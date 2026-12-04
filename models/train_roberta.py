"""Fine-tune RoBERTa on the transit feedback data (CS554 final project) - runs on your PC.

Put this file next to relevance.csv and categories.csv, then run:   python train_roberta.py
Uses a GPU if you have one (roberta-base); otherwise distilroberta-base on the CPU.
Results are saved to roberta_results.json after each step, so nothing is lost if you stop it.
"""
import json, time, random
import csv, os, sys
os.environ["USE_HUB_KERNELS"] = "0"   # the optional 'kernels' add-on is blocked on this PC and not needed
import numpy as np, torch
from torch.utils.data import DataLoader
from transformers import AutoTokenizer, AutoModelForSequenceClassification, get_linear_schedule_with_warmup
from sklearn.metrics import f1_score, precision_score, recall_score, roc_auc_score, average_precision_score

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
if DEVICE == "cuda":            # full setting on a GPU
    MODEL_NAME, MAX_LEN, EPOCHS_REL, EPOCHS_CAT = "roberta-base", 256, 2, 3
else:                           # CPU: smaller RoBERTa and shorter inputs so it finishes in about an hour
    MODEL_NAME, MAX_LEN, EPOCHS_REL, EPOCHS_CAT = "distilroberta-base", 128, 2, 2
    torch.set_num_threads(os.cpu_count() or 4)
BATCH = 16
LR = 3e-5 if DEVICE == "cpu" else 2e-5
SEED = 0
print("Device:", DEVICE, "| model:", MODEL_NAME)


def set_seed(s=SEED):
    random.seed(s); np.random.seed(s); torch.manual_seed(s); torch.cuda.manual_seed_all(s)


def load_tokenizer():
    return AutoTokenizer.from_pretrained(MODEL_NAME)


def load_model(n_labels, multi):
    return AutoModelForSequenceClassification.from_pretrained(
        MODEL_NAME, num_labels=n_labels,
        problem_type="multi_label_classification" if multi else "single_label_classification",
        use_kernels=False)


def batches(tok, texts, labels=None, shuffle=False):
    idx = list(range(len(texts)))
    def collate(ix):
        enc = tok([str(texts[i]) for i in ix], truncation=True, max_length=MAX_LEN, padding=True, return_tensors="pt")
        if labels is not None:
            enc["labels"] = torch.tensor(np.array([labels[i] for i in ix]))
        return enc
    return DataLoader(idx, batch_size=BATCH, shuffle=shuffle, collate_fn=collate)


def train(texts, labels, n_labels, multi, epochs, tag):
    set_seed()
    tok = load_tokenizer()
    model = load_model(n_labels, multi).to(DEVICE)
    labels = [np.asarray(l, dtype=np.float32) for l in labels] if multi else [int(l) for l in labels]
    dl = batches(tok, texts, labels, shuffle=True)
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=0.01)
    steps = len(dl) * epochs
    sch = get_linear_schedule_with_warmup(opt, int(0.06 * steps), steps)
    use_amp = DEVICE == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    model.train(); t0 = time.time()
    for ep in range(epochs):
        tot = 0.0
        for b in dl:
            b = {k: v.to(DEVICE) for k, v in b.items()}
            with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=use_amp):
                loss = model(**b).loss
            opt.zero_grad(); scaler.scale(loss).backward(); scaler.step(opt); scaler.update(); sch.step()
            tot += loss.item()
        print(f"  [{tag}] epoch {ep + 1}/{epochs}  loss {tot / len(dl):.4f}  ({(time.time() - t0) / 60:.1f} min)")
    model.eval()
    return tok, model


@torch.no_grad()
def predict(tok, model, texts, multi):
    """returns probabilities and the [CLS] embedding of the fine-tuned encoder"""
    probs, embs = [], []
    for b in batches(tok, texts):
        b = {k: v.to(DEVICE) for k, v in b.items()}
        out = model(**b, output_hidden_states=True)
        logits = out.logits.float()
        probs.append((torch.sigmoid(logits) if multi else torch.softmax(logits, -1)).cpu().numpy())
        h = out.hidden_states[-1][:, 0, :].float()
        embs.append(torch.nn.functional.normalize(h, dim=-1).cpu().numpy())
    return np.vstack(probs), np.vstack(embs)


RESULTS = {}
HERE = os.path.dirname(os.path.abspath(__file__))


def read(name):
    with open(os.path.join(HERE, name), encoding="utf-8") as f:
        return list(csv.DictReader(f))


def texts(rows): return [r["text"] for r in rows]


# ---------- Experiment A: relevance filter ----------
def run_relevance():
    rows = read("relevance.csv")
    tr = [r for r in rows if r["split"] in ("train", "val")]
    te = [r for r in rows if r["split"] == "test"]
    print(f"\nA. Relevance filter: train on {len(tr)} GPT filter labels, test on {len(te)} hand-coded comments")
    tok, model = train(texts(tr), [int(r["label"]) for r in tr], 2, False, EPOCHS_REL, "relevance")
    p, _ = predict(tok, model, texts(te), False)
    pred = p.argmax(1); y = np.array([int(r["label"]) for r in te])
    RESULTS["A_relevance_roberta"] = dict(P=precision_score(y, pred), R=recall_score(y, pred), F1=f1_score(y, pred))
    print("   RoBERTa (fine-tuned on GPT labels): P %.2f  R %.2f  F1 %.2f" % tuple(RESULTS["A_relevance_roberta"].values()))
    del model


# ---------- Experiments C + D: categories under domain shift, and novelty detection ----------
CATS = []


def Y(rows): return np.array([[float(r[c]) for c in CATS] for r in rows], dtype=np.float32)


def run_categories():
    rows = read("categories.csv")
    CATS[:] = [c for c in rows[0].keys() if c not in ("source", "split", "text")]
    pick = lambda src, sp: [r for r in rows if r["source"] == src and r["split"] == sp]
    ptr, pva, pte = pick("pittsburgh", "train"), pick("pittsburgh", "val"), pick("pittsburgh", "test")
    rtr, rte = pick("reddit", "cat_train"), pick("reddit", "cat_test")

    def cat_scores(tok, model, d):
        p, _ = predict(tok, model, texts(d), True)
        pred = (p >= 0.5).astype(int); t = Y(d).astype(int)
        return f1_score(t, pred, average="micro", zero_division=0), f1_score(t, pred, average="macro", zero_division=0)

    out = {}
    for name, d in [("Pittsburgh only", ptr), ("Pittsburgh + Reddit", ptr + rtr)]:
        print(f"\nC. Category classifier trained on {name} ({len(d)} comments)")
        tok, model = train(texts(d), list(Y(d)), len(CATS), True, EPOCHS_CAT, name)
        out[name] = dict(zip(["pitt_micro", "pitt_macro"], cat_scores(tok, model, pte)))
        out[name].update(zip(["reddit_micro", "reddit_macro"], cat_scores(tok, model, rte)))
        print("   Pittsburgh test micro/macro F1 %.2f/%.2f | Reddit test %.2f/%.2f" % tuple(out[name].values()))
        RESULTS["C_domain_shift_roberta"] = out
        if name == "Pittsburgh only":
            run_novelty(tok, model, ptr, pva, pick)
        del model


def run_novelty(tok, model, ptr, pva, pick):
    print("\nD. Novelty detection with the Pittsburgh-only RoBERTa")
    get = lambda d: predict(tok, model, texts(d), True)
    p_tr, e_tr = get(ptr)
    ytr = Y(ptr)
    cent = np.vstack([e_tr[ytr[:, k] == 1].mean(0) for k in range(len(CATS)) if ytr[:, k].any()])
    cent /= np.linalg.norm(cent, axis=1, keepdims=True)

    def scores(d):
        p, e = get(d)
        return {"Confidence threshold (MSP)": 1 - p.max(1),
                "Distance: category centroid": 1 - (e @ cent.T).max(1),
                "Distance: kNN (k=10)": 1 - np.sort(e @ e_tr.T, 1)[:, -10:].mean(1)}

    s_val = scores(pva)
    s_cal = scores(pick("reddit", "nov_calib"))
    s_kn = scores(pick("reddit", "nov_test_known"))
    s_nv = scores(pick("reddit", "nov_test_novel"))
    res = {}
    for d in s_kn:
        y = np.r_[np.zeros(len(s_kn[d])), np.ones(len(s_nv[d]))]
        s = np.r_[s_kn[d], s_nv[d]]
        row = dict(AUROC=roc_auc_score(y, s), AUPRC=average_precision_score(y, s))
        for cal, ref in [("pitt", s_val[d]), ("reddit", s_cal[d])]:
            thr = np.percentile(ref, 95)
            row[f"TPR_{cal}"] = float((s_nv[d] > thr).mean()); row[f"FPR_{cal}"] = float((s_kn[d] > thr).mean())
        res[d] = row
        print("   %-30s AUROC %.2f AUPRC %.2f | Pittsburgh threshold TPR %.2f FPR %.2f | Reddit-calibrated TPR %.2f FPR %.2f"
              % (d, row["AUROC"], row["AUPRC"], row["TPR_pitt"], row["FPR_pitt"], row["TPR_reddit"], row["FPR_reddit"]))
    RESULTS["D_novelty_roberta"] = res
    save()


def save():
    json.dump(RESULTS, open(os.path.join(HERE, "roberta_results.json"), "w"), indent=2, default=float)
    print("\n================ SUMMARY (screenshot this) ================")
    rnd = lambda o: {k: rnd(v) for k, v in o.items()} if isinstance(o, dict) else round(float(o), 2)
    print(json.dumps(rnd(RESULTS), indent=1))


if __name__ == "__main__":
    print("This trains 3 models. On a CPU it takes about 1 hour; leave the window open.")
    run_relevance()
    save()
    run_categories()
    save()
