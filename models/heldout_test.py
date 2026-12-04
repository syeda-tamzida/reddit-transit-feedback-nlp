"""Held-out-category novelty test for TF-IDF and the fine-tuned DistilRoBERTa (CS554 final project).

Simulates "new concerns": hide a group of categories during training, then check whether each
detector flags comments from the hidden categories as novel. The 8 smaller categories are split into
3 groups, so every one is hidden once; service_availability_change (70% of requests) always stays known.

Put this next to train_roberta.py and categories.csv, then run:   python heldout_test.py
About 75 minutes on a CPU. Results are saved to heldout_results.json after each group.
"""
import json
import os

import numpy as np
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.multiclass import OneVsRestClassifier
from sklearn.preprocessing import normalize

import train_roberta as R

GROUPS = {
    "G1 service level": ["service_level_change"],
    "G2 stops and access": ["stop_change", "stop_facility_change", "access_infrastructure_change"],
    "G3 network, transfers, info, equity": ["transfer_connectivity_change", "process_or_information",
                                            "mode_or_network_design_change", "equity_or_access_need"],
}
OUT = os.path.join(R.HERE, "heldout_results.json")


def labels(r, cats):
    return {c for c in cats if r[c] == "1"}


def detector_scores(prob, emb, emb_tr, ytr):
    cent = np.vstack([emb_tr[ytr[:, k] == 1].mean(0) for k in range(ytr.shape[1])])
    cent = normalize(cent)
    return {"Confidence threshold (MSP)": 1 - prob.max(1),
            "Distance: category centroid": 1 - (emb @ cent.T).max(1),
            "Distance: kNN (k=10)": 1 - np.sort(emb @ emb_tr.T, 1)[:, -10:].mean(1)}


def tfidf_model(tr_text, ytr):
    v = TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True)
    T = v.fit_transform(tr_text)
    clf = OneVsRestClassifier(LogisticRegression(max_iter=3000, class_weight="balanced", C=4)).fit(T, ytr)
    svd = TruncatedSVD(150, random_state=0).fit(T)
    emb_tr = normalize(svd.transform(T))
    def get(texts):
        X = v.transform(texts)
        return clf.predict_proba(X), normalize(svd.transform(X))
    return get, emb_tr


def roberta_model(tr_text, ytr, n):
    tok, model = R.train(tr_text, list(ytr.astype(np.float32)), n, True, R.EPOCHS_CAT, "roberta")
    get = lambda texts: R.predict(tok, model, texts, True)
    _, emb_tr = get(tr_text)
    return get, emb_tr


def metrics(s_val, s_kn, s_nv):
    y = np.r_[np.zeros(len(s_kn)), np.ones(len(s_nv))]
    s = np.r_[s_kn, s_nv]
    thr = np.percentile(s_val, 95)
    return dict(AUROC=roc_auc_score(y, s), AUPRC=average_precision_score(y, s),
                TPR=float((s_nv > thr).mean()), FPR=float((s_kn > thr).mean()))


def main():
    rows = R.read("categories.csv")
    cats = [c for c in rows[0].keys() if c not in ("source", "split", "text")]
    P = lambda sp: [r for r in rows if r["source"] == "pittsburgh" and r["split"] == sp]
    tr_all, va_all, te_all = P("train"), P("val"), P("test")
    results = json.load(open(OUT)) if os.path.exists(OUT) else {}

    for gname, held in GROUPS.items():
        if gname in results:
            print(f"{gname}: already done, skipping"); continue
        known = [c for c in cats if c not in held]
        tr = [r for r in tr_all if not (labels(r, cats) & set(held))]
        va = [r for r in va_all if not (labels(r, cats) & set(held))]
        te_kn = [r for r in te_all if not (labels(r, cats) & set(held))]
        te_nv = [r for r in te_all if labels(r, cats) and labels(r, cats) <= set(held)]
        ytr = np.array([[int(r[c]) for c in known] for r in tr])
        text = lambda d: [r["text"] for r in d]
        print(f"\n=== Hiding {gname}: train {len(tr)}, test known {len(te_kn)}, test novel {len(te_nv)} ===")
        results[gname] = {}
        for mname, build in [("TF-IDF", lambda: tfidf_model(text(tr), ytr)),
                             ("DistilRoBERTa", lambda: roberta_model(text(tr), ytr, len(known)))]:
            get, emb_tr = build()
            sc = {k: detector_scores(*get(text(d)), emb_tr, ytr) for k, d in
                  [("val", va), ("kn", te_kn), ("nv", te_nv)]}
            for det in sc["val"]:
                m = metrics(sc["val"][det], sc["kn"][det], sc["nv"][det])
                results[gname][f"{mname} | {det}"] = m
                print("   %-13s %-28s AUROC %.2f  AUPRC %.2f  TPR %.2f  FPR %.2f" % (mname, det, *m.values()))
        json.dump(results, open(OUT, "w"), indent=2)

    print("\n================ SUMMARY: mean over the 3 hidden groups (screenshot this) ================")
    keys = list(next(iter(results.values())).keys())
    for k in keys:
        vals = np.array([[results[g][k][m] for m in ("AUROC", "AUPRC", "TPR", "FPR")] for g in results])
        print("  %-45s AUROC %.2f  AUPRC %.2f  TPR %.2f  FPR %.2f" % (k, *vals.mean(0)))


if __name__ == "__main__":
    main()
