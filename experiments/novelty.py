"""Novelty detection: confidence-threshold (MSP) vs distance-based detectors,
with and without domain calibration, on (N1) simulated unknown Pittsburgh categories
and (N2) real Reddit outside-taxonomy concerns."""
import json, csv, random, numpy as np, openpyxl
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.multiclass import OneVsRestClassifier
from sklearn.preprocessing import MultiLabelBinarizer, normalize
from sklearn.decomposition import TruncatedSVD
from sklearn.metrics import roc_auc_score, average_precision_score
from sklearn.model_selection import train_test_split

# ---- paths: run from the project folder (the one holding reddit_transit_all.csv) ----
U = "./"                                            # Reddit files: pilot_300.csv, relevance.jsonl, reddit_labels_v3.jsonl ...
P = "pittsburgh_results.jsonl"                      # Pittsburgh labeled comments (private, not included)
HAND = "Reddit_Hand_Coding_60.xlsx"                 # our 60 hand-coded test comments

NO = "no_actionable_transit_request"
eval_ids = [r["id"] for r in list(csv.DictReader(open(U + "pilot_300.csv", encoding="utf-8-sig")))[20:80]]
E = set(eval_ids)

PX, PY = [], []
for l in open(P, encoding="utf-8"):
    r = json.loads(l)
    if r.get("status") != "ok": continue
    res = r["result"]
    cats = sorted({s["category"] for s in (res.get("service_requests") or []) if s.get("category") and s["category"] != NO})
    if cats:
        PX.append(res["comment"].lower()); PY.append(cats)
CATS = sorted({c for y in PY for c in y})

v3 = {}
for l in open(U + "reddit_labels_v3.jsonl", encoding="utf-8"):
    r = json.loads(l)
    if r.get("status") == "ok": v3[r["id"]] = r
ws = openpyxl.load_workbook(HAND)["Coding"]
hdr = [c.value for c in ws[1]]
H = {row[1]: dict(zip(hdr, row)) for row in ws.iter_rows(min_row=2, values_only=True)}


def status(i):  # human label for the 60 eval comments, GPT v3 otherwise
    return H[i]["feedback_status"] if i in H else v3[i]["result"]["feedback_status"]


def rcats(i):
    return sorted({s["category"] for s in v3[i]["result"]["service_requests"] if s["taxonomy_valid"]})


class Model:
    def __init__(self, X, Y, labels):
        self.v = TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True)
        T = self.v.fit_transform(X)
        self.mlb = MultiLabelBinarizer(classes=labels).fit(Y)
        self.clf = OneVsRestClassifier(LogisticRegression(max_iter=3000, class_weight="balanced", C=4)).fit(T, self.mlb.transform(Y))
        self.svd = TruncatedSVD(150, random_state=0).fit(T)
        Z = normalize(self.svd.transform(T))
        Yb = self.mlb.transform(Y)
        self.cent = normalize(np.vstack([Z[Yb[:, k] == 1].mean(0) for k in range(Yb.shape[1])]))
        self.Ztr = Z

    def scores(self, X):
        T = self.v.transform(X)
        msp = 1 - self.clf.predict_proba(T).max(1)                     # confidence-threshold baseline
        Z = normalize(self.svd.transform(T))
        cen = 1 - (Z @ self.cent.T).max(1)                              # distance to nearest known category
        knn = 1 - np.sort(Z @ self.Ztr.T, 1)[:, -10:].mean(1)            # distance to 10 nearest known comments
        return {"Confidence threshold (MSP)": msp, "Distance: category centroid": cen, "Distance: kNN (k=10)": knn}


def metr(known, novel, thr):
    y = np.r_[np.zeros(len(known)), np.ones(len(novel))]
    s = np.r_[known, novel]
    return roc_auc_score(y, s), average_precision_score(y, s), (novel > thr).mean(), (known > thr).mean()


# ---------------- N1: simulated unknown categories (leave one category out, Pittsburgh) ----------------
print("N1  Leave-one-category-out on Pittsburgh (in-domain), mean over 9 categories")
Ptr, Pte, PYtr, PYte = train_test_split(PX, PY, test_size=0.2, random_state=0)
agg = {}
for held in CATS:
    tr = [(x, y) for x, y in zip(Ptr, PYtr) if held not in y]
    keep = [c for c in CATS if c != held]
    trX, trY = [x for x, _ in tr], [y for _, y in tr]
    trX, vaX = trX[:int(.85 * len(trX))], trX[int(.85 * len(trX)):]
    trY = trY[:len(trX)]
    m = Model(trX, trY, keep)
    va = m.scores(vaX)
    kn = [x for x, y in zip(Pte, PYte) if held not in y]
    nv = [x for x, y in zip(Pte, PYte) if y == [held]]
    if len(nv) < 10: continue
    sk, sn = m.scores(kn), m.scores(nv)
    for d in sk:
        thr = np.percentile(va[d], 95)
        agg.setdefault(d, []).append(metr(sk[d], sn[d], thr))
for d, v in agg.items():
    a = np.mean(v, 0)
    print("  %-30s AUROC %.2f  AUPRC %.2f  TPR %.2f  FPR %.2f   (%d held-out categories)" % (d, *a, len(v)))

# ---------------- N2: real novelty on Reddit ----------------
print("\nN2  Train on Pittsburgh, detect Reddit OUTSIDE_TAXONOMY vs IN_TAXONOMY comments")
rng = random.Random(0)
ids = [i for i in v3 if status(i) in ("IN_TAXONOMY", "OUTSIDE_TAXONOMY")]
known_pool = [i for i in ids if status(i) == "IN_TAXONOMY" and i not in E]
rng.shuffle(known_pool)
n3 = len(known_pool) // 3
adapt = known_pool[:n3]          # Reddit known comments added to training (cross-platform model only)
calib = known_pool[n3:2 * n3]    # Reddit known comments used only to set the threshold
test_known = known_pool[2 * n3:] + [i for i in ids if i in E and status(i) == "IN_TAXONOMY"]
test_novel = [i for i in ids if status(i) == "OUTSIDE_TAXONOMY"]
print("  Reddit adapt %d, calibration %d (known only) | test known %d, test novel %d" % (len(adapt), len(calib), len(test_known), len(test_novel)))
body = lambda i: v3[i]["body"].lower()

trX, vaX, trY, vaY = train_test_split(Ptr, PYtr, test_size=0.15, random_state=0)
rows = []
for train_name, X, Y in [("Pittsburgh only", trX, trY),
                         ("Pittsburgh + Reddit (cross-platform)", trX + [body(i) for i in adapt], trY + [rcats(i) for i in adapt])]:
    m = Model(X, Y, CATS)
    sp = m.scores(vaX)                     # Pittsburgh validation (known)
    sc = m.scores([body(i) for i in calib])  # Reddit calibration (known)
    sk = m.scores([body(i) for i in test_known]); sn = m.scores([body(i) for i in test_novel])
    for d in sk:
        for cal_name, ref in [("Pittsburgh threshold", sp[d]), ("Reddit-calibrated threshold", sc[d])]:
            rows.append((train_name, d, cal_name) + metr(sk[d], sn[d], np.percentile(ref, 95)))
        if train_name == "Pittsburgh only":
            print("  median score %-28s Pittsburgh known %.2f | Reddit known %.2f | Reddit novel %.2f" %
                  (d, np.median(sp[d]), np.median(sk[d]), np.median(sn[d])))
print()
for r in rows:
    print("  %-38s %-28s %-28s AUROC %.2f AUPRC %.2f TPR %.2f FPR %.2f" % r)
json.dump(rows, open("novelty_rows.json", "w"))
