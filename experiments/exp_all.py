import json, csv, re, random, numpy as np
from collections import Counter
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.multiclass import OneVsRestClassifier
from sklearn.preprocessing import MultiLabelBinarizer
from sklearn.metrics import f1_score, precision_score, recall_score
from sklearn.model_selection import train_test_split
# ---- paths: run from the project folder (the one holding reddit_transit_all.csv) ----
U = "./"                                            # Reddit files: pilot_300.csv, relevance.jsonl, reddit_labels_v3.jsonl ...
P = "pittsburgh_results.jsonl"                      # Pittsburgh labeled comments (private, not included)
HAND = "Reddit_Hand_Coding_60.xlsx"                 # our 60 hand-coded test comments

NO = "no_actionable_transit_request"
random.seed(0)

eval_ids = [r["id"] for r in list(csv.DictReader(open(U + "pilot_300.csv", encoding="utf-8-sig")))[20:80]]
E = set(eval_ids)
allrows = {r["id"]: r for r in csv.DictReader(open(U + "reddit_transit_all.csv", encoding="utf-8-sig"))}

# ---------- Task A: relevance ----------
rel = {}
for l in open(U + "relevance.jsonl", encoding="utf-8"):
    r = json.loads(l); rel[r["id"]] = r["keep"]
train_ids = [i for i in rel if i not in E and i in allrows]
Xa = [allrows[i]["body"] for i in train_ids]; ya = [int(rel[i]) for i in train_ids]
print("Task A train (GPT filter labels):", len(Xa), "kept share %.2f" % np.mean(ya))
va = TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True)
ca = LogisticRegression(max_iter=3000, class_weight="balanced", C=2).fit(va.fit_transform(Xa), ya)
# keyword baseline = exploration rule: service problem words + (request words or place)  -> approximated: request/service words
SERV = r"\b(late|delay\w*|on time|frequen\w*|crowd\w*|packed|fares?|drivers?|shelters?|bench(es)?|bus stops?|stations?|route|schedule|transfer\w*|safe\w*|should|need|please|wish|bring back)\b"
v3 = {}
for l in open(U + "reddit_labels_v3.jsonl", encoding="utf-8"):
    r = json.loads(l)
    if r.get("status") == "ok": v3[r["id"]] = r
# silver check on the 60 vs GPT-v3 (human later)
def rel_v3(i): return int(v3[i]["result"]["feedback_status"] != "NOT_RELEVANT_FEEDBACK")
ev = [i for i in eval_ids if i in v3]
y = [rel_v3(i) for i in ev]
texts = [v3[i]["body"] for i in ev]
preds = {"Keyword rule": [int(bool(re.search(SERV, t.lower()))) for t in texts],
         "TF-IDF + LR (trained on GPT filter)": list(ca.predict(va.transform(texts))),
         "GPT short filter": [int(rel[i]) for i in ev]}
print("Task A vs GPT-v3 detailed labels (silver) on", len(ev))
for k, p in preds.items():
    print("  %-38s P %.2f R %.2f F1 %.2f" % (k, precision_score(y, p), recall_score(y, p), f1_score(y, p)))

# ---------- Task B: category ----------
PX, PY = [], []
for l in open(P, encoding="utf-8"):
    r = json.loads(l)
    if r.get("status") != "ok": continue
    res = r["result"]
    PX.append(res["comment"].lower())
    PY.append(sorted({s["category"] for s in (res.get("service_requests") or []) if s.get("category") and s["category"] != NO}))
RX, RY, RID = [], [], []
for i, r in v3.items():
    cats = sorted({s["category"] for s in r["result"]["service_requests"] if s["taxonomy_valid"]})
    if cats:
        RX.append(r["body"].lower()); RY.append(cats); RID.append(i)
mlb = MultiLabelBinarizer().fit(PY + RY)
print("\nTask B: Pittsburgh", len(PX), "| Reddit in-taxonomy (GPT v3)", len(RX), "of which eval", sum(i in E for i in RID))
rtr = [k for k, i in enumerate(RID) if i not in E]; rte = [k for k, i in enumerate(RID) if i in E]
# Reddit held-out test = eval ids + random 25% of the rest (silver), so the test set is larger
random.shuffle(rtr); cut = len(rtr) // 4
rte_all = rte + rtr[:cut]; rtr = rtr[cut:]
def fit(X, Y):
    v = TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True)
    c = OneVsRestClassifier(LogisticRegression(max_iter=3000, class_weight="balanced", C=4)).fit(v.fit_transform(X), mlb.transform(Y))
    return v, c
def score(v, c, X, Y):
    p = c.predict(v.transform(X)); t = mlb.transform(Y)
    return f1_score(t, p, average="micro", zero_division=0), f1_score(t, p, average="macro", zero_division=0)
Ptr, Pte, PYtr, PYte = train_test_split(PX, PY, test_size=0.2, random_state=0)
m1 = fit(Ptr, PYtr)
m2 = fit(Ptr + [RX[k] for k in rtr], PYtr + [RY[k] for k in rtr])
m3 = fit([RX[k] for k in rtr], [RY[k] for k in rtr])
RteX = [RX[k] for k in rte_all]; RteY = [RY[k] for k in rte_all]
print("  Reddit test n=%d, Reddit train n=%d" % (len(RteX), len(rtr)))
for name, m in [("Pittsburgh only", m1), ("Reddit only", m3), ("Pittsburgh + Reddit", m2)]:
    print("  %-22s Pittsburgh test micro/macro F1 %.2f/%.2f | Reddit test %.2f/%.2f" % ((name,) + score(*m, Pte, PYte) + score(*m, RteX, RteY)))
