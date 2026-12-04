"""Build the two CSV files the Colab notebook needs, using exactly the same splits as the
classical experiments (so the RoBERTa numbers are directly comparable)."""
import json, csv, random, os
from sklearn.model_selection import train_test_split
import openpyxl

# ---- paths: run from the project folder (the one holding reddit_transit_all.csv) ----
U = "./"                                            # Reddit files: pilot_300.csv, relevance.jsonl, reddit_labels_v3.jsonl ...
P = "pittsburgh_results.jsonl"                      # Pittsburgh labeled comments (private, not included)
HAND = "Reddit_Hand_Coding_60.xlsx"                 # our 60 hand-coded test comments

NO = "no_actionable_transit_request"
OUT = "models/"   # training files for the scripts in models/
os.makedirs(OUT, exist_ok=True)

eval_ids = [r["id"] for r in list(csv.DictReader(open(U + "pilot_300.csv", encoding="utf-8-sig")))[20:80]]
E = set(eval_ids)
allrows = {r["id"]: r for r in csv.DictReader(open(U + "reddit_transit_all.csv", encoding="utf-8-sig"))}
ws = openpyxl.load_workbook(HAND)["Coding"]
hdr = [c.value for c in ws[1]]
H = {row[1]: dict(zip(hdr, row)) for row in ws.iter_rows(min_row=2, values_only=True)}

# ---- 1. relevance.csv: GPT filter labels (train/val) + 60 human-coded (test)
rel = {}
for l in open(U + "relevance.jsonl", encoding="utf-8"):
    r = json.loads(l); rel[r["id"]] = r["keep"]
tr = [i for i in rel if i not in E and i in allrows]
random.Random(0).shuffle(tr)
nval = len(tr) // 10
with open(OUT + "relevance.csv", "w", newline="", encoding="utf-8") as f:
    w = csv.writer(f); w.writerow(["id", "text", "label", "split"])
    for k, i in enumerate(tr):
        w.writerow([i, allrows[i]["body"], int(rel[i]), "val" if k < nval else "train"])
    for i in eval_ids:
        w.writerow([i, allrows[i]["body"], int(H[i]["feedback_status"] != "NOT_RELEVANT_FEEDBACK"), "test"])

# ---- 2. categories.csv: Pittsburgh + Reddit, with category columns and novelty roles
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
status = lambda i: H[i]["feedback_status"] if i in H else v3[i]["result"]["feedback_status"]
rcats = lambda i: sorted({s["category"] for s in v3[i]["result"]["service_requests"] if s["taxonomy_valid"]})

rows = []
Ptr, Pte, PYtr, PYte = train_test_split(PX, PY, test_size=0.2, random_state=0)
trX, vaX, trY, vaY = train_test_split(Ptr, PYtr, test_size=0.15, random_state=0)
for X, Y, sp in [(trX, trY, "train"), (vaX, vaY, "val"), (Pte, PYte, "test")]:
    rows += [("pittsburgh", sp, x, y) for x, y in zip(X, Y)]

# Reddit category split (same as the domain-shift experiment)
RID = [i for i in v3 if rcats(i)]
rtr = [i for i in RID if i not in E]; rte = [i for i in RID if i in E]
random.seed(0); random.shuffle(rtr); cut = len(rtr) // 4
rows += [("reddit", "cat_test", v3[i]["body"].lower(), rcats(i)) for i in rte + rtr[:cut]]
rows += [("reddit", "cat_train", v3[i]["body"].lower(), rcats(i)) for i in rtr[cut:]]

# Reddit novelty split (same as the novelty experiment)
rng = random.Random(0)
ids = [i for i in v3 if status(i) in ("IN_TAXONOMY", "OUTSIDE_TAXONOMY")]
kp = [i for i in ids if status(i) == "IN_TAXONOMY" and i not in E]
rng.shuffle(kp); n3 = len(kp) // 3
roles = {}
for i in kp[:n3]: roles[i] = "nov_adapt"
for i in kp[n3:2 * n3]: roles[i] = "nov_calib"
for i in kp[2 * n3:] + [i for i in ids if i in E and status(i) == "IN_TAXONOMY"]: roles[i] = "nov_test_known"
for i in ids:
    if status(i) == "OUTSIDE_TAXONOMY": roles[i] = "nov_test_novel"
for i, role in roles.items():
    rows.append(("reddit", role, v3[i]["body"].lower(), rcats(i) if role != "nov_test_novel" else []))

with open(OUT + "categories.csv", "w", newline="", encoding="utf-8") as f:
    w = csv.writer(f); w.writerow(["source", "split", "text"] + CATS)
    for s, sp, x, y in rows:
        w.writerow([s, sp, x] + [int(c in y) for c in CATS])
from collections import Counter
print(Counter((r[0], r[1]) for r in rows))
print(Counter(r[3] for r in csv.DictReader(open(OUT + "relevance.csv", encoding="utf-8")) for _ in [0]) if False else "")
print(Counter(r["split"] for r in csv.DictReader(open(OUT + "relevance.csv", encoding="utf-8"))))
