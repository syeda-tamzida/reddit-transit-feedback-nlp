import os; exec(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "exp_all.py")).read().split("# ---------- Task B")[0])
import openpyxl
ws = openpyxl.load_workbook(HAND)["Coding"]
hdr = [c.value for c in ws[1]]
H = {r[1]: dict(zip(hdr, r)) for r in ws.iter_rows(min_row=2, values_only=True)}
yh = [int(H[i]["feedback_status"] != "NOT_RELEVANT_FEEDBACK") for i in ev]
preds["GPT detailed v3"] = y
print("\nTask A vs HUMAN labels, n=%d, relevant=%d" % (len(ev), sum(yh)))
for k, p in preds.items():
    print("  %-38s P %.2f R %.2f F1 %.2f" % (k, precision_score(yh, p), recall_score(yh, p), f1_score(yh, p)))
