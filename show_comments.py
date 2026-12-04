"""Show the labeled Reddit comments in a readable way.

    python show_comments.py            # in-taxonomy comments (default)
    python show_comments.py outside    # comments with an outside-taxonomy concern
    python show_comments.py dropped    # comments judged not relevant
    python show_comments.py all        # everything
"""
import json
import sys
import textwrap

FILE = "reddit_labels_v3.jsonl"
group = (sys.argv[1] if len(sys.argv) > 1 else "in").lower()

recs = [json.loads(line) for line in open(FILE, encoding="utf-8")]
recs = [r for r in recs if r.get("status") == "ok"]


def wrap(text, indent="   "):
    return textwrap.fill(" ".join(text.split()), width=110, initial_indent=indent, subsequent_indent=indent)


def show(r, k):
    res = r["result"]
    print(f"\n[{k}] {r['city']}  |  {res['feedback_status']}")
    print(wrap(r["body"]))
    for s in res["service_requests"]:
        print(f"   -> {s['category']} / {s['subtype']}")
        print(f"      place: {s['location']} ({s['location_role']})")
        print(f"      quote: \"{s['evidence']}\"")
    for o in res["outside_taxonomy_concerns"]:
        print(f"   -> OUTSIDE TAXONOMY: {o['description']}")
        print(f"      place: {o['location']} ({o['location_role']})")
        print(f"      quote: \"{o['evidence']}\"")
    if not res["service_requests"] and not res["outside_taxonomy_concerns"]:
        print(f"   -> why dropped: {res['explanation']}")


chosen = []
for r in recs:
    res = r["result"]
    has_in = any(s["taxonomy_valid"] for s in res["service_requests"])
    has_out = bool(res["outside_taxonomy_concerns"])
    if (group == "all" or (group == "in" and has_in) or (group == "outside" and has_out)
            or (group == "dropped" and not has_in and not has_out)):
        chosen.append(r)

print(f"{len(chosen)} comments ({group})")
print("=" * 110)
for k, r in enumerate(chosen, 1):
    show(r, k)
