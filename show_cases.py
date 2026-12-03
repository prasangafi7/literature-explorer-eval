"""Print question, reference, answer and Ragas scores for given ids (manual judge check).
Usage: python show_cases.py A13 F01 A11
"""
import csv, json, sys

def load_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return {r["id"]: r for r in map(json.loads, filter(str.strip, f))}

tests = load_jsonl("data/testset.jsonl")
resp = load_jsonl("raw/responses.jsonl")
with open("results/ragas_scores.csv") as f:
    scores = {r["id"]: r for r in csv.DictReader(f)}

for qid in sys.argv[1:]:
    t, s = tests[qid], scores.get(qid, {})
    answer = resp[qid]["response"]["choices"][0]["message"]["content"]
    print("=" * 80)
    print(qid, t["type"], {k: v for k, v in s.items() if v and k not in ("id", "type")})
    print("Q:     ", t["question"])
    print("REF:   ", t.get("reference", ""))
    print("ANSWER:", answer[:1000])