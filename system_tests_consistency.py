"""Consistency test: ask 5 questions 2 more times and compare with the first answer.

Same answer text? Same retrieved sources? Results: raw/system/consistency.json (cached).
"""
import json, os, time
from pathlib import Path

import requests
from dotenv import load_dotenv

load_dotenv()
BASE = os.environ["RAG_BASE_URL"]
H = {"Authorization": f"Bearer {os.environ['RAG_API_KEY']}", "Content-Type": "application/json"}
IDS = ["A02", "B05", "D04", "E04", "F06"]
REPEATS = 2
OUT = Path("raw/system/consistency.json")

first = {r["id"]: r for r in map(json.loads, open("raw/responses.jsonl", encoding="utf-8"))}
results = json.loads(OUT.read_text(encoding="utf-8")) if OUT.exists() else {}

def answer_and_sources(resp):
    return (resp["choices"][0]["message"]["content"],
            [(c["source"], c["page"]) for c in resp["contexts"]])

for qid in IDS:
    runs = results.get(qid, [])
    while len(runs) < REPEATS:
        r = requests.post(f"{BASE}/v1/chat/completions", headers=H, timeout=120,
                          json={"messages": [{"role": "user", "content": first[qid]["question"]}]})
        with open("raw/request_log.jsonl", "a", encoding="utf-8") as f:
            f.write(json.dumps({"id": f"cons:{qid}", "status": r.status_code}) + "\n")
        runs.append(r.json() if r.ok else {"error": r.status_code})
        results[qid] = runs
        OUT.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
        time.sleep(1.5)

    a0, s0 = answer_and_sources(first[qid]["response"])
    same_answer = sum(answer_and_sources(r)[0] == a0 for r in runs if "error" not in r)
    same_sources = sum(answer_and_sources(r)[1] == s0 for r in runs if "error" not in r)
    print(f"{qid}: identical answer {same_answer}/{REPEATS}, identical sources {same_sources}/{REPEATS}")
    if same_answer < REPEATS:
        print("   first :", a0[:150])
        for r in runs:
            print("   repeat:", answer_and_sources(r)[0][:150])