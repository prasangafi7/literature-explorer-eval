"""Coverage test: can every PDF be retrieved by its own title via /v1/context?

One request per PDF (~182). Results are cached in raw/system/coverage.json,
so re-running only requests the papers that are still missing.
"""
import json, os, re, time, unicodedata
from pathlib import Path

import requests
from dotenv import load_dotenv

load_dotenv()
BASE = os.environ["RAG_BASE_URL"]
HEADERS = {"Authorization": f"Bearer {os.environ['RAG_API_KEY']}",
           "Content-Type": "application/json"}
OUT = Path("raw/system/coverage.json")
LOG = Path("raw/request_log.jsonl")
BACKOFF = [5, 10, 20]

norm = lambda s: unicodedata.normalize("NFC", s)
title_of = lambda fname: re.sub(r"^\d+\s*-\s*", "", fname[:-4]).strip()   # "175 - WOLF.pdf" -> "WOLF"


def ask_context(query, key):
    for attempt in range(1, len(BACKOFF) + 2):
        start = time.perf_counter()
        try:
            r = requests.post(f"{BASE}/v1/context", headers=HEADERS, json={"query": query}, timeout=60)
            status = r.status_code
        except requests.RequestException:
            r, status = None, None
        latency = round(time.perf_counter() - start, 3)
        with LOG.open("a", encoding="utf-8") as f:
            f.write(json.dumps({"time": time.time(), "id": f"cov:{key}", "attempt": attempt,
                                "status": status, "latency_s": latency}) + "\n")
        if status == 200:
            return status, latency, r.json()
        if status not in (None, 429, 500, 502, 503, 504) or attempt > len(BACKOFF):
            return status, latency, None
        time.sleep(BACKOFF[attempt - 1])


def main():
    files = sorted(norm(p) for p in os.listdir("data/papers") if p.lower().endswith(".pdf"))
    results = json.loads(OUT.read_text(encoding="utf-8")) if OUT.exists() else {}

    for i, fname in enumerate(files, 1):
        if results.get(fname, {}).get("status") == 200:
            continue                                        # cached
        title = title_of(fname)
        status, latency, data = ask_context(title, fname[:3])
        sources = [norm(c["source"]) for c in (data or {}).get("contexts", [])]
        # a duplicate file with the same title also counts as "found"
        same_title = [k for k, s in enumerate(sources) if title_of(s) == title]
        results[fname] = {"title": title, "status": status, "latency_s": latency,
                          "found": bool(same_title),
                          "rank": same_title[0] + 1 if same_title else None,
                          "chunks_from_paper": len(same_title),
                          "sources": sources}
        OUT.parent.mkdir(parents=True, exist_ok=True)
        OUT.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
        mark = f"rank {results[fname]['rank']}" if same_title else "NOT FOUND"
        print(f"[{i}/{len(files)}] {fname[:60]:60s} {mark}")
        time.sleep(1.0)

    ok = [r for r in results.values() if r["status"] == 200]
    found = [r for r in ok if r["found"]]
    print(f"\nPapers tested: {len(ok)} | found in top 5: {len(found)} "
          f"| found at rank 1: {sum(r['rank'] == 1 for r in found)}")
    print("NOT FOUND:")
    for f, r in results.items():
        if r["status"] == 200 and not r["found"]:
            print("  ", f)
    failed = [f for f, r in results.items() if r["status"] != 200]
    if failed:
        print("Request failures (re-run the script to retry):", failed)


if __name__ == "__main__":
    main()
    