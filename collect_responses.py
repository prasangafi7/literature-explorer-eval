"""Send every test-set question to the LiteratureExplorer chat endpoint and cache the raw responses.

Usage:
  python collect_responses.py --limit 3        # smoke test: first 3 questions only
  python collect_responses.py                  # all questions (cached ones are skipped)
  python collect_responses.py --ids E05 F07    # only these ids
  python collect_responses.py --force --ids A02  # re-request even if cached
"""
import argparse, json, os, time
from datetime import datetime, timezone
from pathlib import Path

import requests
from dotenv import load_dotenv

load_dotenv()
BASE = os.environ["RAG_BASE_URL"]
HEADERS = {"Authorization": f"Bearer {os.environ['RAG_API_KEY']}",
           "Content-Type": "application/json"}

TESTSET = Path("data/testset.jsonl")
CACHE_DIR = Path("raw/chat")                 # one JSON file per question id
REQUEST_LOG = Path("raw/request_log.jsonl")  # every HTTP request ever sent (budget proof)
MERGED = Path("raw/responses.jsonl")         # final deliverable: all responses in one file

RETRY_STATUS = {429, 500, 502, 503, 504}     # temporary problems: worth retrying
BACKOFF = [5, 10, 20]                        # seconds to wait before attempt 2, 3, 4
PAUSE_BETWEEN = 1.0                          # be polite: 1 s between questions


def now():
    return datetime.now(timezone.utc).isoformat()


def log_request(qid, attempt, status, latency):
    """Append one line per HTTP request, so we can count our budget use."""
    with REQUEST_LOG.open("a", encoding="utf-8") as f:
        f.write(json.dumps({"time": now(), "id": qid, "attempt": attempt,
                            "status": status, "latency_s": latency}) + "\n")


def ask(qid, question):
    """Send one question, retrying only on temporary errors. Returns a result dict."""
    body = {"messages": [{"role": "user", "content": question}]}
    for attempt in range(1, len(BACKOFF) + 2):
        start = time.perf_counter()
        try:
            r = requests.post(f"{BASE}/v1/chat/completions", headers=HEADERS,
                              json=body, timeout=120)
            latency = round(time.perf_counter() - start, 3)
            status = r.status_code
        except requests.RequestException as e:          # timeout, connection error
            latency = round(time.perf_counter() - start, 3)
            status, r = None, None
            error = f"{type(e).__name__}: {e}"
        log_request(qid, attempt, status, latency)

        if status == 200:
            return {"status": 200, "latency_s": latency, "attempts": attempt,
                    "response": r.json(), "error": None}
        if status is not None and status not in RETRY_STATUS:
            # 400/401/403/404...: a permanent problem, retrying will not help
            return {"status": status, "latency_s": latency, "attempts": attempt,
                    "response": None, "error": r.text[:500]}
        if attempt <= len(BACKOFF):
            wait = BACKOFF[attempt - 1]
            print(f"   {qid}: status {status}, waiting {wait}s before retry...")
            time.sleep(wait)

    return {"status": status, "latency_s": latency, "attempts": attempt, "response": None,
            "error": error if status is None else r.text[:500]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, help="only the first N questions (smoke test)")
    ap.add_argument("--ids", nargs="*", help="only these question ids")
    ap.add_argument("--force", action="store_true", help="ignore the cache and re-request")
    args = ap.parse_args()

    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    rows = [json.loads(l) for l in TESTSET.open(encoding="utf-8") if l.strip()]
    if args.ids:
        rows = [r for r in rows if r["id"] in set(args.ids)]
    if args.limit:
        rows = rows[: args.limit]

    sent = cached = failed = 0
    for i, row in enumerate(rows, 1):
        path = CACHE_DIR / f"{row['id']}.json"
        if path.exists() and not args.force:
            old = json.loads(path.read_text(encoding="utf-8"))
            if old["status"] == 200:                     # only successful answers count as cached
                cached += 1
                continue

        result = ask(row["id"], row["question"])
        record = {"id": row["id"], "type": row["type"], "question": row["question"],
                  "requested_at": now(), **result}
        path.write_text(json.dumps(record, ensure_ascii=False, indent=2), encoding="utf-8")
        sent += 1
        failed += result["status"] != 200
        print(f"[{i}/{len(rows)}] {row['id']}: status {result['status']}, "
              f"{result['latency_s']}s, attempts {result['attempts']}")
        time.sleep(PAUSE_BETWEEN)

    # Merge all cached files into one deliverable file
    with MERGED.open("w", encoding="utf-8") as f:
        for p in sorted(CACHE_DIR.glob("*.json")):
            f.write(json.dumps(json.loads(p.read_text(encoding="utf-8")),
                               ensure_ascii=False) + "\n")

    total_requests = sum(1 for _ in REQUEST_LOG.open()) if REQUEST_LOG.exists() else 0
    print(f"\nDone. Asked {sent}, from cache {cached}, failed {failed}.")
    print(f"Total HTTP requests sent so far (all runs): {total_requests}")


if __name__ == "__main__":
    main()