"""Offline analysis of the cached responses (no endpoint requests).

Reports latency (median, p95), retrieval hit@1/hit@5 against the test set's
source_doc, and how often the 5 retrieved chunks contain duplicates.
"""
import json, statistics, unicodedata
from collections import defaultdict
from pathlib import Path

norm = lambda s: unicodedata.normalize("NFC", s or "")

tests = {r["id"]: r for r in (json.loads(l) for l in open("data/testset.jsonl", encoding="utf-8") if l.strip())}
resps = {r["id"]: r for r in (json.loads(l) for l in open("raw/responses.jsonl", encoding="utf-8") if l.strip())}


def p95(values):
    values = sorted(values)
    return values[min(len(values) - 1, int(round(0.95 * (len(values) - 1))))]


by_type = defaultdict(list)
rows = []
for qid, t in tests.items():
    r = resps.get(qid)
    if not r or r["status"] != 200:
        print(f"{qid}: no successful response")
        continue
    chunks = r["response"].get("contexts", [])
    sources = [norm(c["source"]) for c in chunks]
    texts = [c["text"] for c in chunks]

    expected = [norm(d) for d in t.get("source_doc", "").split(" | ") if d.endswith(".pdf")]
    hit5 = hit1 = None
    if expected:                                    # only questions with a known source PDF
        hit5 = any(e in sources for e in expected)
        hit1 = bool(sources) and sources[0] in expected

    row = {"id": qid, "type": t["type"], "latency": r["latency_s"], "hit1": hit1, "hit5": hit5,
           "unique_sources": len(set(sources)),
           "duplicate_text": len(texts) - len(set(texts)),
           "top_score": max((c["score"] for c in chunks), default=None)}
    rows.append(row)
    by_type[t["type"]].append(row)

# ---------- 1. Latency ----------
lat = [r["latency"] for r in rows]
print(f"\nLATENCY (n={len(lat)}): median {statistics.median(lat):.2f}s, "
      f"p95 {p95(lat):.2f}s, min {min(lat):.2f}s, max {max(lat):.2f}s")

# ---------- 2. Retrieval hit rate per type ----------
print(f"\n{'type':14s} {'n':>3s} {'hit@1':>7s} {'hit@5':>7s} {'median_s':>9s} {'dup_q':>6s}")
for typ, rs in sorted(by_type.items()):
    scored = [r for r in rs if r["hit5"] is not None]
    h1 = f"{sum(r['hit1'] for r in scored)}/{len(scored)}" if scored else "-"
    h5 = f"{sum(r['hit5'] for r in scored)}/{len(scored)}" if scored else "-"
    dup = sum(r["duplicate_text"] > 0 for r in rs)
    print(f"{typ:14s} {len(rs):3d} {h1:>7s} {h5:>7s} {statistics.median(r['latency'] for r in rs):9.2f} {dup:6d}")

# ---------- 3. Misses: the interesting cases to read by hand ----------
misses = [r["id"] for r in rows if r["hit5"] is False]
print(f"\nRetrieval misses (source paper NOT in top 5): {misses}")

dups = [(r["id"], r["duplicate_text"]) for r in rows if r["duplicate_text"] > 0]
print(f"Responses with identical chunks (id, n duplicates): {dups}")

Path("results").mkdir(exist_ok=True)
with open("results/retrieval_latency.json", "w", encoding="utf-8") as f:
    json.dump(rows, f, indent=2)
print("\nPer-question details saved to results/retrieval_latency.json")
