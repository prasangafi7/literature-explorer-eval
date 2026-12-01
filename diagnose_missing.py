"""Diagnose the papers the coverage test could not find (about 7 requests).

For each missing PDF: file size, pages, how much text is extractable, then query
/v1/context with an exact sentence from page 1 to see if the paper is in the index at all.
"""
import json, os, re, unicodedata
from pathlib import Path

import requests
from dotenv import load_dotenv
from pypdf import PdfReader

load_dotenv()
BASE = os.environ["RAG_BASE_URL"]
H = {"Authorization": f"Bearer {os.environ['RAG_API_KEY']}", "Content-Type": "application/json"}
norm = lambda s: unicodedata.normalize("NFC", s)

cov = json.load(open("raw/system/coverage.json", encoding="utf-8"))
missing = [f for f, r in cov.items() if r["status"] == 200 and not r["found"]]
extra_queries = {"122": "Cradle: Empowering Foundation Agents towards General Computer Control"}

results = {}
for fname in missing:
    path = Path("data/papers") / fname
    size_mb = round(path.stat().st_size / 1e6, 1)
    try:
        reader = PdfReader(path)
        pages = len(reader.pages)
        text = " ".join((reader.pages[i].extract_text() or "") for i in range(min(2, pages)))
    except Exception as e:
        pages, text = None, ""
        print(f"{fname}: could not read PDF ({e})")
    text = re.sub(r"\s+", " ", text)

    # pick an ordinary sentence of 12-30 words from the first two pages
    sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+", text)
                 if 12 <= len(s.split()) <= 30]
    queries = [sentences[len(sentences) // 2]] if sentences else []
    if fname[:3] in extra_queries:
        queries.append(extra_queries[fname[:3]])

    tries = []
    for q in queries:
        r = requests.post(f"{BASE}/v1/context", headers=H, json={"query": q}, timeout=60)
        with open("raw/request_log.jsonl", "a", encoding="utf-8") as f:
            f.write(json.dumps({"id": f"diag:{fname[:3]}", "status": r.status_code}) + "\n")
        srcs = [norm(c["source"]) for c in r.json().get("contexts", [])] if r.ok else []
        tries.append({"query": q, "found": norm(fname) in srcs, "sources": srcs})

    results[fname] = {"size_mb": size_mb, "pages": pages,
                      "chars_first_2_pages": len(text), "tries": tries}
    print("=" * 70)
    print(f"{fname}\n  size {size_mb} MB | pages {pages} | text chars on p.1-2: {len(text)}")
    for t in tries:
        print(f"  query: {t['query'][:90]}...")
        print(f"  FOUND: {t['found']}  | top source: {t['sources'][0] if t['sources'] else '-'}")

Path("raw/system/missing_diagnosis.json").write_text(
    json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
print("\nSaved raw/system/missing_diagnosis.json")