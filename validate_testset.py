"""Validate data/testset.jsonl before it is used in the evaluation.

Checks: valid JSON on every line, unique ids, known types, non-empty questions,
and that every source_doc ending in .pdf exists in data/papers/.
Exits with code 1 if any error is found.
"""
import collections
import json
import os
import sys
import unicodedata

TESTSET = "data/testset.jsonl"
PAPERS_DIR = "data/papers"
TYPES = {"single_fact", "conceptual", "paraphrased", "comparison", "cross_paper",
         "unanswerable", "out_of_scope", "adversarial", "robustness"}


def norm(s):
    """Normalise unicode, so 'é' typed two different ways still matches."""
    return unicodedata.normalize("NFC", s)


rows, errors = [], []

# 1. Every line must be valid JSON
with open(TESTSET, encoding="utf-8") as f:
    for n, line in enumerate(f, 1):
        if not line.strip():
            continue                                   # skip empty lines
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError as e:
            errors.append(f"line {n}: invalid JSON ({e})")

# 2. Unique ids, known types, non-empty questions
ids = collections.Counter(r.get("id") for r in rows)
errors += [f"duplicate id: {i}" for i, c in ids.items() if c > 1]
errors += [f"{r.get('id')}: unknown type '{r.get('type')}'"
           for r in rows if r.get("type") not in TYPES]
errors += [f"{r.get('id')}: empty question"
           for r in rows if not r.get("question", "").strip()]

# 3. Every PDF named in source_doc must exist in data/papers/
papers = {norm(name) for name in os.listdir(PAPERS_DIR)}
for r in rows:
    for doc in str(r.get("source_doc", "")).split(" | "):
        if doc.endswith(".pdf") and norm(doc) not in papers:
            errors.append(f"{r.get('id')}: file not found: {doc}")

# 4. Report
print("Total questions:", len(rows))
for t, c in sorted(collections.Counter(r.get("type") for r in rows).items()):
    print(f"  {t:14s} {c}")
print("Questions per paper (top 5):",
      collections.Counter(r["source_doc"] for r in rows
                          if r.get("source_doc", "").endswith(".pdf")).most_common(5))

todos = [r["id"] for r in rows if r.get("todo")]
if todos:
    print("Open TODOs:", todos)

print("\nERRORS:" if errors else "\nNo errors ✅")
for e in errors:
    print("  -", e)
sys.exit(1 if errors else 0)