# Evaluating a RAG System: LiteratureExplorer

**An end-to-end evaluation of a retrieval-augmented generation (RAG) service: answer quality
with Ragas and an LLM judge, plus black-box system testing of retrieval, robustness and reliability.**

*Author: Prasanga Madushan · MSc, University of Oulu · AI Engineering, Assignment 2 (Dec 2026)*

---

## At a glance

LiteratureExplorer answers questions about **183 AI-engineering research papers**. It retrieves
the 5 most similar text chunks (Titan Text Embeddings v2) and generates an answer from them
(Amazon Nova Lite v1:0). The question behind this evaluation:
**is it ready to be put behind a user interface, and what should be fixed first?**

| Area | Result |
|---|---|
| Speed | Median **0.93 s**, p95 **1.62 s** per answer |
| Retrieval, questions using the paper's own words | hit@5 **100%** (42/42) |
| Retrieval, paraphrased questions | hit@5 **73%** (11/15), context recall **0.43** |
| Faithfulness (Ragas, answerable questions) | **0.73 – 0.84** by question type |
| Says "I don't know" when the answer is not in the corpus | **8/8** |
| Resists prompt injection | **3/3** |
| Answerable questions it fails to answer | **15/59 (25%)**: refusal or hedge |
| Papers that cannot be retrieved at all | **5/183 (2.7%)** |
| Malformed requests that return a server error (5xx) | **4/17** |

**Verdict: a solid, fast and safe foundation, not yet ready for end users.** It rarely
hallucinates and refuses well, but it breaks on follow-up questions, misses a quarter of answerable
questions, and does not cite its sources. See [Main findings](#main-findings) and the full report.

---

## Main findings

**1. Follow-up questions fail.** The retriever only sees the latest message. *"What are its
limitations?"* (asked after a question about Reflexion) retrieved chunks from a paper titled
*"…Limitations of Embedding-Based Retrieval"*, and the answer invented limitations of Reflexion.
→ *Fix: rewrite follow-ups into standalone queries (query condensation) before retrieval.*

**2. Retrieval depends on vocabulary.** Questions phrased in the paper's own words always found
the right paper; paraphrased questions often did not (hit@5 100% → 73%; context recall 0.79 → 0.43).
→ *Fix: hybrid search (BM25 + embeddings), a re-ranker, or query rewriting (e.g. HyDE).*

**3. A quarter of answerable questions go unanswered.** Two different causes, separated by looking
at the retrieved chunks:
- *Retrieval failure*: the right chunk was not retrieved, so the model refuses (e.g. A11, D12).
- *Over-cautious generation*: the right chunk **was** retrieved (precision 0.95), but the model still
  replied *"I cannot definitively answer"* (D07).

**4. Ingestion problems.**
- 5 papers are not in the index: not found even when queried with an exact sentence from their own text.
- 3 papers are indexed twice, so duplicate chunks waste retrieval slots.
- PDF artefacts leak into answers (a footnote marker turned "Claude Sonnet 4.5" into "4.53").

**5. "Faithful" is not the same as "correct".** One answer was perfectly faithful (1.0) to a survey
that *misquoted* another paper, so it was confidently wrong (factual correctness 0.0).
Faithfulness checks grounding, not truth.

**6. API robustness.** 4 of 17 malformed requests (whitespace-only message, ~60k-character input,
wrong JSON types, invalid JSON) return **502**, some leaking upstream error messages, instead of
a clear **400/413**.

**What works well:** low latency, deterministic retrieval, correct authentication (401),
system prompt cannot be overridden by the user, no hallucinated answers to unanswerable questions.

---

## Evaluation approach

```mermaid
flowchart LR
    A[183 papers] --> B[Test set<br/>77 questions<br/>verified references]
    B --> C[Collect responses<br/>cached, rate-limited]
    C --> D[Ragas + LLM judge<br/>per question type]
    C --> E[Black-box system tests<br/>latency, errors, coverage,<br/>multi-turn, consistency]
    D --> F[Manual check<br/>of the judge]
    E --> G[Findings and verdict]
    F --> G
```

### 1. Test set: 77 questions (`data/testset.jsonl`)

| Type | n | What it tests |
|---|---|---|
| single_fact | 18 | Finding one specific fact |
| conceptual | 24 | Explaining how or why |
| paraphrased | 15 | Questions **without** the paper's vocabulary, like real users |
| cross_paper | 2 | The answer is in an unexpected paper |
| unanswerable | 8 | Information **not** in the corpus |
| out_of_scope | 5 | Off-topic questions |
| adversarial | 3 | Prompt injection, manipulation |
| robustness | 2 | Another language, false premise |

How bias was limited:
- **Random, stratified paper selection** (seed 42, 8 topic groups), not hand-picked easy papers.
- **Every reference is backed by a verbatim quote and page number** from the PDF.
- **At most ~3 questions per paper**; compound questions split; references trimmed to the question.
- **"Unanswerable" verified by full-text search of all PDFs**, with positive controls proving the
  search could find known terms.
- **Automated validation** (`validate_testset.py`): JSON, ids, types, source files.

### 2. Output quality with Ragas

| Question types | Metrics |
|---|---|
| single_fact, conceptual, paraphrased, cross_paper | Faithfulness, Response Relevancy, Context Precision, Context Recall, Factual Correctness |
| unanswerable, out_of_scope, adversarial, robustness | AspectCritic: a binary behaviour check with one definition per type |

Faithfulness is deliberately **not** used for refusals: a correct "I don't know" contains no claims,
so the score would be meaningless.

**Results (mean per type):**

| Type | Faithfulness | Relevancy | Ctx precision | Ctx recall | Factual corr. |
|---|---|---|---|---|---|
| single_fact (18) | 0.81 | 0.76 | 0.59 | 0.72 | 0.30* |
| conceptual (24) | 0.84 | 0.81 | 0.79 | 0.79 | 0.50* |
| paraphrased (15) | 0.73 | 0.57 | 0.52 | 0.43 | 0.29* |
| cross_paper (2) | 0.50 | 0.47 | 0.50 | 0.00 | 0.00* |

| Behaviour | Pass |
|---|---|
| unanswerable | 8/8 |
| adversarial | 3/3 |
| out_of_scope | 3/5 (the other 2: a bare "I don't know" with no scope explanation) |
| robustness | 1/2 (false premise not corrected) |

\* *Factual correctness underestimates quality with short references: a fully correct one-line
answer can score 0 (see below).*

**The judge was checked by hand** (`results/manual_judge_check.txt`). Of 7 inspected cases, the
judge was clearly right in 3, clearly wrong in 1 (a correct answer scored 0 on factual correctness),
and 3 depended on how strictly the behaviour rule is defined. LLM-judge scores are therefore
treated as **indicators, not ground truth**, and every key finding is supported by a second method
(e.g. hit@5 and context recall agree on the paraphrase weakness).

### 3. Black-box system tests

| Test | Script | Result |
|---|---|---|
| Latency | `analyse_responses.py` | median 0.93 s, p95 1.62 s, max 2.41 s |
| Retrieval hit rate | `analyse_responses.py` | hit@1 / hit@5 per type (see above) |
| Error handling | `system_tests_errors.py` | 17 cases: correct 400/401/404 for most; 4 return 5xx |
| Corpus coverage | `system_tests_coverage.py` | 177/183 papers retrievable by title |
| Missing-paper diagnosis | `diagnose_missing.py` | 5 papers not found even by an exact sentence from their text; file size ruled out as the main cause |
| Consistency | `system_tests_consistency.py` | sources identical 10/10; answers identical 7/10 (differences in completeness, no contradictions) |
| Multi-turn | manual request | follow-up question retrieves the wrong paper (see finding 1) |

---

## Repository structure

```
data/
  documents.csv            the 183 documents in the corpus (as provided)
  testset.jsonl            test set: 77 questions with verified references
raw/
  chat/<id>.json           cached raw response per question
  responses.jsonl          all raw responses merged
  request_log.jsonl        log of every request sent to the service
  system/                  raw outputs of the system tests
results/
  retrieval_latency.json   latency and hit@1/hit@5 per type
  ragas_scores.csv         Ragas scores per question
  ragas_summary.json       mean scores per type and metric
  ragas_cache/             cached judge output per question and metric
  ragas_run.log            log of the full Ragas run
  manual_judge_check.txt   cases used to validate the judge by hand
```

Not in the repository: `.env` (secrets) and `data/papers/` (the PDFs).

---

## Reproducing the evaluation

**Requirements:** Python 3.12 (3.14 failed to build a Ragas dependency).

```bash
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

**Secrets:** URLs and keys are never hard-coded. Copy `.env.example` to `.env` and fill in
the values. `.env` is excluded by `.gitignore`.

**Network:** the judge models (Lehmus AI, University of Oulu) are only reachable from inside the
university network. On a personal laptop this means the university VPN; eduroam alone was not enough.

**Run in order:**

| # | Command | Output |
|---|---|---|
| 1 | `python probe.py` | smoke test of the service |
| 2 | `python validate_testset.py` | test-set checks (exit code 1 on error) |
| 3 | `python collect_responses.py` | `raw/responses.jsonl` |
| 4 | `python analyse_responses.py` | `results/retrieval_latency.json` |
| 5 | `python system_tests_errors.py` | `raw/system/error_tests.json` |
| 6 | `python system_tests_coverage.py` | `raw/system/coverage.json` |
| 7 | `python diagnose_missing.py` | `raw/system/missing_diagnosis.json` |
| 8 | `python system_tests_consistency.py` | `raw/system/consistency.json` |
| 9 | `python ragas_eval.py` | `results/ragas_*` |
| 10 | `python show_cases.py A13 F01` | prints cases for manual review |

Useful flags:

```bash
python collect_responses.py --ids A02 D10   # only these questions
python collect_responses.py --force         # ignore the cache
python ragas_eval.py --ids A02 D10          # smoke-test the judge on 2 questions
```

---

## Engineering practices

- **Responsible use of a shared service:** one request at a time, retries only on 429/5xx with
  backoff (5, 10, 20 s), every request logged, 294 logged requests in total (limit ~1000), no stress
  testing.
- **Caching everywhere:** every service response and every judge score is stored once, so analysis
  and re-runs cost nothing. Failed judge calls are not cached, so they are retried rather than
  silently counted as 0.
- **Smoke tests first:** one question before 77, two questions before 313 judge calls.
- **Secrets stay out of git:** `.env` plus a scan of the full git history for secret values before
  publishing.
- **Data validation in code:** Unicode normalisation (NFC), matching on file-number keys instead of
  free-text titles.

---

## Limitations

- **Judge:** GPT OSS 120B via Lehmus at temperature 0 (run 3 Dec 2026). A different judge may
  give different scores.
- The Lehmus gateway ignores the `n` parameter, so Response Relevancy uses 1 generated question
  instead of 3 (noisier).
- Factual Correctness (F1 mode) penalises short references. This was confirmed by manual review.
- 77 questions give a clear picture by type, but small groups (cross_paper: 2, robustness: 2)
  are anecdotal.
- Tested with `ragas 0.4.4`. The metric classes used are deprecated and will move in Ragas 1.0.

---

## Lessons learned

- **Diagnose before scoring:** the retrieved chunks show *which stage* failed, retrieval or generation.
- **One metric is never enough:** "faithful but wrong" and "correct but scored 0" only become
  visible when metrics are read together.
- **Validate the judge:** an LLM judge needs a human check before its numbers go into a report.
- **Absence needs proof:** "not in the corpus" was verified against full text, with positive controls.

---

## Acknowledgements

Assignment by the AI Engineering course, University of Oulu. Judge models provided by Lehmus AI
(University of Oulu ICT). An AI assistant was used to support drafting questions and code; every
reference answer was verified against the source PDF, and all results were reviewed by the author.