# Phase 1 / Phase 2 Precision Fixes — Diagnosis Report

Scope: only the three issues flagged (small eval set, single-chunk ground
truth, Q2 failure) were investigated and fixed. **Phase 3 is not touched.**
No files from `chroma_db/` or `data/processed/` were deleted or overwritten —
everything here is additive/replacement source files you review and re-run
yourself.

## Environment note (read this first)

This sandbox has **no internet access** and does not have `pymupdf`,
`chromadb`, `sentence-transformers`, or Ollama installed. That means I could
not re-run `notebooks/01_...ipynb` (needs PyMuPDF + the real PDFs) or
`notebooks/02_...ipynb` (needs the Qwen3-Embedding-0.6B model + a live Chroma
collection) to produce brand-new numbers. What I *could* do, and did:

- Fix the actual bug in `chunking/hierarchical_chunker.py` and unit-test it
  offline with synthetic paragraphs (no PDF needed).
- Read the real chunk text already sitting in `data/processed/chunks.jsonl`
  and the raw PDFs to verify every ground-truth claim below by hand.
- Recompute Phase 2 metrics against the **already-retrieved** chunks in your
  existing `retrieval_results.csv`, using the corrected ground truth and a
  corrected metric formula — this needs no model and no network, and it
  already shows the fix working (see the last section).

You still need to re-run notebook 01 (fixed chunker → new `chunks.jsonl` →
new vector DB) and notebook 02 (pointed at `evaluation_questions_v2.csv`) on
your own machine to get final, fresh precision numbers with the real
embedding model.

---

## 1. The real bug behind the Q2 failure

I read the actual text of every chunk involved, not just the labels:

| chunk | page | section label (old) | what the text actually is about |
|---|---|---|---|
| `chunk_0021` (old expected answer) | 36 | "Treating haemorrhagic strokes" | thrombolysis complication monitoring + door-to-needle timing |
| `chunk_0015` (retrieved, marked wrong) | 29 | "known well time..." (garbled) | general BP caution + Labetalol dosing for stroke patients |
| `chunk_0017` | 32 | "STROKE FACILITY" | ED protocol incl. **"For haemorrhagic stroke aggressive BP reduction to less than 140/90 mmHg"** |

**`chunk_0021` was never the right answer.** The system's own retrieval
(`chunk_0015` at rank 1) was already clinically correct — it was marked
`is_expected_chunk=False` purely because the ground truth pointed at the
wrong chunk. `chunk_0017` is in fact the *most* specific correct answer
(it states the exact 140/90 mmHg target for hemorrhagic stroke) and wasn't
in the ground truth at all.

### Why the label was wrong: a chunker bug, not a retrieval bug

`chunking/hierarchical_chunker.py` tracks "what section is this chunk in"
with one variable. When a section is short (< 400 tokens) it gets merged
forward into the next section instead of becoming its own chunk — correct
behavior, avoids tiny chunks. But the old code then **overwrote the
chunk's section label with the newest heading it had seen**, even though
that heading only covers the *tail* of the chunk's text. A chunk that
actually starts with "Dos and Don'ts for thrombolysis" content ends up
labelled "Treating haemorrhagic strokes" (or worse, "Measures after
discharge") because that's whatever heading happened to appear last before
the chunk hit the token ceiling.

This is a **citation-accuracy bug**: for a medical RAG that shows
section/page next to every claim, a mislabelled section is a real citation
error, independent of whether the retriever found the right passage.

**Fix (`chunking/hierarchical_chunker.py`):** the chunker now tracks two
separate things — `chunk_start_section` (the section active when the
chunk's real text began, which is what gets written to `Chunk.section_title`
and never changes mid-chunk) and `running_section` (updated on every
paragraph, used only to detect the *next* boundary). This matches what the
module's own docstring already promised ("every chunk keeps the
section_title that was active when its text began") — the old code just
didn't implement it. I verified this with an offline unit test
(`chunking/hierarchical_chunker.py` → `_chunk_paragraphs`, testable without
a real PDF) reproducing the exact old-vs-new labelling difference.

Chunk **text and chunk_ids are unaffected** by this fix — only the
`section_title` metadata written per chunk changes. You'll still want to
re-run notebook 01 so the corrected labels land in `chunks.jsonl` and the
vector DB metadata.

### On the hemorrhagic / haemorrhagic spelling theory

I checked this specifically: the query said "hemorrhagic" (US spelling),
`chunk_0015` (the correct, retrieved answer) doesn't contain the word
"h(a)emorrhagic" at all, and `chunk_0021` (the wrongly-labelled distractor)
does contain "haemorrhagic" in its heading — and the model still ranked
`chunk_0015` higher. **The embedding model already handles the spelling
variant fine**; it matched on real semantic content, not surface heading
text. The Q2 failure was 100% the ground-truth/label bug above, not a
tokenization or spelling issue.

That said, since this system may see clinicians typing either spelling, a
cheap defensive addition (for when you build the query-side pipeline in
Phase 3) is a small US↔UK medical-spelling normalization step (hemorrhagic/
haemorrhagic, anemia/anaemia, esophagus/oesophagus, pediatric/paediatric,
etc.) applied before any lexical/BM25 matching, if you add hybrid search
later. Not required for the current dense-only retriever — just noted for
later.

---

## 2. The other real bug: "Precision@k" wasn't precision

Independent of ground truth, look at the notebook's formula:

```python
precision_sum += (1.0 / k) if hit else 0
```

With exactly one allowed correct chunk per question, this is **mathematically
capped at 1/k** — Precision@3 can never exceed 0.333, Precision@5 can never
exceed 0.200, no matter how good the retriever is. Your own numbers
(0.267 and 0.200) sit right at that ceiling. The "precision collapses as k
grows" conclusion in `phase2_evaluation_summary.md` is largely an artifact
of the formula, not a real property of the retriever.

**Fix (`evaluation/metrics.py`):** real set-based `precision_at_k` (matches
against ALL acceptable chunks, not one), plus `recall_at_k`, `hit_at_k`, and
`reciprocal_rank`/MRR, which is the more informative metric here anyway
(exactly one truly-correct answer is fine for MRR; it's the "only one chunk
can ever be right" assumption baked into Precision@k that was the problem).

---

## 3. Ground truth: single chunk → acceptable set (`evaluation_questions_v2.csv`)

Expanded from 5 to 10 questions (5 original, verified/corrected, + 5 new,
each individually verified against the real chunk text — see the `notes`
column in the CSV for what was checked). Ground truth is now
`expected_chunk_ids` (semicolon-separated, best match first) instead of a
single `expected_chunk_id`, so a question whose answer legitimately spans
adjacent/overlapping chunks (Q1, Q2) isn't penalized for retrieving the
"other" correct chunk.

Point notebook 02 at `evaluation_questions_v2.csv` and split
`expected_chunk_ids` on `;` when building the ground-truth dict for
`evaluation/metrics.py`.

---

## 4. Proof this actually fixes something, right now, with zero re-embedding

`scripts/recompute_baseline_with_fixed_ground_truth.py` takes the chunks
your pipeline **already retrieved** (`retrieval_results.csv`, untouched) and
scores them against the corrected ground truth with the corrected formula.
No model, no network needed — this isolates "how much of the old bad number
was measurement error" from "how good is the retriever":

```
OLD ground truth + old-style formula (reproduces your original numbers):
k=1  precision=0.800  recall/hit=0.800  mrr=0.850
k=3  precision=0.267  recall/hit=0.800  mrr=0.850
k=5  precision=0.200  recall/hit=1.000  mrr=0.850

CORRECTED ground truth, SAME retrieved chunks:
k=1  precision=1.000  recall/hit=1.000  mrr=1.000
k=3  precision=0.333  recall/hit=1.000  mrr=1.000
k=5  precision=0.280  recall/hit=1.000  mrr=1.000
```

Q2's "failure" disappears (hit rate 0.8 → 1.0 at k=1) purely from fixing
the ground truth — the retriever didn't need to change at all. Precision
also improves at every k once it's allowed to credit more than one correct
chunk.

---

## 5. What to do next (on your machine, where Ollama/the model are available)

1. Re-run `notebooks/01_phase1_ingestion_chunking_embedding.ipynb` end to
   end — same PDFs, same chunk-size settings, just the fixed
   `hierarchical_chunker.py`. Confirm `validate_chunks()` still reports
   zero problems.
2. In `notebooks/02_phase2_retrieval_evaluation.ipynb`, swap
   `evaluation_questions.csv` → `evaluation_questions_v2.csv`, and swap the
   inline precision/recall computation for `evaluation.metrics.evaluate_run`.
3. Re-run the embedding-model comparison and chunk-size experiments as
   before — the methodology there (top-k sweep, two embedding models, three
   chunk configs) was already sound; it was only the scoring underneath it
   that needed fixing.
4. Once you're happy with the new numbers, send me the Phase 3 checklist
   and I'll pick up system prompt / generation / evidence-verification from
   there — as requested, that part hasn't been started.
