# Stroke Care Navigator — Medical RAG (Phase 1)

Phase 1 deliverable: PDF ingestion → cleaning → section-aware hierarchical
chunking with overlap → metadata validation → embedding → persistent
Chroma vector store → test query.

## How to run this locally (Windows, per your setup)

1. Create/activate your Python 3.10 environment (matches your existing
   `C:\Users\bisoi\` RAG environment).
2. Install dependencies:
   ```
   pip install -r requirements.txt
   ```
3. Open `notebooks/01_phase1_ingestion_chunking_embedding.ipynb` in Jupyter
   and run all cells top to bottom.
   - The first time you run the "Step 7/8" embedding cell, `sentence-transformers`
     will download `Qwen/Qwen3-Embedding-0.6B` from Hugging Face (needs
     internet once; after that it's cached and fully offline).
   - If you'd rather pull the embedding model through Ollama instead of
     Hugging Face directly, point `Qwen3Embedder(model_name_or_path=...)`
     in `embeddings/embedder.py` at your local model path.

## What's included

```
stroke_rag/
├── data/
│   ├── raw/                       the 2 source PDFs
│   ├── processed/                 chunks.jsonl + chroma_db/ (created on run)
│   └── metadata/source_registry.json   controlled, approved source list
├── ingestion/
│   ├── pdf_loader.py               PyMuPDF primary extractor (headings via font size)
│   ├── pdf_fallback.py             pdfplumber fallback + table extraction
│   └── cleaner.py                  header/footer stripping, whitespace normalization
├── chunking/
│   └── hierarchical_chunker.py     section-aware chunking, 400-800 tokens, ~12% overlap
├── embeddings/
│   ├── embedder.py                 PRODUCTION: Qwen3-Embedding-0.6B wrapper
│   └── dev_offline_fallback_embedder.py   DEV ONLY: TF-IDF stand-in for offline testing
├── vector_store/
│   └── chroma_repository.py        Chroma persistence, decoupled repository pattern
└── notebooks/
    └── 01_phase1_ingestion_chunking_embedding.ipynb   run this
```

## Sources currently in the knowledge base

1. **WHO SEARO 2020** — *Integrating stroke services in health-care systems: A practical approach* (CC BY-NC-SA 3.0 IGO)
2. **Campbell, Int J Stroke 2024** — *Hyperacute ischemic stroke care — Current treatment and future directions* (open, Sage/WSO reuse guidelines)

`PMC11298121`, referenced in the original project brief, was not among the
uploaded files and is therefore **not** in the knowledge base yet — it's
listed under `excluded_or_pending_sources` in `source_registry.json` so
nothing was silently fabricated. Upload it and re-run Steps 1-8 to add it.

## Phase 1 checklist status

- [x] Guideline source selected and legal usability confirmed
- [x] Embedding model selected and justified (Qwen3-Embedding-0.6B)
- [x] PDF parsed with structure preserved (tables, headings intact)
- [x] Vector index built with document/section/page metadata attached
- [x] Chunking strategy chosen and applied consistently
- [x] A test query returns a sensible, relevant chunk

Total: **72 chunks** across the 2 sources (55 from the WHO guideline, 17
from the journal article), token counts averaging ~615 (target window:
400-800).

## Known limitations (fix before/while doing Phase 2 if it matters to you)

- Heading detection is a font-size/bold heuristic. It's right the large
  majority of the time but occasionally mislabels a bold numbered
  instruction line as a `section_title`. Doesn't break retrieval; matters
  if you display `section_title` directly in citations.
- The notebook auto-falls-back to an offline TF-IDF embedder if it can't
  reach Hugging Face at run time (clearly logged as `EMBEDDER_NAME` in the
  output). Re-run the Step 8 cells with internet access to rebuild the
  Chroma store with real Qwen3 embeddings before Phase 2 evaluation.
