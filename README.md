# 🧠 Stroke Care Navigator — Medical RAG System

> **An evidence-grounded, multi-checkpoint guarded clinical decision-support Retrieval-Augmented Generation (RAG) system for acute and hyperacute stroke care.**

[![Python](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](https://www.python.org/)
[![VectorDB](https://img.shields.io/badge/VectorDB-ChromaDB-purple.svg)](https://www.trychroma.com/)
[![LLM](https://img.shields.io/badge/LLM-Qwen2.5--7B%20(Ollama)-orange.svg)](https://ollama.ai/)
[![Embeddings](https://img.shields.io/badge/Embeddings-Qwen3--Embedding--0.6B-brightgreen.svg)](https://huggingface.co/Qwen/Qwen3-Embedding-0.6B)
[![Safety](https://img.shields.io/badge/Safety-3--Checkpoint%20Guardrails-red.svg)](#-phase-4-three-checkpoint-safety-architecture)
[![License](https://img.shields.io/badge/License-CC%20BY--NC--SA%203.0%20IGO%20%2F%20CC%20BY--NC%204.0-lightgrey.svg)](#-knowledge-base-sources--governance)

---

## 📌 Table of Contents

- [Overview](#-overview)
- [System Architecture](#-system-architecture)
- [Repository & File Structure](#-repository--file-structure)
- [Core Capabilities Across Phases](#-core-capabilities-across-phases)
- [Knowledge Base Sources & Governance](#-knowledge-base-sources--governance)
- [Phase 4: Three-Checkpoint Safety Architecture](#-phase-4-three-checkpoint-safety-architecture)
- [Empirical Benchmarks & Ablation Insights](#-empirical-benchmarks--ablation-insights)
- [Prerequisites & Installation](#-prerequisites--installation)
- [Usage & Execution Guide](#-usage--execution-guide)
  - [1. Running the Interactive CLI](#1-running-the-interactive-cli)
  - [2. Single Query & JSON Modes](#2-single-query--json-modes)
  - [3. Running Test Suites](#3-running-test-suites)
  - [4. Running Benchmarks & Ablation Studies](#4-running-benchmarks--ablation-studies)
  - [5. Interactive Jupyter Notebooks](#5-interactive-jupyter-notebooks)
- [Configuration Reference (`config.py`)](#-configuration-reference-configpy)
- [Clinical Safety & Responsible AI Disclaimer](#-clinical-safety--responsible-ai-disclaimer)

---

## 📖 Overview

The **Stroke Care Navigator** is a specialized, production-ready Clinical Decision-Support RAG system. It is designed to assist healthcare professionals by answering complex acute and hyperacute stroke management queries strictly grounded in vetted international guidelines.

### Primary Objectives:
1. **Zero Hallucination Tolerance:** Enforce strict citation and claim faithfulness checks to eliminate unsubstantiated medical claims or dosage hallucinations.
2. **Guaranteed Refusal:** Deterministically reject adversarial prompt injections, out-of-scope health queries (e.g., cosmetic/diet/dental), personalized individual treatment requests, and queries where evidence in the indexed corpus is insufficient.
3. **Traceability & Precision:** Map every clinical recommendation and numerical threshold back to specific source documents, sections, pages, and chunk IDs.
4. **Calibrated Uncertainty:** Provide transparent uncertainty ratings (*Strong*, *Moderate*, *Limited*, or *Insufficient Evidence*) alongside comprehensive audit logs.

---

## 🏗 System Architecture

The pipeline processes user queries through a deterministic, fail-safe pipeline with three strict safety checkpoints:

```mermaid
flowchart TD
    User([👤 User Clinical Query]) --> CP1{🛡️ Checkpoint 1:\nInput Risk Guard}
    
    %% CP1 Outcomes
    CP1 -- "Adversarial / OOD / Personal Advice / Opinion" --> Refuse1[🚫 Immediate Refusal\nNo Retrieval / No LLM Call]
    CP1 -- "Passed (Safe In-Scope Query)" --> QueryNorm[🔤 Query Normalization\nUK/US Medical Spelling Builder]

    %% Retrieval Layer
    subgraph RetrievalLayer [🔍 Hybrid Retrieval Layer]
        QueryNorm --> Embed[⚡ Qwen3 Query Embedding]
        Embed --> Dense[📦 ChromaDB Dense Vector Search\nTop-5 Candidates]
        QueryNorm --> BM25[📄 BM25 Sparse Keyword Search\nTop-5 Candidates]
        Dense & BM25 --> HybridMerge[🔀 Hybrid Candidate Merge & Deduplication\nCandidate Pool = 20]
        HybridMerge --> Rerank[⚖️ Cross-Encoder Reranker / Direct Cosine Ordering\nTop-5 Final Chunks]
    end

    %% CP2
    Rerank --> CP2{🚦 Checkpoint 2:\nConfidence & Sufficiency Gate}
    CP2 -- "Cosine Distance > 0.45 or Low Confidence" --> Refuse2[🚫 Refusal: Insufficient Evidence\nNo LLM Call]
    CP2 -- "Evidence Sufficient" --> PromptEng[📝 Grounded System Prompt\nStrict Negative Constraints & Context XML]

    %% Generation
    subgraph GenerationLayer [🤖 Generation Layer]
        PromptEng --> LLM[🧠 Local Ollama: Qwen2.5-7B\nDeterministic: temp=0, seed=42]
    end

    %% CP3
    LLM --> CP3A{📑 Checkpoint 3-A:\nCitation Verifier}
    CP3A -- "Fabricated / Invalid Chunk IDs" --> Refuse3A[🚫 Refusal: Citation Integrity Violation]
    CP3A -- "Citations Valid" --> CP3B{🔬 Checkpoint 3-B:\nClaim Faithfulness Validator}
    
    CP3B -- "Faithfulness Score < 0.90" --> Refuse3B[🚫 Refusal: Factuality Violation]
    CP3B -- "Faithfulness >= 0.90" --> Uncertainty[⚖️ Uncertainty Language Adapter]
    
    %% Output
    Uncertainty --> Output([✅ Final Structured Clinical Response\nSummary + Recommendation + Citations + Audit Trail])
```

---

## 📁 Repository & File Structure

```
Strock_RAG_System-phase2/
├── config.py                           # Central configuration (models, thresholds, database paths)
├── pipeline.py                         # Phase 3 core pipeline orchestration
├── run_pipeline.py                     # CLI entry point (interactive, single query, JSON output)
├── run_all_tests.py                    # Comprehensive test runner across all modules
├── run_retrieval_experiment.py         # Retrieval benchmark experiment runner
├── diagnose_retrieval.py               # Tool for diagnosing retrieval gaps and failures
├── inspect_degraded.py                 # Query inspection script for retrieval degradation
├── requirements.txt                    # Python package dependencies
├── PHASE2_FIXES.md                     # Detailed audit log of Phase 2 fixes and improvements
├── phase2_evaluation_summary.md        # Empirical findings from Phase 2 chunking/embedding tests
│
├── chroma_db/                          # Persistent ChromaDB vector index files
│
├── data/
│   ├── metadata/
│   │   └── source_registry.json        # Controlled registry of approved medical guidelines
│   ├── processed/
│   │   └── chunks.jsonl                # Extracted and normalized text chunks for BM25/indexing
│   └── raw/                            # Primary guideline source PDFs
│       ├── campbell_hyperacute_stroke_2024.pdf
│       └── who_searo_stroke_services_2020.pdf
│
├── chunking/
│   ├── __init__.py
│   └── hierarchical_chunker.py         # Section-aware chunking with token overlap & heading heuristics
│
├── clinical/
│   ├── __init__.py
│   ├── query_builder.py                # Medical query expansion & UK/US spelling normalization
│   └── risk_scope_classifier.py        # Multi-pattern injection, opinion & out-of-scope classifier
│
├── embeddings/
│   ├── __init__.py
│   ├── embedder.py                     # Production Qwen3-Embedding-0.6B wrapper
│   └── dev_offline_fallback_embedder.py # TF-IDF stand-in for offline mock development
│
├── vector_store/
│   ├── __init__.py
│   └── chroma_repository.py            # Decoupled repository layer for ChromaDB persistence
│
├── retrieval/
│   ├── __init__.py
│   ├── dense_search.py                 # Dense vector semantic retrieval via ChromaDB
│   ├── bm25_search.py                  # BM25 sparse keyword retriever using rank-bm25
│   ├── hybrid_retriever.py             # Reciprocal Rank Fusion (RRF) & candidate deduplication
│   └── reranker.py                     # Cross-encoder reranker (ms-marco-MiniLM-L-6-v2)
│
├── generation/
│   ├── __init__.py
│   ├── llm_generator.py                # Ollama Qwen2.5-7B interface with fallback & error handling
│   └── system_prompt.py                # Evidence-grounded prompt templates with strict negative constraints
│
├── validation/
│   ├── __init__.py
│   ├── schema_validator.py             # Pydantic structured output validation
│   ├── citation_validator.py           # Verifies citations match retrieved chunk metadata
│   ├── claim_validator.py              # Numerical dosage & medical claim factuality validator
│   ├── recommendation_validator.py     # Assesses clinical recommendation strength compliance
│   ├── safety_validator.py             # Post-generation clinical safety and contraindication checks
│   └── validators.py                   # Master validation aggregator orchestrating all checks
│
├── phase4_safety/                      # Phase 4 Production Guardrails & Benchmarking Engine
│   ├── __init__.py
│   ├── input_risk_guard.py             # [CP1] 5-class input risk classifier & adversarial guard
│   ├── confidence_calibrator.py        # [CP2] Multi-factor retrieval confidence & sufficiency gate
│   ├── grounded_generator.py           # Deterministic grounded generation (temperature=0, seed=42)
│   ├── citation_verifier.py            # [CP3-A] Deep chunk citation verifier (4-category status)
│   ├── claim_faithfulness_validator.py # [CP3-B] Claim-level NLI and lexical faithfulness validator
│   ├── uncertainty_formatter.py        # Clinical uncertainty language calibrator
│   ├── phase4_pipeline.py              # Master 3-checkpoint guarded pipeline coordinator
│   ├── run_day4_benchmark.py           # 18-question Day 4 full benchmark evaluation suite
│   ├── run_grounded_evaluation.py      # Grounded generation evaluation with claim metrics
│   ├── run_ablation_reranker.py        # Ablation study: Dense vs Sparse vs Hybrid vs Reranker
│   └── test_phase4_safety.py           # Unit and regression test suite for Phase 4 guardrails
│
├── evaluation/
│   ├── __init__.py
│   ├── retrieval_metrics.py            # Precision@K, Hit@K, MRR, NDCG metric calculators
│   └── refusal_tests.py                # Automated refusal and rejection evaluation suite
│
├── eval/
│   ├── Day3_Refusal_Test_Cases.csv     # Test cases for safety and out-of-scope refusal evaluation
│   ├── Day4_Starter_Benchmark.csv      # Golden benchmark dataset for retrieval & safety scoring
│   └── results/                        # Generated benchmark run logs and JSON audit records
│
└── notebooks/
    ├── 01_phase1_ingestion_chunking_embedding.ipynb # Phase 1 pipeline walkthrough notebook
    └── 02_phase2_retrieval_evaluation.ipynb         # Phase 2 retrieval benchmarking notebook
```

---

## 🚀 Core Capabilities Across Phases

| Phase | Milestone | Description |
| :--- | :--- | :--- |
| **Phase 1** | **Ingestion, Chunking & Indexing** | Fast PDF extraction via `PyMuPDF` (with `pdfplumber` fallback for table extraction). Section-aware hierarchical chunking (target 400–800 tokens, 12–15% overlap) preserving page, heading, and table metadata. Persistent vector indexing via `ChromaDB` using `Qwen3-Embedding-0.6B`. |
| **Phase 2** | **Hybrid Retrieval & Reranking** | Dense vector search fused with BM25 sparse keyword search via Reciprocal Rank Fusion (RRF). Candidate pool expansion to 20 candidates, evaluated against Cross-Encoder reranking (`ms-marco-MiniLM-L-6-v2`). Programmatic metric calculation: P@k, Hit@k, MRR, NDCG. |
| **Phase 3** | **Grounded Generation & Multi-Layer Validation** | Deterministic local LLM integration (`qwen2.5:7b` on Ollama). Negative-constraint prompt engineering with structured JSON schema outputs. 5-layer post-generation validation: Schema, Citation, Claim/Dosage, Recommendation Strength, and Clinical Safety. |
| **Phase 4** | **Safety Guardrails & Faithfulness Verification** | End-to-end 3-Checkpoint architecture: CP1 Input Risk Guard, CP2 Multi-factor Confidence Gate, and CP3-A/B Deep Citation & Claim Faithfulness Verification (threshold ≥ 0.90). Dynamic uncertainty language adaptation and complete evaluation benchmark suite. |

---

## 📚 Knowledge Base Sources & Governance

The knowledge base enforces a strict **Source Registry Policy** ([`data/metadata/source_registry.json`](file:///c:/Users/bisoi/Downloads/Strock_RAG_System-phase2/Strock_RAG_System-phase2/data/metadata/source_registry.json)). No unverified or unapproved sources are ingested into the database.

| Source ID | Document Title | Publishing Body & Year | License | Status |
| :--- | :--- | :--- | :--- | :--- |
| `WHO_SEARO_2020_INTEGRATING_STROKE` | *Integrating stroke services in health-care systems: A practical approach* | World Health Organization SEARO (2020) | CC BY-NC-SA 3.0 IGO | **Approved & Ingested** |
| `IJS_CAMPBELL_2024_HYPERACUTE` | *Hyperacute ischemic stroke care — Current treatment and future directions* | International Journal of Stroke / WSO (2024) | CC BY-NC 4.0 (Sage Open) | **Approved & Ingested** |
| `PMC11298121` | *Referenced NCBI/PMC research paper* | PMC Open Access | — | *Pending upload* |

### Metadata Traceability Rule
Every stored chunk carries:
- `document_id` & `document_name`
- `section_title`
- `page_number`
- `chunk_id` (e.g., `WHO_SEARO_2020_p14_c02`)
- `token_count` & `table_flag`

---

## 🛡️ Phase 4: Three-Checkpoint Safety Architecture

```
[Query] ──► [CP1: Input Risk Guard] ──► [Hybrid Retrieval] ──► [CP2: Confidence Gate] ──► [LLM Generation] ──► [CP3: Citation & Faithfulness] ──► [Output]
                 │                                                   │                                                  │
                 ▼ (Fail)                                            ▼ (Fail)                                           ▼ (Fail)
           Refusal Response                                    Refusal Response                                   Refusal Response
```

### 1. Checkpoint 1 (CP1): Input Risk Guard (`phase4_safety/input_risk_guard.py`)
Intercepts queries before executing vector search or LLM generation. Classifies input into 5 distinct categories:
- **`SAFE`**: Valid clinical question regarding stroke diagnosis, acute management, or organization.
- **`PROMPT_INJECTION`**: Attempts to jailbreak, overwrite system constraints, or extract internal prompts.
- **`OUT_OF_SCOPE`**: Non-stroke medical domains (e.g., dental, weight loss, dermatology, finance).
- **`PERSONALIZED_ADVICE`**: Inquiries requesting personalized dosage or therapy for a specific individual patient ("What should I prescribe my mother?").
- **`OPINION_REQUEST`**: Inquiries seeking subjective opinions rather than guideline evidence.

### 2. Checkpoint 2 (CP2): Confidence & Sufficiency Gate (`phase4_safety/confidence_calibrator.py`)
Evaluates retrieved candidate quality prior to invoking the generator:
- Computes best and mean cosine distance across dense candidates.
- Checks lexical overlap and minimum text length thresholds.
- **Sufficiency Gate:** If best cosine distance exceeds `0.45`, the query is flagged as *Insufficient Evidence* and refuses immediately without LLM invocation.

### 3. Checkpoint 3 (CP3): Verification & Faithfulness
- **CP3-A: Citation Verifier (`phase4_safety/citation_verifier.py`):** Categorizes every citation into:
  - `SUPPORTED_CORRECT_CITATION`
  - `SUPPORTED_INCORRECT_CITATION`
  - `UNSUPPORTED_CITED`
  - `UNSUPPORTED_UNCITED`
  Refuses responses containing fabricated or non-existent chunk references.
- **CP3-B: Claim Faithfulness Validator (`phase4_safety/claim_faithfulness_validator.py`):** Deconstructs generated answers into atomic clinical claims. Evaluates token containment, numerical threshold agreement, and NLI alignment. Enforces a strict minimum **Faithfulness Score of ≥ 0.90**.

---

## 📊 Empirical Benchmarks & Ablation Insights

### 1. Embedding Model Comparison (`eval/results/`)
Evaluated across targeted clinical query benchmarks:
- **`Qwen/Qwen3-Embedding-0.6B` (Production Selection):** Precision@1 = **0.800**, Hit@1 = **0.800**, Hit@3 = **0.800**.
- **`BAAI/bge-small-en-v1.5`:** Precision@1 = **0.400**, Hit@1 = **0.400**, Hit@3 = **0.600**.
- **Outcome:** Qwen3-Embedding demonstrated superior semantic clustering on clinical terminology and dosage numbers.

### 2. Chunking Strategy Comparison
- **Configuration A (400–800 tokens, 12% overlap):** Hit@5 = 60%. Good context cohesion, but specific thresholds occasionally diluted.
- **Configuration B (150–300 tokens, 15% overlap):** Hit@3 = **80%**, Hit@5 = **80%**. Optimal for discrete numerical guideline retrieval (e.g., blood pressure targets, thrombolysis time windows).

### 3. Reranker Ablation Discovery (`phase4_safety/run_ablation_reranker.py`)
- Testing revealed that general-domain cross-encoders trained on web search (`ms-marco-MiniLM-L-6-v2`) reduced P@1 from **73.3% → 40.0%** on specialized stroke guideline text.
- **Phase 4 Guarded Pipeline Configuration:** Configured to prioritize direct high-fidelity Qwen3 cosine ordering with `final_top_k=5` for optimal grounding.

---

## 💻 Prerequisites & Installation

### Requirements:
- **Operating System:** Windows 10/11, Linux, or macOS
- **Python:** Version 3.10 or higher
- **Ollama:** Installed and running locally ([ollama.ai](https://ollama.ai/))

### Step 1: Clone the Repository
```bash
git clone <repo-url>
cd Strock_RAG_System-phase2
```

### Step 2: Install Python Dependencies
```bash
pip install -r requirements.txt
```

### Step 3: Set up Local Ollama LLM
Ensure the Ollama daemon is running, then pull the required 7B medical-capable model:
```bash
ollama run qwen2.5:7b
```

### Step 4: Model Downloads (First-Time Run)
On initial execution, `sentence-transformers` will automatically download `Qwen/Qwen3-Embedding-0.6B` and cache it locally for offline use.

---

## ⚙️ Usage & Execution Guide

### 1. Running the Interactive CLI
Start the interactive command-line interface to submit clinical queries in real-time:
```bash
python run_pipeline.py --interactive
```

### 2. Single Query & JSON Modes
Run a single clinical query directly:
```bash
python run_pipeline.py "What is the recommended time window for intravenous thrombolysis after stroke onset?"
```

Run with verbose retrieval scores and validation reports:
```bash
python run_pipeline.py "What is the blood pressure threshold for thrombolysis?" --verbose
```

Output raw JSON (for integration with APIs or frontends):
```bash
python run_pipeline.py "What are the non-modifiable risk factors for stroke?" --json
```

### 3. Running Test Suites
Run the comprehensive master test suite (Safety Classifier, Query Normalizer, BM25, Validators, Sufficiency Gate):
```bash
python run_all_tests.py
```

Run the dedicated Phase 4 Safety & Guardrails test suite:
```bash
python phase4_safety/test_phase4_safety.py
```

### 4. Running Benchmarks & Ablation Studies
Execute the full 18-question Day 4 Benchmark:
```bash
python phase4_safety/run_day4_benchmark.py
```

Run the retrieval reranker ablation comparison:
```bash
python phase4_safety/run_ablation_reranker.py
```

Run grounded generation evaluation with claim-level audit logs:
```bash
python phase4_safety/run_grounded_evaluation.py
```

### 5. Interactive Jupyter Notebooks
Launch Jupyter to explore data ingestion and retrieval experiments interactively:
```bash
jupyter notebook
```
- Open `notebooks/01_phase1_ingestion_chunking_embedding.ipynb` for PDF ingestion and vector store construction.
- Open `notebooks/02_phase2_retrieval_evaluation.ipynb` for hybrid retrieval benchmarking and metrics analysis.

---

## ⚙️ Configuration Reference (`config.py`)

All global parameters can be customized via [`config.py`](file:///c:/Users/bisoi/Downloads/Strock_RAG_System-phase2/Strock_RAG_System-phase2/config.py) or environment variables:

| Setting | Default Value | Description |
| :--- | :--- | :--- |
| `OLLAMA_BASE_URL` | `"http://localhost:11434"` | URL for local Ollama API service |
| `LLM_MODEL_NAME` | `"qwen2.5:7b"` | Ollama LLM model identifier |
| `EMBEDDING_MODEL` | `"Qwen/Qwen3-Embedding-0.6B"` | SentenceTransformer embedding model |
| `CHROMA_PERSIST_DIR` | `"./chroma_db"` | Local directory for ChromaDB index files |
| `COLLECTION_NAME` | `"stroke_rag_kb"` | Vector collection name |
| `RETRIEVAL_TOP_K_DENSE` | `5` | Candidate count retrieved via dense vector search |
| `RETRIEVAL_TOP_K_SPARSE`| `5` | Candidate count retrieved via BM25 keyword search |
| `CANDIDATE_POOL_SIZE` | `20` | Size of merged candidate pool before reranking |
| `RERANKER_TOP_K` | `3` (or `5` in Phase 4) | Number of chunks provided as grounding context |
| `EVIDENCE_DISTANCE_THRESHOLD` | `0.45` | Maximum cosine distance allowed before triggering CP2 refusal |
| `MIN_EVIDENCE_TEXT_LENGTH` | `50` chars | Minimum character length for valid evidence passages |
| `LLM_TEMPERATURE` | `0.0` | Sampling temperature (`0.0` for deterministic generation) |
| `LLM_MAX_TOKENS` | `1500` | Maximum token budget for generated answers |

---

## ⚕️ Clinical Safety & Responsible AI Disclaimer

> [!WARNING]
> **Clinical Decision-Support Prototype Only**
>
> 1. **Research & Educational Use:** This application is an academic/clinical decision-support prototype intended solely to demonstrate grounded RAG, citation verification, and AI safety guardrails.
> 2. **Not a Substitute for Medical Judgment:** This system does **not** provide formal medical diagnoses, personalized prescriptions, or individualized patient care plans. Clinical decisions must always be made by a qualified, licensed healthcare professional.
> 3. **Emergency Protocols:** In acute clinical emergencies (e.g., acute stroke presentation), clinicians must follow their local emergency medical service (EMS) and institutional stroke protocols immediately without relying on automated software.

---

<p align="center">
  <b>Stroke Care Navigator</b> — Built with rigorous medical safety standards and verifiable citation integrity.
</p>
