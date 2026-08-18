# Phase 2 Evaluation Summary

## Best Top-k Decision
* **Best Top-k:** `k=1`
* **Measured Reason:** For the baseline Phase 1 configuration using Qwen3, setting `k=1` achieved an 80% Hit rate while maintaining an 80% Precision rate. Expanding to `k=3` or `k=5` drastically eroded Precision down to 26.7% and 20.0% respectively. Since clinical RAG requires extremely high factual precision to prevent hallucinations, `k=1` is mathematically optimal for the default embeddings.

## Embedding Model Comparison
* **Model A (`Qwen/Qwen3-Embedding-0.6B`)**
  * Precision@1: 0.800
  * Precision@3: 0.267
  * Precision@5: 0.200
* **Model B (`BAAI/bge-small-en-v1.5`)**
  * Precision@1: 0.400
  * Precision@3: 0.200
  * Precision@5: 0.120

* **Best Embedding Model:** `Qwen/Qwen3-Embedding-0.6B` vastly outperformed `bge-small` across all precision and hit metrics for the target clinical queries.

## Chunking Experiment Comparison
* **Best Chunking Configuration:** **Configuration B (150–300 tokens, 15% overlap)**
* **Main Retrieval Findings:** The baseline 400-800 token chunks maxed out at a 60% Hit@5. However, when the chunks were tightened to 150-300 tokens (Configuration B), the Hit@3 and Hit@5 rates shot up to 80%. This proves that for specific factual medical questions (like dosage or threshold values), smaller chunks prevent the critical evidence from being mathematically washed out by surrounding irrelevant narrative. Larger chunks (Configuration C) performed strictly worse, stalling at a 40% hit rate.

## Limitations of the Evaluation
1. **Sample Size:** The evaluation was conducted against a highly tailored but very small dataset of only 5 medical queries.
2. **Computational Constraints:** Due to strictly offline CPU requirements, evaluating massive combinations of overlap brackets was computationally prohibitive.
3. **Context Truncation:** While smaller chunks improved pure vector retrieval ranking, we have not yet evaluated how passing such fragmented 150-token blocks to the LLM affects its ability to synthesize a cohesive human-readable answer.
