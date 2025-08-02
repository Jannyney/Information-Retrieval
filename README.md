# Information Retrieval Assignment: Cranfield Collection  
*Author: Tawanrat Piriyalertsak*  
*Date: 2025-05-13*

## Overview

This project implements an end-to-end Information Retrieval (IR) pipeline using the Cranfield dataset. It evaluates multiple document representation and similarity strategies for retrieving relevant documents for a set of queries, and provides both quantitative results and implementation details.

## Representation Methods

Documents and queries were represented using the following weighting schemes:

- **Binary Vector**: A 1 is assigned if a term appears in the document/query, 0 otherwise.
- **Term Frequency (TF)**: Counts the frequency of each term in a document/query.
- **TF-IDF**: Weights terms by their importance across the document corpus using TF * IDF.
- **Embeddings (Sentence-BERT)**: Converts text into dense vector representations using `all-MiniLM-L6-v2` from HuggingFace.

## Similarity Measures

The following methods were used to compute relevance scores between query and document vectors:

- **Cosine Similarity**: Measures angular similarity between vectors.
- **Euclidean Distance**: Measures straight-line distance and is inverted to derive similarity: `1 / (1 + distance)`.

## Evaluation Metrics

Each method was evaluated using these metrics:

- **Precision@k**: Proportion of top-k retrieved documents that are relevant.
- **Recall@k**: Proportion of relevant documents retrieved in the top-k.
- **F1@k**: Harmonic mean of Precision and Recall.
- **MRR@k (Mean Reciprocal Rank)**: Average of the reciprocal rank of the first relevant result.

Evaluations were computed for `k = 1, 3, 5`.

## Results Summary

Results were saved to: `./results/evaluation_results.csv`

Each row in the CSV logs:

- Representation type (`binary`, `tf`, `tfidf`, `embed`)
- Similarity method (`cosine`, `euclidean`)
- Evaluation value of `k`
- Precision@k, Recall@k, F1@k, and MRR@k

Key observations:

- **Embeddings + Cosine** achieved the highest performance:
  - **Precision@1** = 0.627
  - **F1@5** = 0.323
  - **MRR@5** = 0.723

- **TF-IDF + Cosine** also performed well:
  - Outperformed TF and Binary across all metrics.
  - **F1@5** = 0.266
  - **MRR@5** = 0.657

- **Euclidean** similarity generally underperformed for all discrete vector types (Binary, TF, TF-IDF), but worked well with Embeddings.

| Representation | Similarity | P@5   | R@5   | F1@5  | MRR   |
|----------------|------------|-------|-------|-------|-------|
| Binary         | Cosine     | 0.212 | 0.163 | 0.172 | 0.457 |
| Binary         | Euclidean  | 0.012 | 0.010 | 0.010 | 0.023 |
| TF             | Cosine     | 0.176 | 0.125 | 0.137 | 0.381 |
| TF             | Euclidean  | 0.012 | 0.010 | 0.010 | 0.023 |
| TF-IDF         | Cosine     | 0.334 | 0.252 | 0.266 | 0.657 |
| TF-IDF         | Euclidean  | 0.255 | 0.200 | 0.208 | 0.236 |
| Embeddings     | Cosine     | 0.401 | 0.311 | 0.323 | 0.723 |
| Embeddings     | Euclidean  | 0.401 | 0.311 | 0.323 | 0.723 |

## Implementation

All code is modular and located in `src/`, with the main implementation in `modular_ir.py`.

Key modules:
- `load_texts` and `load_relevances`: Load documents, queries, and relevance judgements.
- `get_vectorizer`: Handles representation generation.
- `compute_similarity`: Computes relevance scores.
- `evaluate_top_k`: Computes metrics and writes results.

## Output

- All evaluation results are saved in: `results/evaluation_results.csv`
- Each line corresponds to one configuration (representation + similarity + k)

## Design Challenges

- **Data Format**: Preprocessed data was split across folders (`d`, `q`, `r`) with multiple files; had to standardize input reading.
- **Embedding Inference Time**: Sentence-BERT embeddings are slower to compute; caching or batch processing could help.
- **Evaluation Variability**: MRR heavily depends on the first match position, so results may vary with near-ties.

## Future Work

- Add **query expansion** or **relevance feedback** methods to improve recall.
- Test additional **transformer models** (e.g., `mpnet`, `distilroberta`) for embeddings.
- Implement **BM25** as another ranking method.
- Include **visualizations** of score distributions or confusion matrices.
- Support **parallel inference** for embeddings to improve speed.

## How to Run

Ensure you have all dependencies installed, then run:

```bash
python src/modular_ir.py
