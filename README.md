# Robust RAG under Corpus Poisoning

Final project for the Natural Language Processing course at Korea University (Spring 2025), run as a class Kaggle competition.

**Task.** The retrieval corpus contains *poisoned* documents written to match the retriever's preferences (keywords, format, structure) so that they get retrieved and push the LLM toward wrong answers. The goal is a RAG pipeline that still answers correctly. The test set has 1,272 multiple-choice questions. Accuracy = the ground-truth answer span appears in the model output.

## Approach

Starting from the provided Simple RAG baseline, I changed three things.

1. **Hybrid retrieval**
   - Dense: Chroma + `sentence-transformers/all-MiniLM-L6-v2`
   - Sparse: BM25 (`rank_bm25`)
   - Combined score: `0.6 * dense + 0.4 * normalized BM25`
   - Candidate pool size depends on query length: 30 for short queries (≤ 10 words), 15 for long ones

2. **Poisoned-document detector**
   - TF-IDF (1–2 grams, 20k features) + Logistic Regression
   - Trained on the provided clean vs. poisoned training documents (80/20 split)
   - Validation accuracy: **99.96%**
   - Used as a penalty in ranking: `score -= λ * (1 - p_clean)`, with λ = 0.5

3. **Generation**
   - Top 5 documents are passed as context to Upstage Solar (`solar-pro2-preview`, temperature 0)
   - The LLM picks one of the given options

```
query ─┬─ dense search (Chroma) ─┐
       └─ BM25 ──────────────────┴─ merge → score − poison penalty → top 5 → Solar LLM → answer
```

## Files

| File | Description |
|---|---|
| `robust_rag_poison.ipynb` | Full pipeline: detector training, indexing, hybrid retrieval, inference |

The competition data and the trained detector are not included (course data).

## How to run

The notebook was written for Kaggle. It expects:

- the competition data under `/kaggle/input/nlp-final-project/`
- an Upstage API key in `/kaggle/input/rag-code-dataset/api_key.txt` (not included in this repo)

## Known issues (found on review after the competition)

I'm leaving the code as it was submitted and listing what I would fix:

1. **Heuristic score has the wrong sign.** `compute_suspicious_score` is meant to flag suspicious documents, but in `hybrid_retrieval` it is *added* to the ranking score (`base + h_score - ...`). More suspicious documents were ranked higher. It should be subtracted.
2. **Index built from the wrong corpus.** The vector index and BM25 are built from `clean_for_train.jsonl`, but test-time retrieval should use `test_corpus.jsonl`, which contains the poisoned documents. Because of this, the detector never actually saw the documents it was meant to filter at test time.
3. **Slow inference.** A RoBERTa classifier is re-created for every candidate document inside `compute_suspicious_score`, and that model does not fit this task. Full inference took about 5.5 hours (≈15.8 s per query). The classifier should be loaded once, or removed.
4. **Leftover code.** `llm_rank_candidates` is unused and incomplete; `vec, clf = joblib.load(...)` does not match the saved single pipeline object.

The main lesson: a detector with high validation accuracy is not enough. How its output is combined into the retrieval score, and whether it runs on the right data at test time, decides the result.

---

**한국어 요약**: 검색기를 속이도록 만든 오염 문서가 섞인 코퍼스에서도 정답을 유지하는 RAG 파이프라인입니다. Dense(Chroma)+BM25 하이브리드 검색, TF-IDF+로지스틱 회귀 기반 오염 문서 탐지기(검증 정확도 99.96%), Upstage Solar LLM으로 구성했습니다. 대회 후 코드를 다시 보며 찾은 문제점은 위 Known issues에 정리했습니다.
