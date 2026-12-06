# Educational retrieval investigation

Status on 6 December 2026. Retrieval preparation and initial lexical screening executed on CPU. Dense, reranking, end-to-end and conversational stages await implementation and verification.

The fixed corpus contains four CPython 3.10 documentation sources at the exact commit recorded in manifest.json, with 84 chunks. Preserve the downloaded Python license and notices with all derivatives. The initial scope is Python and introductory statistics. Wider educational coverage requires further licensed sources and a new corpus version.

Twelve query/source-anchor relevance sets were frozen before ranking. These provisional binary judgments overinclude mere mentions and require full passage review before final retrieval selection. Initial results are screening evidence only. Length-based paragraph packing preserves raw code indentation but does not guarantee intact long examples or semantic sections. Improve boundaries before the next frozen version.

## Research and decisions

- Keep the assessed ReAct loop and search_knowledge_base(query) signature. Return up to three compact passages with stable IDs, titles, URLs and section metadata. Model decisions and citation selection remain observable.
- Compare lexical scoring, BM25, dense cosine similarity and reciprocal rank fusion on the same frozen corpus and judgments.
- Candidate embeddings include all-MiniLM-L6-v2 (Apache-2.0), e5-small-v2 (MIT) and bge-small-en-v1.5 (MIT). Respect model-specific query prefixes, pooling and token limits. Official cards https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2 https://huggingface.co/intfloat/e5-small-v2 https://huggingface.co/BAAI/bge-small-en-v1.5
- Start with CPU MiniLM as the compatibility baseline. English sources justify English embeddings initially. No multilingual quality claim.
- Use exact in-memory cosine search for this corpus. FAISS adds indexing capabilities for larger collections, while Qdrant local adds persistence/filtering conveniences. Neither is needed to scan 84 vectors. Qdrant documentation https://qdrant.tech/documentation/quickstart/
- Test a lightweight cross-encoder over the same top candidate pool only after dense/hybrid results exist. Record ranking latency separately. Documentation https://www.sbert.net/examples/sentence_transformer/applications/retrieve_rerank/README.html
- Python license and provenance https://docs.python.org/3/license.html . Actual source revision, file hashes and copied notices accompany the corpus.

## Next execution gate

Complete passage relevance review and section-aware chunking, then freeze version 2 before testing neural retrieval. Measure Recall@3, precision@3, MRR, nDCG@3, latency, index bytes, CPU RSS and context size. Compare algorithms on the same corpus; assess corpus expansion separately.

Proposed later generation comparison is 12 retrieval-dependent questions across original notes, expanded lexical search and selected neural retrieval, using the same Variant A model and tools. Maximum 216 calls for 36 runs. This exceeds the earlier diagnostic authorization and requires the requested workload report before execution. No generative inference is started by retrieval.py.

Original Part 3 questions are regression material only. Author new development and held-out questions separately. Single assisted relevance review must be disclosed. Lexical or neural retrieval cannot determine whether the model maps quantities correctly.

## Supplementary evidence

Variant B remains preserved in ../v1 with all 24 traces and the verified selected_epoch2.zip backup. Its answer correctness was 10/12 versus A 7/12, with zero explicit reference attempts and a failed advancement gate. No attribution of that gain to reference resolution is justified. Variant C is deferred.

## Model selection evidence reviewed on 6 December 2026

The E5 official card reports BEIR/MTEB evaluation, requires query/passsage prefixes (the implementation uses query: and passage:), and limits English inputs to512 tokens. MiniLM is designed for sentences/short paragraphs and defaults to256 wordpieces. We compare both using complete-window aggregation and pinned model revisions. BGE-small-en-v1.5 is a relevant MIT alternative, deferred to keep the initial experiment bounded; public leaderboard position is insufficient to establish local educational quality.

The MS MARCO MiniLM-L6 cross-encoder card reports nDCG@10 74.30 on TREC DL19 and MRR@10 39.01 on MS MARCO dev. These are different benchmarks from our educational passages. Its reported1800documents/s was measured on a V100 GPU, so it is not used to estimate CPU latency. https://huggingface.co/cross-encoder/ms-marco-MiniLM-L6-v2

BEIR evaluates heterogeneous retrieval and reports strong lexical baselines with additional reranking cost. This motivates measuring BM25, dense and reranking under identical local judgments rather than assuming a neural winner. https://arxiv.org/abs/2104.08663

FAISS IndexFlatIP supports exhaustive inner-product search; normalized vectors make this cosine ranking. Qdrant local supports persistent vector storage and payload filtering, which are conveniences to compare with a NumPy matrix. We benchmark all three using identical vectors and top3 equivalence probes. https://github.com/facebookresearch/faiss/wiki/Getting-started https://qdrant.tech/documentation/quickstart/

Official candidate cards and licenses https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2 https://huggingface.co/intfloat/e5-small-v2 https://huggingface.co/BAAI/bge-small-en-v1.5
