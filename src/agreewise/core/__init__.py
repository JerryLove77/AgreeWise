"""Core retrieval components, one block per team member's phase.

Phase 1-2, data and lexical retrieval (Jianrui Zhang):
    loader.py    read PrivacyQA into policies (ordered sentences) and questions (labels)
    passages.py  cut a policy into sentence or paragraph passages; map labels onto them
    index.py     inverted index over one policy's passages
    bm25.py      Okapi BM25 over that index

Phase 3, dense retrieval, fusion and "not found" (Liwei Liu):
    encoder.py   sentence-embedding encoder with unit-length vectors
    retriever.py dense retrieval, Reciprocal Rank Fusion, hybrid retriever
    threshold.py tune and apply the "No relevant clause found" threshold

The rest of the package (Bochun Yuan: corpus storage, pseudo-relevance feedback, evaluation,
statistics, the AgreeWise pipeline, the Streamlit app and the scripts) calls these modules
through agreewise.data, .segment, .index, .lexical, .dense, .hybrid and .answerability.
"""
