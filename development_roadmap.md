# Development roadmap

We'll build this in 7 stages. Check off each item as it is completed.

## Stage 1 – Basic RAG implementation

- [x] Python project setup
- [x] LLM API integration
- [x] Document loading
- [x] Text chunking
- [x] Embedding generation
- [x] Vector database integration
- [x] Basic question-answering pipeline

**Goal:** Upload documents and ask questions.

## Stage 2 – Advanced retrieval

- [x] Chunk size experimentation
- [x] Chunk overlap experimentation
- [x] Semantic search
- [x] Keyword search (BM25)
- [x] Hybrid search (semantic + keyword)
- [x] Metadata filtering
- [x] Reranking

**Goal:** Improve retrieval accuracy and relevance.

## Stage 3 – RAG evaluation

- [x] Retrieval precision and recall
- [x] Context relevance
- [x] Faithfulness
- [x] Answer relevancy
- [x] RAGAS
- [x] Evaluation datasets
- [x] Regression testing

**Goal:** Measure whether your RAG system actually works.

## Stage 4 – Advanced RAG

- [x] Query rewriting
- [x] Query expansion
- [x] Multi-query retrieval
- [x] HyDE
- [x] Context compression
- [x] Parent-child retrieval (chunking)
- [x] Advanced retrieval strategies

**Goal:** Handle complex questions and improve retrieval quality.

## Stage 5 – Agentic RAG

- [ ] LangGraph
- [ ] Multiple retrieval tools
- [ ] Query classification
- [ ] Conditional routing
- [ ] Agent state management
- [ ] Human approval
- [ ] Tool calling

**Goal:** Build an assistant that decides how to answer a question.

## Stage 6 – Enterprise capabilities

- [ ] Multi-tenant document isolation
- [ ] Role-based access control
- [ ] Document-level permissions
- [ ] Prompt injection protection
- [ ] Hallucination prevention
- [ ] Caching
- [ ] Conversation memory

**Goal:** Make it secure enough for enterprise use.

## Stage 7 – Production deployment

- [ ] Spring Boot integration
- [ ] Angular UI
- [ ] FastAPI deployment
- [ ] Docker
- [ ] Logging and tracing
- [ ] Token and cost monitoring
- [ ] Retry mechanisms
- [ ] Performance testing

**Goal:** Deploy a complete application.
