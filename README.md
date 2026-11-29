# AI Knowledge Assistant - FastAPI

A Retrieval-Augmented Generation (RAG) project for answering questions using uploaded documents.

## Technology stack

| Component | Technology |
| --- | --- |
| AI application | Python + FastAPI |
| LLM | OpenAI API initially |
| Embeddings | OpenAI Embeddings |
| Vector database | PostgreSQL + pgvector |
| Document processing | LangChain / LlamaIndex |
| Retrieval | Hybrid search |
| Reranking | Cross-encoder |
| Agent orchestration | LangGraph |
| Frontend | Angular |
| Backend gateway | Spring Boot |
| Containerization | Docker |
| Evaluation | RAGAS + custom evaluations |
| Observability | LangSmith / OpenTelemetry |

## How you should experiment with the project

This is the most important part. Don't just implement the pipeline and move on.

You should deliberately break it, modify it, and observe its behaviour.

Here are some experiments:

| Experiment | What you'll learn |
| --- | --- |
| Chunk size: 200 vs 500 vs 1000 | Chunking strategies |
| Chunk overlap: 0 vs 50 vs 100 | Context preservation |
| Top-K: 3 vs 5 vs 10 | Retrieval trade-offs |
| Vector vs BM25 | Semantic vs keyword retrieval |
| Hybrid vs vector-only | Retrieval performance |
| With vs without reranking | Ranking effectiveness |
| Different embedding models | Embedding quality |
| Different LLMs | Generation quality |
| With vs without query rewriting | Complex query handling |
| Inject malicious instructions into documents | Prompt injection protection |

For every experiment, record:

- Retrieval accuracy
- Answer accuracy
- Faithfulness
- Response latency
- Token consumption
- Cost per query
