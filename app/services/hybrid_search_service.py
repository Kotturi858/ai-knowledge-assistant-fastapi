from app.services.embedding_service import EmbeddingService
from app.services.vector_store import VectorStore
from app.services.bm25_service import BM25Service
from app.services.reranker import Reranker
from app.services.query_rewriter import QueryRewriter
from app.services.hyde_service import HyDEService

class HybridSearchService:

    def __init__(self):
        self.reranker = Reranker()
        self.embedding_service = EmbeddingService()
        self.vector_store = VectorStore()
        self.bm25_service = BM25Service()
        self.query_rewriter = QueryRewriter()
        self.hyde_service = HyDEService()

    def search(
        self,
        query,
        top_k=5,
        chunk_config="500_75",
        metadata_filters=None
    ):
        rewritten_query = self.query_rewriter.rewrite(query)

        hypothetical_document = (
            self.hyde_service.generate_hypothetical_document(query)
        )

        query_embedding = self.embedding_service.generate_embedding(
            hypothetical_document
        )

        semantic_results = self.vector_store.search(
            query_embedding=query_embedding,
            top_k=20,
            chunk_config=chunk_config,
            metadata_filters=metadata_filters
        )

        keyword_results = self.bm25_service.search(
            query=rewritten_query,
            top_k=20,
            chunk_config=chunk_config,
            metadata_filters=metadata_filters
        )

        hybrid_results = self.bm25_service.reciprocal_rank_fusion(
            semantic_results=semantic_results,
            keyword_results=keyword_results
        )

        reranked_results = self.reranker.rerank(
            query=query,
            documents=hybrid_results,
            top_k=top_k
        )

        return reranked_results