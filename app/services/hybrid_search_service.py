from app.services.embedding_service import EmbeddingService
from app.services.vector_store import VectorStore
from app.services.bm25_service import BM25Service
from app.services.reranker import Reranker



class HybridSearchService:

    def __init__(self):
        self.reranker = Reranker()
        self.embedding_service = EmbeddingService()
        self.vector_store = VectorStore()
        self.bm25_service = BM25Service()

    def search(
        self,
        query,
        top_k=5,
        chunk_config="500_75",
        metadata_filters=None
    ):

        query_embedding = self.embedding_service.generate_embedding(query)

        semantic_results = self.vector_store.search(
            query_embedding=query_embedding,
            top_k=20,
            chunk_config=chunk_config,
            metadata_filters=metadata_filters
        )

        keyword_results = self.bm25_service.search(
            query=query,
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