
from app.services.parent_child_chunker import ParentChildChunker
from app.services.embedding_service import EmbeddingService
from app.services.vector_store import VectorStore


class ParentChildIngestionService:

    def __init__(self):
        self.chunker = ParentChildChunker()
        self.embedding_service = EmbeddingService()
        self.vector_store = VectorStore()

    def ingest(
        self,
        text: str,
        source: str,
        page: int | None = None,
        metadata: dict | None = None
    ):

        # 1. Generate parent and child chunks
        parent_child_chunks = self.chunker.split(text)

        # 2. Flatten all child chunks
        child_contents = [
            child
            for parent in parent_child_chunks
            for child in parent["children"]
        ]

        if not child_contents:
            return {"parents": 0, "children": 0}

        # 3. Generate embeddings for child chunks
        embeddings = self.embedding_service.generate_embeddings(
            child_contents
        )

        # 4. Store parents and children
        result = self.vector_store.add_parent_child_chunks(
            parent_child_chunks=parent_child_chunks,
            embeddings=embeddings,
            embedding_model=self.embedding_service.model,
            chunk_config="parent_1000_child_250",
            source=source,
            page=page,
            metadata=metadata
        )

        return result
