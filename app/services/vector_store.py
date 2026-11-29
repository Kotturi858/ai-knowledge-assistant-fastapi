
import psycopg
from psycopg.types.json import Jsonb
from psycopg.rows import dict_row
from pgvector import Vector
from pgvector.psycopg import register_vector

from app.core.config import settings


class VectorStore:

    def __init__(self):
        self.database_url = settings.DATABASE_URL

    def get_connection(self):
        connection = psycopg.connect(
            self.database_url,
            row_factory=dict_row
        )
        register_vector(connection)
        return connection

    def create_tables(self):
        with psycopg.connect(self.database_url) as connection:
            connection.execute(
                "CREATE EXTENSION IF NOT EXISTS vector;"
            )

            register_vector(connection)

            connection.execute("""
                CREATE TABLE IF NOT EXISTS document_chunks (
                    id BIGSERIAL PRIMARY KEY,
                    content TEXT NOT NULL,
                    source TEXT NOT NULL,
                    page INTEGER,
                    chunk_index INTEGER NOT NULL,
                    embedding VECTOR(1536) NOT NULL,
                    embedding_model VARCHAR(100) NOT NULL,
                    metadata JSONB,
                    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
                );
            """)

    def add_chunks(self, chunks: list, embeddings: list,
                   embedding_model: str, chunk_config: str):

        if len(chunks) != len(embeddings):
            raise ValueError("Number of chunks and embeddings must match")

        if not chunks:
            return 0

        with self.get_connection() as connection:
            with connection.cursor() as cursor:
                cursor.executemany("""
                    INSERT INTO document_chunks
                    (content, source, page, chunk_index,
                     embedding, embedding_model, metadata,chunk_config)
                    VALUES (%s, %s, %s, %s, %s, %s, %s, %s)
                """, [
                    (
                        chunk["content"],
                        chunk["metadata"]["source"],
                        chunk["metadata"].get("page"),
                        chunk["metadata"]["chunk_index"],
                        Vector(embedding),
                        embedding_model,
                        Jsonb(chunk["metadata"]),
                        chunk_config
                    )
                    for chunk, embedding in zip(chunks, embeddings)
                ])

        return len(chunks)

    def search(
        self,
        query_embedding: list,
        top_k: int = 5,
        chunk_config: str = "500_75",
        metadata_filters: dict | None = None
    ):
        filter_clause = ""
        params = [
            Vector(query_embedding),
            chunk_config
        ]

        if metadata_filters:
            filter_clause = "AND metadata @> %s"
            params.append(Jsonb(metadata_filters))

        params.extend([
            Vector(query_embedding),
            top_k
        ])

        with self.get_connection() as connection:
            results = connection.execute(f"""
                SELECT
                    id,
                    content,
                    source,
                    page,
                    chunk_index,
                    embedding_model,
                    1 - (embedding <=> %s) AS similarity
                FROM document_chunks
                WHERE chunk_config = %s
                {filter_clause}
                ORDER BY embedding <=> %s
                LIMIT %s
            """, params).fetchall()

        return results
