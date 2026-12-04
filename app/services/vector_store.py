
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
                    parent_id,
                    embedding_model,
                    1 - (embedding <=> %s) AS similarity
                FROM document_chunks
                WHERE chunk_config = %s
                {filter_clause}
                ORDER BY embedding <=> %s
                LIMIT %s
            """, params).fetchall()

        return results


    def add_parent_child_chunks(
        self,
        parent_child_chunks: list,
        embeddings: list,
        embedding_model: str,
        chunk_config: str,
        source: str,
        page: int | None = None,
        metadata: dict | None = None
    ):
        total_children = sum(
            len(parent["children"])
            for parent in parent_child_chunks
        )

        if total_children != len(embeddings):
            raise ValueError("Number of child chunks and embeddings must match")

        if not parent_child_chunks:
            return {"parents": 0, "children": 0}

        metadata = metadata or {}
        embedding_index = 0
        child_index = 0

        with self.get_connection() as connection:
            with connection.cursor() as cursor:

                for parent in parent_child_chunks:

                    # Insert parent
                    parent_result = cursor.execute("""
                        INSERT INTO document_parents
                        (content, source, page, metadata)
                        VALUES (%s, %s, %s, %s)
                        RETURNING id
                    """, (
                        parent["parent_content"],
                        source,
                        page,
                        Jsonb(metadata)
                    )).fetchone()

                    parent_id = parent_result["id"]

                    # Insert children
                    for child_content in parent["children"]:

                        child_metadata = {
                            **metadata,
                            "source": source,
                            "page": page,
                            "parent_index": parent["parent_index"],
                            "child_index": child_index
                        }

                        cursor.execute("""
                            INSERT INTO document_chunks
                            (content, source, page, chunk_index,
                            embedding, embedding_model, metadata,
                            chunk_config, parent_id)
                            VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s)
                        """, (
                            child_content,
                            source,
                            page,
                            child_index,
                            Vector(embeddings[embedding_index]),
                            embedding_model,
                            Jsonb(child_metadata),
                            chunk_config,
                            parent_id
                        ))

                        embedding_index += 1
                        child_index += 1

        return {
            "parents": len(parent_child_chunks),
            "children": total_children
        }

    def get_parents_by_ids(self, parent_ids: list):

        if not parent_ids:
            return []

        with self.get_connection() as connection:
            results = connection.execute("""
                SELECT id, content, source, page, metadata
                FROM document_parents
                WHERE id = ANY(%s)
            """, (list(set(parent_ids)),)).fetchall()

        return results

    def search_parent_child(
        self,
        query_embedding: list,
        top_k: int = 5,
        metadata_filters: dict | None = None
    ):
        filter_clause = ""
        params = [Vector(query_embedding)]

        if metadata_filters:
            filter_clause = "AND c.metadata @> %s"
            params.append(Jsonb(metadata_filters))

        params.extend([Vector(query_embedding), top_k])

        with self.get_connection() as connection:
            results = connection.execute(f"""
                SELECT
                    c.id AS child_id,
                    c.parent_id,
                    c.source,
                    c.page,
                    c.chunk_index,
                    1 - (c.embedding <=> %s) AS similarity
                FROM document_chunks c
                WHERE c.parent_id IS NOT NULL
                {filter_clause}
                ORDER BY c.embedding <=> %s
                LIMIT %s
            """, params).fetchall()

            if not results:
                return []

            parent_ids = list({
                result["parent_id"] for result in results
            })

            parents = connection.execute("""
                SELECT id, content, source, page, metadata
                FROM document_parents
                WHERE id = ANY(%s)
            """, (parent_ids,)).fetchall()

        parent_lookup = {
            parent["id"]: parent for parent in parents
        }

        return [
            {
                "child_id": result["child_id"],
                "parent_id": result["parent_id"],
                "content": parent_lookup[result["parent_id"]]["content"],
                "source": parent_lookup[result["parent_id"]]["source"],
                "page": parent_lookup[result["parent_id"]]["page"],
                "similarity": float(result["similarity"])
            }
            for result in results
            if result["parent_id"] in parent_lookup
        ]