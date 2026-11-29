import re

from rank_bm25 import BM25Okapi
from psycopg.types.json import Jsonb
from app.services.vector_store import VectorStore


class BM25Service:

    def __init__(self):
        self.vector_store = VectorStore()

    def tokenize(self, text):
        return re.findall(r"\b\w+\b", text.lower())

    def search(
    self,
    query,
    top_k=5,
    chunk_config="500_75",
    metadata_filters=None):

        filter_clause = ""
        params = [chunk_config]

        if metadata_filters:
            filter_clause = "AND metadata @> %s"
            params.append(Jsonb(metadata_filters))

        with self.vector_store.get_connection() as connection:
            chunks = connection.execute(f"""
                SELECT id, content, source, page, chunk_index
                FROM document_chunks
                WHERE chunk_config = %s
                {filter_clause}
            """, params).fetchall()

        if not chunks:
            return []

        corpus = [
            self.tokenize(chunk["content"])
            for chunk in chunks
        ]

        bm25 = BM25Okapi(corpus)

        query_tokens = self.tokenize(query)
        scores = bm25.get_scores(query_tokens)

        ranked_results = sorted(
            zip(chunks, scores),
            key=lambda item: item[1],
            reverse=True
        )

        return [
            {
                **chunk,
                "bm25_score": float(score)
            }
            for chunk, score in ranked_results[:top_k]
        ]

    def reciprocal_rank_fusion(
        self,
        semantic_results,
        keyword_results,
        k=60
    ):
        scores = {}

        for rank, result in enumerate(semantic_results, start=1):
            chunk_id = result["id"]
            scores[chunk_id] = scores.get(chunk_id, 0) + 1 / (k + rank)

        for rank, result in enumerate(keyword_results, start=1):
            chunk_id = result["id"]
            scores[chunk_id] = scores.get(chunk_id, 0) + 1 / (k + rank)

        ranked_ids = sorted(
            scores,
            key=scores.get,
            reverse=True
        )

        all_results = {
            result["id"]: result
            for result in semantic_results + keyword_results
        }

        return [
            {
                **all_results[chunk_id],
                "rrf_score": scores[chunk_id]
            }
            for chunk_id in ranked_ids
        ]