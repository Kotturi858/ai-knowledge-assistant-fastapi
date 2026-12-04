
from openai import OpenAI

from app.core.config import settings
from app.services.embedding_service import EmbeddingService
from app.services.vector_store import VectorStore
from app.services.contextual_compressor import ContextualCompressor

class RAGService:

    def __init__(self):
        self.client = OpenAI(api_key=settings.OPENAI_API_KEY)
        self.embedding_service = EmbeddingService()
        self.vector_store = VectorStore()
        self.contextual_compressor = ContextualCompressor()
        self.model = settings.OPENAI_MODEL

    def generate_answer(self, question: str, top_k: int = 5):

        # 1. Generate query embedding
        query_embedding = self.embedding_service.generate_embedding(
            question
        )

        # 2. Retrieve relevant chunks
        # results = self.vector_store.search(
        #     query_embedding=query_embedding,
        #     top_k=top_k
        # )

        results = self.vector_store.search_parent_child(
            query_embedding=query_embedding,
            top_k=top_k
        )

        unique_results = {}

        for result in results:
            parent_id = result["parent_id"]

            if parent_id not in unique_results:
                unique_results[parent_id] = result

        results = list(unique_results.values())

        if not results:
            return "I don't have enough information to answer that question in the knowledge base."

        # 3. Build context (Basic context building without compression)
        # context = "\n\n".join(
        #     [
        #         f"Source: {result['source']}\n"
        #         f"Page: {result['page']}\n"
        #         f"Content: {result['content']}"
        #         for result in results
        #     ]
        # )

        # 3. Compress the context
        compressed_results = []

        for result in results:

            compressed_content = self.contextual_compressor.compress(
                question=question,
                context=result["content"]
            )

            if compressed_content:
                compressed_result = result.copy()
                compressed_result["content"] = compressed_content

                compressed_results.append(compressed_result)

        if not compressed_results:
            return "I don't have enough information to answer that question in comp."

        context = "\n\n".join(
            [
                f"Source: {result['source']}\n"
                f"Page: {result['page']}\n"
                f"Content: {result['content']}"
                for result in compressed_results
            ]
        )

        # 4. Generate grounded answer
        response = self.client.chat.completions.create(
            model=self.model,
            messages=[
                {
                    "role": "system",
                    "content": (
                        "You are an enterprise knowledge assistant. "
                        "Answer questions strictly using the supplied context. "
                        "Do not use outside knowledge or invent information. "
                        "If the context does not contain enough information, "
                        "respond with: I don't have enough information "
                        "to answer that question."
                    )
                },
                {
                    "role": "user",
                    "content": (
                        f"Context:\n{context}\n\n"
                        f"Question: {question}"
                    )
                }
            ],
            temperature=0
        )

        return {
            "answer": response.choices[0].message.content,
            "contexts": [
                result["content"]
                for result in compressed_results
            ],
            "sources": [
                {
                    "source": result["source"],
                    "page": result["page"],
                    "similarity": float(result["similarity"])
                }
                for result in compressed_results
            ]
        }
