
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


    #retrieve_contexts()'
    def retrieve_contexts(self, question: str, top_k: int = 5):

        query_embedding = self.embedding_service.generate_embedding(question)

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

        return {
            "contexts": [
                result["content"] for result in compressed_results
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

    #Separate answer generation
    def generate_answer_from_contexts(self, question: str, contexts: list[str]):

        if not contexts:
            return "I don't have enough information to answer that question."

        context = "\n\n".join(contexts)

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
                        "say so."
                    )
                },
                {
                    "role": "user",
                    "content": f"Context:\n{context}\n\nQuestion: {question}"
                }
            ],
            temperature=0
        )

        return response.choices[0].message.content

    def generate_answer(self, question: str, top_k: int = 5):

        retrieval = self.retrieve_contexts(question, top_k)

        answer = self.generate_answer_from_contexts(
            question,
            retrieval["contexts"]
        )

        return {
            "answer": answer,
            "contexts": retrieval["contexts"],
            "sources": retrieval["sources"]
        }