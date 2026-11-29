from app.services.embedding_service import EmbeddingService
from app.services.vector_store import VectorStore
from app.services.bm25_service import BM25Service
from app.services.hybrid_search_service import HybridSearchService

class RetrievalEvaluator:

    def __init__(self):
        self.results = []

    def add_result(self, question, chunk_config, retrieved_chunks):
        self.results.append({
            "question": question,
            "chunk_config": chunk_config,
            "retrieved_chunks": retrieved_chunks
        })

    def evaluate_retrieval(
        self,
        question,
        chunk_config,
        search_type="semantic",
        top_k=20
    ):
        if search_type == "semantic":
            embedding_service = EmbeddingService()
            vector_store = VectorStore()

            query_embedding = embedding_service.generate_embedding(question)

            retrieved_chunks = vector_store.search(
                query_embedding=query_embedding,
                top_k=top_k,
                chunk_config=chunk_config
            )

        elif search_type == "bm25":
            retrieved_chunks = BM25Service().search(
                query=question,
                top_k=top_k,
                chunk_config=chunk_config
            )

        elif search_type == "hybrid":
            retrieved_chunks = HybridSearchService().search(
                query=question,
                top_k=top_k,
                chunk_config=chunk_config
            )

        else:
            raise ValueError(f"Unsupported search type: {search_type}")

        self.add_result(
            question=question,
            chunk_config=chunk_config,
            retrieved_chunks=retrieved_chunks
        )

        return retrieved_chunks

    def calculate_metrics(self, relevance_scores, k=5):
        scores = relevance_scores[:k]

        relevant_count = sum(scores)

        total_relevant = sum(relevance_scores)
        recall = relevant_count / max(total_relevant, 1)
        precision = relevant_count / k

        reciprocal_rank = 0

        for index, score in enumerate(scores):
            if score == 1:
                reciprocal_rank = 1 / (index + 1)
                break

        return {
            "recall_at_k": recall,
            "precision_at_k": precision,
            "mrr": reciprocal_rank
        }

    def judge_relevance(self, question, expected_answer, retrieved_chunks):

        from openai import OpenAI
        from app.core.config import settings

        client = OpenAI(api_key=settings.OPENAI_API_KEY)

        relevance_scores = []

        for chunk in retrieved_chunks:
            response = client.chat.completions.create(
                model=settings.OPENAI_MODEL,
                temperature=0,
                messages=[
                    {
                        "role": "system",
                        "content": (
                            "You are a retrieval evaluator. "
                            "Determine whether the retrieved chunk contains "
                            "information relevant to answering the question. "
                            "Return only 1 if relevant, otherwise 0."
                        )
                    },
                    {
                        "role": "user",
                        "content": (
                            f"Question: {question}\n"
                            f"Expected answer: {expected_answer}\n"
                            f"Retrieved chunk: {chunk['content']}"
                        )
                    }
                ]
            )

            score = response.choices[0].message.content.strip()
            relevance_scores.append(1 if score == "1" else 0)

        return relevance_scores

    def run_evaluation(self, chunk_config="500_75", metric_k=5):

        from app.evaluation.evaluation_dataset import EVALUATION_DATASET

        evaluation_report = []

        search_types = ["semantic", "bm25", "hybrid"]

        for test_case in EVALUATION_DATASET:
            question = test_case["question"]
            expected_answer = test_case["expected_answer"]

            for search_type in search_types:

                retrieved_chunks = self.evaluate_retrieval(
                    question=question,
                    chunk_config=chunk_config,
                    search_type=search_type,
                    top_k=20
                )

                relevance_scores = self.judge_relevance(
                    question=question,
                    expected_answer=expected_answer,
                    retrieved_chunks=retrieved_chunks
                )

                metrics = self.calculate_metrics(
                    relevance_scores=relevance_scores,
                    k=metric_k
                )

                evaluation_report.append({
                    "question": question,
                    "search_type": search_type,
                    "chunk_config": chunk_config,
                    **metrics
                })

        return evaluation_report