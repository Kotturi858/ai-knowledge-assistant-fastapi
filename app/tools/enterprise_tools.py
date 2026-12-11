
from app.services.rag_service import RAGService


rag_service = RAGService()


def search_knowledge_base(question: str):
    result = rag_service.generate_answer(question=question)

    return {
        "answer": result["answer"],
        "contexts": result["contexts"]
    }

def retrieve_knowledge_contexts(question: str, top_k: int = 5):
    return rag_service.retrieve_contexts(
        question=question,
        top_k=top_k
    )


def generate_knowledge_answer(question: str, contexts: list[str]):
    return rag_service.generate_answer_from_contexts(
        question=question,
        contexts=contexts
    )


def check_employee_assets(employee_id: str):
    # Simulated external Asset Management API response

    return {
        "employee_id": employee_id,
        "assigned_devices": [
            {
                "device": "Laptop",
                "asset_tag": "LAP-1024",
                "status": "Active"
            }
        ]
    }
