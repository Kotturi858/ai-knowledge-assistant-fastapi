
from app.services.rag_service import RAGService


rag_service = RAGService()


def search_knowledge_base(question: str):
    result = rag_service.generate_answer(question=question)

    return result["answer"]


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
