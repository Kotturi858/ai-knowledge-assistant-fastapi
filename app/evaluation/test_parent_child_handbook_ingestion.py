from pathlib import Path

from app.services.parent_child_ingestion_service import ParentChildIngestionService

file_path = Path("documents/northstar_employee_it_handbook.txt")

text = file_path.read_text(encoding="utf-8")

ingestion_service = ParentChildIngestionService()

result = ingestion_service.ingest(
    text=text,
    source=file_path.name,
    metadata={
        "department": "IT",
        "document_type": "employee_handbook"
    }
)

print(result)