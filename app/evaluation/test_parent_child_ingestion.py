from app.services.parent_child_ingestion_service import (
    ParentChildIngestionService
)

service = ParentChildIngestionService()

text = """
Employees are entitled to 18 days of annual leave per calendar year.

Employees may carry forward up to 5 unused annual leave days
to the following year, subject to HR policy limits.

Any additional unused leave may be forfeited.

Employees must report stolen laptops immediately to the IT Service Desk.
They must also notify their manager and provide the device asset tag,
last known location, and approximate time of loss.
"""

result = service.ingest(
    text=text,
    source="parent_child_test.txt",
    metadata={
        "department": "HR",
        "document_type": "policy",
        "access_level": "internal"
    }
)

print("Ingestion result:", result)