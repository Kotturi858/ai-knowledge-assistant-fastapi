from app.services.hyde_service import HyDEService


hyde = HyDEService()

questions = [
    "Can I save some leave for next year?",
    "My laptop is gone. What should I do?",
    "Someone keeps sending MFA requests. What now?"
]

for question in questions:

    hypothetical_document = hyde.generate_hypothetical_document(
        question
    )

    print("\nQuestion:", question)
    print("Hypothetical document:", hypothetical_document)