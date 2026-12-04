from openai import OpenAI

from app.core.config import settings


class HyDEService:

    def __init__(self):
        self.client = OpenAI(
            api_key=settings.OPENAI_API_KEY
        )
        self.model = settings.OPENAI_MODEL

    def generate_hypothetical_document(self, question: str) -> str:

        response = self.client.chat.completions.create(
            model=self.model,
            messages=[
                {
                    "role": "system",
                    "content": """
                    You are a hypothetical document generator
                    for an enterprise knowledge retrieval system.

                    Generate a short hypothetical document passage
                    that directly answers the user's question.

                    Rules:
                    1. Write in a factual, document-like style.
                    2. Include relevant terminology and details.
                    3. Do not mention that the passage is hypothetical.
                    4. Do not claim certainty about unknown company policies.
                    5. Return only the generated passage.
                    """
                },
                {
                    "role": "user",
                    "content": question
                }
            ],
            temperature=0
        )

        return response.choices[0].message.content.strip()