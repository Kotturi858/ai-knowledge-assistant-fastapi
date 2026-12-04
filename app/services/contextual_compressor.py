
from openai import OpenAI

from app.core.config import settings


class ContextualCompressor:

    def __init__(self):
        self.client = OpenAI(api_key=settings.OPENAI_API_KEY)
        self.model = settings.OPENAI_MODEL

    def compress(self, question: str, context: str) -> str:

        response = self.client.chat.completions.create(
            model=self.model,
            messages=[
                {
                    "role": "system",
                    "content": """
                    You are a contextual compression assistant.

                    Extract only the information from the supplied
                    context that is relevant to answering the question.

                    Rules:
                    1. Use only information from the supplied context.
                    2. Preserve important facts, numbers, and conditions.
                    3. Do not add assumptions or external knowledge.
                    4. Do not change the original meaning.
                    5. Return only the relevant extracted information.
                    6. If nothing is relevant, return an empty string.
                    """
                },
                {
                    "role": "user",
                    "content": (
                        f"Question: {question}\n\n"
                        f"Context: {context}"
                    )
                }
            ],
            temperature=0
        )

        return response.choices[0].message.content.strip()
