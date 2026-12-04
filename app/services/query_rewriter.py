from openai import OpenAI

from app.core.config import settings


class QueryRewriter:

    def __init__(self):
        self.client = OpenAI(
            api_key=settings.OPENAI_API_KEY
        )
        self.model = settings.OPENAI_MODEL

    def rewrite(self, question: str) -> str:

        response = self.client.chat.completions.create(
            model=self.model,
            messages=[
                {
                    "role": "system",
                    "content": """
                    You are a search query rewriting assistant.

                    Rewrite the user's question into a clear,
                    standalone search query optimized for
                    retrieving relevant documents.

                    Rules:
                    1. Preserve the original intent.
                    2. Do not answer the question.
                    3. Do not introduce new information.
                    4. Preserve important keywords and entities.
                    5. Return only the rewritten query.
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