import json
from openai import OpenAI

from app.core.config import settings


class RetrievalEvaluator:

    def __init__(self):
        self.client = OpenAI(api_key=settings.OPENAI_API_KEY)

    def evaluate(self, question: str, contexts: list[str]):

        context_text = "\n\n".join(contexts)

        prompt = f"""
        Evaluate whether the retrieved context contains sufficient
        information to answer the user's question.

        User question:
        {question}

        Retrieved context:
        {context_text}

        Return JSON:
        {{
            "status": "sufficient" or "insufficient",
            "reason": "Brief explanation"
        }}

        Rules:
        - Mark sufficient only if the context supports the answer.
        - Mark insufficient if important information is missing.
        - Do not use external knowledge.
        """

        response = self.client.chat.completions.create(
            model=settings.OPENAI_MODEL,
            messages=[
                {
                    "role": "system",
                    "content": "You are a strict retrieval evaluation system."
                },
                {
                    "role": "user",
                    "content": prompt
                }
            ],
            response_format={"type": "json_object"},
            temperature=0
        )

        return json.loads(response.choices[0].message.content)