import json
from openai import OpenAI

from app.core.config import settings


class FaithfulnessEvaluator:

    def __init__(self):
        self.client = OpenAI(api_key=settings.OPENAI_API_KEY)
        self.model = settings.OPENAI_MODEL

    def evaluate(self, context, answer):

        response = self.client.chat.completions.create(
            model=self.model,
            messages=[
                {
                    "role": "system",
                    "content": """
                    You are a faithfulness evaluator.

                    Break the answer into individual factual claims.
                    For each claim, determine whether it is supported
                    by the provided context.

                    Return only valid JSON in this format:

                    {
                        "claims": [
                            {
                                "claim": "claim text",
                                "supported": true
                            }
                        ],
                        "faithfulness_score": 1.0
                    }

                    The faithfulness score must be:
                    supported claims / total factual claims.

                    Do not use outside knowledge.
                    """
                },
                {
                    "role": "user",
                    "content": f"""
                    Context:
                    {context}

                    Answer:
                    {answer}
                    """
                }
            ],
            temperature=0
        )

        result = json.loads(
            response.choices[0].message.content
        )

        claims = result.get("claims", [])

        total_claims = len(claims)
        supported_claims = sum(
            1 for claim in claims
            if claim.get("supported") is True
        )

        faithfulness_score = (
            supported_claims / total_claims
            if total_claims > 0
            else None
        )

        return {
            "claims": claims,
            "total_claims": total_claims,
            "supported_claims": supported_claims,
            "faithfulness_score": faithfulness_score
        }