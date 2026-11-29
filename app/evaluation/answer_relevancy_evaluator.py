import json
from openai import OpenAI

from app.core.config import settings


class AnswerRelevancyEvaluator:

    def __init__(self):
        self.client = OpenAI(api_key=settings.OPENAI_API_KEY)
        self.model = settings.OPENAI_MODEL

    def evaluate(self, question, answer):

        response = self.client.chat.completions.create(
            model=self.model,
            messages=[
                {
                    "role": "system",
                    "content": """
                    
                    You are an answer relevancy evaluator.

                    Evaluate whether the answer directly addresses the user's question.

                    Rules:
                    1. Identify only the core requirements explicitly implied
                    by the question.
                    2. Do not introduce optional steps or additional expectations.
                    3. Do not penalize an answer for omitting information
                    that the question does not require.
                    4. Do not evaluate factual correctness.
                    5. Do not evaluate completeness beyond the question's scope.

                    Return only valid JSON:

                    {
                        "relevant_aspects": [
                            {
                                "aspect": "core requirement",
                                "addressed": true
                            }
                        ]
                    }

                    Generate only the minimum necessary aspects.
                    """
                },
                {
                    "role": "user",
                    "content": f"""
                    Question:
                    {question}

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

        aspects = result.get("relevant_aspects", [])

        total_aspects = len(aspects)
        addressed_aspects = sum(
            1 for aspect in aspects
            if aspect.get("addressed") is True
        )

        score = (
            addressed_aspects / total_aspects
            if total_aspects > 0
            else None
        )

        return {
            "relevant_aspects": aspects,
            "total_aspects": total_aspects,
            "addressed_aspects": addressed_aspects,
            "answer_relevancy_score": score
        }