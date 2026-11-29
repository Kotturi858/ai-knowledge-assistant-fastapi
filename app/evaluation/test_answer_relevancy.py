from app.evaluation.answer_relevancy_evaluator import AnswerRelevancyEvaluator

evaluator = AnswerRelevancyEvaluator()

question = "What should I do if my company laptop is stolen?"

answer = """
Immediately report the theft to the IT Service Desk
and your manager. Provide the device asset tag,
last known location, and approximate time of loss.
"""

result = evaluator.evaluate(
    question=question,
    answer=answer
)

print(result)