from app.evaluation.faithfulness_evaluator import FaithfulnessEvaluator

evaluator = FaithfulnessEvaluator()

context = """
Full-time employees receive 18 days of annual leave per calendar year.
A maximum of 5 unused annual leave days can be carried forward.
"""

answer = """
Full-time employees receive 18 annual leave days.
They can carry forward a maximum of 5 unused days.
Employees also receive 20 sick leave days.
"""

result = evaluator.evaluate(
    context=context,
    answer=answer
)

print(result)