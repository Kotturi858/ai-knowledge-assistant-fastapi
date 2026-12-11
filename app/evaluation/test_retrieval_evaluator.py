from app.services.retrieval_evaluator import RetrievalEvaluator

evaluator = RetrievalEvaluator()

question = "What should I do if my company laptop is stolen?"

contexts = [
    """
    Employees are entitled to 18 days of annual leave per year.
    Up to 5 unused days may be carried forward.
    """
]

result = evaluator.evaluate(question, contexts)

print(result)