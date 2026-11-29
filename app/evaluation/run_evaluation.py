import json

from app.evaluation.retrieval_evaluator import RetrievalEvaluator


evaluator = RetrievalEvaluator()

report = evaluator.run_evaluation(
    chunk_config="500_75",
    metric_k=5
)

print(json.dumps(report, indent=4))