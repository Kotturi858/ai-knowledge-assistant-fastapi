from ragas import EvaluationDataset

from app.services.rag_service import RAGService
from app.evaluation.ragas_dataset import evaluation_dataset


rag_service = RAGService()

ragas_samples = []

for item in evaluation_dataset:

    result = rag_service.generate_answer(
        question=item["question"]
    )

    ragas_samples.append({
        "user_input": item["question"],
        "retrieved_contexts": result["contexts"],
        "response": result["answer"],
        "reference": item["ground_truth"]
    })

for sample in ragas_samples:
    print("\nQuestion:", sample["user_input"])
    print("Retrieved contexts:", len(sample["retrieved_contexts"]))
    print("Answer:", sample["response"])
    print("Reference:", sample["reference"])

dataset = EvaluationDataset.from_list(ragas_samples)

print("\nRAGAS dataset created successfully")
print("Number of samples:", len(dataset.samples))