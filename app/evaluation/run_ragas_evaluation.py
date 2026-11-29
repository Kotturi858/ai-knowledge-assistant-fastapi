import asyncio

from app.evaluation.collect_ragas_data import ragas_samples
from test_ragas import faithfulness, answer_relevancy, context_precision, context_recall


async def run_evaluation():

    for sample in ragas_samples:

        faith_result = await faithfulness.ascore(
            user_input=sample["user_input"],
            response=sample["response"],
            retrieved_contexts=sample["retrieved_contexts"]
        )

        relevancy_result = await answer_relevancy.ascore(
            user_input=sample["user_input"],
            response=sample["response"]
        )

        precision_result = await context_precision.ascore(
            user_input=sample["user_input"],
            reference=sample["reference"],
            retrieved_contexts=sample["retrieved_contexts"]
        )

        recall_result = await context_recall.ascore(
            user_input=sample["user_input"],
            reference=sample["reference"],
            retrieved_contexts=sample["retrieved_contexts"]
        )

        print("\nQuestion:", sample["user_input"])
        print("Faithfulness:", faith_result.value)
        print("Answer Relevancy:", relevancy_result.value)
        print("Context Precision:", precision_result.value)
        print("Context Recall:", recall_result.value)


if __name__ == "__main__":
    asyncio.run(run_evaluation())