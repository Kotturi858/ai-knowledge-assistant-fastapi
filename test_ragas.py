from openai import AsyncOpenAI

from app.core.config import settings
from ragas.llms import llm_factory
from ragas.metrics.collections import (
    Faithfulness,
    AnswerRelevancy,
    ContextPrecision,
    ContextRecall
)
from ragas.embeddings import OpenAIEmbeddings


# LLM client
async_client = AsyncOpenAI(
    api_key=settings.OPENAI_API_KEY
)

evaluator_embeddings = OpenAIEmbeddings(
    client=async_client,
    model="text-embedding-3-small"
)

evaluator_llm = llm_factory(
    settings.OPENAI_MODEL,
    client=async_client
)

# Initialize metrics
faithfulness = Faithfulness(llm=evaluator_llm)
answer_relevancy = AnswerRelevancy(
    llm=evaluator_llm,
    embeddings=evaluator_embeddings
)
context_precision = ContextPrecision(
    llm=evaluator_llm
)
context_recall = ContextRecall(
    llm=evaluator_llm
)



print("RAGAS evaluators initialized successfully")