
from typing import TypedDict
from langgraph.graph import StateGraph, START, END
from app.core.config import settings
from app.services.rag_service import RAGService
from app.tools.enterprise_tools import (
    search_knowledge_base,
    check_employee_assets
)
from app.services.tool_selector import ToolSelector
from app.services.retrieval_evaluator import RetrievalEvaluator
from app.tools.enterprise_tools import retrieve_knowledge_contexts
from app.tools.enterprise_tools import generate_knowledge_answer

rag_service = RAGService()
tool_selector = ToolSelector()
retrieval_evaluator = RetrievalEvaluator()

class AgentState(TypedDict):
    question: str
    category: str
    required_tools: list[str]
    policy_answer: str
    asset_info: dict
    response: str
    retrieved_contexts: list[str]
    evaluation_status: str
    evaluation_reason: str
    retrieval_query: str
    retry_count: int
    max_retries: int
    sources: list[dict]
    knowledge_question: str


def select_it_tools(state: AgentState):
    result = tool_selector.select_tools(state["question"])

    print("Selected tools:", result["required_tools"])
    print("Knowledge question:", result["knowledge_question"])

    return {
        "required_tools": result["required_tools"],
        "knowledge_question": result["knowledge_question"],
        "retrieval_query": result["knowledge_question"]
    }


def route_it_tools(state: AgentState):
    required_tools = set(state["required_tools"])

    if {"knowledge_base", "asset_lookup"}.issubset(required_tools):
        return "parallel"

    if "knowledge_base" in required_tools:
        return "knowledge_only"

    if "asset_lookup" in required_tools:
        return "asset_only"

    return "knowledge_only"

def evaluate_retrieval(state: AgentState):

    result = retrieval_evaluator.evaluate(
        question=state["knowledge_question"],
        contexts=state["retrieved_contexts"]
    )

    print("Retrieval Evaluation:", result)

    return {
        "evaluation_status": result["status"],
        "evaluation_reason": result["reason"]
    }

def retrieve_knowledge(state: AgentState):

    result = retrieve_knowledge_contexts(
        question=state["retrieval_query"]
    )

    print("Retrieved contexts:", len(result["contexts"]))

    return {
        "retrieved_contexts": result["contexts"],
        "sources": result["sources"]
    }

def refine_retrieval_query(state: AgentState):

    prompt = f"""
    Original question:
    {state['knowledge_question']}

    Previous retrieval query:
    {state['retrieval_query']}

    Evaluation feedback:
    {state['evaluation_reason']}

    Generate a more targeted search query that may retrieve
    the missing information.

    Do not answer the question.
    Return only the improved search query.
    """

    response = retrieval_evaluator.client.chat.completions.create(
        model=settings.OPENAI_MODEL,
        messages=[
            {
                "role": "system",
                "content": "You are a search query refinement assistant."
            },
            {
                "role": "user",
                "content": prompt
            }
        ],
        temperature=0
    )

    refined_query = response.choices[0].message.content.strip()

    return {
        "retrieval_query": refined_query,
        "retry_count": state["retry_count"] + 1
    }

def generate_knowledge_response(state: AgentState):

    answer = generate_knowledge_answer(
        question=state["knowledge_question"],
        contexts=state["retrieved_contexts"]
    )

    return {"response": answer}

def generate_parallel_knowledge_response(state: AgentState):

    answer = generate_knowledge_answer(
        question=state["knowledge_question"],
        contexts=state["retrieved_contexts"]
    )

    return {"policy_answer": answer}

def handle_insufficient_context(state: AgentState):

    return {
        "response": (
            "I couldn't find sufficient information in the "
            "knowledge base to answer your question."
        ),
        "policy_answer": (
            "I couldn't find sufficient information in the "
            "knowledge base to answer your question."
        )
    }


def start_parallel_execution(state: AgentState):
    return {}

def asset_complete(state: AgentState):
    return {}

def classify_request(state: AgentState):
    question = state["question"].lower()

    if any(word in question for word in ["leave", "salary", "payroll"]):
        category = "HR"
    elif any(word in question for word in ["laptop", "wifi", "password"]):
        category = "IT"
    else:
        category = "GENERAL"

    return {"category": category}


def route_request(state: AgentState):
    if state["category"] == "HR":
        return "hr"

    elif state["category"] == "IT":
        return "it"

    return "general"


def handle_hr_request(state: AgentState):
    result = rag_service.generate_answer(
        question=state["question"]
    )

    return {"response": result["answer"]}

def handle_knowledge_request(state: AgentState):
    return {}

def handle_parallel_knowledge(state: AgentState):
    result = search_knowledge_base(state["question"])

    return {"policy_answer": result["answer"], "retrieved_contexts": result["contexts"]}

def handle_asset_only_request(state: AgentState):
    asset_info = check_employee_assets("EMP001")

    return {
        "response": f"Assigned Assets:\n{asset_info}"
    }

def handle_asset_request(state: AgentState):
    asset_info = check_employee_assets("EMP001")

    return {"asset_info": asset_info}


def handle_it_request(state: AgentState):
    policy_answer = search_knowledge_base(
        state["question"]
    )

    asset_info = check_employee_assets(
        employee_id="EMP001"
    )

    return {
        "response": (
            f"IT Policy Information:\n{policy_answer}\n\n"
            f"Assigned Assets:\n{asset_info}"
        )
    }


def handle_general_request(state: AgentState):
    return {
        "response": "I cannot handle this request currently."
    }

def combine_results(state: AgentState):
    return {
        "response": (
            f"Policy Information:\n{state['policy_answer']}\n\n"
            f"Assigned Assets:\n{state['asset_info']}"
        )
    }

def route_after_evaluation(state: AgentState):

    if state["evaluation_status"] == "sufficient":
        if "asset_lookup" in state["required_tools"]:
            return "parallel_answer"

        return "knowledge_answer"

    if state["retry_count"] < state["max_retries"]:
        return "retry"

    return "exhausted"


builder = StateGraph(AgentState)

builder.add_node("classify", classify_request)
builder.add_node("hr", handle_hr_request)
builder.add_node("it", handle_it_request)
builder.add_node("general", handle_general_request)
builder.add_node("select_it_tools", select_it_tools)
builder.add_node("asset", handle_asset_request)
builder.add_node("asset_only", handle_asset_only_request)
builder.add_node("parallel_start", start_parallel_execution)
builder.add_node("knowledge_only", handle_knowledge_request)
builder.add_node("knowledge", handle_parallel_knowledge)
builder.add_node("combine", combine_results)
builder.add_node("evaluate", evaluate_retrieval)
builder.add_node("retrieve", retrieve_knowledge)
builder.add_node("refine", refine_retrieval_query)
builder.add_node("generate_knowledge", generate_knowledge_response)
builder.add_node("generate_parallel_knowledge", generate_parallel_knowledge_response)
builder.add_node("insufficient", handle_insufficient_context)
builder.add_node("asset_complete", asset_complete)

builder.add_edge(START, "classify")

# 1. Classify the request
builder.add_conditional_edges(
    "classify",
    route_request,
    {
        "it": "select_it_tools",
        "hr": "hr",
        "general": "general"
    }
)

# 2. Select IT tools
builder.add_conditional_edges(
    "select_it_tools",
    route_it_tools,
    {
        "parallel": "parallel_start",
        "knowledge_only": "knowledge_only",
        "asset_only": "asset_only"
    }
)

# 3. Knowledge-only and combined request paths
builder.add_edge("knowledge_only", "retrieve")
builder.add_edge("parallel_start", "retrieve")

# 4. Retrieval and evaluation
builder.add_edge("retrieve", "evaluate")

builder.add_conditional_edges(
    "evaluate",
    route_after_evaluation,
    {
        "knowledge_answer": "generate_knowledge",
        "parallel_answer": "generate_parallel_knowledge",
        "retry": "refine",
        "exhausted": "insufficient"
    }
)

# 5. Retry retrieval if context is insufficient
builder.add_edge("refine", "retrieve")

# 6. Knowledge-only completion
builder.add_edge("generate_knowledge", END)

# 7. Combined request: answer first, then check assets
builder.add_edge("generate_parallel_knowledge", "asset")

# If retrieval fails after retries, still perform asset lookup
builder.add_conditional_edges(
    "insufficient",
    lambda state: (
        "asset" if "asset_lookup" in state["required_tools"] else "end"
    ),
    {
        "asset": "asset",
        "end": END
    }
)

# 8. Combine policy answer and asset information
builder.add_edge("asset", "combine")
builder.add_edge("combine", END)

# 9. Asset-only completion
builder.add_edge("asset_only", END)

# 10. HR and general completion
builder.add_edge("hr", END)
builder.add_edge("general", END)

agent = builder.compile()

if __name__ == "__main__":
    # result = agent.invoke({
    #     "question": "My laptop was stolen. What should I do, and do I have another laptop assigned?",
    #     "category": "",
    #     "required_tools": [],
    #     "policy_answer": "",
    #     "asset_info": {},
    #     "response": ""
    # })

    question = "My laptop was stolen. What should I do, and can you check whether I have another laptop assigned to me?"

    initial_state = {
        "question": question,
        "category": "",
        "required_tools": [],
        "policy_answer": "",
        "asset_info": {},
        "response": "",

        # Retrieval loop state
        "retrieval_query": question,
        "retry_count": 0,
        "max_retries": 2,
        "retrieved_contexts": [],
        "evaluation_status": "",
        "evaluation_reason": "",
        "sources": [],
        "knowledge_question": "",
    }

    result = agent.invoke(initial_state)

    print("FINAL STATE:", result)
    print("FINAL RESPONSE:", result.get("response"))
