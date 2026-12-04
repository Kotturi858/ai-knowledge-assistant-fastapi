
from typing import TypedDict
from langgraph.graph import StateGraph, START, END
from app.services.rag_service import RAGService
from app.tools.enterprise_tools import (
    search_knowledge_base,
    check_employee_assets
)
from app.services.tool_selector import ToolSelector

rag_service = RAGService()
tool_selector = ToolSelector()

class AgentState(TypedDict):
    question: str
    category: str
    required_tools: list[str]
    policy_answer: str
    asset_info: dict
    response: str


def select_it_tools(state: AgentState):
    required_tools = tool_selector.select_tools(
        state["question"]
    )

    print("Selected tools:", required_tools)

    return {"required_tools": required_tools}


def route_it_tools(state: AgentState):
    print("Routing tools:", state["required_tools"])

    if "asset_lookup" in state["required_tools"]:
        return "parallel_start"

    return "knowledge_only"

def start_parallel_execution(state: AgentState):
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
    answer = search_knowledge_base(state["question"])

    return {"response": answer}

def handle_parallel_knowledge(state: AgentState):
    answer = search_knowledge_base(state["question"])

    return {"policy_answer": answer}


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


builder = StateGraph(AgentState)

builder.add_node("classify", classify_request)
builder.add_node("hr", handle_hr_request)
builder.add_node("it", handle_it_request)
builder.add_node("general", handle_general_request)
builder.add_node("select_it_tools", select_it_tools)
builder.add_node("asset", handle_asset_request)
builder.add_node("parallel_start", start_parallel_execution)
builder.add_node("knowledge_only", handle_knowledge_request)
builder.add_node("knowledge", handle_parallel_knowledge)
builder.add_node("combine", combine_results)

builder.add_edge(START, "classify")

builder.add_conditional_edges(
    "classify",
    route_request,
    {
        "it": "select_it_tools"
    }
)

builder.add_conditional_edges(
    "select_it_tools",
    route_it_tools,
    {
        "parallel_start": "parallel_start",
        "knowledge_only": "knowledge_only"
    }
)

# Fan-out: execute both nodes concurrently
builder.add_edge("parallel_start", "knowledge")
builder.add_edge("parallel_start", "asset")

# Join: wait for both results
builder.add_edge(["knowledge", "asset"], "combine")

# Knowledge-only path
builder.add_edge("knowledge_only", END)

builder.add_edge("combine", END)

builder.add_edge("general", END)

agent = builder.compile()

if __name__ == "__main__":
    result = agent.invoke({
        "question": "My laptop was stolen. What should I do?",
        "category": "",
        "required_tools": [],
        "policy_answer": "",
        "asset_info": {},
        "response": ""
    })

    print("FINAL STATE:", result)
    print("FINAL RESPONSE:", result.get("response"))
