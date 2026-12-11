
from typing import TypedDict
import sys
from langgraph.graph import StateGraph, START, END
from langgraph.types import interrupt, Command
# from langgraph.checkpoint.memory import InMemorySaver
from app.core.config import settings
from langgraph.checkpoint.postgres import PostgresSaver


class ApprovalState(TypedDict):
    employee_id: str
    reason: str
    approval_status: str
    response: str


#pause mechanism
def request_human_approval(state: ApprovalState):

    decision = interrupt({
        "message": "An employee account deactivation requires approval.",
        "employee_id": state["employee_id"],
        "reason": state["reason"]
    })

    return {
        "approval_status": decision
    }

def process_approval(state: ApprovalState):

    if state["approval_status"] == "approved":

        return {
            "response": (
                f"Account deactivation approved for "
                f"employee {state['employee_id']}."
            )
        }

    return {
        "response": (
            f"Account deactivation rejected for "
            f"employee {state['employee_id']}."
        )
    }

builder = StateGraph(ApprovalState)

builder.add_node("request_approval", request_human_approval)
builder.add_node("process_approval", process_approval)

builder.add_edge(START, "request_approval")
builder.add_edge("request_approval", "process_approval")
builder.add_edge("process_approval", END)

# # In-memory checkpointing
# checkpointer = InMemorySaver()

# # Compile graph
# approval_agent = builder.compile(
#     checkpointer=checkpointer
# )

with PostgresSaver.from_conn_string(settings.DATABASE_URL) as checkpointer:
    checkpointer.setup()
    approval_agent = builder.compile(checkpointer=checkpointer)

    if __name__ == "__main__":

        config = {
            "configurable": {
                "thread_id": "deactivation-EMP001"
            }
        }

        mode = sys.argv[1] if len(sys.argv) > 1 else "pause"

        if mode == "pause":

            initial_state = {
                "employee_id": "EMP001",
                "reason": "Employee account deactivation request",
                "approval_status": "",
                "response": ""
            }

            result = approval_agent.invoke(
                initial_state,
                config=config
            )

            print("Workflow paused:", result)

        elif mode == "resume":

            human_decision = "approved"

            result = approval_agent.invoke(
                Command(resume=human_decision),
                config=config
            )

            print("Workflow resumed:", result)

        else:
            print("Invalid mode. Use 'pause' or 'resume'.")