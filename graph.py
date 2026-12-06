
from langgraph.graph import StateGraph, START, END
from langgraph.types import interrupt

from state import AgentState

from nodes import (
    planner_node,
    executor_node,
    evaluator_node,
    revision_node,
    final_report_node,
    route_execution,
    route_quality
)


# ==========================================
# 1. EXECUTION ROUTER
# ==========================================

def route_after_execution(state: AgentState):

    if route_execution(state) == "continue":

        return "continue"

    if state.get("recommendation"):

        return "evaluate"

    return "report"


# ==========================================
# 2. HUMAN APPROVAL NODE
# ==========================================

def human_approval_node(state: AgentState):

    # Pause workflow and wait for human input
    decision = interrupt({
        "message": "Human review required",
        "report": state["final_report"],
        "quality_passed": state.get(
            "quality_passed", False
        ),
        "revision_count": state.get(
            "revision_count", 0
        )
    })

    # Validate resumed decision
    if decision not in ("approve", "reject"):

        raise ValueError(
            "Decision must be approve or reject."
        )

    approved = decision == "approve"

    print("\n[HUMAN] Decision:", decision)

    return {
        "approved": approved
    }


# ==========================================
# 3. HUMAN APPROVAL ROUTER
# ==========================================

def route_approval(state: AgentState):

    if state["approved"]:

        return "approved"

    return "rejected"


# ==========================================
# 4. APPROVED REPORT NODE
# ==========================================

def approved_report_node(state: AgentState):

    print("[AGENT] Report approved by human")

    report = state["final_report"]

    report += (
        "\n\nHUMAN REVIEW:"
        "\nStatus: Approved by human."
    )

    return {
        "final_report": report
    }


# ==========================================
# 5. REJECTED REPORT NODE
# ==========================================

def rejected_report_node(state: AgentState):

    print("[AGENT] Report rejected by human")

    report = state["final_report"]

    report += (
        "\n\nHUMAN REVIEW:"
        "\nStatus: Rejected by human."
        "\nWARNING: Do not use this report "
        "as an approved business recommendation."
    )

    return {
        "final_report": report
    }


# ==========================================
# 6. BUILD LANGGRAPH WORKFLOW
# ==========================================

def build_graph(checkpointer):

    print("[GRAPH] Building agent workflow")

    workflow = StateGraph(AgentState)

    # Register existing nodes
    workflow.add_node(
        "planner",
        planner_node
    )

    workflow.add_node(
        "executor",
        executor_node
    )

    workflow.add_node(
        "evaluator",
        evaluator_node
    )

    workflow.add_node(
        "revision",
        revision_node
    )

    workflow.add_node(
        "report",
        final_report_node
    )

    # Register human approval nodes
    workflow.add_node(
        "human_approval",
        human_approval_node
    )

    workflow.add_node(
        "approved_report",
        approved_report_node
    )

    workflow.add_node(
        "rejected_report",
        rejected_report_node
    )

    # Start workflow
    workflow.add_edge(
        START,
        "planner"
    )

    workflow.add_edge(
        "planner",
        "executor"
    )

    # Execute planned tasks
    workflow.add_conditional_edges(
        "executor",
        route_after_execution,
        {
            "continue": "executor",
            "evaluate": "evaluator",
            "report": "report"
        }
    )

    # Evaluate recommendation quality
    workflow.add_conditional_edges(
        "evaluator",
        route_quality,
        {
            "finish": "report",
            "revise": "revision",
            "limit_reached": "report"
        }
    )

    # Re-evaluate revised recommendations
    workflow.add_edge(
        "revision",
        "evaluator"
    )

    # Send draft report for human approval
    workflow.add_edge(
        "report",
        "human_approval"
    )

    # Route based on human decision
    workflow.add_conditional_edges(
        "human_approval",
        route_approval,
        {
            "approved": "approved_report",
            "rejected": "rejected_report"
        }
    )

    # End workflow
    workflow.add_edge(
        "approved_report",
        END
    )

    workflow.add_edge(
        "rejected_report",
        END
    )

    # Compile with persistent memory
    app = workflow.compile(
        checkpointer=checkpointer
    )

    print("[GRAPH] Workflow compiled successfully")

    return app


# ==========================================
# 7. TEST GRAPH INDEPENDENTLY
# ==========================================

if __name__ == "__main__":

    from langgraph.checkpoint.memory import (
        InMemorySaver
    )

    checkpointer = InMemorySaver()

    app = build_graph(checkpointer)

    print("\n--- AGENT GRAPH ---")

    print(
        app.get_graph().draw_mermaid()
    )
