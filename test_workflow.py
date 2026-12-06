
import json
import pytest

from types import SimpleNamespace
from uuid import uuid4

from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.types import Command

import nodes

from graph import build_graph
from main import is_waiting_for_approval


# ==========================================
# 1. SAMPLE WORKFLOW INPUT
# ==========================================

def initial_state():

    return {
        "objective": (
            "Analyze my business and "
            "provide recommendations"
        ),
        "price": 500.0,
        "quantity": 100,
        "cost": 30000.0,
        "target": 40000.0,
        "plan": [],
        "current_step": 0,
        "completed_tasks": [],
        "metrics": {},
        "recommendation": "",
        "evaluation_history": [],
        "revision_count": 0,
        "quality_passed": False
    }


def thread_config():

    return {
        "configurable": {
            "thread_id": str(uuid4())
        },
        "recursion_limit": 50
    }


# ==========================================
# 2. SAMPLE AI RESPONSES
# ==========================================

FULL_PLAN = [
    "calculate_revenue",
    "calculate_profit",
    "calculate_profit_margin",
    "calculate_sales_gap",
    "calculate_target_achievement",
    "generate_recommendations"
]

CALCULATION_PLAN = [
    "calculate_revenue",
    "calculate_sales_gap"
]

GOOD_EVALUATION = {
    "accuracy": 9,
    "relevance": 9,
    "practicality": 8,
    "completeness": 8,
    "grounding": 9,
    "feedback": "Good analysis."
}

BAD_EVALUATION = {
    "accuracy": 5,
    "relevance": 6,
    "practicality": 5,
    "completeness": 6,
    "grounding": 5,
    "feedback": "Improve accuracy and grounding."
}


# ==========================================
# 3. MOCK SEQUENTIAL GEMINI RESPONSES
# ==========================================

def mock_responses(monkeypatch, responses):

    queue = list(responses)

    calls = []

    def generate_content(**kwargs):

        calls.append(kwargs)

        if not queue:

            raise AssertionError(
                "Unexpected extra Gemini call."
            )

        return SimpleNamespace(
            text=queue.pop(0)
        )

    fake_client = SimpleNamespace(
        models=SimpleNamespace(
            generate_content=generate_content
        )
    )

    monkeypatch.setattr(
        nodes,
        "get_client",
        lambda: fake_client
    )

    return calls, queue


# ==========================================
# 4. TEMPORARY DATABASE FIXTURE
# ==========================================

@pytest.fixture
def agent(tmp_path):

    database_path = (
        tmp_path / "test_memory.db"
    )

    with SqliteSaver.from_conn_string(
        str(database_path)
    ) as checkpointer:

        yield build_graph(checkpointer)


# ==========================================
# 5. COMPLETE WORKFLOW AND APPROVAL
# ==========================================

def test_complete_workflow(
    agent, monkeypatch
):

    calls, queue = mock_responses(
        monkeypatch,
        [
            json.dumps(FULL_PLAN),
            "Monitor expenses and sales performance.",
            json.dumps(GOOD_EVALUATION)
        ]
    )

    config = thread_config()

    agent.invoke(
        initial_state(),
        config=config
    )

    snapshot = agent.get_state(config)

    assert is_waiting_for_approval(snapshot)

    assert snapshot.values["metrics"][
        "revenue"
    ] == 50000

    assert snapshot.values["metrics"][
        "profit"
    ] == 20000

    assert snapshot.values[
        "quality_score"
    ] == 43

    assert len(
        snapshot.values["completed_tasks"]
    ) == 6

    result = agent.invoke(
        Command(resume="approve"),
        config=config
    )

    assert result["approved"] is True

    assert (
        "Approved by human"
        in result["final_report"]
    )

    assert not agent.get_state(config).next

    assert len(calls) == 3
    assert not queue


# ==========================================
# 6. HUMAN REJECTION
# ==========================================

def test_human_rejection(
    agent, monkeypatch
):

    calls, queue = mock_responses(
        monkeypatch,
        [
            json.dumps(FULL_PLAN),
            "Review business expenses.",
            json.dumps(GOOD_EVALUATION)
        ]
    )

    config = thread_config()

    agent.invoke(
        initial_state(),
        config=config
    )

    result = agent.invoke(
        Command(resume="reject"),
        config=config
    )

    assert result["approved"] is False

    assert (
        "Rejected by human"
        in result["final_report"]
    )

    assert not agent.get_state(config).next

    assert len(calls) == 3
    assert not queue


# ==========================================
# 7. CALCULATION-ONLY WORKFLOW
# ==========================================

def test_calculation_only(
    agent, monkeypatch
):

    calls, queue = mock_responses(
        monkeypatch,
        [
            json.dumps(CALCULATION_PLAN)
        ]
    )

    state = initial_state()

    state["objective"] = (
        "Calculate revenue and sales gap"
    )

    config = thread_config()

    agent.invoke(
        state,
        config=config
    )

    snapshot = agent.get_state(config)

    assert is_waiting_for_approval(snapshot)

    assert snapshot.values[
        "recommendation"
    ] == ""

    assert snapshot.values[
        "evaluation_history"
    ] == []

    assert snapshot.values["metrics"][
        "revenue"
    ] == 50000

    result = agent.invoke(
        Command(resume="approve"),
        config=config
    )

    assert result["approved"] is True

    # Only the planner should call Gemini
    assert len(calls) == 1
    assert not queue


# ==========================================
# 8. REVISION AND RE-EVALUATION
# ==========================================

def test_revision_workflow(
    agent, monkeypatch
):

    calls, queue = mock_responses(
        monkeypatch,
        [
            json.dumps(FULL_PLAN),
            "Initial recommendation.",
            json.dumps(BAD_EVALUATION),
            "Improved recommendation.",
            json.dumps(GOOD_EVALUATION)
        ]
    )

    config = thread_config()

    agent.invoke(
        initial_state(),
        config=config
    )

    snapshot = agent.get_state(config)

    assert is_waiting_for_approval(snapshot)

    assert snapshot.values[
        "revision_count"
    ] == 1

    assert snapshot.values[
        "quality_passed"
    ] is True

    assert snapshot.values[
        "recommendation"
    ] == "Improved recommendation."

    assert len(
        snapshot.values["evaluation_history"]
    ) == 2

    assert len(calls) == 5
    assert not queue


# ==========================================
# 9. MAXIMUM REVISION LIMIT
# ==========================================

def test_maximum_revision_limit(
    agent, monkeypatch
):

    responses = [
        json.dumps(FULL_PLAN),
        "Initial recommendation.",
        json.dumps(BAD_EVALUATION)
    ]

    for index in range(nodes.MAX_REVISIONS):

        responses.extend([
            f"Revision {index + 1}",
            json.dumps(BAD_EVALUATION)
        ])

    calls, queue = mock_responses(
        monkeypatch,
        responses
    )

    config = thread_config()

    agent.invoke(
        initial_state(),
        config=config
    )

    snapshot = agent.get_state(config)

    assert is_waiting_for_approval(snapshot)

    assert snapshot.values[
        "revision_count"
    ] == nodes.MAX_REVISIONS

    assert snapshot.values[
        "quality_passed"
    ] is False

    assert (
        "Revision limit reached"
        in snapshot.values["final_report"]
    )

    assert (
        "Human review required"
        in snapshot.values["final_report"]
    )

    assert len(calls) == (
        3 + 2 * nodes.MAX_REVISIONS
    )

    assert not queue


# ==========================================
# 10. PERSISTENT MEMORY TEST
# ==========================================

def test_persistent_memory(
    tmp_path, monkeypatch
):

    calls, queue = mock_responses(
        monkeypatch,
        [
            json.dumps(FULL_PLAN),
            "Review operating costs.",
            json.dumps(GOOD_EVALUATION)
        ]
    )

    database_path = (
        tmp_path / "persistent_test.db"
    )

    config = thread_config()

    # First application session
    with SqliteSaver.from_conn_string(
        str(database_path)
    ) as checkpointer:

        app = build_graph(checkpointer)

        app.invoke(
            initial_state(),
            config=config
        )

        snapshot = app.get_state(config)

        assert is_waiting_for_approval(
            snapshot
        )

    # Database connection is now closed

    # Second application session
    with SqliteSaver.from_conn_string(
        str(database_path)
    ) as checkpointer:

        app = build_graph(checkpointer)

        snapshot = app.get_state(config)

        assert is_waiting_for_approval(
            snapshot
        )

        assert snapshot.values["metrics"][
            "profit"
        ] == 20000

        result = app.invoke(
            Command(resume="approve"),
            config=config
        )

        assert result["approved"] is True

        assert not app.get_state(config).next

    # Resuming approval must not call Gemini
    assert len(calls) == 3
    assert not queue


# ==========================================
# 11. THREAD ISOLATION TEST
# ==========================================

def test_thread_isolation(
    agent, monkeypatch
):

    calls, queue = mock_responses(
        monkeypatch,
        [
            json.dumps(CALCULATION_PLAN),
            json.dumps(CALCULATION_PLAN)
        ]
    )

    config_a = thread_config()
    config_b = thread_config()

    state_a = initial_state()
    state_a["quantity"] = 100
    state_a["objective"] = (
        "Calculate revenue and sales gap"
    )

    state_b = initial_state()
    state_b["quantity"] = 200
    state_b["objective"] = (
        "Calculate revenue and sales gap"
    )

    agent.invoke(
        state_a,
        config=config_a
    )

    agent.invoke(
        state_b,
        config=config_b
    )

    result_a = agent.get_state(
        config_a
    ).values

    result_b = agent.get_state(
        config_b
    ).values

    assert result_a["metrics"][
        "revenue"
    ] == 50000

    assert result_b["metrics"][
        "revenue"
    ] == 100000

    agent.invoke(
        Command(resume="approve"),
        config=config_a
    )

    assert is_waiting_for_approval(
        agent.get_state(config_b)
    )

    assert len(calls) == 2
    assert not queue
