
import json
import pytest

from types import SimpleNamespace

import nodes


# ==========================================
# 1. SAMPLE BUSINESS STATE
# ==========================================

def sample_state():

    return {
        "objective": "Analyze my business",
        "price": 500.0,
        "quantity": 100,
        "cost": 30000.0,
        "target": 40000.0,
        "metrics": {
            "revenue": 50000,
            "profit": 20000,
            "profit_margin": 40.0,
            "sales_gap": 0,
            "target_achievement": 125.0
        },
        "recommendation": (
            "Monitor costs and maintain sales."
        ),
        "revision_count": 0,
        "evaluation_history": []
    }


# ==========================================
# 2. MOCK GEMINI CLIENT
# ==========================================

def mock_gemini(monkeypatch, response_text):

    fake_response = SimpleNamespace(
        text=response_text
    )

    fake_models = SimpleNamespace(
        generate_content=lambda **kwargs: (
            fake_response
        )
    )

    fake_client = SimpleNamespace(
        models=fake_models
    )

    monkeypatch.setattr(
        nodes,
        "get_client",
        lambda: fake_client
    )


# ==========================================
# 3. PLANNER TESTS
# ==========================================

def test_valid_plan(monkeypatch):

    plan = [
        "calculate_revenue",
        "calculate_profit"
    ]

    mock_gemini(
        monkeypatch,
        json.dumps(plan)
    )

    result = nodes.planner_node(
        sample_state()
    )

    assert result["plan"] == plan
    assert result["current_step"] == 0
    assert result["completed_tasks"] == []


@pytest.mark.parametrize(
    "invalid_plan",
    [
        [],
        ["unknown_task"],
        ["calculate_profit"],
        [
            "calculate_revenue",
            "calculate_revenue"
        ],
        ["generate_recommendations"],
        {"task": "calculate_revenue"},
        [123]
    ]
)
def test_invalid_plan(
    monkeypatch, invalid_plan
):

    mock_gemini(
        monkeypatch,
        json.dumps(invalid_plan)
    )

    with pytest.raises(ValueError):

        nodes.planner_node(
            sample_state()
        )


def test_invalid_json(monkeypatch):

    mock_gemini(
        monkeypatch,
        "This is not valid JSON"
    )

    with pytest.raises(ValueError):

        nodes.planner_node(
            sample_state()
        )


# ==========================================
# 4. EVALUATOR TESTS
# ==========================================

def test_quality_pass(monkeypatch):

    evaluation = {
        "accuracy": 9,
        "relevance": 9,
        "practicality": 8,
        "completeness": 8,
        "grounding": 9,
        "feedback": "Good business analysis."
    }

    mock_gemini(
        monkeypatch,
        json.dumps(evaluation)
    )

    result = nodes.evaluator_node(
        sample_state()
    )

    assert result["quality_score"] == 43
    assert result["quality_passed"] is True
    assert len(result["evaluation_history"]) == 1


def test_quality_failure(monkeypatch):

    evaluation = {
        "accuracy": 6,
        "relevance": 7,
        "practicality": 6,
        "completeness": 7,
        "grounding": 6,
        "feedback": "Improve factual accuracy."
    }

    mock_gemini(
        monkeypatch,
        json.dumps(evaluation)
    )

    result = nodes.evaluator_node(
        sample_state()
    )

    assert result["quality_score"] == 32
    assert result["quality_passed"] is False


def test_high_score_low_accuracy(monkeypatch):

    evaluation = {
        "accuracy": 7,
        "relevance": 10,
        "practicality": 10,
        "completeness": 10,
        "grounding": 10,
        "feedback": "Correct inaccurate claims."
    }

    mock_gemini(
        monkeypatch,
        json.dumps(evaluation)
    )

    result = nodes.evaluator_node(
        sample_state()
    )

    assert result["quality_score"] == 47
    assert result["quality_passed"] is False


@pytest.mark.parametrize(
    "invalid_score",
    [-1, 11, "nine", True, 8.5]
)
def test_invalid_evaluation_score(
    monkeypatch, invalid_score
):

    evaluation = {
        "accuracy": invalid_score,
        "relevance": 9,
        "practicality": 8,
        "completeness": 8,
        "grounding": 9,
        "feedback": "Test feedback."
    }

    mock_gemini(
        monkeypatch,
        json.dumps(evaluation)
    )

    with pytest.raises(ValueError):

        nodes.evaluator_node(
            sample_state()
        )


# ==========================================
# 5. REVISION TESTS
# ==========================================

def test_revision_node(monkeypatch):

    improved = (
        "Review operating expenses and "
        "monitor weekly profit margins."
    )

    mock_gemini(
        monkeypatch,
        improved
    )

    state = sample_state()

    state["evaluation"] = (
        "Provide more actionable recommendations."
    )

    state["evaluation_scores"] = {
        "accuracy": 8,
        "relevance": 7,
        "practicality": 6,
        "completeness": 7,
        "grounding": 8
    }

    result = nodes.revision_node(state)

    assert result["revision_count"] == 1
    assert result["recommendation"] == improved


# ==========================================
# 6. QUALITY ROUTER TESTS
# ==========================================

def test_router_quality_passed():

    state = {
        "quality_passed": True,
        "revision_count": 0
    }

    assert nodes.route_quality(state) == "finish"


def test_router_revision_required():

    state = {
        "quality_passed": False,
        "revision_count": 1
    }

    assert nodes.route_quality(state) == "revise"


def test_router_revision_limit():

    state = {
        "quality_passed": False,
        "revision_count": nodes.MAX_REVISIONS
    }

    assert (
        nodes.route_quality(state)
        == "limit_reached"
    )
