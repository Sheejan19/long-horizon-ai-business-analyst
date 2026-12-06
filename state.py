
from typing import TypedDict


class AgentState(TypedDict, total=False):

    # User objective
    objective: str

    # Business input data
    price: float
    quantity: int
    cost: float
    target: float

    # Planning
    plan: list[str]
    current_step: int
    completed_tasks: list[str]

    # Execution results
    metrics: dict

    # AI recommendations
    recommendation: str

    # Evaluation
    evaluation: str
    evaluation_scores: dict
    quality_score: int
    quality_passed: bool
    evaluation_history: list[dict]

    # Revision tracking
    revision_count: int

    # Human approval
    approved: bool

    # Final report
    final_report: str

    # Error tracking
    error: str
