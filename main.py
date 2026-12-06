
import math
import json

from pathlib import Path
from uuid import uuid4

from google.genai import errors

from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.types import Command

from graph import build_graph
from state import AgentState

from config import (
    MAX_PLAN_STEPS,
    MAX_REVISIONS
)


# ==========================================
# 1. DATABASE CONFIGURATION
# ==========================================

DATABASE_PATH = (
    Path(__file__).resolve().parent
    / "agent_memory.db"
)

RECURSION_LIMIT = (
    MAX_PLAN_STEPS
    + (MAX_REVISIONS * 2)
    + 15
)


# ==========================================
# 2. CREATE THREAD CONFIGURATION
# ==========================================

def create_thread_config(thread_id):

    return {
        "configurable": {
            "thread_id": thread_id
        },
        "recursion_limit": RECURSION_LIMIT
    }


# ==========================================
# 3. COLLECT USER INPUT
# ==========================================

def collect_user_input():

    print("\n--- NEW BUSINESS ANALYSIS ---")

    objective = input(
        "Enter your business objective: "
    ).strip()

    if not objective:

        raise ValueError(
            "Objective cannot be empty."
        )

    price = float(
        input("Enter product price: ")
    )

    quantity = int(
        input("Enter quantity sold: ")
    )

    cost = float(
        input("Enter total cost: ")
    )

    target = float(
        input("Enter sales target: ")
    )

    values = [
        price,
        quantity,
        cost,
        target
    ]

    if not all(math.isfinite(v) for v in values):

        raise ValueError(
            "Inputs must be finite numbers."
        )

    if any(v < 0 for v in values):

        raise ValueError(
            "Inputs cannot be negative."
        )

    initial_state: AgentState = {
        "objective": objective,
        "price": price,
        "quantity": quantity,
        "cost": cost,
        "target": target,
        "plan": [],
        "current_step": 0,
        "completed_tasks": [],
        "metrics": {},
        "recommendation": "",
        "evaluation_history": [],
        "revision_count": 0,
        "quality_passed": False
    }

    return initial_state


# ==========================================
# 4. DISPLAY FINAL REPORT
# ==========================================

def display_summary(result):

    print("\n--- EXECUTION SUMMARY ---")

    print(
        "Planned tasks:",
        len(result.get("plan", []))
    )

    print(
        "Completed tasks:",
        len(result.get("completed_tasks", []))
    )

    print(
        "Revisions:",
        result.get("revision_count", 0)
    )

    print(
        "\n" + result.get(
            "final_report",
            "No report available."
        )
    )

    history = result.get(
        "evaluation_history",
        []
    )

    if history:

        print("\n--- EVALUATION HISTORY ---")

        for item in history:

            print(
                f"Revision {item['revision']}: "
                f"{item['total_score']}/50"
            )

    if result.get("approved") is True:

        print("\n[STATUS] APPROVED")

    elif result.get("approved") is False:

        print("\n[STATUS] REJECTED")

    else:

        print("\n[STATUS] NOT REVIEWED")


# ==========================================
# 5. CHECK FOR HUMAN INTERRUPT
# ==========================================

def is_waiting_for_approval(snapshot):

    if "human_approval" not in snapshot.next:

        return False

    return any(
        bool(task.interrupts)
        for task in snapshot.tasks
    )


# ==========================================
# 6. HANDLE HUMAN APPROVAL
# ==========================================

def handle_human_approval(app, config):

    snapshot = app.get_state(config)

    if not snapshot.values:

        print("\n[MEMORY] Thread not found")

        return

    if not is_waiting_for_approval(snapshot):

        if not snapshot.next:

            print("\n[AGENT] Workflow already completed")

            display_summary(snapshot.values)

        else:

            print(
                "\n[AGENT] Workflow is incomplete "
                "but is not waiting for approval."
            )

            print("Pending nodes:", snapshot.next)

        return

    print("\n--- HUMAN APPROVAL REQUIRED ---")

    print(
        snapshot.values.get(
            "final_report",
            "No draft report available."
        )
    )

    if (
        snapshot.values.get("recommendation")
        and not snapshot.values.get("quality_passed")
    ):

        print(
            "\nWARNING: The AI quality check failed."
            "\nReview the report carefully."
        )

    print("\n1. Approve report")
    print("2. Reject report")
    print("3. Decide later")

    while True:

        choice = input(
            "\nEnter your decision: "
        ).strip()

        if choice == "1":

            decision = "approve"
            break

        elif choice == "2":

            decision = "reject"
            break

        elif choice == "3":

            print(
                "\n[MEMORY] Workflow saved successfully"
            )

            print(
                "Thread ID:",
                config["configurable"]["thread_id"]
            )

            print(
                "Resume this workflow later "
                "using the same Thread ID."
            )

            return

        else:

            print("Invalid choice. Enter 1, 2 or 3.")

    # Resume the interrupted workflow
    result = app.invoke(
        Command(resume=decision),
        config=config
    )

    display_summary(result)


# ==========================================
# 7. START NEW WORKFLOW
# ==========================================

def start_new_workflow(app):

    initial_state = collect_user_input()

    # Generate a unique thread ID
    thread_id = str(uuid4())

    config = create_thread_config(thread_id)

    print("\n--- WORKFLOW INFORMATION ---")

    print("Thread ID:", thread_id)

    print(
        "Save this Thread ID "
        "to resume your workflow later."
    )

    print("\n[AGENT] Starting workflow")

    # Execute until completion or interrupt
    app.invoke(
        initial_state,
        config=config
    )

    # Check for human approval
    handle_human_approval(app, config)


# ==========================================
# 8. RESUME SAVED WORKFLOW
# ==========================================

def resume_workflow(app):

    thread_id = input(
        "\nEnter saved Thread ID: "
    ).strip()

    if not thread_id:

        raise ValueError(
            "Thread ID cannot be empty."
        )

    config = create_thread_config(thread_id)

    print("\n[MEMORY] Loading saved workflow")

    handle_human_approval(app, config)


# ==========================================
# 9. INSPECT SAVED AGENT STATE
# ==========================================

def inspect_workflow(app):

    thread_id = input(
        "\nEnter Thread ID to inspect: "
    ).strip()

    if not thread_id:

        raise ValueError(
            "Thread ID cannot be empty."
        )

    config = create_thread_config(thread_id)

    snapshot = app.get_state(config)

    if not snapshot.values:

        print("\n[MEMORY] Thread not found")

        return

    print("\n--- SAVED AGENT STATE ---")

    print(
        json.dumps(
            snapshot.values,
            indent=4,
            default=str,
            ensure_ascii=False
        )
    )

    print("\n--- WORKFLOW STATUS ---")

    print("Thread ID:", thread_id)

    print(
        "Pending nodes:",
        snapshot.next
    )

    if is_waiting_for_approval(snapshot):

        print("Status: Waiting for human approval")

    elif snapshot.next:

        print("Status: Incomplete workflow")

    elif snapshot.values.get("approved") is True:

        print("Status: Completed and approved")

    elif snapshot.values.get("approved") is False:

        print("Status: Completed and rejected")

    else:

        print("Status: Finished without approval")


# ==========================================
# 10. MAIN APPLICATION
# ==========================================

def main():

    print("\n--- LONG-HORIZON AI AGENT ---")

    print("Memory database:", DATABASE_PATH)

    # Open persistent SQLite checkpoint storage
    with SqliteSaver.from_conn_string(
        str(DATABASE_PATH)
    ) as checkpointer:

        app = build_graph(checkpointer)

        while True:

            print("\n==============================")
            print("AI BUSINESS ANALYST AGENT")
            print("==============================")
            print("1. Start new business analysis")
            print("2. Resume saved workflow")
            print("3. Inspect saved agent state")
            print("4. Exit")

            choice = input(
                "\nEnter your choice: "
            ).strip()

            try:

                if choice == "1":

                    start_new_workflow(app)

                elif choice == "2":

                    resume_workflow(app)

                elif choice == "3":

                    inspect_workflow(app)

                elif choice == "4":

                    print(
                        "\n[AGENT] Goodbye!"
                    )

                    print(
                        "[MEMORY] Database connection closing"
                    )

                    break

                else:

                    print("Invalid choice.")

            except errors.APIError as error:

                print("\n[API ERROR]")
                print(error)

            except ValueError as error:

                print("\n[VALIDATION ERROR]")
                print(error)

            except KeyboardInterrupt:

                print(
                    "\n[AGENT] Operation cancelled"
                )

            except Exception as error:

                print("\n[WORKFLOW ERROR]")
                print(type(error).__name__)
                print(error)


# ==========================================
# 11. START APPLICATION
# ==========================================

if __name__ == "__main__":

    try:

        main()

    except KeyboardInterrupt:

        print("\n[AGENT] Application closed")

    except Exception as error:

        print("\n[APPLICATION ERROR]")
        print(type(error).__name__)
        print(error)
