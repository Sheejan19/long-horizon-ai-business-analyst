
import math


# TOOL 1: Revenue calculator
def calculate_revenue(price: float, quantity: int) -> float:
    """Calculate total sales revenue."""

    return price * quantity


# TOOL 2: Profit calculator
def calculate_profit(revenue: float, cost: float) -> float:
    """Calculate profit after deducting total costs."""

    return revenue - cost


# TOOL 3: Profit margin calculator
def calculate_profit_margin(
    revenue: float,
    profit: float
) -> float | None:
    """Calculate profit margin as a percentage."""

    if revenue == 0:
        return None

    return round((profit / revenue) * 100, 2)


# TOOL 4: Sales gap calculator
def calculate_sales_gap(
    revenue: float,
    target: float
) -> float:
    """Calculate additional revenue needed to reach target."""

    return max(0, target - revenue)


# TOOL 5: Target achievement calculator
def calculate_target_achievement(
    revenue: float,
    target: float
) -> float | None:
    """Calculate percentage of sales target achieved."""

    if target == 0:
        return None

    return round((revenue / target) * 100, 2)


# TOOL 6: Combined business analysis
def analyze_business_metrics(
    price: float,
    quantity: int,
    cost: float,
    target: float
) -> dict:
    """Calculate and return all business metrics."""

    # Validate input data
    values = [price, quantity, cost, target]

    if not all(math.isfinite(value) for value in values):
        raise ValueError("Inputs must be finite numbers.")

    if any(value < 0 for value in values):
        raise ValueError("Business inputs cannot be negative.")

    if not isinstance(quantity, int):
        raise ValueError("Quantity must be a whole number.")

    revenue = calculate_revenue(price, quantity)

    profit = calculate_profit(revenue, cost)

    margin = calculate_profit_margin(revenue, profit)

    gap = calculate_sales_gap(revenue, target)

    achievement = calculate_target_achievement(
        revenue, target
    )

    return {
        "revenue": revenue,
        "profit": profit,
        "profit_margin": margin,
        "sales_gap": gap,
        "target_achievement": achievement
    }


# Test tools independently
if __name__ == "__main__":

    print("--- BUSINESS TOOLS TEST ---")

    try:

        price = float(input("Enter product price: "))
        quantity = int(input("Enter quantity sold: "))
        cost = float(input("Enter total cost: "))
        target = float(input("Enter sales target: "))

        result = analyze_business_metrics(
            price,
            quantity,
            cost,
            target
        )

        print("\n--- BUSINESS METRICS ---")

        for key, value in result.items():
            print(f"{key}: {value}")

    except ValueError as error:

        print("[VALIDATION ERROR]", error)
