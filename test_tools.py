
import pytest

from tools import (
    calculate_revenue,
    calculate_profit,
    calculate_profit_margin,
    calculate_sales_gap,
    calculate_target_achievement,
    analyze_business_metrics
)


# ==========================================
# 1. REVENUE TESTS
# ==========================================

def test_calculate_revenue():

    assert calculate_revenue(500, 100) == 50000


def test_zero_quantity():

    assert calculate_revenue(500, 0) == 0


def test_zero_price():

    assert calculate_revenue(0, 100) == 0


# ==========================================
# 2. PROFIT TESTS
# ==========================================

def test_calculate_profit():

    assert calculate_profit(50000, 30000) == 20000


def test_business_loss():

    assert calculate_profit(50000, 65000) == -15000


def test_break_even():

    assert calculate_profit(50000, 50000) == 0


# ==========================================
# 3. PROFIT MARGIN TESTS
# ==========================================

def test_profit_margin():

    assert calculate_profit_margin(
        50000, 20000
    ) == 40.0


def test_negative_profit_margin():

    assert calculate_profit_margin(
        50000, -15000
    ) == -30.0


def test_zero_revenue_margin():

    assert calculate_profit_margin(
        0, -10000
    ) is None


# ==========================================
# 4. SALES GAP TESTS
# ==========================================

def test_sales_gap():

    assert calculate_sales_gap(
        20000, 50000
    ) == 30000


def test_target_exceeded():

    assert calculate_sales_gap(
        50000, 40000
    ) == 0


def test_target_exactly_achieved():

    assert calculate_sales_gap(
        50000, 50000
    ) == 0


# ==========================================
# 5. TARGET ACHIEVEMENT TESTS
# ==========================================

def test_target_achievement():

    assert calculate_target_achievement(
        50000, 40000
    ) == 125.0


def test_partial_target_achievement():

    assert calculate_target_achievement(
        20000, 50000
    ) == 40.0


def test_zero_target():

    assert calculate_target_achievement(
        50000, 0
    ) is None


# ==========================================
# 6. COMPLETE BUSINESS ANALYSIS
# ==========================================

def test_complete_business_analysis():

    result = analyze_business_metrics(
        price=500,
        quantity=100,
        cost=30000,
        target=40000
    )

    assert result["revenue"] == 50000
    assert result["profit"] == 20000
    assert result["profit_margin"] == 40.0
    assert result["sales_gap"] == 0
    assert result["target_achievement"] == 125.0


def test_zero_sales_business():

    result = analyze_business_metrics(
        price=500,
        quantity=0,
        cost=10000,
        target=40000
    )

    assert result["revenue"] == 0
    assert result["profit"] == -10000
    assert result["profit_margin"] is None
    assert result["sales_gap"] == 40000
    assert result["target_achievement"] == 0


# ==========================================
# 7. INVALID INPUT TESTS
# ==========================================

@pytest.mark.parametrize(
    "price, quantity, cost, target",
    [
        (-500, 100, 30000, 40000),
        (500, -100, 30000, 40000),
        (500, 100, -30000, 40000),
        (500, 100, 30000, -40000)
    ]
)
def test_negative_inputs(
    price, quantity, cost, target
):

    with pytest.raises(ValueError):

        analyze_business_metrics(
            price,
            quantity,
            cost,
            target
        )


def test_fractional_quantity():

    with pytest.raises(ValueError):

        analyze_business_metrics(
            500, 10.5, 30000, 40000
        )


@pytest.mark.parametrize(
    "invalid_price",
    [
        float("nan"),
        float("inf"),
        float("-inf")
    ]
)
def test_non_finite_inputs(invalid_price):

    with pytest.raises(ValueError):

        analyze_business_metrics(
            invalid_price,
            100,
            30000,
            40000
        )
