"""Bad inputs are refused (ValueError); they never become a covenant verdict or a share price."""
import math

import pytest

from credit_dcf_model import (
    calculate_credit_metrics,
    calculate_valuation,
    get_baseline_inputs,
)


@pytest.mark.parametrize("shock", [math.nan, math.inf, -math.inf, -1.0, -1.5, "0.1", None])
def test_revenue_shock_must_be_finite_and_above_minus_100_percent(shock):
    with pytest.raises(ValueError):
        calculate_credit_metrics(revenue_shock=shock)


@pytest.mark.parametrize("kwargs", [{"rate_shock": math.nan}, {"capex_flex": math.inf}, {"capex_flex": -0.1}])
def test_other_shocks_must_be_finite(kwargs):
    with pytest.raises(ValueError):
        calculate_credit_metrics(**kwargs)


def test_nan_in_company_inputs_is_refused():
    company = get_baseline_inputs()["company"]
    company["total_debt"] = math.nan
    with pytest.raises(ValueError):
        calculate_credit_metrics(company=company)
    with pytest.raises(ValueError):
        calculate_valuation(company=company)


def test_nan_terminal_growth_is_refused_with_a_clear_message():
    inputs = get_baseline_inputs()
    inputs["wacc"]["terminal_growth"] = math.nan
    with pytest.raises(ValueError, match="terminal_growth"):
        calculate_valuation(inputs["company"], inputs["wacc"])


def test_an_empty_dict_is_not_silently_replaced_by_the_case_study():
    with pytest.raises(ValueError):
        calculate_credit_metrics(company={})
    with pytest.raises(ValueError):
        calculate_valuation(company={})


def test_missing_key_names_the_key():
    company = get_baseline_inputs()["company"]
    del company["cash"]
    with pytest.raises(ValueError, match="cash"):
        calculate_valuation(company=company)


def test_wacc_refuses_an_empty_dict():
    from credit_dcf_model import calculate_wacc
    with pytest.raises(ValueError):
        calculate_wacc(company={})
