"""Economic properties the model must respect over whole ranges, not only at the case-study point."""
import numpy as np
import pytest

from credit_dcf_model import (
    calculate_credit_metrics,
    calculate_valuation,
    find_covenant_breakeven_shocks,
    get_baseline_inputs,
    project_credit_deleveraging,
)


def _valuation(rf=None, g=None):
    i = get_baseline_inputs()
    if rf is not None:
        i["wacc"]["rf"] = rf
    if g is not None:
        i["wacc"]["terminal_growth"] = g
    return calculate_valuation(i["company"], i["wacc"])


def test_enterprise_value_falls_as_the_discount_rate_rises():
    evs = [_valuation(rf=rf)["enterprise_value"] for rf in np.linspace(0.035, 0.050, 7)]
    assert all(a > b for a, b in zip(evs, evs[1:]))


def test_enterprise_value_rises_with_terminal_growth_below_wacc():
    evs = [_valuation(g=g)["enterprise_value"] for g in np.linspace(0.015, 0.030, 7)]
    assert all(a < b for a, b in zip(evs, evs[1:]))


def test_valuation_bridge_identities():
    v = _valuation()
    assert v["enterprise_value"] == pytest.approx(v["pv_explicit_fcff"] + v["pv_terminal_value"], rel=1e-12)
    assert v["equity_value"] == pytest.approx(v["enterprise_value"] - v["net_debt"], rel=1e-12)
    assert v["projection"]["PV_FCFF"].sum() == pytest.approx(v["pv_explicit_fcff"], rel=1e-12)


def test_credit_metrics_worsen_monotonically_with_the_revenue_shock():
    shocks = np.linspace(0.10, -0.40, 26)
    m = [calculate_credit_metrics(revenue_shock=s) for s in shocks]
    for a, b in zip(m, m[1:]):
        assert b["ebitda"] < a["ebitda"]
        assert b["dscr"] < a["dscr"]
        assert b["net_leverage"] > a["net_leverage"]
        assert b["ebitda_margin"] < a["ebitda_margin"]       # fixed costs: margin compresses, not constant


def test_breach_status_matches_the_solved_breakevens():
    b = find_covenant_breakeven_shocks().set_index("Covenant")["Revenue_Shock"]
    lev, dscr = b["Maximum Net Leverage"], b["Minimum DSCR"]
    assert "Net Leverage" not in calculate_credit_metrics(revenue_shock=lev + 1e-4)["breaches"]
    assert "Net Leverage" in calculate_credit_metrics(revenue_shock=lev - 1e-4)["breaches"]
    assert "DSCR" not in calculate_credit_metrics(revenue_shock=dscr + 1e-4)["breaches"]
    assert "DSCR" in calculate_credit_metrics(revenue_shock=dscr - 1e-4)["breaches"]


def test_debt_never_rises_and_never_goes_negative_in_the_sweep():
    d = project_credit_deleveraging(years=10)
    for _, g in d.groupby("Scenario"):
        ending = list(g["Ending_Debt"])
        assert all(x >= 0 for x in ending)
        assert all(a >= b for a, b in zip([g["Beginning_Debt"].iloc[0]] + ending, ending))
