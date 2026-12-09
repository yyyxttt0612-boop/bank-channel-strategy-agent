import pandas as pd
import pytest

from src.analytics import (
    OPPORTUNITY_WEIGHTS,
    create_labels,
    grouped_performance,
    kpi_summary,
    opportunity_table,
    organization_performance,
    scenario_projection,
)
from src.data_io import validate_and_clean
from src.demo_data import make_demo_data


def clean_demo():
    clean, errors = validate_and_clean(make_demo_data(months=24))
    assert not errors
    return clean


def test_demo_data_and_validation():
    raw_demo = make_demo_data(months=24)
    assert "month" in raw_demo.columns
    assert raw_demo.month.nunique() == 24
    clean, errors = validate_and_clean(raw_demo)
    assert not errors
    assert len(clean) > 0
    assert clean.month.nunique() == 24


def test_kpi_summary_handles_product_column_name():
    clean = clean_demo()
    summary = kpi_summary(clean)
    assert summary["products"] == clean["product"].nunique()
    assert summary["products"] == 6
    product_performance = grouped_performance(clean, "product")
    assert len(product_performance) == clean["product"].nunique()


def test_organization_hierarchy_keeps_branch_parent_context():
    clean = clean_demo()
    hierarchy = organization_performance(clean)
    expected_paths = clean[["bank", "province", "branch"]].drop_duplicates().shape[0]
    assert len(hierarchy) == expected_paths
    assert kpi_summary(clean)["branches"] == expected_paths
    assert hierarchy["sales_amount"].sum() == pytest.approx(clean["sales_amount"].sum())
    assert clean["branch"].nunique() < expected_paths


def test_profile_has_categorized_tags_and_peer_scores():
    profiles = create_labels(clean_demo(), "province")
    expected = {
        "scale_tags", "growth_tags", "flow_quality_tags", "risk_tags",
        "coverage_tags", "portfolio_tags", "scale_score", "growth_score",
        "flow_quality_score", "coverage_score", "stability_score",
        "diversification_score", "investment_return_available",
    }
    assert expected.issubset(profiles.columns)
    for col in ["scale_score", "growth_score", "flow_quality_score", "coverage_score",
                "stability_score", "diversification_score"]:
        assert profiles[col].between(0, 100).all()
    assert profiles.investment_return_available.str.contains("未提供").all()


def test_opportunity_score_weights_are_transparent_and_sum_to_one():
    clean = clean_demo()
    opp = opportunity_table(clean, "province")
    assert opp.opportunity_score.between(0, 100).all()
    assert opp.hard_gate_status.str.contains("待人工核验").all()
    assert sum(OPPORTUNITY_WEIGHTS.values()) == pytest.approx(1.0)
    recomputed = (
        opp.scale_gap_score * OPPORTUNITY_WEIGHTS["scale_gap_score"]
        + opp.momentum_score * OPPORTUNITY_WEIGHTS["momentum_score"]
        + opp.flow_quality_score * OPPORTUNITY_WEIGHTS["flow_quality_score"]
        + opp.coverage_gap_score * OPPORTUNITY_WEIGHTS["coverage_gap_score"]
    )
    assert opp.opportunity_score.tolist() == pytest.approx(recomputed.round(1).tolist())
    assert opp.peer_count.eq(len(opp)).all()


def test_scenario_projection_rows():
    scenarios = scenario_projection(clean_demo(), years=3)
    assert len(scenarios) == 9
    assert set(scenarios.scenario) == {"谨慎", "基准", "乐观"}


def test_scenario_projection_applies_external_adjustments():
    clean = clean_demo()
    assumptions = {"验证": (0.10, 0.05)}
    impacts = {"验证": (0.02, -0.01)}
    result = scenario_projection(clean, years=2, assumptions=assumptions, external_adjustments=impacts)
    first = result[result.year == 1].iloc[0]
    base = clean.sort_values("month").groupby("month")[["net_flow", "sales_amount"]].sum().tail(12)
    assert first.effective_net_growth == pytest.approx(0.12)
    assert first.effective_sales_growth == pytest.approx(0.04)
    assert first.projected_net_flow == pytest.approx(base.net_flow.sum() * 1.12)
    assert first.projected_sales == pytest.approx(base.sales_amount.sum() * 1.04)


def test_invalid_dimension_rejected():
    with pytest.raises(ValueError):
        grouped_performance(clean_demo(), "customer_secret")


def test_chinese_column_mapping_and_derived_net_flow():
    raw = pd.DataFrame({
        "日期": ["2026-01-01"], "银行": ["演示银行"], "分行": ["江苏分行"],
        "省份": ["江苏"], "产品": ["演示基金"], "产品类型": ["固收"],
        "销售额": [100], "赎回金额": [30], "期末保有": [500],
    })
    clean, errors = validate_and_clean(raw)
    assert not errors
    assert clean.iloc[0].net_flow == 70
