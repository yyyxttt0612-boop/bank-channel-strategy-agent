import pandas as pd
import pytest

from src.analytics import (
    OPPORTUNITY_WEIGHTS,
    compare_periods,
    create_labels,
    customer_segment_performance,
    grouped_performance,
    kpi_summary,
    latest_month_comparison,
    management_metrics,
    management_watchlist,
    opportunity_levers,
    product_channel_fit,
    opportunity_table,
    organization_performance,
    scenario_projection,
    scenario_reference,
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


def test_period_comparison_contains_mom_and_yoy_comparison_columns():
    clean = clean_demo()
    result = compare_periods(clean, clean.month.min(), clean.month.max())
    assert set(["指标", "本期", "上期", "环比/较上期变化率", "去年同期", "同比变化率"]).issubset(result.columns)
    assert set(result["指标"]) == {"销售额", "赎回额", "净流入", "期末保有"}
    latest = latest_month_comparison(clean)
    assert len(latest) == 4


def test_profile_has_categorized_tags_and_explicit_product_mix_label():
    profiles = create_labels(clean_demo(), "province")
    expected = {
        "scale_tags", "growth_tags", "flow_quality_tags", "risk_tags",
        "coverage_tags", "portfolio_tags", "scale_score", "growth_score",
        "flow_quality_score", "coverage_score", "stability_score",
        "diversification_score", "investment_return_available",
    }
    assert expected.issubset(profiles.columns)
    assert not profiles.portfolio_tags.str.contains("结构特征一般").any()
    for col in ["scale_score", "growth_score", "flow_quality_score", "coverage_score",
                "stability_score", "diversification_score"]:
        assert profiles[col].between(0, 100).all()
    assert profiles.investment_return_available.str.contains("未提供").all()


def test_customer_dimensions_are_optional_and_aggregated():
    raw = pd.DataFrame({
        "日期": ["2026-01-01", "2026-01-01", "2026-02-01", "2026-02-01"],
        "银行": ["演示银行"] * 4,
        "分行": ["江苏分行"] * 4,
        "省份": ["江苏"] * 4,
        "产品": ["固收基金", "权益基金"] * 2,
        "产品类型": ["固收", "权益"] * 2,
        "销售额": [100, 50, 120, 60],
        "赎回金额": [20, 10, 20, 15],
        "期末保有": [500, 200, 550, 220],
        "客群分层": ["高净值", "大众客群"] * 2,
        "客户数": [30, 80, 35, 90],
        "活跃客户数": [22, 60, 26, 66],
        "客群保有": [300, 150, 340, 170],
        "年龄段": ["50岁以上", "30-50岁"] * 2,
    })
    clean, errors = validate_and_clean(raw)
    assert not errors
    assert clean.customer_segment.nunique() == 2
    result = customer_segment_performance(clean, "customer_segment")
    assert set(result.customer_segment) == {"高净值", "大众客群"}
    affluent = result[result.customer_segment == "高净值"].iloc[0]
    # Latest per bank / branch / segment snapshot, not summing across products or months.
    assert affluent.customer_count == 35
    assert affluent.active_customer_count == 26
    assert affluent.customer_asset_aum == 340



def test_product_channel_fit_signals_are_explicit_and_conservative():
    clean = clean_demo()
    result = product_channel_fit(clean)
    assert not result.empty
    expected = {
        "bank", "product_type", "sales_amount", "sales_share_in_bank",
        "net_flow_rate", "redemption_rate", "latest_aum",
        "active_branch_count", "active_months", "operating_signal",
        "suggested_action", "interpretation_boundary",
    }
    assert expected.issubset(result.columns)
    assert result.sales_amount.sum() == pytest.approx(clean.sales_amount.sum())
    assert result.sales_share_in_bank.dropna().between(0, 1).all()
    assert result.interpretation_boundary.str.contains("不是客户需求").all()

    short_sample = clean[clean.month == clean.month.max()]
    short_result = product_channel_fit(short_sample)
    assert short_result.operating_signal.eq("样本偏少｜暂不判断").all()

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


def test_opportunity_levers_are_specific_and_include_gating_conditions():
    clean = clean_demo()
    levers = opportunity_levers(clean, "bank")
    assert {"发力方向", "经营依据", "具体动作", "核心监控指标", "前置条件"}.issubset(levers.columns)
    assert {"客群深耕", "渠道扩展与网点提效", "优化产品结构",
            "提升留存与保有质量", "复制已验证增长"}.issubset(set(levers["发力方向"]))
    assert levers["前置条件"].notna().all()
    without_customer = clean.drop(columns=[
        "customer_segment", "customer_age_band", "customer_asset_band",
        "risk_tolerance", "customer_source",
    ])
    fallback_levers = opportunity_levers(without_customer, "bank")
    assert "客群深耕（待补数据）" in set(fallback_levers["发力方向"])


def test_management_watchlist_prioritizes_attention_gaps():
    clean = clean_demo()
    without_customer = clean.drop(columns=[
        "customer_segment", "customer_age_band", "customer_asset_band",
        "risk_tolerance", "customer_source",
    ])
    watch = management_watchlist(without_customer)
    assert {"优先级", "关注事项", "管理动作", "下期监控指标"}.issubset(watch.columns)
    assert "客群数据缺口" in set(watch["关注事项"])
    assert "资源投入产出不可衡量" in set(watch["关注事项"])

    # Customer labels without customer-count snapshots are not sufficient for penetration analysis.
    segment_only = clean.drop(columns=[
        "customer_count", "new_customer_count", "active_customer_count", "customer_asset_aum",
    ])
    partial_watch = management_watchlist(segment_only)
    assert "客群规模口径不完整" in set(partial_watch["关注事项"])


def test_scenario_reference_exposes_historical_basis():
    result = scenario_reference(clean_demo())
    assert result["has_24m_comparison"]
    assert result["months_in_recent_window"] == 12
    assert "sales_yoy" in result
    assert "sales_mom_volatility" in result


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


def test_scenario_projection_handles_nonpositive_net_flow_with_margin_changes():
    clean = clean_demo()
    clean["net_flow"] = -clean["sales_amount"] * 0.08
    assumptions = {
        "谨慎": (-0.03, 0.00),
        "基准": (0.00, 0.02),
        "乐观": (0.04, 0.05),
    }
    result = scenario_projection(clean, years=2, assumptions=assumptions)
    first = result[(result.scenario == "谨慎") & (result.year == 1)].iloc[0]
    base = clean.groupby("month")[["sales_amount", "net_flow"]].sum().tail(12)
    base_rate = base.net_flow.sum() / base.sales_amount.sum()
    assert first.net_flow_projection_mode == "flow_rate_delta_pp"
    assert first.projected_net_flow_rate == pytest.approx(base_rate - 0.03)
    assert first.projected_net_flow == pytest.approx(first.projected_sales * (base_rate - 0.03))


def test_management_cost_presence_requires_nonempty_numeric_values():
    clean = clean_demo()
    clean["channel_cost"] = float("nan")
    metrics = management_metrics(clean)
    assert metrics["resource_cost_available"] is False
    assert metrics["resource_cost_fields"] == []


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
