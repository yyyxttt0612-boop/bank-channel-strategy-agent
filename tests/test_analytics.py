import pandas as pd
import pytest

from src.analytics import (
    OPPORTUNITY_WEIGHTS,
    compare_periods,
    create_labels,
    customer_segment_performance,
    duplicate_key_diagnostics,
    exclude_incomplete_month,
    infer_date_grain,
    aum_bridge_reconciliation,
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
    product_quality_opportunities,
    channel_roi_by_bank,
)
from src.data_io import validate_and_clean, validate_and_clean_roi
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
    assert {"begin_aum", "investment_pnl", "other_aum_adjustments"}.issubset(clean.columns)
    bridge = aum_bridge_reconciliation(clean)
    assert bridge["available"] is True
    assert bridge["difference"] == pytest.approx(0.0, abs=0.02)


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
    assert opp.opportunity_score.tolist() == pytest.approx(recomputed.round(0).tolist())
    assert opp.opportunity_score.mod(1).eq(0).all()
    assert opp.score_method.str.contains("不可跨期直接比较").all()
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



def test_date_grain_identifies_monthly_aggregate_and_excludes_ambiguous_current_month():
    today = "2026-12-09"
    monthly = pd.DataFrame({
        "date": pd.to_datetime(["2026-10-01", "2026-11-01", "2026-12-01"]),
        "month": pd.to_datetime(["2026-10-01", "2026-11-01", "2026-12-01"]),
    })
    assert infer_date_grain(monthly) == "monthly"

    # Auto mode cannot infer that a current-month label represents a closed month.
    auto_filtered, auto_meta = exclude_incomplete_month(monthly, "auto", today=today)
    assert auto_filtered["month"].max() == pd.Timestamp("2026-11-01")
    assert auto_meta["excluded_month"] == pd.Timestamp("2026-12-01")
    assert auto_meta["excluded_month_calendar_days"] == 1
    assert auto_meta["excluded_month_total_days"] == 31
    assert auto_meta["excluded_month_calendar_progress"] == pytest.approx(1 / 31)

    # Users can explicitly confirm a closed monthly aggregate.
    confirmed_monthly, confirmed_meta = exclude_incomplete_month(monthly, "monthly", today=today)
    assert len(confirmed_monthly) == 3
    assert confirmed_meta["excluded_month"] is None

    dates = pd.date_range("2026-11-01", "2026-11-30", freq="D").tolist()
    dates.append(pd.Timestamp("2026-12-01"))
    daily = pd.DataFrame({"date": dates})
    daily["month"] = daily["date"].dt.to_period("M").dt.to_timestamp()
    assert infer_date_grain(daily) == "daily"
    daily_filtered, daily_meta = exclude_incomplete_month(daily, "auto", today=today)
    assert daily_filtered["month"].max() == pd.Timestamp("2026-11-01")
    assert daily_meta["excluded_month"] == pd.Timestamp("2026-12-01")


def test_duplicate_diagnostics_include_customer_dimensions_in_business_key():
    clean = clean_demo()
    diagnostics = duplicate_key_diagnostics(clean)
    assert diagnostics["duplicate_key_count"] == 0
    assert diagnostics["duplicate_rows"] == 0

    with_duplicate = pd.concat([clean, clean.iloc[[0]]], ignore_index=True)
    diagnostics = duplicate_key_diagnostics(with_duplicate)
    assert diagnostics["duplicate_key_count"] == 1
    assert diagnostics["duplicate_rows"] == 2
    assert diagnostics["excess_rows"] == 1
    assert diagnostics["business_duplicate_rows"] == 2

    # Same natural key with different measured values is not an exact row duplicate.
    first = clean.iloc[[0]].copy()
    changed = first.copy()
    changed["sales_amount"] = changed["sales_amount"] + 1
    natural_key_candidates = duplicate_key_diagnostics(
        pd.concat([first, changed], ignore_index=True)
    )
    assert natural_key_candidates["duplicate_key_count"] == 1
    assert natural_key_candidates["business_duplicate_rows"] == 2
    assert natural_key_candidates["exact_duplicate_rows"] == 0

    # Empty optional ID columns must not become part of the business key.
    with_blank_ids = clean.assign(transaction_id="")
    blank_id_diagnostics = duplicate_key_diagnostics(with_blank_ids)
    assert "transaction_id" not in blank_id_diagnostics["key_columns"]


def test_aum_bridge_reconciliation_requires_full_fields_and_reconciles():
    frame = pd.DataFrame({
        "month": pd.to_datetime(["2026-11-01", "2026-11-01"]),
        "begin_aum": [1000.0, 2000.0],
        "net_flow": [100.0, -50.0],
        "investment_pnl": [20.0, 30.0],
        "other_aum_adjustments": [0.0, 10.0],
        "end_aum": [1120.0, 1990.0],
    })
    result = aum_bridge_reconciliation(frame)
    assert result["available"] is True
    assert result["observed_end_aum"] == pytest.approx(3110.0)
    assert result["reconciled_end_aum"] == pytest.approx(3110.0)
    assert result["difference"] == pytest.approx(0.0)

    missing = aum_bridge_reconciliation(frame.drop(columns=["investment_pnl"]))
    assert missing["available"] is False
    assert "investment_pnl" in missing["missing_fields"]


def test_bank_concentration_alert_skips_small_peer_groups():
    clean = clean_demo()
    watch = management_watchlist(clean)
    assert "合作银行集中度" not in set(watch["关注事项"])

    one_bank = clean[clean["bank"] == clean["bank"].iloc[0]]
    one_bank_watch = management_watchlist(one_bank)
    assert "合作银行集中度" not in set(one_bank_watch["关注事项"])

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



def test_branch_concentration_alert_uses_peer_count_adjusted_hhi():
    base = {
        "date": pd.Timestamp("2026-01-01"),
        "month": pd.Timestamp("2026-01-01"),
        "bank": "示例银行",
        "province": "江苏",
        "product": "示例产品",
        "product_type": "固收",
        "redemption_amount": 30.0,
        "net_flow": 70.0,
        "end_aum": 1000.0,
    }
    balanced_rows = []
    for index in range(4):
        row = dict(base)
        row["branch"] = f"分行{index + 1}"
        row["sales_amount"] = 100.0
        balanced_rows.append(row)
    balanced = pd.DataFrame(balanced_rows)
    balanced_metrics = management_metrics(balanced)
    assert balanced_metrics["active_branch_count"] == 4
    assert balanced_metrics["top3_branch_share"] > 0.70
    assert balanced_metrics["branch_hhi"] == pytest.approx(0.25)
    assert "分支行贡献集中" not in set(management_watchlist(balanced)["关注事项"])

    concentrated = balanced.copy()
    concentrated["sales_amount"] = [400.0, 10.0, 10.0, 10.0]
    concentrated["redemption_amount"] = concentrated["sales_amount"] * 0.30
    concentrated["net_flow"] = concentrated["sales_amount"] - concentrated["redemption_amount"]
    watch = management_watchlist(concentrated)
    assert "分支行贡献集中" in set(watch["关注事项"])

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


def test_product_quality_opportunity_surfaces_low_share_high_flow_types():
    rows = []
    for month in pd.date_range("2026-01-01", periods=4, freq="MS"):
        for product_type, sales, rate in [
            ("固收", 850.0, 0.30),
            ("养老", 100.0, 0.60),
            ("权益", 50.0, 0.20),
        ]:
            rows.append({
                "month": month,
                "product_type": product_type,
                "sales_amount": sales,
                "net_flow": sales * rate,
            })
    result = product_quality_opportunities(pd.DataFrame(rows))
    assert result.product_type.tolist() == ["养老"]
    pension = result.iloc[0]
    assert pension.sales_share == pytest.approx(0.10)
    assert pension.net_flow_rate == pytest.approx(0.60)
    assert pension.net_flow_rate_uplift >= 0.05
    assert "不等于市场需求" in pension.interpretation_boundary

    short = product_quality_opportunities(pd.DataFrame(rows)[
        pd.DataFrame(rows)["month"] < pd.Timestamp("2026-03-01")
    ])
    assert short.empty


def test_channel_roi_validation_and_bank_level_calculation():
    raw = pd.DataFrame({
        "period_end": ["2026-01-31", "2026-02-28", "2026-01-31"],
        "bank": ["示例银行A", "示例银行A", "示例银行B"],
        "fund_channel_management_fee_income": [1000, 1200, 800],
        "distribution_commission_cost": [200, 250, 100],
        "channel_cost": [100, 100, 50],
        "activity_cost": [50, 80, 30],
        "sales_cost": [50, 50, 20],
        "staff_cost": [100, 120, 100],
        "staff_hours": [10, 12, 8],
        "allocation_method": ["总行直接归属"] * 3,
        "allocation_basis": ["财务成本中心"] * 3,
        "cost_record_id": ["A-1", "A-2", "B-1"],
    })
    clean, errors = validate_and_clean_roi(raw)
    assert not errors
    result = channel_roi_by_bank(
        clean, start_date="2026-01-01", end_date="2026-02-28"
    )
    bank_a = result[result.bank == "示例银行A"].iloc[0]
    assert bank_a.attributed_management_fee_income == pytest.approx(2200)
    assert bank_a.total_cost == pytest.approx(1100)
    assert bank_a.net_contribution == pytest.approx(1100)
    assert bank_a.channel_roi == pytest.approx(1.0)
    assert bank_a.cost_record_count == 2

    duplicate_id = pd.concat([raw, raw.iloc[[0]]], ignore_index=True)
    _, duplicate_errors = validate_and_clean_roi(duplicate_id)
    assert any("费用记录 ID" in error for error in duplicate_errors)

    incomplete = raw.drop(columns=["allocation_basis"])
    _, incomplete_errors = validate_and_clean_roi(incomplete)
    assert any("allocation_basis" in error for error in incomplete_errors)

    unmatched_period = channel_roi_by_bank(clean, start_date="2026-03-01", end_date="2026-03-31")
    assert unmatched_period.empty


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



def test_aum_bridge_compares_beginning_aum_to_previous_month_end_only_on_matching_grain():
    rows = []
    for month, begins, ends in [
        ("2026-01-01", [100.0, 200.0], [110.0, 220.0]),
        ("2026-02-01", [112.0, 225.0], [120.0, 235.0]),
    ]:
        for product, begin, end in zip(["P1", "P2"], begins, ends):
            rows.append({
                "month": pd.Timestamp(month),
                "bank": "演示银行",
                "province": "江苏",
                "branch": "南京分行",
                "product": product,
                "begin_aum": begin,
                "net_flow": 5.0,
                "investment_pnl": 1.0,
                "other_aum_adjustments": 0.0,
                "end_aum": end,
            })
    frame = pd.DataFrame(rows)
    bridge = aum_bridge_reconciliation(frame)
    assert bridge["available"] is True
    assert bridge["begin_vs_previous_end_delta"] == pytest.approx(7.0)

    # A missing prior snapshot row breaks one-to-one coverage, so comparison is withheld.
    incomplete = frame[~(
        (frame["month"] == pd.Timestamp("2026-01-01"))
        & (frame["product"] == "P2")
    )].copy()
    assert aum_bridge_reconciliation(incomplete)["begin_vs_previous_end_delta"] is None

    # Duplicate key rows also prevent a misleading partial comparison.
    duplicated = pd.concat([frame, frame.iloc[[0]]], ignore_index=True)
    assert aum_bridge_reconciliation(duplicated)["begin_vs_previous_end_delta"] is None



def test_quality_stress_samples_trigger_missing_duplicate_name_and_cross_bank_checks():
    sales_raw = pd.read_csv("data/quality_stress_sales_sample.csv")
    sales_clean, sales_errors = validate_and_clean(sales_raw)
    assert sales_errors
    assert any("sales_amount" in error or "销售" in error for error in sales_errors)

    diagnostics = duplicate_key_diagnostics(sales_clean)
    assert diagnostics["exact_duplicate_rows"] >= 1

    branch_paths = sales_clean[["branch", "bank", "province"]].drop_duplicates()
    reused_names = (
        branch_paths.groupby("branch")[["bank", "province"]]
        .nunique().max(axis=1).gt(1).sum()
    )
    assert reused_names >= 1

    roi_raw = pd.read_csv("data/quality_stress_roi_sample.csv")
    _, roi_errors = validate_and_clean_roi(roi_raw)
    assert any("费用记录 ID" in error for error in roi_errors)


def test_onboarding_templates_have_headers_and_example_rows():
    expected_templates = [
        "data/channel_resource_roi_template.csv",
        "data/bank_product_shelf_template.csv",
        "data/customer_segment_template.csv",
        "data/branch_coverage_template.csv",
    ]
    for path in expected_templates:
        template = pd.read_csv(path)
        assert not template.empty
        assert len(template.columns) >= 10
