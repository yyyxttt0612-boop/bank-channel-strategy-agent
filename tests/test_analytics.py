import pandas as pd
import pytest
from src.analytics import create_labels, grouped_performance, kpi_summary, opportunity_table, organization_performance, scenario_projection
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
    # Demo bank regions overlap, so the same branch label occurs under different head offices.
    assert clean["branch"].nunique() < expected_paths

def test_performance_and_labels():
    clean = clean_demo()
    perf = grouped_performance(clean, "province")
    labels = create_labels(clean, "province")
    assert "sales_amount" in perf.columns
    assert "historical_tags" in labels.columns

def test_opportunity_score_range_and_hard_gate():
    opp = opportunity_table(clean_demo(), "province")
    assert opp.opportunity_score.between(0, 100).all()
    assert opp.hard_gate_status.str.contains("待人工核实").all()

def test_scenario_projection_rows():
    scenarios = scenario_projection(clean_demo(), years=3)
    assert len(scenarios) == 9
    assert set(scenarios.scenario) == {"谨慎", "基准", "乐观"}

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
