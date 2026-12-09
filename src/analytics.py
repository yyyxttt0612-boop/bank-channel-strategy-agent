"""Explainable channel analytics: KPIs, trends, hierarchy and scenarios."""
from __future__ import annotations
import numpy as np
import pandas as pd

ALLOWED_DIMENSIONS = {"bank", "branch", "province", "product", "product_type"}

def _check_dimension(dimension: str) -> None:
    if dimension not in ALLOWED_DIMENSIONS:
        raise ValueError(f"Unsupported dimension: {dimension}")

def _safe_div(a: float, b: float) -> float:
    return float(a / b) if b and np.isfinite(b) else 0.0

def _org_keys(df: pd.DataFrame) -> list[str]:
    """Use the available descriptive/code fields to keep branch identities in context."""
    preferred = ["bank_id", "bank", "province", "branch_id", "branch"]
    return [c for c in preferred if c in df.columns]

def _latest_aum_rows(df: pd.DataFrame) -> pd.DataFrame:
    if df.empty:
        return df.copy()
    keys = [c for c in [*_org_keys(df), "product_id", "product"] if c in df.columns]
    if not keys:
        return df.sort_values("month").tail(1)
    return df.sort_values("month").groupby(keys, as_index=False, dropna=False).tail(1)

def kpi_summary(df: pd.DataFrame) -> dict:
    if df.empty:
        return {"sales": 0.0, "redemption": 0.0, "net_flow": 0.0, "aum": 0.0, "branches": 0, "products": 0, "banks": 0}
    latest_rows = _latest_aum_rows(df)
    org_keys = _org_keys(df)
    branch_keys = [c for c in ["bank_id", "bank", "province", "branch_id", "branch"] if c in df.columns]
    return {
        "sales": float(df["sales_amount"].sum()),
        "redemption": float(df["redemption_amount"].sum()),
        "net_flow": float(df["net_flow"].sum()),
        "aum": float(latest_rows["end_aum"].sum()),
        "branches": int(df[branch_keys].drop_duplicates().shape[0]) if branch_keys else int(df["branch"].nunique()),
        "products": int(df["product"].nunique()),
        "banks": int(df[[c for c in ["bank_id", "bank"] if c in df.columns]].drop_duplicates().shape[0]) if "bank" in df.columns else 0,
    }

def monthly_trend(df: pd.DataFrame, group: str | None = None) -> pd.DataFrame:
    if group:
        _check_dimension(group)
    keys = ["month"] + ([group] if group else [])
    return df.groupby(keys, dropna=False, as_index=False).agg(
        sales_amount=("sales_amount", "sum"),
        redemption_amount=("redemption_amount", "sum"),
        net_flow=("net_flow", "sum"),
    ).sort_values(keys).reset_index(drop=True)

def grouped_performance(df: pd.DataFrame, dimension: str) -> pd.DataFrame:
    _check_dimension(dimension)
    if df.empty:
        return pd.DataFrame()
    out = df.groupby(dimension, as_index=False, dropna=False).agg(
        sales_amount=("sales_amount", "sum"),
        redemption_amount=("redemption_amount", "sum"),
        net_flow=("net_flow", "sum"),
        products=("product", "nunique"),
    )
    # Count distinct organization paths, not distinct branch-name strings.
    path_columns = list(dict.fromkeys([dimension, *_org_keys(df)]))
    branch_counts = (
        df[path_columns].drop_duplicates()
        .groupby(dimension, as_index=False, dropna=False).size()
        .rename(columns={"size": "branches"})
    )
    out = out.merge(branch_counts, on=dimension, how="left")
    latest = _latest_aum_rows(df)
    aum = latest.groupby(dimension, as_index=False, dropna=False)["end_aum"].sum().rename(columns={"end_aum": "latest_aum"})
    out = out.merge(aum, on=dimension, how="left")
    out["net_flow_rate"] = out.apply(lambda r: _safe_div(r.net_flow, r.sales_amount), axis=1)
    out["net_retention_proxy"] = out.apply(lambda r: _safe_div(r.net_flow, r.sales_amount), axis=1)
    return out.sort_values("sales_amount", ascending=False).reset_index(drop=True)

def organization_performance(df: pd.DataFrame) -> pd.DataFrame:
    """Aggregate performance at bank → province → branch grain, never branch name alone."""
    keys = _org_keys(df)
    required = [c for c in ["bank", "province", "branch"] if c in keys]
    if df.empty or len(required) != 3:
        return pd.DataFrame()
    out = df.groupby(keys, as_index=False, dropna=False).agg(
        sales_amount=("sales_amount", "sum"),
        redemption_amount=("redemption_amount", "sum"),
        net_flow=("net_flow", "sum"),
        products=("product", "nunique"),
        active_months=("month", "nunique"),
    )
    latest = _latest_aum_rows(df)
    aum = latest.groupby(keys, as_index=False, dropna=False)["end_aum"].sum().rename(columns={"end_aum": "latest_aum"})
    out = out.merge(aum, on=keys, how="left")
    out["net_flow_rate"] = np.where(out.sales_amount > 0, out.net_flow / out.sales_amount, 0.0)

    max_month = pd.Timestamp(df["month"].max()).to_period("M").to_timestamp()
    current_start = max_month - pd.DateOffset(months=11)
    prior_start = current_start - pd.DateOffset(months=12)
    current = (df[df["month"].between(current_start, max_month)]
               .groupby(keys, as_index=False, dropna=False)["sales_amount"].sum()
               .rename(columns={"sales_amount": "recent_12m_sales"}))
    prior = (df[df["month"].between(prior_start, current_start - pd.DateOffset(months=1))]
             .groupby(keys, as_index=False, dropna=False)["sales_amount"].sum()
             .rename(columns={"sales_amount": "prior_12m_sales"}))
    out = out.merge(current, on=keys, how="left").merge(prior, on=keys, how="left")
    out[["recent_12m_sales", "prior_12m_sales"]] = out[["recent_12m_sales", "prior_12m_sales"]].fillna(0)
    out["sales_growth"] = np.where(out.prior_12m_sales > 0,
                                   out.recent_12m_sales / out.prior_12m_sales - 1, np.nan)
    total_sales = max(float(out.sales_amount.sum()), 1.0)
    out["sales_share"] = out.sales_amount / total_sales
    return out.sort_values(["bank", "province", "sales_amount"], ascending=[True, True, False]).reset_index(drop=True)

def growth_table(df: pd.DataFrame, dimension: str, periods: int = 12) -> pd.DataFrame:
    _check_dimension(dimension)
    if periods < 1:
        raise ValueError("periods must be positive")
    if df.empty:
        return pd.DataFrame()
    max_month = pd.Timestamp(df.month.max()).to_period("M").to_timestamp()
    current_start = max_month - pd.DateOffset(months=periods - 1)
    prior_start = current_start - pd.DateOffset(months=periods)
    current = df[df.month.between(current_start, max_month)].groupby(dimension).agg(
        current_sales=("sales_amount", "sum"), current_net=("net_flow", "sum"))
    prior = df[(df.month >= prior_start) & (df.month < current_start)].groupby(dimension).agg(
        prior_sales=("sales_amount", "sum"), prior_net=("net_flow", "sum"))
    out = current.join(prior, how="outer").fillna(0).reset_index()
    out["sales_growth"] = np.where(out.prior_sales > 0, out.current_sales / out.prior_sales - 1, np.nan)
    out["net_flow_change"] = out.current_net - out.prior_net
    return out.sort_values("current_sales", ascending=False).reset_index(drop=True)

def create_labels(df: pd.DataFrame, dimension: str = "province") -> pd.DataFrame:
    """Descriptive, explainable tags. Labels are sample-dependent and not causal."""
    perf = grouped_performance(df, dimension)
    if perf.empty:
        return perf
    perf["sales_share"] = perf.sales_amount / max(float(perf.sales_amount.sum()), 1.0)
    flow_median = float(perf.net_flow_rate.median())
    top_cut = float(perf.sales_amount.quantile(0.75)) if len(perf) > 1 else float("inf")
    labels = []
    for _, row in perf.iterrows():
        tags = []
        if row.sales_amount >= top_cut:
            tags.append("规模贡献较高")
        if row.net_flow_rate >= flow_median:
            tags.append("净流入表现较好")
        if row.branches >= float(perf.branches.median()):
            tags.append("分支覆盖较广")
        if row.net_flow < 0:
            tags.append("净流出需关注")
        labels.append(" / ".join(tags) if tags else "待观察")
    perf["historical_tags"] = labels
    perf["tag_method"] = "透明规则标签；非模型结论"
    perf["tag_window_start"] = pd.Timestamp(df.month.min()).date().isoformat()
    perf["tag_window_end"] = pd.Timestamp(df.month.max()).date().isoformat()
    perf["sample_rows"] = len(df)
    return perf

def _opportunity_reason(row: pd.Series) -> str:
    reasons = []
    if row.scale_gap_score >= 60:
        reasons.append("当前规模相对同组偏低，可核查补齐空间")
    if row.momentum_score >= 65:
        reasons.append("近期销售动能较好")
    if row.flow_quality_score >= 60:
        reasons.append("净流入质量相对较好")
    if row.coverage_score < 45:
        reasons.append("覆盖分支较少，需先核实可触达范围")
    return "；".join(reasons) if reasons else "建议结合准入、客群和资源情况进一步核实"

def opportunity_table(df: pd.DataFrame, dimension: str = "province") -> pd.DataFrame:
    """Internal relative score; NOT a true addressable-market or sales-potential estimate."""
    _check_dimension(dimension)
    perf = grouped_performance(df, dimension)
    if perf.empty:
        return perf
    growth = growth_table(df, dimension)
    out = perf.merge(growth[[dimension, "sales_growth", "net_flow_change"]], on=dimension, how="left")
    median_growth = float(out.sales_growth.replace([np.inf, -np.inf], np.nan).median())
    median_net_rate = float(out.net_flow_rate.median())
    peer_p90 = max(float(out.sales_amount.quantile(0.90)), 1.0)
    out["scale_gap_score"] = (1 - out.sales_amount / peer_p90).clip(0, 1) * 100
    out["momentum_score"] = ((out.sales_growth.fillna(median_growth) - min(median_growth, 0)) /
                             max(abs(median_growth) + 0.25, 0.25) * 50 + 50).clip(0, 100)
    out["flow_quality_score"] = ((out.net_flow_rate - min(median_net_rate, 0)) /
                                 max(abs(median_net_rate) + 0.5, 0.5) * 50 + 50).clip(0, 100)
    out["coverage_score"] = (out.branches / max(float(out.branches.max()), 1) * 100).clip(0, 100)
    out["opportunity_score"] = (0.30 * out.scale_gap_score + 0.25 * out.momentum_score +
                                0.25 * out.flow_quality_score + 0.20 * out.coverage_score).round(1)
    out["priority"] = np.select([out.opportunity_score >= 70, out.opportunity_score >= 50],
                                ["高", "中"], default="观察")
    out["interpretation"] = out.apply(_opportunity_reason, axis=1)
    out["limitations"] = "内部相对评分；未纳入外部市场容量、产品准入、客群适配及销售资源成本"
    out["hard_gate_status"] = "待人工核实：产品可售、适当性、合规及数据权限"
    return out.sort_values("opportunity_score", ascending=False).reset_index(drop=True)

def scenario_projection(df: pd.DataFrame, years: int = 3,
                        assumptions: dict[str, tuple[float, float]] | None = None) -> pd.DataFrame:
    """Scenario arithmetic based on the latest 12 months; not a statistical forecast."""
    if years < 1 or years > 5:
        raise ValueError("years must be between 1 and 5")
    if df.empty:
        return pd.DataFrame()
    monthly = df.groupby("month", as_index=False).agg(net_flow=("net_flow", "sum"), sales=("sales_amount", "sum"))
    monthly = monthly.sort_values("month").tail(12)
    base_net, base_sales = float(monthly.net_flow.sum()), float(monthly.sales.sum())
    scenarios = assumptions or {"谨慎": (0.00, 0.00), "基准": (0.05, 0.04), "乐观": (0.12, 0.09)}
    rows = []
    for name, (net_growth, sales_growth) in scenarios.items():
        for year in range(1, years + 1):
            rows.append({
                "scenario": name, "year": year,
                "projected_net_flow": base_net * (1 + net_growth) ** year,
                "projected_sales": base_sales * (1 + sales_growth) ** year,
                "assumption_net_growth": net_growth, "assumption_sales_growth": sales_growth,
                "base_window": "最近12个月",
            })
    return pd.DataFrame(rows)
