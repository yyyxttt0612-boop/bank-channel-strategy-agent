"""Explainable bank-channel analytics: history, profiles, opportunities and scenarios."""
from __future__ import annotations

import numpy as np
import pandas as pd

ALLOWED_DIMENSIONS = {"bank", "branch", "province", "product", "product_type"}

OPPORTUNITY_WEIGHTS = {
    "scale_gap_score": 0.25,
    "momentum_score": 0.30,
    "flow_quality_score": 0.30,
    "coverage_gap_score": 0.15,
}


def _check_dimension(dimension: str) -> None:
    if dimension not in ALLOWED_DIMENSIONS:
        raise ValueError(f"Unsupported dimension: {dimension}")


def _safe_div(a: float, b: float) -> float:
    return float(a / b) if b and np.isfinite(b) else 0.0


def _org_keys(df: pd.DataFrame) -> list[str]:
    """Use organization names and optional IDs to keep branch identities in context."""
    preferred = ["bank_id", "bank", "province", "branch_id", "branch"]
    return [c for c in preferred if c in df.columns]


def _latest_aum_rows(df: pd.DataFrame) -> pd.DataFrame:
    if df.empty:
        return df.copy()
    keys = [c for c in [*_org_keys(df), "product_id", "product"] if c in df.columns]
    if not keys:
        return df.sort_values("month").tail(1)
    return df.sort_values("month").groupby(keys, as_index=False, dropna=False).tail(1)


def _peer_score(values: pd.Series, reverse: bool = False) -> pd.Series:
    """Convert a peer-group ranking to 0-100; 50 is neutral when evidence is insufficient."""
    numeric = pd.to_numeric(values, errors="coerce").replace([np.inf, -np.inf], np.nan)
    valid = int(numeric.notna().sum())
    if valid <= 1:
        return pd.Series(50.0, index=values.index, dtype=float)
    score = numeric.rank(method="average", pct=True) * 100
    if reverse:
        score = 100 - score
    return score.reindex(values.index).fillna(50.0).clip(0, 100)


def kpi_summary(df: pd.DataFrame) -> dict:
    if df.empty:
        return {
            "sales": 0.0, "redemption": 0.0, "net_flow": 0.0, "aum": 0.0,
            "branches": 0, "products": 0, "banks": 0,
        }
    latest_rows = _latest_aum_rows(df)
    branch_keys = [c for c in ["bank_id", "bank", "province", "branch_id", "branch"] if c in df.columns]
    return {
        "sales": float(df["sales_amount"].sum()),
        "redemption": float(df["redemption_amount"].sum()),
        "net_flow": float(df["net_flow"].sum()),
        "aum": float(latest_rows["end_aum"].sum()),
        "branches": int(df[branch_keys].drop_duplicates().shape[0]) if branch_keys else int(df["branch"].nunique()),
        "products": int(df["product"].nunique()),
        "banks": int(df[[c for c in ["bank_id", "bank"] if c in df.columns]].drop_duplicates().shape[0])
        if "bank" in df.columns else 0,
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
    path_columns = list(dict.fromkeys([dimension, *_org_keys(df)]))
    branch_counts = (
        df[path_columns].drop_duplicates()
        .groupby(dimension, as_index=False, dropna=False).size()
        .rename(columns={"size": "branches"})
    )
    out = out.merge(branch_counts, on=dimension, how="left")
    latest = _latest_aum_rows(df)
    aum = latest.groupby(dimension, as_index=False, dropna=False)["end_aum"].sum().rename(
        columns={"end_aum": "latest_aum"}
    )
    out = out.merge(aum, on=dimension, how="left")
    out["net_flow_rate"] = out.apply(lambda r: _safe_div(r.net_flow, r.sales_amount), axis=1)
    out["net_retention_proxy"] = out["net_flow_rate"]
    return out.sort_values("sales_amount", ascending=False).reset_index(drop=True)


def organization_performance(df: pd.DataFrame) -> pd.DataFrame:
    """Aggregate at bank → province → branch grain, never by branch name alone."""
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
    aum = latest.groupby(keys, as_index=False, dropna=False)["end_aum"].sum().rename(
        columns={"end_aum": "latest_aum"}
    )
    out = out.merge(aum, on=keys, how="left")
    out["net_flow_rate"] = np.where(out.sales_amount > 0, out.net_flow / out.sales_amount, 0.0)

    max_month = pd.Timestamp(df["month"].max()).to_period("M").to_timestamp()
    current_start = max_month - pd.DateOffset(months=11)
    prior_start = current_start - pd.DateOffset(months=12)
    current = (
        df[df["month"].between(current_start, max_month)]
        .groupby(keys, as_index=False, dropna=False)["sales_amount"].sum()
        .rename(columns={"sales_amount": "recent_12m_sales"})
    )
    prior = (
        df[df["month"].between(prior_start, current_start - pd.DateOffset(months=1))]
        .groupby(keys, as_index=False, dropna=False)["sales_amount"].sum()
        .rename(columns={"sales_amount": "prior_12m_sales"})
    )
    out = out.merge(current, on=keys, how="left").merge(prior, on=keys, how="left")
    out[["recent_12m_sales", "prior_12m_sales"]] = out[
        ["recent_12m_sales", "prior_12m_sales"]
    ].fillna(0)
    out["sales_growth"] = np.where(
        out.prior_12m_sales > 0, out.recent_12m_sales / out.prior_12m_sales - 1, np.nan
    )
    out["sales_share"] = out.sales_amount / max(float(out.sales_amount.sum()), 1.0)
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
    current = df[df.month.between(current_start, max_month)].groupby(dimension, dropna=False).agg(
        current_sales=("sales_amount", "sum"),
        current_net=("net_flow", "sum"),
    )
    prior = df[(df.month >= prior_start) & (df.month < current_start)].groupby(dimension, dropna=False).agg(
        prior_sales=("sales_amount", "sum"),
        prior_net=("net_flow", "sum"),
    )
    out = current.join(prior, how="outer").fillna(0).reset_index()
    out["sales_growth"] = np.where(out.prior_sales > 0, out.current_sales / out.prior_sales - 1, np.nan)
    out["net_flow_change"] = out.current_net - out.prior_net
    out["net_flow_rate_12m"] = np.where(out.current_sales > 0, out.current_net / out.current_sales, np.nan)
    return out.sort_values("current_sales", ascending=False).reset_index(drop=True)


def create_labels(df: pd.DataFrame, dimension: str = "province") -> pd.DataFrame:
    """Create categorized, evidence-backed descriptive tags; not causal or permanent traits."""
    perf = grouped_performance(df, dimension)
    if perf.empty:
        return perf

    growth = growth_table(df, dimension)
    keep = [dimension, "current_sales", "prior_sales", "sales_growth", "current_net", "net_flow_rate_12m"]
    perf = perf.merge(growth[keep], on=dimension, how="left")
    perf["sales_share"] = perf.sales_amount / max(float(perf.sales_amount.sum()), 1.0)
    perf["redemption_rate"] = np.where(perf.sales_amount > 0, perf.redemption_amount / perf.sales_amount, np.nan)

    monthly = monthly_trend(df, dimension)
    vol = monthly.groupby(dimension, dropna=False)["sales_amount"].agg(["mean", "std"]).reset_index()
    vol["sales_volatility"] = np.where(vol["mean"] > 0, vol["std"].fillna(0) / vol["mean"], 0.0)
    perf = perf.merge(vol[[dimension, "sales_volatility"]], on=dimension, how="left")

    mix = df.groupby([dimension, "product_type"], dropna=False, as_index=False)["sales_amount"].sum()
    mix["mix_share"] = mix["sales_amount"] / mix.groupby(dimension, dropna=False)["sales_amount"].transform("sum").replace(0, np.nan)
    mix["mix_share"] = mix.mix_share.fillna(0)
    mix["hhi_piece"] = mix.mix_share ** 2
    concentration = mix.groupby(dimension, dropna=False).agg(
        product_hhi=("hhi_piece", "sum"),
        top_product_type_share=("mix_share", "max"),
    ).reset_index()
    perf = perf.merge(concentration, on=dimension, how="left")

    perf["scale_score"] = _peer_score(perf.sales_amount)
    perf["growth_score"] = _peer_score(perf.sales_growth)
    perf["flow_quality_score"] = _peer_score(perf.net_flow_rate_12m)
    perf["coverage_score"] = _peer_score(perf.branches)
    perf["stability_score"] = _peer_score(perf.sales_volatility, reverse=True)
    perf["diversification_score"] = (1 - perf.product_hhi.fillna(1).clip(0, 1)) * 100

    high_scale = float(perf.sales_amount.quantile(0.75)) if len(perf) > 1 else float("inf")
    high_coverage = float(perf.branches.quantile(0.75)) if len(perf) > 1 else float("inf")
    high_volatility = float(perf.sales_volatility.quantile(0.75)) if len(perf) > 1 else float("inf")
    high_redemption = float(perf.redemption_rate.quantile(0.75)) if len(perf) > 1 else float("inf")

    rows = []
    for _, row in perf.iterrows():
        scale_tags, growth_tags, flow_tags, risk_tags, coverage_tags, portfolio_tags = [], [], [], [], [], []

        if row.sales_amount >= high_scale:
            scale_tags.append("规模贡献领先")
        elif row.sales_share < 1 / max(len(perf), 1):
            scale_tags.append("规模贡献偏低")

        if pd.isna(row.sales_growth):
            growth_tags.append("同比样本不足")
        elif row.sales_growth >= 0.10 and row.growth_score >= 75:
            growth_tags.append("增长动能领先")
        elif row.sales_growth > 0:
            growth_tags.append("销售正增长")
        elif row.sales_growth < 0:
            growth_tags.append("销售增长承压")
            risk_tags.append("销售同比下降")

        if pd.isna(row.net_flow_rate_12m):
            flow_tags.append("资金质量样本不足")
        elif row.net_flow_rate_12m > 0 and row.flow_quality_score >= 75:
            flow_tags.append("净流入质量领先")
        elif row.net_flow_rate_12m > 0:
            flow_tags.append("净流入为正")
        else:
            flow_tags.append("净流出压力")
            risk_tags.append("近12个月净流出")

        if row.net_flow < 0 and "近12个月净流出" not in risk_tags:
            risk_tags.append("累计净流出")
        if pd.notna(row.redemption_rate) and row.redemption_rate >= max(high_redemption, 0.90):
            risk_tags.append("赎回压力偏高")
        if pd.notna(row.sales_volatility) and row.sales_volatility >= high_volatility and high_volatility < float("inf"):
            risk_tags.append("销售波动偏高")
        if pd.notna(row.product_hhi) and row.product_hhi >= 0.35:
            risk_tags.append("产品结构集中")

        if row.branches >= high_coverage:
            coverage_tags.append("网点覆盖较广")
        elif row.branches <= float(perf.branches.median()):
            coverage_tags.append("覆盖网点相对较少")

        if pd.notna(row.top_product_type_share) and row.top_product_type_share >= 0.60:
            portfolio_tags.append("单一产品类型占比较高")
        elif pd.notna(row.product_hhi) and row.product_hhi < 0.25:
            portfolio_tags.append("产品类型相对分散")

        if not risk_tags:
            risk_tags.append("未触发当前规则预警")
        if not portfolio_tags:
            portfolio_tags.append("结构特征一般")

        rows.append({
            "scale_tags": " / ".join(scale_tags) or "待观察",
            "growth_tags": " / ".join(growth_tags) or "待观察",
            "flow_quality_tags": " / ".join(flow_tags) or "待观察",
            "risk_tags": " / ".join(dict.fromkeys(risk_tags)),
            "coverage_tags": " / ".join(coverage_tags) or "待观察",
            "portfolio_tags": " / ".join(portfolio_tags),
        })

    tag_frame = pd.DataFrame(rows, index=perf.index)
    perf = pd.concat([perf, tag_frame], axis=1)
    category_columns = ["scale_tags", "growth_tags", "flow_quality_tags", "risk_tags", "coverage_tags", "portfolio_tags"]
    perf["historical_tags"] = perf[category_columns].apply(
        lambda row: "；".join(f"{name}：{value}" for name, value in zip(
            ["规模", "增长", "资金质量", "风险", "覆盖", "产品结构"], row
        )), axis=1
    )
    perf["tag_method"] = "透明规则 + 同组分位数；描述性标签，非因果判断"
    perf["tag_window_start"] = pd.Timestamp(df.month.min()).date().isoformat()
    perf["tag_window_end"] = pd.Timestamp(df.month.max()).date().isoformat()
    perf["sample_months"] = int(df.month.nunique())
    perf["sample_rows"] = len(df)
    perf["investment_return_available"] = "否：当前未提供基金收益率/客户持有收益字段"
    return perf.sort_values("sales_amount", ascending=False).reset_index(drop=True)


def _opportunity_reason(row: pd.Series) -> str:
    reasons = []
    if row.scale_gap_score >= 60:
        reasons.append("销售体量低于同组较多，属于待核查的覆盖/规模差距，不等于市场容量")
    if row.momentum_score >= 65:
        reasons.append("近12个月销售增长在同组较靠前")
    elif row.momentum_score <= 35:
        reasons.append("近12个月销售动能偏弱")
    if row.flow_quality_score >= 65:
        reasons.append("近12个月净流入率在同组较好")
    elif row.flow_quality_score <= 35:
        reasons.append("近12个月净流入质量偏弱")
    if row.coverage_gap_score >= 60:
        reasons.append("现有分支覆盖相对较少，需核实可触达网点")
    return "；".join(reasons) if reasons else "结合准入、客群、渠道策略与资源成本进一步核验"


def opportunity_table(df: pd.DataFrame, dimension: str = "province") -> pd.DataFrame:
    """Peer-relative opportunity triage, not addressable market or revenue potential."""
    _check_dimension(dimension)
    perf = grouped_performance(df, dimension)
    if perf.empty:
        return perf
    growth = growth_table(df, dimension)
    out = perf.merge(
        growth[[dimension, "sales_growth", "net_flow_change", "net_flow_rate_12m", "current_sales", "prior_sales"]],
        on=dimension, how="left",
    )

    out["scale_gap_score"] = _peer_score(out.sales_amount, reverse=True)
    out["momentum_score"] = _peer_score(out.sales_growth)
    out["flow_quality_score"] = _peer_score(out.net_flow_rate_12m)
    out["coverage_gap_score"] = _peer_score(out.branches, reverse=True)
    out["opportunity_score"] = (
        OPPORTUNITY_WEIGHTS["scale_gap_score"] * out.scale_gap_score
        + OPPORTUNITY_WEIGHTS["momentum_score"] * out.momentum_score
        + OPPORTUNITY_WEIGHTS["flow_quality_score"] * out.flow_quality_score
        + OPPORTUNITY_WEIGHTS["coverage_gap_score"] * out.coverage_gap_score
    ).round(1)
    out["priority"] = np.select(
        [out.opportunity_score >= 70, out.opportunity_score >= 55],
        ["优先核查", "备选"], default="观察",
    )
    out["interpretation"] = out.apply(_opportunity_reason, axis=1)
    out["peer_count"] = len(out)
    out["growth_data_status"] = np.where(
        out.prior_sales > 0, "具备前后12个月可比样本", "前12个月销售基数不足，动能分按中性值处理"
    )
    out["score_method"] = "同组分位数评分；规模差距25% + 增长动能30% + 净流入质量30% + 覆盖差距15%"
    out["limitations"] = "未纳入外部市场容量、客户资产、银行准入、实际可售网点、产品适配和资源成本"
    out["hard_gate_status"] = "待人工核验：产品可售、适当性、合规、银行准入及数据权限"
    return out.sort_values("opportunity_score", ascending=False).reset_index(drop=True)


def scenario_projection(
    df: pd.DataFrame,
    years: int = 3,
    assumptions: dict[str, tuple[float, float]] | None = None,
    external_adjustments: dict[str, tuple[float, float]] | None = None,
) -> pd.DataFrame:
    """Scenario arithmetic using a 12-month operating base plus documented external assumptions."""
    if years < 1 or years > 5:
        raise ValueError("years must be between 1 and 5")
    if df.empty:
        return pd.DataFrame()
    monthly = df.groupby("month", as_index=False).agg(
        net_flow=("net_flow", "sum"), sales=("sales_amount", "sum")
    ).sort_values("month").tail(12)
    base_net, base_sales = float(monthly.net_flow.sum()), float(monthly.sales.sum())
    base_months = int(monthly.month.nunique())
    scenarios = assumptions or {
        "谨慎": (0.00, 0.00), "基准": (0.05, 0.04), "乐观": (0.12, 0.09)
    }
    impacts = external_adjustments or {}
    rows = []
    for name, (net_growth, sales_growth) in scenarios.items():
        net_impact, sales_impact = impacts.get(name, (0.0, 0.0))
        effective_net_growth = float(np.clip(net_growth + net_impact, -0.90, 1.00))
        effective_sales_growth = float(np.clip(sales_growth + sales_impact, -0.90, 1.00))
        for year in range(1, years + 1):
            rows.append({
                "scenario": name,
                "year": year,
                "projected_net_flow": base_net * (1 + effective_net_growth) ** year,
                "projected_sales": base_sales * (1 + effective_sales_growth) ** year,
                "assumption_net_growth": net_growth,
                "assumption_sales_growth": sales_growth,
                "external_net_impact": net_impact,
                "external_sales_impact": sales_impact,
                "effective_net_growth": effective_net_growth,
                "effective_sales_growth": effective_sales_growth,
                "base_window": "最近12个月",
                "base_months": base_months,
            })
    return pd.DataFrame(rows)
