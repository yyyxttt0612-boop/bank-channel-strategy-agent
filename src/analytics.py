"""Explainable bank-channel analytics for management decisions."""
from __future__ import annotations

import numpy as np
import pandas as pd

CUSTOMER_DIMENSIONS = {
    "customer_segment", "customer_age_band", "customer_asset_band",
    "risk_tolerance", "customer_source",
}
ALLOWED_DIMENSIONS = {
    "bank", "branch", "province", "product", "product_type",
    *CUSTOMER_DIMENSIONS,
}
CUSTOMER_COUNT_COLUMNS = [
    "customer_count", "new_customer_count", "active_customer_count", "customer_asset_aum",
]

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
    preferred = ["bank_id", "bank", "province", "branch_id", "branch"]
    return [c for c in preferred if c in df.columns]


def _snapshot_keys(df: pd.DataFrame) -> list[str]:
    customer_keys = [c for c in CUSTOMER_DIMENSIONS if c in df.columns]
    return list(dict.fromkeys([*_org_keys(df), "product_id", "product", *customer_keys]))


def _latest_aum_rows(df: pd.DataFrame) -> pd.DataFrame:
    if df.empty:
        return df.copy()
    keys = [c for c in _snapshot_keys(df) if c in df.columns]
    if not keys:
        return df.sort_values("month").tail(1)
    return df.sort_values("month").groupby(keys, as_index=False, dropna=False).tail(1)


def kpi_summary(df: pd.DataFrame) -> dict:
    if df.empty:
        return {
            "sales": 0.0, "redemption": 0.0, "net_flow": 0.0, "aum": 0.0,
            "branches": 0, "products": 0, "banks": 0,
        }
    latest_rows = _latest_aum_rows(df)
    branch_keys = [c for c in ["bank_id", "bank", "province", "branch_id", "branch"] if c in df.columns]
    bank_keys = [c for c in ["bank_id", "bank"] if c in df.columns]
    return {
        "sales": float(df["sales_amount"].sum()),
        "redemption": float(df["redemption_amount"].sum()),
        "net_flow": float(df["net_flow"].sum()),
        "aum": float(latest_rows["end_aum"].sum()),
        "branches": int(df[branch_keys].drop_duplicates().shape[0]) if branch_keys else 0,
        "products": int(df["product"].nunique()),
        "banks": int(df[bank_keys].drop_duplicates().shape[0]) if bank_keys else 0,
    }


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


def _snapshot_aum(df: pd.DataFrame, as_of: pd.Timestamp) -> float:
    eligible = df[df["month"] <= as_of].copy()
    if eligible.empty:
        return float("nan")
    return float(_latest_aum_rows(eligible)["end_aum"].sum())


def _period_value(df: pd.DataFrame, start: pd.Timestamp, end: pd.Timestamp) -> dict:
    active = df[df["month"].between(start, end)]
    return {
        "sales_amount": float(active.sales_amount.sum()),
        "redemption_amount": float(active.redemption_amount.sum()),
        "net_flow": float(active.net_flow.sum()),
        "end_aum": _snapshot_aum(df, end),
        "months": int(active.month.nunique()),
    }


def compare_periods(
    df: pd.DataFrame,
    start_date: str | pd.Timestamp | None = None,
    end_date: str | pd.Timestamp | None = None,
) -> pd.DataFrame:
    """Compare a selected window with the preceding equal-length window and same window last year."""
    if df.empty:
        return pd.DataFrame()
    start = pd.Timestamp(start_date or df.month.min()).to_period("M").to_timestamp()
    end = pd.Timestamp(end_date or df.month.max()).to_period("M").to_timestamp()
    if end < start:
        raise ValueError("end_date must not be earlier than start_date")
    month_count = (end.year - start.year) * 12 + end.month - start.month + 1
    prior_end = start - pd.DateOffset(months=1)
    prior_start = start - pd.DateOffset(months=month_count)
    year_start = start - pd.DateOffset(years=1)
    year_end = end - pd.DateOffset(years=1)
    current = _period_value(df, start, end)
    prior = _period_value(df, prior_start, prior_end)
    year = _period_value(df, year_start, year_end)

    rows = []
    labels = {
        "sales_amount": "销售额",
        "redemption_amount": "赎回额",
        "net_flow": "净流入",
        "end_aum": "期末保有",
    }
    for key, label in labels.items():
        now, p, y = current[key], prior[key], year[key]
        period_delta = now - p if pd.notna(now) and pd.notna(p) else np.nan
        yoy_delta = now - y if pd.notna(now) and pd.notna(y) else np.nan
        rows.append({
            "指标": label,
            "本期": now,
            "上期": p,
            "环比/较上期变化": period_delta,
            "环比/较上期变化率": period_delta / abs(p) if pd.notna(period_delta) and pd.notna(p) and p != 0 else np.nan,
            "去年同期": y,
            "同比变化": yoy_delta,
            "同比变化率": yoy_delta / abs(y) if pd.notna(yoy_delta) and pd.notna(y) and y != 0 else np.nan,
        })
    result = pd.DataFrame(rows)
    # Keep attrs JSON-safe for Streamlit / Arrow table serialization.
    result.attrs["current_months"] = int(current["months"])
    result.attrs["prior_months"] = int(prior["months"])
    result.attrs["year_months"] = int(year["months"])
    result.attrs["current_start"] = start.date().isoformat()
    result.attrs["current_end"] = end.date().isoformat()
    return result


def latest_month_comparison(df: pd.DataFrame) -> pd.DataFrame:
    """Compare the latest available month with previous month and same month last year."""
    if df.empty:
        return pd.DataFrame()
    latest = pd.Timestamp(df.month.max()).to_period("M").to_timestamp()
    result = compare_periods(df, latest, latest)
    if result.empty:
        return result
    result.attrs["latest_month"] = latest
    return result


def scenario_reference(df: pd.DataFrame) -> dict:
    """Provide historical anchors and volatility for scenario assumptions; not a forecast."""
    if df.empty:
        return {}
    month = pd.Timestamp(df.month.max()).to_period("M").to_timestamp()
    cur_start = month - pd.DateOffset(months=11)
    prev_start = cur_start - pd.DateOffset(months=12)
    cur = df[df.month.between(cur_start, month)]
    prev = df[df.month.between(prev_start, cur_start - pd.DateOffset(months=1))]
    monthly = df.groupby("month", as_index=False).agg(
        sales=("sales_amount", "sum"), net_flow=("net_flow", "sum")
    ).sort_values("month")
    recent_monthly = monthly.tail(12).copy()
    sales_mom = recent_monthly.sales.pct_change().replace([np.inf, -np.inf], np.nan).dropna()
    net_mom = recent_monthly.net_flow.pct_change().replace([np.inf, -np.inf], np.nan).dropna()
    cur_sales = float(cur.sales_amount.sum())
    prev_sales = float(prev.sales_amount.sum())
    cur_net = float(cur.net_flow.sum())
    prev_net = float(prev.net_flow.sum())
    return {
        "latest_month": month,
        "months_in_recent_window": int(cur.month.nunique()),
        "recent_12m_sales": cur_sales,
        "prior_12m_sales": prev_sales,
        "recent_12m_net_flow": cur_net,
        "prior_12m_net_flow": prev_net,
        "sales_yoy": cur_sales / prev_sales - 1 if prev_sales > 0 else np.nan,
        "net_flow_yoy": cur_net / abs(prev_net) - 1 if prev_net > 0 else np.nan,
        "recent_12m_net_flow_rate": cur_net / cur_sales if cur_sales > 0 else np.nan,
        "sales_mom_volatility": float(sales_mom.std()) if len(sales_mom) > 1 else np.nan,
        "net_flow_mom_volatility": float(net_mom.std()) if len(net_mom) > 1 else np.nan,
        "monthly_sales_mom_mean": float(sales_mom.mean()) if len(sales_mom) else np.nan,
        "monthly_net_flow_mom_mean": float(net_mom.mean()) if len(net_mom) else np.nan,
        "has_24m_comparison": prev.month.nunique() >= 12,
    }


def management_metrics(df: pd.DataFrame) -> dict:
    """Concentration, quality and capability indicators for a time-poor manager."""
    if df.empty:
        return {}
    banks = df.groupby("bank", dropna=False).sales_amount.sum().sort_values(ascending=False)
    total_sales = float(df.sales_amount.sum())
    bank_shares = banks / total_sales if total_sales else banks * 0
    product_mix = df.groupby("product_type", dropna=False).sales_amount.sum()
    product_share = product_mix / float(product_mix.sum()) if float(product_mix.sum()) else product_mix * 0
    top_branches = organization_performance(df).sort_values("sales_amount", ascending=False)
    branch_shares = top_branches.sales_share if not top_branches.empty else pd.Series(dtype=float)
    recent_month = pd.Timestamp(df.month.max()).to_period("M").to_timestamp()
    recent = df[df.month == recent_month]
    prev = df[df.month == recent_month - pd.DateOffset(months=1)]
    recent_sales, prev_sales = float(recent.sales_amount.sum()), float(prev.sales_amount.sum())
    customer_fields_present = [c for c in CUSTOMER_DIMENSIONS if c in df.columns and df[c].notna().any()]
    return {
        "top_bank": str(banks.index[0]) if len(banks) else "—",
        "top_bank_share": float(bank_shares.iloc[0]) if len(bank_shares) else 0.0,
        "top3_bank_share": float(bank_shares.head(3).sum()) if len(bank_shares) else 0.0,
        "bank_hhi": float((bank_shares ** 2).sum()),
        "top3_branch_share": float(branch_shares.head(3).sum()) if len(branch_shares) else 0.0,
        "product_hhi": float((product_share ** 2).sum()),
        "top_product_share": float(product_share.max()) if len(product_share) else 0.0,
        "net_flow_rate": _safe_div(float(df.net_flow.sum()), total_sales),
        "redemption_rate": _safe_div(float(df.redemption_amount.sum()), total_sales),
        "latest_month": recent_month,
        "latest_month_sales": recent_sales,
        "previous_month_sales": prev_sales,
        "latest_month_mom": recent_sales / prev_sales - 1 if prev_sales > 0 else np.nan,
        "customer_fields_present": customer_fields_present,
        "customer_count_available": "customer_count" in df.columns and df["customer_count"].notna().any(),
        "resource_cost_available": any(c in df.columns for c in ["channel_cost", "activity_cost", "sales_cost"]),
    }


def management_watchlist(df: pd.DataFrame) -> pd.DataFrame:
    """Rank a small number of management attention items, not a generic KPI dump."""
    m = management_metrics(df)
    if not m:
        return pd.DataFrame()
    items = []

    def add(priority, theme, finding, management_action, monitor, reason):
        items.append({
            "优先级": priority, "关注事项": theme, "当前信号": finding,
            "管理动作": management_action, "下期监控指标": monitor, "判断依据": reason,
        })

    if m["net_flow_rate"] < 0:
        add("P1", "资金留存与赎回", f"全样本净流入率为 {m['net_flow_rate']:.1%}",
            "按总行和产品拆解净流出来源，优先安排存量客户陪伴和赎回原因回访",
            "净流入率、赎回率、期末保有变化", "累计净流入为负，销售规模不能代表保有质量")
    if m["top3_bank_share"] >= 0.75:
        add("P1", "合作银行集中度", f"前三家总行贡献 {m['top3_bank_share']:.1%} 销售",
            "制定核心总行维护计划，同时建立第二梯队银行培育清单",
            "前三家总行销售占比、净流入占比、保有占比", "单一或少数渠道变化可能显著影响部门整体")
    if m["product_hhi"] >= 0.35 or m["top_product_share"] >= 0.60:
        add("P2", "产品结构集中", f"产品类型 HHI={m['product_hhi']:.2f}，最大类型占比 {m['top_product_share']:.1%}",
            "检查集中原因、银行准入和客户需求，确定是否需要补齐产品梯队",
            "产品类型销售份额、净流入份额、可售产品覆盖", "集中度高会提高对单一产品类型的依赖")
    if pd.notna(m["latest_month_mom"]) and m["latest_month_mom"] <= -0.15:
        add("P1", "最新月销售下滑", f"最新月份销售环比下降 {m['latest_month_mom']:.1%}",
            "拆分银行、分支行、产品与活动，判断季节性、基数和异常流失",
            "销售环比、同月同比、重点机构贡献", "最新月销售显著低于上月")
    if not m["customer_fields_present"]:
        add("P2", "客群数据缺口", "当前经营数据没有客群分类字段",
            "补充经授权的聚合客群规模、资产分层、风险偏好和客户来源数据",
            "客群数、客群保有、客群净流入、分层转化", "缺少客群维度，无法验证客群深耕机会")
    elif not m["customer_count_available"]:
        add("P2", "客群规模口径不完整", "已有客群标签或销售记录，但缺少客户人数快照",
            "补充客群客户数、活跃客户数、新增客户数；有条件时补充客群资产保有和可触达客群总量",
            "客户人数占比、活跃率、新增客户、客群保有、客群渗透率（具备分母后）",
            "只有客群标签和销售额不能计算客户占比、渗透率或客群资产空间")
    if not m["resource_cost_available"]:
        add("P2", "资源投入产出不可衡量", "未提供渠道费用、活动成本或人力投入字段",
            "先在重点试点记录活动费用、渠道费用和团队投入，再计算单位成本产出",
            "单位获客成本、单位净流入成本、投入产出比", "仅凭销售额无法判断渠道经营利润和资源效率")
    if not items:
        add("P2", "保持经营质量", "当前规则未触发明显集中或净流出预警",
            "按月复盘销售、净流入、保有、产品与客群结构，不以单月冲量代替持续经营",
            "同比、环比、净流入率、重点对象执行进度", "规则未触发不代表没有潜在风险")
    priority_rank = {"P1": 0, "P2": 1, "P3": 2}
    return pd.DataFrame(items).assign(_rank=lambda x: x["优先级"].map(priority_rank)).sort_values(
        ["_rank", "关注事项"]
    ).drop(columns="_rank").reset_index(drop=True)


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


def customer_segment_performance(df: pd.DataFrame, dimension: str = "customer_segment") -> pd.DataFrame:
    """Aggregate segment sales and the latest de-duplicated customer snapshot when present."""
    _check_dimension(dimension)
    if dimension not in df.columns or df[dimension].notna().sum() == 0:
        return pd.DataFrame()
    grouped = df.dropna(subset=[dimension]).groupby(dimension, as_index=False, dropna=False).agg(
        sales_amount=("sales_amount", "sum"),
        redemption_amount=("redemption_amount", "sum"),
        net_flow=("net_flow", "sum"),
        products=("product", "nunique"),
    )
    total = float(grouped.sales_amount.sum())
    grouped["sales_share"] = grouped.sales_amount / total if total else 0.0
    grouped["net_flow_rate"] = np.where(grouped.sales_amount > 0, grouped.net_flow / grouped.sales_amount, np.nan)

    snapshot_cols = [c for c in CUSTOMER_COUNT_COLUMNS if c in df.columns]
    if snapshot_cols:
        org = _org_keys(df)
        keys = list(dict.fromkeys(["month", *org, dimension]))
        monthly = df.dropna(subset=[dimension]).groupby(keys, as_index=False, dropna=False)[snapshot_cols].max()
        latest = monthly.sort_values("month").groupby([*org, dimension], as_index=False, dropna=False).tail(1)
        counts = latest.groupby(dimension, as_index=False, dropna=False)[snapshot_cols].sum(min_count=1)
        grouped = grouped.merge(counts, on=dimension, how="left")
    return grouped.sort_values("sales_amount", ascending=False).reset_index(drop=True)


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
    _check_dimension(dimension)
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
        product_type_count=("product_type", "nunique"),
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
        if pd.notna(row.product_hhi) and (row.product_hhi >= 0.35 or row.top_product_type_share >= 0.60):
            risk_tags.append("产品结构集中")

        if row.branches >= high_coverage:
            coverage_tags.append("网点覆盖较广")
        elif row.branches <= float(perf.branches.median()):
            coverage_tags.append("覆盖网点相对较少")

        hhi = float(row.product_hhi) if pd.notna(row.product_hhi) else np.nan
        top_share = float(row.top_product_type_share) if pd.notna(row.top_product_type_share) else np.nan
        type_count = int(row.product_type_count) if pd.notna(row.product_type_count) else 0
        if pd.isna(hhi):
            portfolio_tags.append("产品结构数据不足")
        elif hhi >= 0.35 or top_share >= 0.60:
            portfolio_tags.append(f"产品类型集中（HHI={hhi:.2f}，最大类型占比={top_share:.1%}）")
        elif hhi <= 0.25 and type_count >= 3:
            portfolio_tags.append(f"产品类型较分散（HHI={hhi:.2f}，覆盖{type_count}类）")
        else:
            portfolio_tags.append(f"产品类型集中度适中（HHI={hhi:.2f}，覆盖{type_count}类）")

        if not risk_tags:
            risk_tags.append("未触发当前规则预警")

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

    if dimension in CUSTOMER_DIMENSIONS:
        customer = customer_segment_performance(df, dimension)
        if not customer.empty:
            customer_columns = [c for c in CUSTOMER_COUNT_COLUMNS if c in customer.columns]
            if customer_columns:
                perf = perf.merge(customer[[dimension, *customer_columns]], on=dimension, how="left")

    return perf.sort_values("sales_amount", ascending=False).reset_index(drop=True)


def opportunity_levers(df: pd.DataFrame, dimension: str = "bank") -> pd.DataFrame:
    """Return executable growth directions per object, independent of the composite score."""
    _check_dimension(dimension)
    if df.empty or dimension not in df.columns:
        return pd.DataFrame()
    records = []
    org_columns = _org_keys(df)
    branch_counts = pd.Series({
        entity: part[org_columns].drop_duplicates().shape[0] if org_columns else 0
        for entity, part in df.groupby(dimension, dropna=False)
    }, dtype=float)
    median_branches = float(branch_counts.median()) if len(branch_counts) else 0.0
    customer_dimensions = [c for c in CUSTOMER_DIMENSIONS if c in df.columns and df[c].notna().any()]

    for entity, part in df.groupby(dimension, dropna=False):
        sales = float(part.sales_amount.sum())
        net = float(part.net_flow.sum())
        redemption = float(part.redemption_amount.sum())
        flow_rate = net / sales if sales > 0 else np.nan
        redemption_rate = redemption / sales if sales > 0 else np.nan
        paths = part[_org_keys(part)].drop_duplicates().shape[0] if _org_keys(part) else 0
        recent = scenario_reference(part)
        growth = recent.get("sales_yoy", np.nan)
        mix = part.groupby("product_type").sales_amount.sum()
        mix_share = mix / float(mix.sum()) if float(mix.sum()) else mix * 0
        hhi = float((mix_share ** 2).sum())
        max_share = float(mix_share.max()) if len(mix_share) else 0.0

        if customer_dimensions:
            customer_field = "customer_segment" if "customer_segment" in customer_dimensions else customer_dimensions[0]
            segment_count = part[customer_field].dropna().nunique()
            if segment_count >= 2:
                customer_fact = f"已覆盖 {segment_count} 个{customer_field}类别；当前数据可观察销售和净流入分布"
                customer_action = "按客群规模、资产层级、风险承受能力和现有持仓分层；识别低渗透客群，设计差异化投教、产品组合和客户陪伴"
                customer_kpi = "客群覆盖率、活跃客户率、客群净流入、客群保有、分层转化率"
            else:
                customer_fact = "目前只识别到单一客群类别，无法进行有效分层比较"
                customer_action = "先完善客群分类和聚合客户规模数据，再判断深耕重点"
                customer_kpi = "客群字段完整率、客群数、客群保有"
            records.append({
                dimension: entity, "发力方向": "客群深耕", "建议优先级": "P2",
                "经营依据": customer_fact,
                "具体动作": customer_action,
                "核心监控指标": customer_kpi,
                "前置条件": "仅使用经授权的聚合客群数据；补充客群规模 / 资产 / 风险偏好后再量化渗透空间",
            })
        else:
            records.append({
                dimension: entity, "发力方向": "客群深耕（待补数据）", "建议优先级": "P2",
                "经营依据": "缺少客群分类和客群规模字段，不能判断哪类客户存在渗透空间",
                "具体动作": "补充经授权的客群数量、资产分层、风险偏好、客户来源和活跃客户字段",
                "核心监控指标": "客群字段完整率、客群数、客群净流入、客群保有、分层转化率",
                "前置条件": "先补充脱敏聚合数据，禁止使用客户姓名、证件号、手机号等直接身份信息",
            })

        if paths < median_branches:
            channel_why = f"实际产生销售的组织路径 {paths} 个，低于当前同组中位数 {median_branches:.0f} 个"
            channel_action = "先核实银行有效可售网点和准入范围，再选择客群基础较好、人员覆盖可达的网点开展小范围试点"
            channel_priority = "P1"
        else:
            channel_why = f"已有销售组织路径 {paths} 个，不宜只追求铺点；应识别低效网点和高产网点差异"
            channel_action = "复制高产网点的产品、客户经理和活动打法；对连续低产网点做复盘后再决定资源"
            channel_priority = "P2"
        records.append({
            dimension: entity, "发力方向": "渠道扩展与网点提效", "建议优先级": channel_priority,
            "经营依据": channel_why,
            "具体动作": channel_action,
            "核心监控指标": "有效可售网点数、活跃网点率、单网点销售、单网点净流入、试点转化率",
            "前置条件": "必须取得银行可售网点 / 准入 / 客户经理覆盖资料；当前活跃路径不等于全部可拓展网点",
        })

        if hhi >= 0.35 or max_share >= 0.60:
            product_why = f"产品类型 HHI={hhi:.2f}，最大类型销售占比 {max_share:.1%}，集中度较高"
            product_action = "按银行客群和准入情况评估产品货架缺口；用固收 / 权益 / 指数 / 养老等产品线建立互补组合，不以简单平均铺产品作为目标"
            product_priority = "P1"
        else:
            product_why = f"产品类型 HHI={hhi:.2f}，最大类型占比 {max_share:.1%}，当前未触发集中度规则"
            product_action = "检查产品结构是否匹配客群需求及市场环境，优先测试有客户需求证据且银行准入完备的补充品类"
            product_priority = "P2"
        records.append({
            dimension: entity, "发力方向": "优化产品结构", "建议优先级": product_priority,
            "经营依据": product_why,
            "具体动作": product_action,
            "核心监控指标": "各类型销售 / 净流入 / 保有占比、产品覆盖、单产品赎回率",
            "前置条件": "需要产品准入清单、产品业绩与风险等级、客户需求证据和适当性审核",
        })

        if net < 0 or (pd.notna(flow_rate) and flow_rate < 0.05):
            retention_why = f"累计净流入 {net:,.0f}，净流入率 {flow_rate:.1%}" if pd.notna(flow_rate) else "销售基数为零，无法计算净流入率"
            retention_action = "按产品和客群拆解赎回来源，开展原因归因、投后陪伴和持有行为分析；建立大额赎回预警机制"
            retention_priority = "P1"
        else:
            retention_why = f"累计净流入率 {flow_rate:.1%}，当前未触发净流出规则"
            retention_action = "持续监测客户持有期限、赎回时点和净流入贡献，保持销售质量"
            retention_priority = "P2"
        records.append({
            dimension: entity, "发力方向": "提升留存与保有质量", "建议优先级": retention_priority,
            "经营依据": retention_why,
            "具体动作": retention_action,
            "核心监控指标": "赎回率、净流入率、期末保有变化、持有期限分布、预警客户占比",
            "前置条件": "补充客户持有期限 / 赎回原因 / 保有变化拆解；不得把净流入等同于基金投资收益",
        })

        if pd.notna(growth) and growth > 0 and net > 0:
            scale_why = f"最近12个月销售同比 {growth:.1%} 且累计净流入为正"
            scale_action = "筛选高增长的总行 / 省份 / 分支行及其产品组合，按相同客群和准入条件复制试点，分阶段配置人力"
            scale_priority = "P2"
        else:
            scale_why = "当前尚未同时观察到正向销售增长和正净流入"
            scale_action = "先改善增长和资金留存质量，暂不依据规模差距直接扩大资源"
            scale_priority = "P3"
        records.append({
            dimension: entity, "发力方向": "复制已验证增长", "建议优先级": scale_priority,
            "经营依据": scale_why,
            "具体动作": scale_action,
            "核心监控指标": "近12个月销售同比、净流入、试点复用率、边际资源产出",
            "前置条件": "增长与净流入连续两个复盘周期达到门槛后再扩大投入",
        })

    priority_rank = {"P1": 0, "P2": 1, "P3": 2}
    return pd.DataFrame(records).assign(
        _rank=lambda x: x["建议优先级"].map(priority_rank)
    ).sort_values(["_rank", dimension, "发力方向"]).drop(columns="_rank").reset_index(drop=True)



def opportunity_table(df: pd.DataFrame, dimension: str = "province") -> pd.DataFrame:
    """Peer-relative screening score; not addressable market or revenue potential."""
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
    out["interpretation"] = out.apply(
        lambda row: "；".join([
            reason for condition, reason in [
                (row.scale_gap_score >= 60, "销售规模差距较大，需要与可售网点和客群容量核对"),
                (row.momentum_score >= 65, "近期销售动能处于同组较高分位"),
                (row.flow_quality_score >= 65, "近期净流入质量处于同组较高分位"),
                (row.coverage_gap_score >= 60, "实际有销售的分支机构覆盖偏少"),
            ] if condition
        ]) or "结合准入、客群、渠道策略与资源成本进一步核验",
        axis=1,
    )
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
        "谨慎": (-0.05, -0.04), "基准": (0.03, 0.03), "乐观": (0.10, 0.08)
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
