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



def infer_date_grain(df: pd.DataFrame) -> str:
    """Infer monthly aggregates vs daily observations from date density; callers can override."""
    if df.empty or "date" not in df.columns:
        return "monthly"
    dates = pd.to_datetime(df["date"], errors="coerce").dropna()
    if dates.empty:
        return "monthly"
    months = dates.dt.to_period("M")
    unique_dates_per_month = dates.groupby(months).nunique()
    median_days = float(unique_dates_per_month.median()) if len(unique_dates_per_month) else 1.0
    month_start_or_end = dates.dt.is_month_start | dates.dt.is_month_end
    boundary_ratio = float(month_start_or_end.mean()) if len(dates) else 1.0
    return "monthly" if median_days <= 2 and boundary_ratio >= 0.80 else "daily"


def exclude_incomplete_month(
    df: pd.DataFrame, grain: str = "auto", today: pd.Timestamp | str | None = None
) -> tuple[pd.DataFrame, dict]:
    """Conservatively exclude a partial latest month; explicit monthly mode can confirm a closed aggregate."""
    if df.empty:
        return df.copy(), {
            "grain": "monthly", "data_cutoff": None, "excluded_month": None,
            "latest_complete_month": None, "excluded_month_calendar_days": None,
            "excluded_month_total_days": None, "excluded_month_calendar_progress": None,
            "exclusion_reason": None,
        }
    is_auto = grain == "auto"
    selected_grain = infer_date_grain(df) if is_auto else grain
    if selected_grain not in {"monthly", "daily"}:
        raise ValueError("grain must be auto, monthly or daily")

    date_col = "date" if "date" in df.columns else "month"
    cutoff = pd.to_datetime(df[date_col], errors="coerce").max()
    latest_month = pd.Timestamp(df["month"].max()).to_period("M").to_timestamp()
    reference_date = pd.Timestamp.today().normalize() if today is None else pd.Timestamp(today).normalize()
    excluded_month = None
    exclusion_reason = None
    filtered = df.copy()

    if pd.notna(cutoff):
        cutoff_day = pd.Timestamp(cutoff).normalize()
        month_end = latest_month + pd.offsets.MonthEnd(0)
        month_is_partial = cutoff_day < month_end.normalize()
        current_month_is_ambiguous = (
            is_auto
            and latest_month.to_period("M") == reference_date.to_period("M")
            and month_is_partial
        )
        if (selected_grain == "daily" and month_is_partial) or current_month_is_ambiguous:
            excluded_month = latest_month
            exclusion_reason = (
                "自动识别下当月月初日期无法证明整月已结账，按保守口径剔除"
                if current_month_is_ambiguous
                else "日度数据截止日早于月末，剔除未完整月份"
            )
            filtered = filtered[filtered["month"] < latest_month].copy()

    excluded_days = int(pd.Timestamp(cutoff).day) if excluded_month is not None and pd.notna(cutoff) else None
    excluded_total_days = int((excluded_month + pd.offsets.MonthEnd(0)).day) if excluded_month is not None else None
    calendar_progress = (
        min(excluded_days / excluded_total_days, 1.0)
        if excluded_days is not None and excluded_total_days else None
    )
    complete_month = pd.Timestamp(filtered["month"].max()) if not filtered.empty else None
    return filtered, {
        "grain": selected_grain,
        "data_cutoff": pd.Timestamp(cutoff) if pd.notna(cutoff) else None,
        "excluded_month": excluded_month,
        "latest_complete_month": complete_month,
        "excluded_month_calendar_days": excluded_days,
        "excluded_month_total_days": excluded_total_days,
        "excluded_month_calendar_progress": calendar_progress,
        "exclusion_reason": exclusion_reason,
    }


def duplicate_key_diagnostics(df: pd.DataFrame) -> dict:
    """Separate exact duplicate rows from same-natural-key records needing review."""
    candidates = [
        "date", "transaction_id", "bank_id", "bank", "province", "branch_id", "branch",
        "product_id", "product", "customer_segment", "customer_age_band",
        "customer_asset_band", "risk_tolerance", "customer_source",
    ]
    keys = []
    normalized = df.copy()
    for column in candidates:
        if column not in normalized.columns:
            continue
        values = normalized[column]
        if pd.api.types.is_object_dtype(values) or pd.api.types.is_string_dtype(values):
            values = values.astype("string").str.strip().replace("", pd.NA)
            normalized[column] = values
        if values.notna().any():
            keys.append(column)

    exact_duplicated_mask = df.duplicated(keep=False) if not df.empty else pd.Series(dtype=bool)
    exact_excess_mask = df.duplicated(keep="first") if not df.empty else pd.Series(dtype=bool)
    if df.empty or not keys:
        return {
            "key_columns": keys, "duplicate_key_count": 0,
            "duplicate_rows": int(exact_duplicated_mask.sum()),
            "excess_rows": int(exact_excess_mask.sum()),
            "exact_duplicate_rows": int(exact_duplicated_mask.sum()),
            "exact_duplicate_excess_rows": int(exact_excess_mask.sum()),
            "business_duplicate_rows": 0,
            "business_duplicate_excess_rows": 0,
        }

    business_duplicated_mask = normalized.duplicated(subset=keys, keep=False)
    business_excess_mask = normalized.duplicated(subset=keys, keep="first")
    duplicate_keys = (
        normalized.loc[business_duplicated_mask, keys].drop_duplicates().shape[0]
        if business_duplicated_mask.any() else 0
    )
    exact_duplicate_rows = int(exact_duplicated_mask.sum())
    exact_duplicate_excess_rows = int(exact_excess_mask.sum())
    return {
        "key_columns": keys,
        "duplicate_key_count": int(duplicate_keys),
        # Backward-compatible duplicate_rows now means exact full-row duplicates only.
        "duplicate_rows": exact_duplicate_rows,
        "excess_rows": exact_duplicate_excess_rows,
        "exact_duplicate_rows": exact_duplicate_rows,
        "exact_duplicate_excess_rows": exact_duplicate_excess_rows,
        "business_duplicate_rows": int(business_duplicated_mask.sum()),
        "business_duplicate_excess_rows": int(business_excess_mask.sum()),
    }


def aum_bridge_reconciliation(df: pd.DataFrame) -> dict:
    """Reconcile end AUM and compare begin AUM with the prior month's end snapshot."""
    required = {
        "begin_aum", "net_flow", "investment_pnl", "other_aum_adjustments", "end_aum"
    }
    missing = sorted(required.difference(df.columns))
    empty_result = {
        "available": False, "missing_fields": missing,
        "difference": np.nan, "observed_end_aum": np.nan,
        "reconciled_end_aum": np.nan, "begin_vs_previous_end_delta": None,
    }
    valid = all(
        column in df.columns and pd.to_numeric(df[column], errors="coerce").notna().any()
        for column in required
    )
    if df.empty or not valid:
        return empty_result

    latest = pd.Timestamp(df["month"].max()).to_period("M").to_timestamp()
    current = df[pd.to_datetime(df["month"]).dt.to_period("M").dt.to_timestamp() == latest].copy()
    numeric = {
        column: pd.to_numeric(current[column], errors="coerce")
        for column in required
    }
    complete_mask = pd.concat(numeric, axis=1).notna().all(axis=1)
    if not complete_mask.all():
        return {
            **empty_result, "missing_fields": [],
            "complete_rows": int(complete_mask.sum()),
            "total_rows": int(len(current)),
        }

    current = current.loc[complete_mask].copy()
    begin = float(pd.to_numeric(current["begin_aum"]).sum())
    flow = float(pd.to_numeric(current["net_flow"]).sum())
    pnl = float(pd.to_numeric(current["investment_pnl"]).sum())
    other = float(pd.to_numeric(current["other_aum_adjustments"]).sum())
    observed = float(pd.to_numeric(current["end_aum"]).sum())
    reconciled = begin + flow + pnl + other

    # Compare only when the prior and current snapshots have a one-to-one, identical
    # business grain. If keys differ, records duplicate, or coverage changes, return None.
    key_candidates = [
        "bank_id", "bank", "province", "branch_id", "branch",
        "product_id", "product", "customer_segment", "customer_age_band",
        "customer_asset_band", "risk_tolerance", "customer_source",
    ]
    key_columns = [column for column in key_candidates if column in df.columns]
    previous_month = latest - pd.DateOffset(months=1)
    previous = df[
        pd.to_datetime(df["month"]).dt.to_period("M").dt.to_timestamp() == previous_month
    ].copy()
    begin_vs_previous_end_delta = None
    if key_columns and not previous.empty:
        current_keys = current[key_columns].copy()
        previous_keys = previous[key_columns].copy()
        for column in key_columns:
            current_keys[column] = current_keys[column].astype("string").fillna("<NULL>")
            previous_keys[column] = previous_keys[column].astype("string").fillna("<NULL>")
        current_keys = current_keys.astype(str)
        previous_keys = previous_keys.astype(str)
        current_keys_tuple = list(map(tuple, current_keys.to_numpy()))
        previous_keys_tuple = list(map(tuple, previous_keys.to_numpy()))
        current_unique = len(set(current_keys_tuple)) == len(current_keys_tuple)
        previous_unique = len(set(previous_keys_tuple)) == len(previous_keys_tuple)
        same_coverage = set(current_keys_tuple) == set(previous_keys_tuple)
        previous_end = pd.to_numeric(previous["end_aum"], errors="coerce")
        previous_complete = bool(previous_end.notna().all())
        if current_unique and previous_unique and same_coverage and previous_complete:
            prior_by_key = dict(zip(previous_keys_tuple, previous_end.astype(float).tolist()))
            prior_matched = np.array([prior_by_key[key] for key in current_keys_tuple], dtype=float)
            current_begin = pd.to_numeric(current["begin_aum"], errors="coerce").to_numpy(dtype=float)
            begin_vs_previous_end_delta = float(np.sum(current_begin - prior_matched))

    return {
        "available": True, "missing_fields": [],
        "begin_aum": begin, "net_flow": flow,
        "investment_pnl": pnl, "other_aum_adjustments": other,
        "observed_end_aum": observed,
        "reconciled_end_aum": reconciled,
        "difference": observed - reconciled,
        "begin_vs_previous_end_delta": begin_vs_previous_end_delta,
        "complete_rows": int(complete_mask.sum()),
        "latest_month": latest,
        "previous_month": previous_month,
        "comparison_key_columns": key_columns,
    }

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
    """Concentration, quality and management-capability indicators."""
    if df.empty:
        return {}
    banks = df.groupby("bank", dropna=False).sales_amount.sum().sort_values(ascending=False)
    total_sales = float(df.sales_amount.sum())
    bank_shares = banks / total_sales if total_sales else banks * 0
    product_mix = df.groupby("product_type", dropna=False).sales_amount.sum()
    product_share = product_mix / float(product_mix.sum()) if float(product_mix.sum()) else product_mix * 0
    branch_perf = organization_performance(df).sort_values("sales_amount", ascending=False)
    branch_shares = branch_perf.sales_share if not branch_perf.empty else pd.Series(dtype=float)

    recent_month = pd.Timestamp(df.month.max()).to_period("M").to_timestamp()
    recent = df[df.month == recent_month]
    prev = df[df.month == recent_month - pd.DateOffset(months=1)]
    same_month_last_year = df[df.month == recent_month - pd.DateOffset(years=1)]
    recent_sales = float(recent.sales_amount.sum())
    prev_sales = float(prev.sales_amount.sum())
    prior_year_sales = float(same_month_last_year.sales_amount.sum())

    customer_fields_present = [
        c for c in CUSTOMER_DIMENSIONS if c in df.columns and df[c].notna().any()
    ]
    resource_cost_fields = [
        c for c in ["channel_cost", "activity_cost", "sales_cost"]
        if c in df.columns and df[c].notna().any()
    ]
    customer_count_available = (
        "customer_count" in df.columns and df["customer_count"].notna().any()
    )
    customer_aum_available = (
        "customer_asset_aum" in df.columns and df["customer_asset_aum"].notna().any()
    )
    return {
        "top_bank": str(banks.index[0]) if len(banks) else "—",
        "bank_count": int(banks.shape[0]),
        "top_bank_share": float(bank_shares.iloc[0]) if len(bank_shares) else 0.0,
        "top3_bank_share": float(bank_shares.head(3).sum()) if len(bank_shares) else 0.0,
        "bank_hhi": float((bank_shares ** 2).sum()),
        "bank_concentration_informative": bool(len(banks) > 1),
        "bank_hhi_threshold": (1.5 / len(banks)) if len(banks) > 1 else np.nan,
        "top3_branch_share": float(branch_shares.head(3).sum()) if len(branch_shares) else 0.0,
        "branch_hhi": float((branch_shares ** 2).sum()) if len(branch_shares) else 0.0,
        "branch_concentration_informative": bool(len(branch_perf) > 1),
        "branch_hhi_threshold": (1.5 / len(branch_perf)) if len(branch_perf) > 1 else np.nan,
        "top3_branch_share_informative": bool(len(branch_perf) >= 6),
        "active_branch_count": int(len(branch_perf)),
        "average_sales_per_active_branch": (
            float(branch_perf.sales_amount.sum() / len(branch_perf)) if len(branch_perf) else 0.0
        ),
        "product_hhi": float((product_share ** 2).sum()),
        "top_product_share": float(product_share.max()) if len(product_share) else 0.0,
        "net_flow_rate": _safe_div(float(df.net_flow.sum()), total_sales),
        "redemption_rate": _safe_div(float(df.redemption_amount.sum()), total_sales),
        "latest_month": recent_month,
        "latest_month_sales": recent_sales,
        "previous_month_sales": prev_sales,
        "latest_month_mom": recent_sales / prev_sales - 1 if prev_sales > 0 else np.nan,
        "latest_month_yoy": recent_sales / prior_year_sales - 1 if prior_year_sales > 0 else np.nan,
        "customer_fields_present": customer_fields_present,
        "customer_count_available": customer_count_available,
        "customer_aum_available": customer_aum_available,
        "resource_cost_available": bool(resource_cost_fields),
        "resource_cost_fields": resource_cost_fields,
    }

def management_watchlist(df: pd.DataFrame) -> pd.DataFrame:
    """Rank a concise list of management attention items using explicit review thresholds."""
    m = management_metrics(df)
    if not m:
        return pd.DataFrame()
    branch_performance = organization_performance(df).sort_values(
        "sales_amount", ascending=False
    )
    branch_shares = (
        branch_performance["sales_share"]
        if not branch_performance.empty else pd.Series(dtype=float)
    )
    items = []

    def add(priority, theme, finding, management_action, monitor, reason):
        items.append({
            "优先级": priority, "关注事项": theme, "当前信号": finding,
            "管理动作": management_action, "下期监控指标": monitor, "判断依据": reason,
        })

    if m["net_flow_rate"] < 0:
        add("P1", "资金留存与赎回",
            f"全样本净流入率为 {m['net_flow_rate']:.1%}",
            "按总行、产品和客群拆解净流出来源，优先安排存量客户陪伴和赎回原因回访",
            "净流入率、赎回率、期末保有变化、持有期限",
            "累计净流入为负，销售规模不能代表保有质量")
    if m["redemption_rate"] >= 0.90:
        add("P1", "高赎回压力",
            f"累计赎回额 / 销售额为 {m['redemption_rate']:.1%}",
            "拆解赎回集中银行、产品和客群，核实业绩、到期、资金用途和客户体验原因",
            "赎回率、净流入率、赎回集中度、大额赎回预警",
            "赎回额相对销售额偏高；阈值需结合业务品类校准")
    if (
        m["bank_concentration_informative"]
        and m["bank_hhi"] >= m["bank_hhi_threshold"]
    ):
        priority = "P1" if m["top_bank_share"] >= 0.60 else "P2"
        add(priority, "合作银行集中度",
            f"总行HHI={m['bank_hhi']:.2f}，最大一家贡献 {m['top_bank_share']:.1%}，"
            f"前三家占比 {m['top3_bank_share']:.1%}（总行样本 {m['bank_count']} 家）",
            "制定核心总行维护计划，同时培育第二梯队；对单一总行依赖较高时准备合作条件变化预案",
            "总行HHI、最大一家和前三家销售 / 净流入 / 保有贡献，第二梯队贡献",
            f"总行HHI高于样本量调整阈值 {m['bank_hhi_threshold']:.2f}（均匀分布基准的1.5倍）")
    if (
        m["branch_concentration_informative"]
        and m["branch_hhi"] >= m["branch_hhi_threshold"]
    ):
        add("P2", "分支行贡献集中",
            f"分支行 HHI={m['branch_hhi']:.2f}，最大分支行贡献 {branch_shares.iloc[0]:.1%}，"
            f"前三家占比 {m['top3_branch_share']:.1%}（有效分支 {m['active_branch_count']} 家）",
            "复盘头部分支行的客群、产品和人员打法，并检查其增长能否复制；避免业绩过度依赖个别网点",
            "分支行 HHI、最大分支行 / 前三家贡献、活跃网点率、单网点净流入",
            f"分支行 HHI 高于样本量调整阈值 {m['branch_hhi_threshold']:.2f}（均匀分布基准的1.5倍）")
    if m["product_hhi"] >= 0.35 or m["top_product_share"] >= 0.60:
        add("P2", "产品结构集中",
            f"产品类型 HHI={m['product_hhi']:.2f}，最大类型占比 {m['top_product_share']:.1%}",
            "检查集中原因、银行准入和客群需求，确定是否需要补齐产品梯队；不以平均铺产品代替适配",
            "产品类型销售 / 净流入 / 保有份额、可售产品覆盖、产品赎回率",
            "集中度高会提高对单一产品类型的依赖")
    if pd.notna(m["latest_month_yoy"]) and m["latest_month_yoy"] <= -0.20:
        add("P1", "最新月销售同比下降",
            f"最新月份销售同比下降 {abs(m['latest_month_yoy']):.1%}",
            "按总行、分支行、产品和客群拆解下降来源，区分市场变化、去年高基数、产品业绩和渠道活动",
            "销售同比、净流入同比、重点对象贡献、赎回率",
            "同比降幅超过20%触发管理复核；该阈值应结合部门历史波动校准")
    elif pd.notna(m["latest_month_mom"]) and m["latest_month_mom"] <= -0.15:
        add("P2", "最新月销售环比下降",
            f"最新月份销售环比下降 {abs(m['latest_month_mom']):.1%}",
            "先核实季节性、月内确认节奏和上月活动基数，再拆解银行、分支行和产品",
            "销售环比、同月同比、重点机构贡献",
            "环比下降15%作为观察阈值，不单独等同经营恶化")
    if not m["customer_fields_present"]:
        add("P2", "客群数据缺口",
            "当前经营数据没有客群分类字段",
            "补充经授权的聚合客群规模、资产分层、风险偏好、来源和客户活跃数据",
            "客群数、客群保有、客群净流入、分层转化",
            "缺少客群维度，无法验证深耕客群和客户渗透空间")
    elif not m["customer_count_available"]:
        add("P2", "客群规模口径不完整",
            "已有客群标签或销售记录，但缺少客户人数快照",
            "补充客群客户数、活跃客户数和新增客户数；具备可触达客群分母后再计算渗透率",
            "客户人数占比、活跃率、新增客户、客群保有、客群渗透率（具备分母后）",
            "只有客群标签和销售额不能计算客户占比或渗透率")
    elif not m["customer_aum_available"]:
        add("P2", "客群资产口径不完整",
            "有客群人数，但没有客群资产保有快照",
            "补充按客群 / 月 / 组织汇总的资产保有，并明确跨产品去重方式",
            "客群资产占比、单客资产、客群净流入和保有变化",
            "缺少客群资产分布，无法比较客群资产深度")
    if not m["resource_cost_available"]:
        add("P2", "资源投入产出不可衡量",
            "未提供有效的渠道费用、活动成本或销售成本数值",
            "对重点试点记录渠道费用、活动成本、人力工时和有效客户数，再计算单位成本产出",
            "单位获客成本、单位净流入成本、单网点产出、投入产出比",
            "仅凭销售额无法判断渠道经营利润和资源效率")
    if not items:
        add("P2", "保持经营质量",
            "当前规则未触发明显集中或净流出预警",
            "按月复盘销售、净流入、保有、产品与客群结构，不以单月冲量代替持续经营",
            "同比、环比、净流入率、重点对象执行进度",
            "规则未触发不代表不存在潜在风险")
    priority_rank = {"P1": 0, "P2": 1, "P3": 2}
    return pd.DataFrame(items).assign(
        _rank=lambda x: x["优先级"].map(priority_rank)
    ).sort_values(["_rank", "关注事项"]).drop(columns="_rank").reset_index(drop=True)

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


def product_quality_opportunities(
    df: pd.DataFrame,
    low_share_threshold: float = 0.15,
    net_flow_uplift_threshold: float = 0.05,
    min_active_months: int = 3,
) -> pd.DataFrame:
    """Find low-sales-share product types with meaningfully stronger net-flow rates."""
    if df.empty or "product_type" not in df.columns:
        return pd.DataFrame()
    grouped = df.groupby("product_type", as_index=False, dropna=False).agg(
        sales_amount=("sales_amount", "sum"),
        net_flow=("net_flow", "sum"),
        active_months=("month", "nunique"),
    )
    total_sales = float(grouped["sales_amount"].sum())
    overall_rate = _safe_div(float(grouped["net_flow"].sum()), total_sales)
    grouped["sales_share"] = grouped["sales_amount"] / total_sales if total_sales > 0 else 0.0
    grouped["net_flow_rate"] = grouped.apply(
        lambda row: _safe_div(float(row.net_flow), float(row.sales_amount)), axis=1
    )
    grouped["net_flow_rate_uplift"] = grouped["net_flow_rate"] - overall_rate
    grouped["overall_net_flow_rate"] = overall_rate
    candidates = grouped[
        (grouped["sales_amount"] > 0)
        & (grouped["sales_share"] <= low_share_threshold)
        & (grouped["net_flow_rate_uplift"] >= net_flow_uplift_threshold)
        & (grouped["active_months"] >= min_active_months)
    ].copy()
    candidates["screening_rule"] = (
        f"销售占比不高于{low_share_threshold:.0%}、净流入率高于整体至少"
        f"{net_flow_uplift_threshold:.0%}、有效观察至少{min_active_months}个月"
    )
    candidates["interpretation_boundary"] = (
        "这是已发生销售与净流入的质量线索，不等于市场需求、产品适配或可实现增长空间；"
        "需继续核验准入、可售网点、客户风险偏好和资源成本。"
    )
    return candidates.sort_values(
        ["net_flow_rate_uplift", "sales_amount"], ascending=[False, False]
    ).reset_index(drop=True)


def channel_roi_by_bank(
    roi_df: pd.DataFrame,
    start_date: pd.Timestamp | str | None = None,
    end_date: pd.Timestamp | str | None = None,
) -> pd.DataFrame:
    """Aggregate a validated, uniquely identified channel contribution ledger to bank level."""
    if roi_df.empty or "bank" not in roi_df.columns:
        return pd.DataFrame()
    active = roi_df.copy()
    if "period" not in active.columns:
        if "period_end" not in active.columns:
            return pd.DataFrame()
        active["period"] = pd.to_datetime(active["period_end"], errors="coerce").dt.to_period("M").dt.to_timestamp()
    if start_date is not None:
        start = pd.Timestamp(start_date).to_period("M").to_timestamp()
        active = active[active["period"] >= start]
    if end_date is not None:
        end = pd.Timestamp(end_date).to_period("M").to_timestamp()
        active = active[active["period"] <= end]
    if active.empty:
        return pd.DataFrame()

    income_column = "fund_channel_management_fee_income"
    cost_columns = [
        "distribution_commission_cost", "channel_cost", "activity_cost",
        "sales_cost", "staff_cost",
    ]
    required = [income_column, *cost_columns]
    if any(column not in active.columns for column in required):
        return pd.DataFrame()

    grouped = active.groupby("bank", as_index=False, dropna=False).agg(
        attributed_management_fee_income=(income_column, "sum"),
        distribution_commission_cost=("distribution_commission_cost", "sum"),
        channel_cost=("channel_cost", "sum"),
        activity_cost=("activity_cost", "sum"),
        sales_cost=("sales_cost", "sum"),
        staff_cost=("staff_cost", "sum"),
        cost_record_count=("cost_record_id", "nunique"),
    )
    grouped["total_cost"] = grouped[cost_columns].sum(axis=1)
    grouped["net_contribution"] = (
        grouped["attributed_management_fee_income"] - grouped["total_cost"]
    )
    grouped["channel_roi"] = np.where(
        grouped["total_cost"] > 0,
        grouped["net_contribution"] / grouped["total_cost"],
        np.nan,
    )
    grouped["period_start"] = active["period"].min()
    grouped["period_end"] = active["period"].max()
    grouped["roi_interpretation_boundary"] = (
        "基金公司渠道归因管理费收入减渠道成本后的净贡献 / 总成本；"
        "不是合作银行中收，也不包含未归因收入或未计量成本。"
    )
    return grouped.sort_values(
        ["channel_roi", "net_contribution"], ascending=[False, False], na_position="last"
    ).reset_index(drop=True)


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



def product_channel_fit(df: pd.DataFrame) -> pd.DataFrame:
    """Screen observed bank × product-type operating combinations; not true demand fit."""
    required = {"bank", "product_type", "month", "sales_amount", "redemption_amount", "net_flow", "end_aum"}
    if df.empty or not required.issubset(df.columns):
        return pd.DataFrame()

    keys = ["bank", "product_type"]
    out = df.groupby(keys, as_index=False, dropna=False).agg(
        sales_amount=("sales_amount", "sum"),
        redemption_amount=("redemption_amount", "sum"),
        net_flow=("net_flow", "sum"),
        active_months=("month", "nunique"),
    )

    # Count complete organization paths, not branch names alone.
    org_columns = [c for c in _org_keys(df) if c not in keys]
    if org_columns:
        branch_counts = (
            df[[*keys, *org_columns]].drop_duplicates()
            .groupby(keys, as_index=False, dropna=False).size()
            .rename(columns={"size": "active_branch_count"})
        )
        out = out.merge(branch_counts, on=keys, how="left")
    else:
        out["active_branch_count"] = 0

    latest = _latest_aum_rows(df)
    aum = latest.groupby(keys, as_index=False, dropna=False)["end_aum"].sum().rename(
        columns={"end_aum": "latest_aum"}
    )
    out = out.merge(aum, on=keys, how="left")

    bank_totals = df.groupby("bank", as_index=False, dropna=False).agg(
        bank_sales=("sales_amount", "sum"),
        bank_net_flow=("net_flow", "sum"),
    )
    out = out.merge(bank_totals, on="bank", how="left")
    out["sales_share_in_bank"] = np.where(
        out.bank_sales > 0, out.sales_amount / out.bank_sales, np.nan
    )
    out["bank_net_flow_rate"] = np.where(
        out.bank_sales > 0, out.bank_net_flow / out.bank_sales, np.nan
    )
    out["net_flow_rate"] = np.where(
        out.sales_amount > 0, out.net_flow / out.sales_amount, np.nan
    )
    out["redemption_rate"] = np.where(
        out.sales_amount > 0, out.redemption_amount / out.sales_amount, np.nan
    )

    latest_month = pd.Timestamp(df.month.max()).to_period("M").to_timestamp()
    recent_start = latest_month - pd.DateOffset(months=11)
    prior_start = recent_start - pd.DateOffset(months=12)
    recent = (
        df[df.month.between(recent_start, latest_month)]
        .groupby(keys, as_index=False, dropna=False)["sales_amount"].sum()
        .rename(columns={"sales_amount": "recent_12m_sales"})
    )
    prior = (
        df[df.month.between(prior_start, recent_start - pd.DateOffset(months=1))]
        .groupby(keys, as_index=False, dropna=False)["sales_amount"].sum()
        .rename(columns={"sales_amount": "prior_12m_sales"})
    )
    out = out.merge(recent, on=keys, how="left").merge(prior, on=keys, how="left")
    out[["recent_12m_sales", "prior_12m_sales"]] = out[
        ["recent_12m_sales", "prior_12m_sales"]
    ].fillna(0)
    out["sales_growth_12m"] = np.where(
        out.prior_12m_sales > 0,
        out.recent_12m_sales / out.prior_12m_sales - 1,
        np.nan,
    )

    signals = []
    actions = []
    for row in out.itertuples(index=False):
        share = float(row.sales_share_in_bank) if pd.notna(row.sales_share_in_bank) else 0.0
        flow_rate = float(row.net_flow_rate) if pd.notna(row.net_flow_rate) else np.nan
        bank_flow_rate = float(row.bank_net_flow_rate) if pd.notna(row.bank_net_flow_rate) else np.nan
        if int(row.active_months) < 3:
            signal = "样本偏少｜暂不判断"
            action = "先连续观察至少3个月的销售、赎回和净流入，再判断是否扩大或调整"
        elif share >= 0.20 and pd.notna(flow_rate) and flow_rate <= 0:
            signal = "规模贡献较高｜净流入承压"
            action = "优先拆解该组合的赎回来源、客户持有行为和产品表现，先修复资金质量"
        elif share >= 0.20 and pd.notna(flow_rate) and flow_rate > 0:
            signal = "核心经营组合｜净流入为正"
            action = "维护现有准入和重点网点，复盘有效客群与销售打法，关注保有持续性"
        elif (
            pd.notna(flow_rate) and pd.notna(bank_flow_rate)
            and flow_rate >= bank_flow_rate + 0.05
        ):
            signal = "补充组合候选｜净流入率领先本行"
            action = "核验产品准入、客群需求和风险适配后做小范围试点，不直接推断为未开发市场"
        else:
            signal = "经营表现待验证"
            action = "结合可售产品清单、客户需求、产品业绩和网点覆盖，判断是需求不足还是渠道限制"

        signals.append(signal)
        actions.append(action)

    out["operating_signal"] = signals
    out["suggested_action"] = actions
    out["interpretation_boundary"] = (
        "仅依据已发生销售、赎回、净流入、保有和活跃组织路径形成经营线索；"
        "不是客户需求、产品适当性或市场潜力的直接测量"
    )
    return out.sort_values(
        ["bank", "sales_share_in_bank", "sales_amount"],
        ascending=[True, False, False],
    ).reset_index(drop=True)

def opportunity_levers(df: pd.DataFrame, dimension: str = "bank") -> pd.DataFrame:
    """Create object-specific growth levers using segment, channel, product and retention evidence."""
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
    customer_dimension_order = [
        "customer_segment", "customer_asset_band", "customer_age_band",
        "risk_tolerance", "customer_source",
    ]
    customer_dimensions = [
        c for c in customer_dimension_order
        if c in df.columns and df[c].notna().any()
    ]

    for entity, part in df.groupby(dimension, dropna=False):
        sales = float(part.sales_amount.sum())
        net = float(part.net_flow.sum())
        redemption = float(part.redemption_amount.sum())
        flow_rate = net / sales if sales > 0 else np.nan
        redemption_rate = redemption / sales if sales > 0 else np.nan
        paths = part[org_columns].drop_duplicates().shape[0] if org_columns else 0
        recent = scenario_reference(part)
        growth = recent.get("sales_yoy", np.nan)

        mix = part.groupby("product_type").sales_amount.sum()
        mix_share = mix / float(mix.sum()) if float(mix.sum()) else mix * 0
        hhi = float((mix_share ** 2).sum())
        max_share = float(mix_share.max()) if len(mix_share) else 0.0
        product_perf = part.groupby("product_type", dropna=False).agg(
            type_sales=("sales_amount", "sum"),
            type_net=("net_flow", "sum"),
            type_redemption=("redemption_amount", "sum"),
        )
        if not product_perf.empty:
            product_perf["sales_share"] = product_perf.type_sales / max(sales, 1.0)
            product_perf["net_flow_rate"] = np.where(
                product_perf.type_sales > 0,
                product_perf.type_net / product_perf.type_sales,
                np.nan,
            )
        product_candidate = None
        if len(product_perf) > 1:
            candidates = product_perf[
                (product_perf.sales_share <= 0.30)
                & (product_perf.net_flow_rate > (flow_rate + 0.05 if pd.notna(flow_rate) else 0.05))
            ].sort_values("net_flow_rate", ascending=False)
            if not candidates.empty:
                product_candidate = candidates.iloc[0]

        if customer_dimensions:
            customer_field = customer_dimensions[0]
            customer_perf = customer_segment_performance(part, customer_field)
            if len(customer_perf) >= 2:
                best_net = customer_perf.sort_values("net_flow_rate", ascending=False).iloc[0]
                if "customer_count" in customer_perf and customer_perf.customer_count.notna().any():
                    count_total = float(customer_perf.customer_count.fillna(0).sum())
                    customer_perf["customer_share"] = (
                        customer_perf.customer_count / count_total if count_total > 0 else np.nan
                    )
                    customer_perf["sales_per_customer_index"] = np.where(
                        customer_perf.customer_share > 0,
                        customer_perf.sales_share / customer_perf.customer_share,
                        np.nan,
                    )
                    mismatch = customer_perf[
                        (customer_perf.customer_share >= 0.15)
                        & (customer_perf.sales_per_customer_index < 0.85)
                    ].sort_values("sales_per_customer_index")
                    if not mismatch.empty:
                        candidate = mismatch.iloc[0]
                        customer_fact = (
                            f"{customer_field}={candidate[customer_field]}：客户数占比 "
                            f"{candidate.customer_share:.1%}，销售贡献占比 {candidate.sales_share:.1%}；"
                            "销售贡献低于客户人数占比，属于待核查的经营差异"
                        )
                        customer_action = (
                            f"围绕“{candidate[customer_field]}”核查产品适配、客户活跃和服务覆盖；"
                            "通过客户需求访谈、分层投教和产品组合试点验证差异原因，不直接认定为未渗透市场"
                        )
                    else:
                        candidate = customer_perf.sort_values("sales_share", ascending=False).iloc[0]
                        customer_fact = (
                            f"{customer_field}中“{candidate[customer_field]}”销售贡献最高 "
                            f"（{candidate.sales_share:.1%}）；当前未发现明显的客户人数 / 销售贡献错配"
                        )
                        customer_action = (
                            f"维护“{candidate[customer_field]}”现有客户和转化来源，"
                            "再从有客户规模且销售贡献相对偏低的分层中筛选试点"
                        )
                    customer_kpi = "客户数占比、销售贡献占比、活跃率、客群净流入、客群保有、分层转化率"
                    customer_gate = (
                        "客户数为最新聚合快照、销售额为期间流量；销售贡献 / 客户占比只用于筛查，"
                        "还需控制客群资产差异、适当性和可触达分母"
                    )
                else:
                    customer_fact = (
                        f"{customer_field}中“{best_net[customer_field]}”净流入率最高 "
                        f"（{best_net.net_flow_rate:.1%}），销售贡献 {best_net.sales_share:.1%}；"
                        "目前只有销售和资金流数据"
                    )
                    customer_action = (
                        f"先维护“{best_net[customer_field]}”的现有转化和净流入质量，"
                        "同时补充客户人数、活跃客户和客群资产快照，再判断是否存在客群深耕空间"
                    )
                    customer_kpi = "客群销售份额、净流入率、客户人数、活跃率、客群保有"
                    customer_gate = "缺少客户人数 / 资产分母，不能推导客户渗透率或客均产出"
                records.append({
                    dimension: entity, "发力方向": "客群深耕", "建议优先级": "P1" if "错配" in customer_fact else "P2",
                    "经营依据": customer_fact,
                    "具体动作": customer_action,
                    "核心监控指标": customer_kpi,
                    "前置条件": customer_gate + "；仅使用经授权的聚合客群数据",
                })
            else:
                records.append({
                    dimension: entity, "发力方向": "客群深耕（样本不足）", "建议优先级": "P2",
                    "经营依据": f"仅识别到一个 {customer_field} 类别，无法进行同组分层对比",
                    "具体动作": "补齐稳定的客群分类和月末聚合客户数据，再比较不同客群的销售、净流入和保有贡献",
                    "核心监控指标": "客群分类完整率、客群人数、活跃客户、客群资产、分层净流入",
                    "前置条件": "需要至少两个可比客群类别及一致统计口径",
                })
        else:
            records.append({
                dimension: entity, "发力方向": "客群深耕（待补数据）", "建议优先级": "P2",
                "经营依据": "缺少客群分类和客群规模字段，不能判断哪类客户存在渗透空间",
                "具体动作": "补充经授权的聚合客群数量、资产层级、风险偏好、客户来源和活跃客户字段",
                "核心监控指标": "客群字段完整率、客户数、客群净流入、客群保有、分层转化率",
                "前置条件": "先补充脱敏聚合数据，禁止使用客户姓名、证件号、手机号等直接身份信息",
            })

        if paths < median_branches:
            channel_why = (
                f"当前有销售的组织路径 {paths} 个，低于所选同组中位数 {median_branches:.0f} 个；"
                "这只是已实现覆盖差距，不代表仍有可售空白网点"
            )
            channel_action = "先取得银行有效可售网点 / 产品准入清单；按客群基础、客户经理覆盖和历史转化选择少量网点试点，达到单网点净流入门槛后再复制"
            channel_priority = "P1"
        else:
            if not part.empty:
                branch_perf = organization_performance(part).sort_values("sales_amount", ascending=False)
            else:
                branch_perf = pd.DataFrame()
            top_branch = branch_perf.iloc[0] if not branch_perf.empty else None
            channel_why = (
                f"当前已发生销售的组织路径 {paths} 个，不宜只追求铺点；"
                + (
                    f"最高销售分支行贡献 {top_branch.sales_share:.1%}，可进一步拆解头部打法"
                    if top_branch is not None else "需查看网点产出差异"
                )
            )
            channel_action = "复制高产网点中经验证的产品、客群和客户经理打法；对持续低产网点先诊断原因，再决定培训、活动或退出资源"
            channel_priority = "P2"
        records.append({
            dimension: entity, "发力方向": "渠道扩展与网点提效", "建议优先级": channel_priority,
            "经营依据": channel_why,
            "具体动作": channel_action,
            "核心监控指标": "有效可售网点数、活跃网点率、单网点销售、单网点净流入、试点转化率",
            "前置条件": "必须取得银行可售网点 / 准入 / 客户经理覆盖资料；当前活跃路径不等于全部可拓展网点",
        })

        if product_candidate is not None:
            product_name = str(product_candidate.name)
            product_why = (
                f"{product_name}销售占比仅 {product_candidate.sales_share:.1%}，"
                f"净流入率 {product_candidate.net_flow_rate:.1%} 高于对象整体 {flow_rate:.1%}；"
                "可作为产品结构试点线索"
            )
            product_action = (
                f"核实{product_name}的准入、客群适配和业绩竞争力；在匹配的银行 / 客群小范围测试，"
                "以新增净流入和保有贡献而非销售额决定是否扩大"
            )
            product_priority = "P1"
        elif hhi >= 0.35 or max_share >= 0.60:
            product_why = f"产品类型 HHI={hhi:.2f}，最大类型占比 {max_share:.1%}，当前结构较集中"
            product_action = "先定位集中来自客户需求、银行准入还是产品业绩；补齐互补产品货架并做适配性试点，不以平均铺产品作为目标"
            product_priority = "P1"
        elif len(product_perf) <= 1:
            product_why = "当前对象样本只覆盖一种产品类型，无法从现有销售数据判断结构优化方向"
            product_action = "取得银行产品准入和客群需求清单后，再判断是否需要补齐其他品类"
            product_priority = "P2"
        else:
            product_why = f"产品类型 HHI={hhi:.2f}，最大类型占比 {max_share:.1%}，当前集中度未触发预警"
            product_action = "结合客群需求和外部市场环境，优先测试净流入质量较好且准入完整的补充品类"
            product_priority = "P2"
        records.append({
            dimension: entity, "发力方向": "优化产品结构", "建议优先级": product_priority,
            "经营依据": product_why,
            "具体动作": product_action,
            "核心监控指标": "各类型销售 / 净流入 / 保有占比、产品覆盖、单产品赎回率",
            "前置条件": "需要产品准入清单、产品业绩与风险等级、客户需求证据和适当性审核",
        })

        if net < 0 or (pd.notna(flow_rate) and flow_rate < 0.05):
            retention_why = (
                f"累计净流入 {net:,.0f}，净流入率 {flow_rate:.1%}"
                if pd.notna(flow_rate) else "销售基数为零，无法计算净流入率"
            )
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
    ).round(0)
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
    out["score_method"] = "当前筛选同组分位数评分；规模差距25% + 增长动能30% + 净流入质量30% + 覆盖差距15%；不可跨期直接比较"
    out["limitations"] = "未纳入外部市场容量、客户资产、银行准入、实际可售网点、产品适配和资源成本"
    out["hard_gate_status"] = "待人工核验：产品可售、适当性、合规、银行准入及数据权限"
    return out.sort_values("opportunity_score", ascending=False).reset_index(drop=True)


def scenario_projection(
    df: pd.DataFrame,
    years: int = 3,
    assumptions: dict[str, tuple[float, float]] | None = None,
    external_adjustments: dict[str, tuple[float, float]] | None = None,
) -> pd.DataFrame:
    """Scenario arithmetic; positive flows use growth, non-positive flows use margin changes."""
    if years < 1 or years > 5:
        raise ValueError("years must be between 1 and 5")
    if df.empty:
        return pd.DataFrame()
    monthly = df.groupby("month", as_index=False).agg(
        net_flow=("net_flow", "sum"), sales=("sales_amount", "sum")
    ).sort_values("month").tail(12)
    base_net, base_sales = float(monthly.net_flow.sum()), float(monthly.sales.sum())
    base_months = int(monthly.month.nunique())
    base_net_rate = base_net / base_sales if base_sales > 0 else 0.0
    net_mode = "amount_growth" if base_net > 0 else "flow_rate_delta_pp"
    scenarios = assumptions or {
        "谨慎": (-0.05, -0.04), "基准": (0.03, 0.03), "乐观": (0.10, 0.08)
    }
    impacts = external_adjustments or {}
    rows = []
    for name, (net_assumption, sales_growth) in scenarios.items():
        net_impact, sales_impact = impacts.get(name, (0.0, 0.0))
        effective_net_assumption = float(np.clip(net_assumption + net_impact, -0.90, 1.00))
        effective_sales_growth = float(np.clip(sales_growth + sales_impact, -0.90, 1.00))
        for year in range(1, years + 1):
            projected_sales = base_sales * (1 + effective_sales_growth) ** year
            if net_mode == "amount_growth":
                projected_net_flow = base_net * (1 + effective_net_assumption) ** year
            else:
                projected_net_rate = float(np.clip(
                    base_net_rate + effective_net_assumption * year, -1.0, 1.0
                ))
                projected_net_flow = projected_sales * projected_net_rate
            if net_mode == "amount_growth":
                projected_net_rate = (
                    projected_net_flow / projected_sales if projected_sales > 0 else np.nan
                )
            rows.append({
                "scenario": name,
                "year": year,
                "projected_net_flow": projected_net_flow,
                "projected_sales": projected_sales,
                "projected_net_flow_rate": projected_net_rate,
                "net_flow_projection_mode": net_mode,
                "assumption_net_growth": net_assumption,
                "assumption_sales_growth": sales_growth,
                "external_net_impact": net_impact,
                "external_sales_impact": sales_impact,
                "effective_net_growth": effective_net_assumption,
                "effective_sales_growth": effective_sales_growth,
                "base_net_flow_rate": base_net_rate,
                "base_window": "最近12个月",
                "base_months": base_months,
            })
    return pd.DataFrame(rows)

