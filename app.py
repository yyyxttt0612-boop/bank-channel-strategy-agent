from __future__ import annotations

import html
import importlib
import pandas as pd
import plotly.express as px
import streamlit as st

# Reload analytics after GitHub hot updates in a warm Streamlit process.
import src.analytics as channel_analytics
channel_analytics = importlib.reload(channel_analytics)

create_labels = channel_analytics.create_labels
grouped_performance = channel_analytics.grouped_performance
kpi_summary = channel_analytics.kpi_summary
monthly_trend = channel_analytics.monthly_trend
opportunity_table = channel_analytics.opportunity_table
organization_performance = channel_analytics.organization_performance
scenario_projection = channel_analytics.scenario_projection

from src.data_io import validate_and_clean
from src.demo_data import make_demo_data


st.set_page_config(
    page_title="银行渠道战略经营工作台",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
      .stApp { background: #f4f7fb; }
      .block-container { max-width: 1580px; padding-top: 1.1rem; padding-bottom: 3rem; }
      [data-testid="stHeader"] { background: rgba(244,247,251,0.85); }
      [data-testid="stMetric"] {
        background: #ffffff; border: 1px solid #e5eaf2; border-radius: 14px;
        padding: 14px 16px; box-shadow: 0 2px 8px rgba(25,45,75,0.035);
      }
      [data-testid="stMetricLabel"] { color: #62718a; font-size: 0.82rem; }
      [data-testid="stMetricValue"] { color: #14243a; font-weight: 700; }
      div[data-testid="stTabs"] button { font-weight: 600; }
      .hero {
        background: linear-gradient(115deg, #142b49 0%, #1d4567 70%, #24627a 100%);
        color: white; padding: 22px 26px; border-radius: 18px; margin-bottom: 16px;
      }
      .hero-kicker { color: #b9d7e8; font-size: 0.78rem; letter-spacing: .08em; }
      .hero-title { color: white; font-size: 1.7rem; font-weight: 700; margin: 5px 0 4px; }
      .hero-sub { color: #d8e6f1; font-size: 0.92rem; }
      .section-note { color: #66758a; font-size: 0.88rem; }
      .path-chip {
        display: inline-block; color: #1d4567; background: #eaf2f8;
        border: 1px solid #d7e5ef; padding: 5px 10px; border-radius: 8px;
        margin: 2px 4px 2px 0; font-size: .83rem; font-weight: 600;
      }
      .tag {
        display: inline-block; padding: 5px 9px; margin: 3px 5px 3px 0;
        border-radius: 8px; background: #edf3f8; color: #24445f;
        border: 1px solid #dce7ef; font-size: .84rem;
      }
      .tag-risk { background: #fff2ed; color: #8d3b21; border-color: #f4d6c8; }
      .tag-good { background: #eaf6f1; color: #22634c; border-color: #cfe8dc; }
      .subtle-card {
        background: white; border: 1px solid #e5eaf2; border-radius: 13px;
        padding: 14px 16px; min-height: 94px;
      }
    </style>
    """,
    unsafe_allow_html=True,
)

SIGNAL_COLUMNS = [
    "publish_date", "effective_date", "signal_category", "signal_summary", "product_type_scope",
    "source_url", "verification_status",
    "cautious_net_impact_pp", "base_net_impact_pp", "optimistic_net_impact_pp",
    "cautious_sales_impact_pp", "base_sales_impact_pp", "optimistic_sales_impact_pp",
]

SIGNAL_TEMPLATE = pd.DataFrame(columns=SIGNAL_COLUMNS)


def money(value: float) -> str:
    value = float(value or 0)
    absolute = abs(value)
    if absolute >= 100_000_000:
        return f"{value / 100_000_000:,.2f} 亿"
    if absolute >= 10_000:
        return f"{value / 10_000:,.1f} 万"
    return f"{value:,.0f}"


def filter_scope(
    data: pd.DataFrame,
    bank: str | None = None,
    province: str | None = None,
    branch: tuple | str | None = None,
) -> pd.DataFrame:
    out = data
    if bank and bank != "全部总行":
        out = out[out["bank"].astype(str) == bank]
    if province and province != "全部省份":
        out = out[out["province"].astype(str) == province]
    if isinstance(branch, tuple) and len(branch) == 3:
        out = out[
            (out["bank"].astype(str) == branch[0])
            & (out["province"].astype(str) == branch[1])
            & (out["branch"].astype(str) == branch[2])
        ]
    elif branch and branch != "全部分支行":
        out = out[out["branch"].astype(str) == branch]
    return out


def display_performance_table(data: pd.DataFrame) -> pd.DataFrame:
    rename = {
        "bank": "总行", "province": "省份", "branch": "分支行",
        "product": "产品", "product_type": "产品类型",
        "sales_amount": "累计销售额", "redemption_amount": "累计赎回额",
        "net_flow": "累计净流入", "latest_aum": "最新期末保有",
        "end_aum": "期末保有", "products": "产品数", "active_months": "活跃月份",
        "net_flow_rate": "累计净流入率", "net_flow_rate_12m": "近12个月净流入率",
        "sales_share": "销售贡献占比", "sales_growth": "近12个月销售同比",
        "net_flow_change": "净流入变化", "branches": "分支行数",
        "historical_tags": "综合画像", "tag_method": "标签规则",
        "tag_window_start": "画像开始日期", "tag_window_end": "画像结束日期",
        "sample_rows": "样本行数", "sample_months": "样本月份",
        "scale_tags": "规模贡献类", "growth_tags": "增长动能类",
        "flow_quality_tags": "资金质量类", "risk_tags": "风险预警类",
        "coverage_tags": "网点覆盖类", "portfolio_tags": "产品结构类",
        "sales_volatility": "销售波动系数", "redemption_rate": "赎回率",
        "product_hhi": "产品集中度HHI",
    }
    out = data.rename(columns=rename).copy()
    for col in ["累计净流入率", "近12个月净流入率", "销售贡献占比"]:
        if col in out:
            out[col] = out[col].map(lambda v: f"{v:.1%}" if pd.notna(v) else "—")
    for col in ["近12个月销售同比"]:
        if col in out:
            out[col] = out[col].map(lambda v: f"{v:+.1%}" if pd.notna(v) else "样本不足")
    return out


def make_tree_chart(data: pd.DataFrame, metric: str = "sales_amount"):
    if data.empty:
        return None
    grouped = data.groupby(["bank", "province", "branch"], as_index=False, dropna=False)[metric].sum()
    if grouped.empty or grouped[metric].sum() <= 0:
        return None
    fig = px.sunburst(
        grouped, path=["bank", "province", "branch"], values=metric,
        color=metric, color_continuous_scale="Blues", maxdepth=3,
    )
    fig.update_traces(
        textinfo="label+percent entry",
        insidetextorientation="radial",
        hovertemplate="<b>%{label}</b><br>金额：%{value:,.0f}<br>占上级：%{percentParent:.1%}<extra></extra>",
    )
    fig.update_layout(
        margin=dict(t=10, l=10, r=10, b=10), height=470,
        coloraxis_showscale=False, paper_bgcolor="rgba(0,0,0,0)",
        font=dict(color="#24364b"),
    )
    return fig


def load_data() -> tuple[pd.DataFrame, str]:
    st.sidebar.markdown("## 数据工作区")
    source = st.sidebar.radio("数据来源", ["虚构演示数据", "上传新数据"])
    if source == "上传新数据":
        uploaded = st.sidebar.file_uploader("上传销售明细", type=["csv", "xlsx"])
        if uploaded is None:
            st.info("请在左侧上传 CSV 或 Excel 文件。系统会先校验字段，再生成经营看板。")
            st.markdown("**推荐字段：** 日期、总行、分支行、省份、产品、产品类型、销售额、赎回额、净流入、期末保有。")
            st.stop()
        try:
            raw = pd.read_csv(uploaded) if uploaded.name.lower().endswith(".csv") else pd.read_excel(uploaded)
            data, errors = validate_and_clean(raw)
        except Exception as exc:
            st.error(f"文件读取失败：{exc}")
            st.stop()
        if errors:
            st.error("数据校验未通过，请根据提示修正文件后重新上传。")
            for error in errors:
                st.write(f"- {error}")
            st.stop()
        st.sidebar.success(f"已载入 {len(data):,} 行")
        return data, f"上传文件：{uploaded.name}"
    return make_demo_data(), "虚构演示数据（不代表真实银行或基金）"


def profile_tag_html(value: str, risk: bool = False) -> str:
    values = [x.strip() for x in str(value).split(" / ") if x.strip()]
    if not values:
        values = ["待观察"]
    css = "tag tag-risk" if risk else "tag tag-good"
    return " ".join(f'<span class="{css}">{html.escape(item)}</span>' for item in values)


def load_signal_file(uploaded) -> pd.DataFrame:
    if uploaded is None:
        try:
            source = pd.read_csv("data/external_environment_watchlist.csv")
        except Exception:
            return SIGNAL_TEMPLATE.copy()
    else:
        source = pd.read_csv(uploaded) if uploaded.name.lower().endswith(".csv") else pd.read_excel(uploaded)
    missing = [c for c in SIGNAL_COLUMNS if c not in source.columns]
    for col in missing:
        source[col] = pd.NA if col in ("publish_date", "effective_date") else (
            0.0 if col.endswith("_pp") else ""
        )
    source = source[SIGNAL_COLUMNS].copy()
    for date_col in ["publish_date", "effective_date"]:
        source[date_col] = pd.to_datetime(source[date_col], errors="coerce").dt.date
    return source


def calculate_external_adjustments(signals: pd.DataFrame, data: pd.DataFrame) -> tuple[dict, pd.DataFrame]:
    """Convert verified signal impacts (percentage points) into annual growth adjustments."""
    names = ["谨慎", "基准", "乐观"]
    impact = {name: [0.0, 0.0] for name in names}
    if signals.empty:
        return {name: tuple(values) for name, values in impact.items()}, pd.DataFrame()

    signals = signals.copy()
    signals["signal_summary"] = signals["signal_summary"].fillna("").astype(str).str.strip()
    signals["verification_status"] = signals["verification_status"].fillna("待核验").astype(str)
    valid = signals[
        signals["signal_summary"].ne("")
        & signals["verification_status"].eq("已核验并量化")
    ].copy()
    if valid.empty:
        return {name: tuple(values) for name, values in impact.items()}, valid

    latest = pd.Timestamp(data.month.max()).to_period("M").to_timestamp()
    start = latest - pd.DateOffset(months=11)
    recent = data[data.month.between(start, latest)]
    mix = recent.groupby("product_type")["sales_amount"].sum()
    total = float(mix.sum())
    for _, row in valid.iterrows():
        scope_value = row.get("product_type_scope", "全部产品")
        scope = "全部产品" if pd.isna(scope_value) or not str(scope_value).strip() else str(scope_value).strip()
        exposure = 1.0 if scope in ("全部产品", "全部", "所有") else (
            float(mix.get(scope, 0.0)) / total if total > 0 else 0.0
        )
        for scenario, label in zip(names, ["cautious", "base", "optimistic"]):
            net_pp = pd.to_numeric(row.get(f"{label}_net_impact_pp", 0), errors="coerce")
            sales_pp = pd.to_numeric(row.get(f"{label}_sales_impact_pp", 0), errors="coerce")
            impact[scenario][0] += (0.0 if pd.isna(net_pp) else float(net_pp)) / 100 * exposure
            impact[scenario][1] += (0.0 if pd.isna(sales_pp) else float(sales_pp)) / 100 * exposure
    return {name: tuple(values) for name, values in impact.items()}, valid


df_raw, data_source_label = load_data()
if df_raw.empty:
    st.warning("当前数据为空，没有可分析的记录。")
    st.stop()

min_date = df_raw["month"].min().date()
max_date = df_raw["month"].max().date()
st.sidebar.markdown("---")
st.sidebar.markdown("### 全局筛选")
date_range = st.sidebar.date_input(
    "统计期间", value=(min_date, max_date), min_value=min_date, max_value=max_date,
)
if isinstance(date_range, (tuple, list)) and len(date_range) == 2:
    start_date, end_date = pd.Timestamp(date_range[0]), pd.Timestamp(date_range[1])
    df = df_raw[df_raw["month"].between(start_date, end_date)].copy()
else:
    df = df_raw.copy()

bank_list = sorted(df["bank"].dropna().astype(str).unique().tolist())
selected_bank_global = st.sidebar.selectbox("总行范围", ["全部总行", *bank_list])
if selected_bank_global != "全部总行":
    df = df[df["bank"].astype(str) == selected_bank_global].copy()
if df.empty:
    st.warning("当前筛选条件下没有记录，请扩大统计期间或调整总行范围。")
    st.stop()

st.markdown(
    """
    <div class="hero">
      <div class="hero-kicker">BANK CHANNEL STRATEGY WORKBENCH</div>
      <div class="hero-title">银行渠道战略经营工作台</div>
      <div class="hero-sub">历史经营诊断 · 动态画像 · 增长机会 · 外部环境驱动的战略情景</div>
    </div>
    """,
    unsafe_allow_html=True,
)
source_col, period_col, rows_col = st.columns([2, 1, 1])
source_col.caption(f"当前数据：{data_source_label}")
period_col.caption(f"分析期间：{df['month'].min():%Y-%m} 至 {df['month'].max():%Y-%m}")
rows_col.caption(f"有效记录：{len(df):,} 行")

kpi = kpi_summary(df)
k1, k2, k3, k4, k5 = st.columns(5)
k1.metric("累计销售额", money(kpi["sales"]))
k2.metric("累计净流入", money(kpi["net_flow"]))
k3.metric("最新期末保有", money(kpi["aum"]))
k4.metric("合作总行", f"{kpi['banks']:,} 家")
k5.metric("分支机构路径", f"{kpi['branches']:,} 家")

tab_history, tab_product, tab_profile, tab_opportunity, tab_strategy, tab_quality = st.tabs(
    ["历史经营分析", "产品经营", "经营画像", "增长机会", "战略情景", "数据质量"]
)

with tab_history:
    st.subheader("历史经营总览")
    st.markdown(
        '<div class="section-note">同一窗口查看整体经营趋势、总行贡献、产品结构，并向下钻取总行、省份和分支行。</div>',
        unsafe_allow_html=True,
    )
    trend = monthly_trend(df)
    if not trend.empty:
        trend_long = trend.melt(
            id_vars="month", value_vars=["sales_amount", "net_flow"],
            var_name="metric", value_name="amount",
        )
        trend_long["metric"] = trend_long["metric"].map({"sales_amount": "销售额", "net_flow": "净流入"})
        fig = px.line(
            trend_long, x="month", y="amount", color="metric", markers=True,
            labels={"month": "月份", "amount": "金额", "metric": "指标"},
            color_discrete_map={"销售额": "#2673a6", "净流入": "#21a179"},
        )
        fig.update_layout(
            height=330, margin=dict(t=15, l=10, r=10, b=10),
            legend_title_text="", paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)", hovermode="x unified",
        )
        st.plotly_chart(fig, use_container_width=True)

    left, right = st.columns([1.15, 1])
    with left:
        st.markdown("#### 总行销售贡献")
        bank_perf = grouped_performance(df, "bank").sort_values("sales_amount")
        if not bank_perf.empty:
            bank_fig = px.bar(
                bank_perf, x="sales_amount", y="bank", orientation="h",
                color="net_flow_rate", color_continuous_scale="RdYlGn",
                labels={"sales_amount": "累计销售额", "bank": "总行", "net_flow_rate": "累计净流入率"},
            )
            bank_fig.update_layout(
                height=max(260, 55 * len(bank_perf)), margin=dict(t=10, l=10, r=65, b=10),
                coloraxis_showscale=False, paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
            )
            st.plotly_chart(bank_fig, use_container_width=True)
    with right:
        st.markdown("#### 产品类型销售结构")
        type_mix = df.groupby("product_type", as_index=False)["sales_amount"].sum()
        if not type_mix.empty:
            type_fig = px.pie(
                type_mix, names="product_type", values="sales_amount", hole=0.58,
                labels={"product_type": "产品类型", "sales_amount": "销售额"},
            )
            type_fig.update_traces(textposition="inside", textinfo="label+percent")
            type_fig.update_layout(height=330, margin=dict(t=10, l=10, r=10, b=10), showlegend=False)
            st.plotly_chart(type_fig, use_container_width=True)

    st.divider()
    st.subheader("组织层级下钻")
    st.markdown(
        '<div class="section-note">选择总行后，省份列表会随之收敛；选择省份后，分支行列表进一步收敛。所有图表和指标使用同一筛选范围，分支行始终保留所属总行与省份。</div>',
        unsafe_allow_html=True,
    )
    org_all = organization_performance(df)
    if org_all.empty:
        st.warning("数据中缺少总行、省份或分支行字段，暂时无法构建完整组织树。")
    else:
        f1, f2, f3 = st.columns([1.1, 1, 1.5])
        org_banks = ["全部总行", *sorted(org_all["bank"].dropna().astype(str).unique().tolist())]
        with f1:
            org_bank = st.selectbox("第 1 层｜总行", org_banks, key="history_org_bank")
        org_scope_1 = org_all if org_bank == "全部总行" else org_all[org_all["bank"].astype(str) == org_bank]
        provinces = ["全部省份", *sorted(org_scope_1["province"].dropna().astype(str).unique().tolist())]
        with f2:
            org_province = st.selectbox("第 2 层｜省份", provinces, key="history_org_province")
        org_scope_2 = org_scope_1 if org_province == "全部省份" else org_scope_1[org_scope_1["province"].astype(str) == org_province]
        branch_records = org_scope_2[["bank", "province", "branch"]].drop_duplicates()
        branch_options = [None] + sorted(
            [tuple(str(v) for v in row) for row in branch_records.itertuples(index=False, name=None)]
        )
        with f3:
            org_branch = st.selectbox(
                "第 3 层｜分支行", branch_options,
                format_func=lambda value: "全部分支行" if value is None else " / ".join(value),
                key="history_org_branch",
            )

        org_data = filter_scope(df, org_bank, org_province, org_branch)
        org_kpi = kpi_summary(org_data)
        path_parts = list(org_branch) if org_branch is not None else [
            p for p in [org_bank, org_province] if p and not p.startswith("全部")
        ]
        st.markdown(
            "当前观察路径：" + " ".join(
                f'<span class="path-chip">{html.escape(part)}</span>' for part in (path_parts or ["全部合作银行"])
            ),
            unsafe_allow_html=True,
        )
        o1, o2, o3, o4 = st.columns(4)
        o1.metric("当前层级销售额", money(org_kpi["sales"]))
        o2.metric("当前层级净流入", money(org_kpi["net_flow"]))
        o3.metric("当前层级期末保有", money(org_kpi["aum"]))
        o4.metric("覆盖分支机构", f"{org_kpi['branches']:,} 家")

        chart_col, rank_col = st.columns([1.05, 1])
        with chart_col:
            st.markdown("#### 总行 → 省份 → 分支行贡献结构")
            tree_fig = make_tree_chart(org_data, "sales_amount")
            if tree_fig is not None:
                st.plotly_chart(tree_fig, use_container_width=True)
            else:
                st.info("当前筛选范围内没有可用于组织结构图的正销售额。")
        with rank_col:
            st.markdown("#### 分支行表现排名")
            branch_view = organization_performance(org_data)
            if not branch_view.empty:
                branch_view = branch_view.sort_values("sales_amount", ascending=False).head(15).copy()
                branch_view["org_path"] = branch_view[["bank", "province", "branch"]].astype(str).agg(" / ".join, axis=1)
                branch_view = branch_view.sort_values("sales_amount")
                bfig = px.bar(
                    branch_view, x="sales_amount", y="org_path", orientation="h",
                    color="net_flow_rate", color_continuous_scale="RdYlGn",
                    labels={"sales_amount": "累计销售额", "org_path": "总行 / 省份 / 分支行", "net_flow_rate": "累计净流入率"},
                    hover_data=["bank", "province", "branch", "net_flow", "latest_aum"],
                )
                bfig.update_layout(
                    height=440, margin=dict(t=10, l=10, r=15, b=10),
                    coloraxis_showscale=False, paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                )
                st.plotly_chart(bfig, use_container_width=True)

        with st.expander("查看当前组织范围的完整明细与下载"):
            branch_table = display_performance_table(
                organization_performance(org_data).sort_values("sales_amount", ascending=False)
            )
            if not branch_table.empty:
                st.dataframe(branch_table, use_container_width=True, hide_index=True)
                st.download_button(
                    "下载当前组织范围 CSV", branch_table.to_csv(index=False).encode("utf-8-sig"),
                    file_name="organization_performance.csv", mime="text/csv",
                )

        if org_branch is not None:
            st.markdown("#### 当前分支行的产品结构与月度走势")
            c1, c2 = st.columns(2)
            with c1:
                product_mix = org_data.groupby("product_type", as_index=False)["sales_amount"].sum()
                if not product_mix.empty:
                    st.plotly_chart(
                        px.pie(product_mix, names="product_type", values="sales_amount", hole=0.5),
                        use_container_width=True,
                    )
            with c2:
                branch_trend = monthly_trend(org_data)
                st.plotly_chart(
                    px.line(branch_trend, x="month", y="sales_amount", markers=True,
                            labels={"month": "月份", "sales_amount": "销售额"}),
                    use_container_width=True,
                )

with tab_product:
    st.subheader("产品与渠道匹配表现")
    p1, p2 = st.columns([1, 1])
    with p1:
        product_dimension = st.radio("观察维度", ["产品类型", "具体产品"], horizontal=True, key="product_view")
    with p2:
        product_bank_options = ["全部总行", *sorted(df["bank"].dropna().astype(str).unique().tolist())]
        product_bank = st.selectbox("限定总行", product_bank_options, key="product_bank")
    product_data = df if product_bank == "全部总行" else df[df["bank"].astype(str) == product_bank]
    dimension = "product_type" if product_dimension == "产品类型" else "product"
    product_perf = grouped_performance(product_data, dimension)
    if not product_perf.empty:
        product_fig = px.bar(
            product_perf.sort_values("sales_amount"), x="sales_amount", y=dimension,
            orientation="h", color="net_flow_rate", color_continuous_scale="RdYlGn",
            labels={"sales_amount": "累计销售额", dimension: product_dimension, "net_flow_rate": "累计净流入率"},
            hover_data=["net_flow", "latest_aum", "branches"],
        )
        product_fig.update_layout(
            height=max(330, 42 * len(product_perf)), margin=dict(t=10, l=10, r=10, b=10),
            coloraxis_showscale=False, paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        )
        st.plotly_chart(product_fig, use_container_width=True)
        with st.expander("查看产品经营明细"):
            st.dataframe(display_performance_table(product_perf), use_container_width=True, hide_index=True)

    st.markdown("#### 总行 × 产品类型")
    cross = product_data.pivot_table(index="bank", columns="product_type", values="sales_amount",
                                     aggfunc="sum", fill_value=0)
    if not cross.empty:
        heat = px.imshow(
            cross, aspect="auto", color_continuous_scale="Blues",
            labels={"x": "产品类型", "y": "总行", "color": "销售额"},
        )
        heat.update_layout(height=max(250, 70 * len(cross)), margin=dict(t=10, l=10, r=10, b=10))
        st.plotly_chart(heat, use_container_width=True)

with tab_profile:
    st.subheader("动态经营画像")
    st.markdown(
        '<div class="section-note">画像不再以数据表为主，而是按经营维度生成标签卡、经营特征雷达和可追溯依据。</div>',
        unsafe_allow_html=True,
    )
    profile_label = st.selectbox("画像对象", ["总行", "省份", "产品类型"], key="profile_dimension")
    profile_dimension = {"总行": "bank", "省份": "province", "产品类型": "product_type"}[profile_label]
    profiles = create_labels(df, profile_dimension)
    if not profiles.empty:
        profile_names = profiles[profile_dimension].astype(str).tolist()
        selected_profile = st.selectbox("选择观察对象", profile_names, key="profile_entity")
        profile = profiles[profiles[profile_dimension].astype(str) == selected_profile].iloc[0]

        st.markdown(f"### {html.escape(selected_profile)}")
        meta1, meta2, meta3, meta4 = st.columns(4)
        meta1.metric("累计销售额", money(profile.sales_amount))
        meta2.metric("近12个月销售同比", f"{profile.sales_growth:+.1%}" if pd.notna(profile.sales_growth) else "样本不足")
        meta3.metric("近12个月净流入率", f"{profile.net_flow_rate_12m:.1%}" if pd.notna(profile.net_flow_rate_12m) else "样本不足")
        meta4.metric("最新期末保有", money(profile.latest_aum))

        radar_col, category_col = st.columns([0.95, 1.25])
        with radar_col:
            st.markdown("#### 经营特征雷达")
            radar = pd.DataFrame({
                "维度": ["规模贡献", "增长动能", "资金质量", "网点覆盖", "产品分散度", "经营稳定性"],
                "得分": [
                    profile.scale_score, profile.growth_score, profile.flow_quality_score,
                    profile.coverage_score, profile.diversification_score, profile.stability_score,
                ],
            })
            radar_fig = px.line_polar(radar, r="得分", theta="维度", line_close=True, range_r=[0, 100])
            radar_fig.update_traces(fill="toself")
            radar_fig.update_layout(height=360, margin=dict(t=20, l=25, r=25, b=20), showlegend=False)
            st.plotly_chart(radar_fig, use_container_width=True)
            st.caption("雷达是同组相对分位，不是绝对能力分；50 分附近约为同组中位。")

        with category_col:
            st.markdown("#### 分类标签")
            tag_cards = [
                ("规模贡献类", profile.scale_tags, False),
                ("增长动能类", profile.growth_tags, False),
                ("资金质量类", profile.flow_quality_tags, False),
                ("风险预警类", profile.risk_tags, True),
                ("网点覆盖类", profile.coverage_tags, False),
                ("产品结构类", profile.portfolio_tags, False),
            ]
            for label, value, is_risk in tag_cards:
                st.markdown(f"**{label}**", unsafe_allow_html=True)
                st.markdown(profile_tag_html(value, risk=is_risk), unsafe_allow_html=True)
                st.markdown("")

        with st.expander("画像规则、数据依据与边界"):
            st.write(
                "- 规模贡献：累计销售额在同组的相对分位，以及销售贡献占比。"
            )
            st.write(
                "- 增长动能：最近12个月销售额与此前12个月比较；不足完整可比窗口时标记样本不足。"
            )
            st.write(
                "- 资金质量：最近12个月净流入额 / 最近12个月销售额；净流入为负会触发预警。"
            )
            st.write(
                "- 风险预警：销售同比下降、净流出、赎回率偏高、销售波动偏高、产品类型集中。"
            )
            st.write(
                "- 网点覆盖：已发生销售的分支机构路径数量；不是银行全部可触达网点数量。"
            )
            st.write(
                "- 产品结构：按产品类型销售占比计算集中度；不能据此判断客户资产配置是否适当。"
            )
            st.write(
                f"- 画像区间：{profile.tag_window_start} 至 {profile.tag_window_end}；样本 {int(profile.sample_rows):,} 行、{int(profile.sample_months)} 个月。"
            )
            st.warning(
                "当前数据没有基金投资收益率或客户持有收益字段，因此这里的资金质量/留存标签不代表基金投资回报。"
            )
        with st.expander("查看同组画像全量清单 / 下载"):
            st.dataframe(
                display_performance_table(profiles.sort_values("sales_amount", ascending=False)),
                use_container_width=True, hide_index=True,
            )
            st.download_button(
                "下载画像清单 CSV", profiles.to_csv(index=False).encode("utf-8-sig"),
                file_name=f"channel_profile_{profile_dimension}.csv", mime="text/csv",
            )

with tab_opportunity:
    st.subheader("增长机会排序")
    st.markdown(
        '<div class="section-note">优先发现“当前基础相对薄弱，但近期增长和资金质量有支撑”的可核查对象。评分用于排序，不直接等于真实市场潜力。</div>',
        unsafe_allow_html=True,
    )
    st.warning(
        "当前评分只使用已上传经营数据。低销售额或少网点只是差距线索；只有核实银行准入、可售网点、客户需求和资源成本后，才能转化为真实机会。"
    )
    opp_dimension_label = st.selectbox(
        "比较对象", ["总行", "省份", "产品类型", "产品"], key="opportunity_dimension"
    )
    opp_dimension = {
        "总行": "bank", "省份": "province", "产品类型": "product_type", "产品": "product"
    }[opp_dimension_label]
    opps = opportunity_table(df, opp_dimension)
    if not opps.empty:
        score_cols = st.columns(4)
        score_cols[0].metric("比较对象数量", f"{len(opps):,}")
        score_cols[1].metric("优先核查", f"{int((opps.priority == '优先核查').sum()):,}")
        score_cols[2].metric("备选", f"{int((opps.priority == '备选').sum()):,}")
        score_cols[3].metric("最高内部相对分", f"{opps.opportunity_score.max():.1f}")

        st.markdown("#### 评分构成")
        weight_cols = st.columns(4)
        weight_cols[0].metric("规模差距", "25%")
        weight_cols[1].metric("增长动能", "30%")
        weight_cols[2].metric("净流入质量", "30%")
        weight_cols[3].metric("覆盖差距", "15%")
        st.caption(
            "总分 = 规模差距分 × 25% + 增长动能分 × 30% + 净流入质量分 × 30% + 覆盖差距分 × 15%。"
            "各分项为同组 0–100 分位数；规模越小、覆盖越少，差距分越高；增长和净流入越好，质量分越高。"
        )

        top = opps.head(15).sort_values("opportunity_score")
        opp_fig = px.bar(
            top, x="opportunity_score", y=opp_dimension, orientation="h",
            color="priority", text="opportunity_score",
            labels={"opportunity_score": "内部相对机会分", opp_dimension: opp_dimension_label, "priority": "核查优先级"},
        )
        opp_fig.update_traces(textposition="outside", cliponaxis=False)
        opp_fig.update_layout(
            height=max(330, 38 * len(top)), margin=dict(t=10, l=10, r=65, b=10),
            paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        )
        st.plotly_chart(opp_fig, use_container_width=True)

        st.markdown("#### 单项机会拆解")
        choices = opps[opp_dimension].astype(str).tolist()
        selected_opp_name = st.selectbox("选择对象查看评分依据", choices, key="opportunity_entity")
        selected_opp = opps[opps[opp_dimension].astype(str) == selected_opp_name].iloc[0]
        component_defs = [
            ("规模差距", "scale_gap_score", 0.25),
            ("增长动能", "momentum_score", 0.30),
            ("净流入质量", "flow_quality_score", 0.30),
            ("覆盖差距", "coverage_gap_score", 0.15),
        ]
        component_view = pd.DataFrame([
            {"评分因子": label, "分项得分": float(selected_opp[col]), "权重": weight,
             "加权贡献": float(selected_opp[col]) * weight}
            for label, col, weight in component_defs
        ])
        detail_left, detail_right = st.columns([1, 1.2])
        with detail_left:
            st.metric("内部相对机会分", f"{selected_opp.opportunity_score:.1f} / 100")
            st.metric("建议核查级别", selected_opp.priority)
            st.write(selected_opp.interpretation)
        with detail_right:
            part_fig = px.bar(
                component_view, x="分项得分", y="评分因子", orientation="h",
                text="分项得分", range_x=[0, 100],
                labels={"分项得分": "同组分位得分", "评分因子": ""},
            )
            part_fig.update_layout(height=260, margin=dict(t=10, l=10, r=25, b=10))
            st.plotly_chart(part_fig, use_container_width=True)
            st.dataframe(component_view, use_container_width=True, hide_index=True)

        with st.expander("查看全量机会清单 / 下载"):
            view_cols = [
                opp_dimension, "opportunity_score", "priority", "scale_gap_score",
                "momentum_score", "flow_quality_score", "coverage_gap_score",
                "sales_amount", "net_flow", "latest_aum", "branches",
                "growth_data_status", "interpretation", "hard_gate_status",
            ]
            st.dataframe(opps[view_cols], use_container_width=True, hide_index=True)
            st.download_button(
                "下载机会清单 CSV", opps.to_csv(index=False).encode("utf-8-sig"),
                file_name="growth_opportunities.csv", mime="text/csv",
            )

with tab_strategy:
    st.subheader("外部环境驱动的战略情景")
    st.markdown(
        '<div class="section-note">把历史经营基数、前置机会清单与已核验的市场/宏观/政策变化放在同一推演中，形成三种可比较路径。</div>',
        unsafe_allow_html=True,
    )
    st.markdown("#### 第一步｜录入外部环境信号")
    st.write(
        "可上传情报 CSV / Excel，或直接在下表新增行。每条信号应记录发布日期、影响产品范围、来源链接和核验状态；"
        "只有来源、适用范围和量化影响均完成核验，并标记为“已核验并量化”的记录才会进入情景计算。"
    )
    signal_upload = st.file_uploader(
        "导入外部市场 / 政策 / 宏观信号", type=["csv", "xlsx"], key="external_signal_upload"
    )
    try:
        signal_data = load_signal_file(signal_upload)
    except Exception as exc:
        st.error(f"外部信号文件读取失败：{exc}")
        signal_data = SIGNAL_TEMPLATE.copy()

    current_scopes = (
        signal_data["product_type_scope"].dropna().astype(str).tolist()
        if "product_type_scope" in signal_data else []
    )
    product_types = list(dict.fromkeys(
        ["全部产品", *sorted(df["product_type"].dropna().astype(str).unique().tolist()), *current_scopes]
    ))
    signal_config = {
        "publish_date": st.column_config.DateColumn("发布日期", format="YYYY-MM-DD"),
        "effective_date": st.column_config.DateColumn("生效 / 观察日期", format="YYYY-MM-DD"),
        "signal_category": st.column_config.SelectboxColumn(
            "信号类别", options=["政策监管", "宏观经济", "权益市场", "债券利率", "银行经营", "客户需求", "竞争格局"]
        ),
        "signal_summary": st.column_config.TextColumn("变化摘要"),
        "product_type_scope": st.column_config.SelectboxColumn("影响产品类型", options=product_types),
        "source_url": st.column_config.TextColumn("来源链接"),
        "verification_status": st.column_config.SelectboxColumn(
            "核验状态",
            options=["待核验", "来源已核验，影响待量化", "已核验并量化"],
            default="待核验",
        ),
    }
    for col in [c for c in SIGNAL_COLUMNS if c.endswith("_pp")]:
        signal_config[col] = st.column_config.NumberColumn(col, help="请输入对年增长率的影响，单位为百分点；正数为上调，负数为下调。", format="%.2f")
    edited_signals = st.data_editor(
        signal_data, column_config=signal_config, num_rows="dynamic",
        use_container_width=True, hide_index=True, key="external_signal_editor",
    )
    signal_template_bytes = SIGNAL_TEMPLATE.to_csv(index=False).encode("utf-8-sig")
    st.download_button(
        "下载外部环境信号模板 CSV", signal_template_bytes,
        file_name="external_environment_signals_template.csv", mime="text/csv",
    )
    external_adjustments, verified_signals = calculate_external_adjustments(edited_signals, df)
    verified_count = len(verified_signals)
    pending_count = int(
        edited_signals.get("signal_summary", pd.Series(dtype=str)).fillna("").astype(str).str.strip().ne("").sum()
    ) - verified_count
    if verified_count:
        st.success(f"已将 {verified_count} 条已核验并量化的外部信号纳入情景；另有 {max(pending_count, 0)} 条信号未参与计算。")
        with st.expander("查看已纳入情景的外部信号"):
            st.dataframe(verified_signals, use_container_width=True, hide_index=True)
    else:
        watch_count = int(
            edited_signals.get("signal_summary", pd.Series(dtype=str)).fillna("").astype(str).str.strip().ne("").sum()
        )
        if watch_count:
            st.warning(
                f"当前观察清单有 {watch_count} 条外部信号，但尚无完成影响量化的记录。"
                "它们只作为事实线索展示，暂不调整增长率；完成影响评估后再标记为“已核验并量化”。"
            )
        else:
            st.warning(
                "尚无外部环境信号。本次推演只使用历史经营基数和手动增长假设，不代表最新市场或政策研判。"
            )

    st.markdown("#### 当前环境信号的经营含义（截至 2026-12-09）")
    st.caption("数据事实与经营推断分开展示。以下传导方向是需要用银行、产品和区域经营数据验证的假设，不自动视为已发生的销售影响。")
    env1, env2, env3 = st.columns(3)
    with env1:
        st.markdown("**政策监管｜销售费用新规**")
        st.write("事实：证监会于 2025-12-31 发布规定，自 2026-01-01 施行；调整认申购费、销售服务费和赎回费安排，并对客户维护费支付比例作出规定。")
        st.write("经营假设：银行渠道收入结构和客户维护激励可能变化，长期保有与持续服务的重要性上升。")
        st.write("重点验证：分银行维护费收入、费率合同、产品保有期限、赎回率和长期留存。")
        st.markdown("[证监会原文](https://www.csrc.gov.cn/csrc/c100028/c7606047/content.shtml)")
    with env2:
        st.markdown("**债券市场｜国债收益率曲线**")
        st.write("事实：中债 2026-12-08 国债收益率：1 年 1.1488%、10 年 1.5461%、30 年 2.0214%；10 年期较上年同期低 30.38BP。")
        st.write("经营假设：低利率环境可能影响固收产品收益预期、久期偏好和不同固收品类间的需求，但不能直接推导基金回报或销售变化。")
        st.write("重点验证：固收细分类别的销售、赎回、净流入，以及产品久期和区间业绩。")
        st.markdown("[中债收益率曲线](https://yield.chinabond.com.cn/cbweb-cbrc-web/cbrc/showCbrc)")
    with env3:
        st.markdown("**宏观经济｜10 月经济数据**")
        st.write("事实：国家统计局于 2026-11-16 发布数据：10 月规上工业增加值同比 +4.8%；1—10 月社零 +1.0%；固定资产投资 -8.1%，房地产开发投资 -21.6%。")
        st.write("经营假设：经济与居民需求分项表现分化，可能带来不同区域、客群风险偏好和产品需求差异。")
        st.write("重点验证：区域销售与净流入差异、客户结构、权益 / 固收产品占比及赎回变化。")
        st.markdown("[国家统计局原文](https://www.stats.gov.cn/sj/zxfbhjd/202611/t20261116_1965844.html)")

    st.markdown("#### 第二步｜确定经营基数与情景假设")
    years = st.slider("推演年数", 2, 3, 3, key="strategy_years")
    base_columns = st.columns(3)
    with base_columns[0]:
        cautious_net = st.slider("谨慎｜净流入年变化率", -0.30, 0.10, -0.02, 0.01, key="cautious_net")
        cautious_sales = st.slider("谨慎｜销售年变化率", -0.30, 0.10, -0.02, 0.01, key="cautious_sales")
    with base_columns[1]:
        base_net = st.slider("基准｜净流入年变化率", -0.10, 0.20, 0.05, 0.01, key="base_net")
        base_sales = st.slider("基准｜销售年变化率", -0.10, 0.20, 0.04, 0.01, key="base_sales")
    with base_columns[2]:
        optimistic_net = st.slider("乐观｜净流入年变化率", 0.00, 0.35, 0.12, 0.01, key="optimistic_net")
        optimistic_sales = st.slider("乐观｜销售年变化率", 0.00, 0.35, 0.09, 0.01, key="optimistic_sales")

    assumptions = {
        "谨慎": (cautious_net, cautious_sales),
        "基准": (base_net, base_sales),
        "乐观": (optimistic_net, optimistic_sales),
    }
    projection = scenario_projection(
        df, years=years, assumptions=assumptions, external_adjustments=external_adjustments
    )
    if not projection.empty:
        effective = projection[projection.year == 1].copy()
        summary_cols = st.columns(3)
        for col, scenario in zip(summary_cols, ["谨慎", "基准", "乐观"]):
            row = effective[effective.scenario == scenario].iloc[0]
            col.metric(
                f"{scenario}｜纳入外部因素后的净流入变化率",
                f"{row.effective_net_growth:+.1%}",
                delta=f"外部调整 {row.external_net_impact:+.1%}",
            )
        proj_fig = px.line(
            projection, x="year", y="projected_net_flow", color="scenario", markers=True,
            labels={"year": "未来年份", "projected_net_flow": "推演净流入", "scenario": "情景"},
        )
        proj_fig.update_layout(height=340, margin=dict(t=10, l=10, r=10, b=10))
        st.plotly_chart(proj_fig, use_container_width=True)
        sales_fig = px.line(
            projection, x="year", y="projected_sales", color="scenario", markers=True,
            labels={"year": "未来年份", "projected_sales": "推演销售额", "scenario": "情景"},
        )
        sales_fig.update_layout(height=300, margin=dict(t=10, l=10, r=10, b=10))
        st.plotly_chart(sales_fig, use_container_width=True)
        with st.expander("查看逐年推演结果及增长率拆解"):
            st.dataframe(projection, use_container_width=True, hide_index=True)

    st.markdown("#### 第三步｜回接经营机会与资源方向")
    strategy_dimension_label = st.selectbox(
        "机会观察维度", ["总行", "省份", "产品类型", "产品"], key="strategy_opportunity_dimension"
    )
    strategy_dimension = {
        "总行": "bank", "省份": "province", "产品类型": "product_type", "产品": "product"
    }[strategy_dimension_label]
    strategy_opps = opportunity_table(df, strategy_dimension)
    if not strategy_opps.empty:
        focus = strategy_opps.head(5).copy()
        st.markdown("**当前历史数据下优先核查的机会对象**")
        st.dataframe(
            focus[[
                strategy_dimension, "opportunity_score", "priority",
                "momentum_score", "flow_quality_score", "interpretation",
            ]],
            use_container_width=True, hide_index=True,
        )
    st.markdown(
        """
        **情景讨论框架**
        - 谨慎情景：优先守住存量保有与净流入质量；先核实净流出、赎回压力和销售下滑对象，控制新增资源承诺。
        - 基准情景：围绕机会评分较高且增长、资金质量有支撑的总行/省份/产品类型做小范围试点，按月复核转化和净流入。
        - 乐观情景：在准入、适当性、可售网点和合规条件通过后，扩大已验证的高潜力组合；不因情景乐观而跳过硬门槛。
        """
    )
    st.caption(
        "外部影响以用户录入的百分点调整进入增长率，按最近12个月对应产品类型销售占比加权；"
        "这是策略假设而非因果估计或统计预测。请定期核验来源、发布日期、有效期和实际传导。"
    )
    st.markdown(
        "**可用外部信息源：** "
        "[中国证监会](https://www.csrc.gov.cn/) · "
        "[中国人民银行](https://www.pbc.gov.cn/) · "
        "[国家统计局](https://www.stats.gov.cn/) · "
        "[中债收益率曲线](https://yield.chinabond.com.cn/)"
    )

with tab_quality:
    st.subheader("数据质量与口径检查")
    quality_1, quality_2, quality_3, quality_4 = st.columns(4)
    quality_1.metric("数据行数", f"{len(df):,}")
    quality_2.metric("总行数量", f"{df['bank'].nunique():,}")
    quality_3.metric("分支机构路径数", f"{organization_performance(df).shape[0]:,}")
    quality_4.metric("产品数量", f"{df['product'].nunique():,}")

    key_columns = [c for c in ["date", "bank", "province", "branch", "product"] if c in df.columns]
    duplicate_count = int(df.duplicated(subset=key_columns, keep=False).sum()) if key_columns else 0
    branch_name_paths = df[["branch", "bank", "province"]].drop_duplicates()
    reused_branch_names = int(
        branch_name_paths.groupby("branch")[["bank", "province"]].nunique().max(axis=1).gt(1).sum()
    ) if not branch_name_paths.empty else 0

    if duplicate_count:
        st.warning(f"发现 {duplicate_count:,} 行在日期、总行、省份、分支行、产品组合上重复，请确认是否重复导入。")
    else:
        st.success("未发现相同日期、总行、省份、分支行、产品组合的重复记录。")
    if reused_branch_names:
        st.info(
            f"发现 {reused_branch_names} 个分支行名称对应多个总行/省份路径。"
            "组织分析已按完整路径分别展示，不会仅凭分支行名称合并。"
        )

    st.markdown("#### 字段完整性")
    required_fields = [
        "date", "bank", "province", "branch", "product", "product_type",
        "sales_amount", "redemption_amount", "net_flow", "end_aum",
    ]
    completeness = pd.DataFrame({
        "字段": required_fields,
        "非空记录数": [int(df[col].notna().sum()) if col in df.columns else 0 for col in required_fields],
        "完整率": [float(df[col].notna().mean()) if col in df.columns else 0.0 for col in required_fields],
    })
    completeness["完整率"] = completeness["完整率"].map(lambda v: f"{v:.1%}")
    st.dataframe(completeness, use_container_width=True, hide_index=True)

    st.markdown("#### 当前数据口径")
    st.write("- 历史分析、画像、机会和战略情景共用同一统计期间与总行筛选。")
    st.write("- 组织层级按总行 → 省份 → 分支行构建；有机构编码时建议同时提供 bank_id / branch_id。")
    st.write("- 期末保有按每条组织路径 × 产品的最新一期记录汇总，不能把月末存量快照逐月累加。")
    st.write("- 如果上传的是交易流水而非月度汇总，销售与赎回可汇总，但期末保有必须先转换为期末快照口径。")
    st.write("- 当前版本没有自动识别机构更名、撤并、跨区域调整；历史组织归属需要时态机构维表支持。")
    st.caption(
        "安全提示：请只上传虚构数据或经公司批准、充分脱敏的数据。不要将客户个人信息、银行未公开资料或内部销售数据上传至未经批准的云环境。"
    )

st.divider()
st.caption(
    "银行渠道战略经营工作台 · 决策支持原型 | 分析事实、假设和建议分层展示；"
    "外部信号需核验来源与时点，经营资源和对外销售决策须由授权人员审核。"
)
