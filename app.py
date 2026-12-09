from __future__ import annotations

import importlib
import pandas as pd
import plotly.express as px
import streamlit as st

# Streamlit may rerun app.py in a warm process after pulling a GitHub commit.
# Explicitly reload the analytics module so newly added functions are not hidden
# behind Python's cached src.analytics module from an earlier app revision.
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
      .block-container { max-width: 1580px; padding-top: 1.3rem; padding-bottom: 3rem; }
      [data-testid="stHeader"] { background: rgba(244,247,251,0.85); }
      [data-testid="stMetric"] {
        background: #ffffff; border: 1px solid #e5eaf2; border-radius: 14px;
        padding: 15px 17px; box-shadow: 0 2px 8px rgba(25,45,75,0.035);
      }
      [data-testid="stMetricLabel"] { color: #62718a; font-size: 0.82rem; }
      [data-testid="stMetricValue"] { color: #14243a; font-weight: 700; }
      div[data-testid="stTabs"] button { font-weight: 600; }
      .hero {
        background: linear-gradient(115deg, #142b49 0%, #1d4567 70%, #24627a 100%);
        color: white; padding: 22px 26px; border-radius: 18px; margin-bottom: 18px;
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
    </style>
    """,
    unsafe_allow_html=True,
)


def money(value: float) -> str:
    value = float(value or 0)
    absolute = abs(value)
    if absolute >= 100_000_000:
        return f"{value / 100_000_000:,.2f} 亿"
    if absolute >= 10_000:
        return f"{value / 10_000:,.1f} 万"
    return f"{value:,.0f}"


def filter_scope(data: pd.DataFrame, bank: str | None = None,
                 province: str | None = None, branch: tuple | str | None = None) -> pd.DataFrame:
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


def display_performance_table(data: pd.DataFrame, include_org: bool = False) -> pd.DataFrame:
    """Create a presentation-only Chinese view without changing the analytical data."""
    rename = {
        "bank": "总行", "province": "省份", "branch": "分支行",
        "product": "产品", "product_type": "产品类型",
        "sales_amount": "累计销售额", "redemption_amount": "累计赎回额",
        "net_flow": "累计净流入", "latest_aum": "最新期末保有",
        "end_aum": "期末保有", "products": "产品数", "active_months": "活跃月份",
        "net_flow_rate": "净流入率", "sales_share": "销售贡献占比",
        "recent_12m_sales": "近12个月销售额", "prior_12m_sales": "前12个月销售额",
        "sales_growth": "销售同比变化", "net_flow_change": "净流入变化",
        "branches": "分支行数", "historical_tags": "经营特征标签",
        "tag_method": "标签方法", "tag_window_start": "标签开始", "tag_window_end": "标签结束",
        "sample_rows": "样本行数",
    }
    out = data.rename(columns=rename).copy()
    if "净流入率" in out:
        out["净流入率"] = out["净流入率"].map(lambda v: f"{v:.1%}" if pd.notna(v) else "—")
    if "销售贡献占比" in out:
        out["销售贡献占比"] = out["销售贡献占比"].map(lambda v: f"{v:.1%}" if pd.notna(v) else "—")
    if "销售同比变化" in out:
        out["销售同比变化"] = out["销售同比变化"].map(lambda v: f"{v:+.1%}" if pd.notna(v) else "数据不足")
    return out


def make_tree_chart(data: pd.DataFrame, metric: str = "sales_amount"):
    if data.empty:
        return None
    grouped = data.groupby(["bank", "province", "branch"], as_index=False, dropna=False)[metric].sum()
    if grouped.empty or grouped[metric].sum() <= 0:
        return None
    fig = px.sunburst(
        grouped,
        path=["bank", "province", "branch"],
        values=metric,
        color=metric,
        color_continuous_scale="Blues",
        maxdepth=3,
    )
    fig.update_traces(
        textinfo="label+percent entry",
        insidetextorientation="radial",
        hovertemplate="<b>%{label}</b><br>金额：%{value:,.0f}<br>占上级：%{percentParent:.1%}<extra></extra>",
    )
    fig.update_layout(
        margin=dict(t=10, l=10, r=10, b=10),
        height=490,
        coloraxis_showscale=False,
        paper_bgcolor="rgba(0,0,0,0)",
        font=dict(color="#24364b"),
    )
    return fig


def load_data() -> tuple[pd.DataFrame, str, str | None]:
    st.sidebar.markdown("## 数据工作区")
    source = st.sidebar.radio("数据来源", ["虚构演示数据", "上传新数据"], horizontal=False)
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
        return data, f"上传文件：{uploaded.name}", uploaded.name
    return make_demo_data(), "虚构演示数据（不代表真实银行或基金）", None


df_raw, data_source_label, uploaded_name = load_data()
if df_raw.empty:
    st.warning("当前数据为空，没有可分析的记录。")
    st.stop()

min_date = df_raw["month"].min().date()
max_date = df_raw["month"].max().date()
st.sidebar.markdown("---")
st.sidebar.markdown("### 全局筛选")
date_range = st.sidebar.date_input(
    "统计期间",
    value=(min_date, max_date),
    min_value=min_date,
    max_value=max_date,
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
    f"""
    <div class="hero">
      <div class="hero-kicker">BANK CHANNEL STRATEGY WORKBENCH</div>
      <div class="hero-title">银行渠道战略经营工作台</div>
      <div class="hero-sub">从总行到分支机构，贯通经营诊断、组织下钻、产品表现与增长机会</div>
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
k5.metric("分支机构", f"{kpi['branches']:,} 家")

tab_overview, tab_org, tab_product, tab_profile, tab_opportunity, tab_strategy, tab_quality = st.tabs(
    ["经营驾驶舱", "组织架构下钻", "产品经营", "经营画像", "增长机会", "战略情景", "数据质量"]
)

with tab_overview:
    st.subheader("整体经营表现")
    st.markdown('<div class="section-note">先看总量和变化，再看销售贡献来自哪些总行与产品类型。</div>', unsafe_allow_html=True)
    trend = monthly_trend(df)
    if not trend.empty:
        trend_long = trend.melt(
            id_vars="month",
            value_vars=["sales_amount", "net_flow"],
            var_name="metric",
            value_name="amount",
        )
        trend_long["metric"] = trend_long["metric"].map({"sales_amount": "销售额", "net_flow": "净流入"})
        fig = px.line(
            trend_long, x="month", y="amount", color="metric", markers=True,
            labels={"month": "月份", "amount": "金额", "metric": "指标"},
            color_discrete_map={"销售额": "#2673a6", "净流入": "#21a179"},
        )
        fig.update_layout(
            height=340, margin=dict(t=20, l=10, r=10, b=10),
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
                text="sales_amount", color="net_flow",
                color_continuous_scale="RdYlGn",
                labels={"sales_amount": "累计销售额", "bank": "总行", "net_flow": "累计净流入"},
            )
            bank_fig.update_traces(texttemplate="%{x:,.0f}", textposition="outside", cliponaxis=False)
            bank_fig.update_layout(
                height=max(280, 55 * len(bank_perf)), margin=dict(t=10, l=10, r=70, b=10),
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
            type_fig.update_layout(
                height=340, margin=dict(t=10, l=10, r=10, b=10),
                paper_bgcolor="rgba(0,0,0,0)", showlegend=False,
            )
            st.plotly_chart(type_fig, use_container_width=True)

    st.markdown("#### 各总行经营摘要")
    bank_view = display_performance_table(bank_perf)
    if not bank_view.empty:
        st.dataframe(bank_view, use_container_width=True, hide_index=True)
    st.caption("期末保有按当前数据中各机构—产品组合最新一期记录汇总；销售额、净流入和期末保有不是同一口径。")

with tab_org:
    st.subheader("总行 → 省份 → 分支行")
    st.markdown(
        '<div class="section-note">组织关系不是把“分支行名称”单独排名，而是保留其所属总行与省份。选择任一层级，下面的指标、图表和明细都会同步下钻。</div>',
        unsafe_allow_html=True,
    )
    org_all = organization_performance(df)
    if org_all.empty:
        st.warning("数据中缺少总行、省份或分支行字段，暂时无法构建完整组织树。")
    else:
        f1, f2, f3 = st.columns([1.1, 1, 1.2])
        org_banks = ["全部总行", *sorted(org_all["bank"].dropna().astype(str).unique().tolist())]
        with f1:
            org_bank = st.selectbox("第 1 层｜总行", org_banks, key="org_bank")
        org_scope_1 = org_all if org_bank == "全部总行" else org_all[org_all["bank"].astype(str) == org_bank]
        provinces = ["全部省份", *sorted(org_scope_1["province"].dropna().astype(str).unique().tolist())]
        with f2:
            org_province = st.selectbox("第 2 层｜省份", provinces, key="org_province")
        org_scope_2 = org_scope_1 if org_province == "全部省份" else org_scope_1[org_scope_1["province"].astype(str) == org_province]
        branch_records = org_scope_2[["bank", "province", "branch"]].drop_duplicates()
        branch_options = [None] + sorted(
            [tuple(str(v) for v in row) for row in branch_records.itertuples(index=False, name=None)]
        )
        with f3:
            org_branch = st.selectbox(
                "第 3 层｜分支行",
                branch_options,
                format_func=lambda value: "全部分支行" if value is None else " / ".join(value),
                key="org_branch",
            )

        org_data = filter_scope(df, org_bank, org_province, org_branch)
        org_kpi = kpi_summary(org_data)
        if org_branch is not None:
            path_parts = list(org_branch)
        else:
            path_parts = [p for p in [org_bank, org_province] if p and not p.startswith("全部")]
        st.markdown(
            "当前观察路径：" + " ".join(
                f'<span class="path-chip">{part}</span>' for part in (path_parts or ["全部合作银行"])
            ),
            unsafe_allow_html=True,
        )
        o1, o2, o3, o4 = st.columns(4)
        o1.metric("当前层级销售额", money(org_kpi["sales"]))
        o2.metric("当前层级净流入", money(org_kpi["net_flow"]))
        o3.metric("当前层级期末保有", money(org_kpi["aum"]))
        o4.metric("覆盖分支机构", f"{org_kpi['branches']:,} 家")

        chart_col, insight_col = st.columns([1.15, 1])
        with chart_col:
            st.markdown("#### 组织贡献结构")
            tree_fig = make_tree_chart(org_data, "sales_amount")
            if tree_fig is not None:
                st.plotly_chart(tree_fig, use_container_width=True)
            else:
                st.info("当前筛选范围内没有可用于组织结构图的正销售额。")
        with insight_col:
            st.markdown("#### 分支行表现排名")
            branch_view = organization_performance(org_data)
            if not branch_view.empty:
                branch_view = branch_view.sort_values("sales_amount", ascending=False).head(15).copy()
                branch_view["org_path"] = branch_view[["bank", "province", "branch"]].astype(str).agg(" / ".join, axis=1)
                branch_view = branch_view.sort_values("sales_amount")
                bfig = px.bar(
                    branch_view, x="sales_amount", y="org_path", orientation="h",
                    color="net_flow_rate", color_continuous_scale="RdYlGn",
                    labels={"sales_amount": "累计销售额", "org_path": "总行 / 省份 / 分支行", "net_flow_rate": "净流入率"},
                    hover_data=["bank", "province", "branch", "net_flow", "latest_aum"],
                )
                bfig.update_layout(
                    height=440, margin=dict(t=10, l=10, r=15, b=10),
                    coloraxis_showscale=False, paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                )
                st.plotly_chart(bfig, use_container_width=True)

        st.markdown("#### 组织明细（保留完整归属路径）")
        branch_table = display_performance_table(
            organization_performance(org_data).sort_values("sales_amount", ascending=False)
        )
        if not branch_table.empty:
            st.dataframe(branch_table, use_container_width=True, hide_index=True)
            st.download_button(
                "下载当前组织范围明细 CSV",
                branch_table.to_csv(index=False).encode("utf-8-sig"),
                file_name="organization_performance.csv",
                mime="text/csv",
            )

        if org_branch is not None:
            st.markdown("#### 当前分支行的产品结构与月度走势")
            branch_data = org_data
            c1, c2 = st.columns(2)
            with c1:
                product_mix = branch_data.groupby("product_type", as_index=False)["sales_amount"].sum()
                if not product_mix.empty:
                    st.plotly_chart(
                        px.pie(product_mix, names="product_type", values="sales_amount", hole=0.5),
                        use_container_width=True,
                    )
            with c2:
                branch_trend = monthly_trend(branch_data)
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
            labels={"sales_amount": "累计销售额", dimension: product_dimension, "net_flow_rate": "净流入率"},
            hover_data=["net_flow", "latest_aum", "branches"],
        )
        product_fig.update_layout(
            height=max(330, 42 * len(product_perf)), margin=dict(t=10, l=10, r=10, b=10),
            coloraxis_showscale=False, paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        )
        st.plotly_chart(product_fig, use_container_width=True)
        st.dataframe(display_performance_table(product_perf), use_container_width=True, hide_index=True)

    st.markdown("#### 总行 × 产品类型")
    cross = product_data.pivot_table(
        index="bank", columns="product_type", values="sales_amount",
        aggfunc="sum", fill_value=0,
    )
    if not cross.empty:
        heat = px.imshow(
            cross, aspect="auto", color_continuous_scale="Blues",
            labels={"x": "产品类型", "y": "总行", "color": "销售额"},
        )
        heat.update_layout(height=max(250, 70 * len(cross)), margin=dict(t=10, l=10, r=10, b=10))
        st.plotly_chart(heat, use_container_width=True)

with tab_profile:
    st.subheader("银行与区域经营画像")
    st.markdown(
        '<div class="section-note">用历史数据形成动态描述性标签，帮助识别高贡献、净流入表现较好或需要关注的经营单元。</div>',
        unsafe_allow_html=True,
    )
    profile_label = st.selectbox("画像对象", ["总行", "省份", "产品类型"], key="profile_dimension")
    profile_dimension = {"总行": "bank", "省份": "province", "产品类型": "product_type"}[profile_label]
    profiles = create_labels(df, profile_dimension)
    if not profiles.empty:
        st.dataframe(display_performance_table(profiles), use_container_width=True, hide_index=True)
        st.download_button(
            "下载当前画像标签 CSV",
            profiles.to_csv(index=False).encode("utf-8-sig"),
            file_name=f"channel_profile_{profile_dimension}.csv",
            mime="text/csv",
        )
    st.caption("画像标签随当前筛选期间动态变化，只描述样本表现，不代表永久属性或因果判断。")

with tab_opportunity:
    st.subheader("增长机会与经营短板")
    st.warning(
        "这里的机会分数是当前样本内部的相对排序，不是外部市场容量或可实现销售额预测。"
        "产品准入、适当性、银行战略、客户需求和资源成本仍需人工核实。"
    )
    opp_dimension_label = st.selectbox("比较对象", ["总行", "省份", "产品类型", "产品"])
    opp_dimension = {"总行": "bank", "省份": "province", "产品类型": "product_type", "产品": "product"}[opp_dimension_label]
    opps = opportunity_table(df, opp_dimension)
    if not opps.empty:
        top = opps.head(15).sort_values("opportunity_score")
        opp_fig = px.bar(
            top, x="opportunity_score", y=opp_dimension, orientation="h",
            color="priority", text="opportunity_score",
            labels={"opportunity_score": "内部相对机会分", opp_dimension: opp_dimension_label, "priority": "优先级"},
        )
        opp_fig.update_traces(textposition="outside", cliponaxis=False)
        opp_fig.update_layout(
            height=max(330, 38 * len(top)), margin=dict(t=10, l=10, r=60, b=10),
            paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        )
        st.plotly_chart(opp_fig, use_container_width=True)
        st.dataframe(opps, use_container_width=True, hide_index=True)
        st.download_button(
            "下载机会清单 CSV", opps.to_csv(index=False).encode("utf-8-sig"),
            file_name="growth_opportunities.csv", mime="text/csv",
        )

with tab_strategy:
    st.subheader("未来 2—3 年经营情景")
    st.markdown(
        '<div class="section-note">基于当前筛选数据最近 12 个月的销售与净流入基数，调整情景假设观察可能路径；这不是统计预测。</div>',
        unsafe_allow_html=True,
    )
    years = st.slider("推演年数", 2, 3, 3)
    a, b, c = st.columns(3)
    with a:
        cautious = st.slider("谨慎情景净流入年变化率", -0.30, 0.10, 0.00, 0.01)
    with b:
        base = st.slider("基准情景净流入年变化率", -0.10, 0.20, 0.05, 0.01)
    with c:
        optimistic = st.slider("乐观情景净流入年变化率", 0.00, 0.35, 0.12, 0.01)
    scenarios = {"谨慎": (cautious, -0.02), "基准": (base, 0.04), "乐观": (optimistic, 0.09)}
    projection = scenario_projection(df, years=years, assumptions=scenarios)
    if not projection.empty:
        proj_fig = px.line(
            projection, x="year", y="projected_net_flow", color="scenario", markers=True,
            labels={"year": "未来年份", "projected_net_flow": "推演净流入", "scenario": "情景"},
        )
        proj_fig.update_layout(height=340, margin=dict(t=10, l=10, r=10, b=10))
        st.plotly_chart(proj_fig, use_container_width=True)
        st.dataframe(projection, use_container_width=True, hide_index=True)
    st.info("请同时记录关键假设、领先指标、风险阈值和情景切换条件，不要把市场涨跌贡献误认为渠道销售贡献。")

with tab_quality:
    st.subheader("数据质量与组织关系检查")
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
        st.warning(
            f"发现 {duplicate_count:,} 行在日期、总行、省份、分支行、产品组合上重复。"
            "请确认它们是需要汇总的交易明细，还是重复导入记录。"
        )
    else:
        st.success("未发现相同日期、总行、省份、分支行、产品组合的重复记录。")
    if reused_branch_names:
        st.info(
            f"发现 {reused_branch_names} 个分支行名称对应多个总行/省份路径。"
            "组织树已按完整路径分别展示，不会仅凭分支行名称合并。"
        )

    st.markdown("#### 字段完整性")
    required_fields = ["date", "bank", "province", "branch", "product", "product_type",
                       "sales_amount", "redemption_amount", "net_flow", "end_aum"]
    completeness = pd.DataFrame({
        "字段": required_fields,
        "非空记录数": [int(df[col].notna().sum()) if col in df.columns else 0 for col in required_fields],
        "完整率": [float(df[col].notna().mean()) if col in df.columns else 0.0 for col in required_fields],
    })
    completeness["完整率"] = completeness["完整率"].map(lambda v: f"{v:.1%}")
    st.dataframe(completeness, use_container_width=True, hide_index=True)

    st.markdown("#### 当前数据口径")
    st.write(
        "- 组织层级按“总行 → 省份 → 分支行”构建；如果源数据有机构编码，建议后续接入 bank_id / branch_id。"
    )
    st.write("- 期末保有按每条组织路径 × 产品的最新一期记录汇总，不能把月末存量快照逐月累加。")
    st.write("- 如果上传的是交易流水而非月度汇总，销售与赎回可汇总，但期末保有必须先转换为期末快照口径。")
    st.write("- 当前版本没有自动识别机构更名、撤并、跨区域调整；历史组织归属需要时态机构维表支持。")
    st.caption("安全提示：请只上传虚构数据或经公司批准、充分脱敏的数据。不要将客户个人信息、银行未公开资料或内部销售数据上传至未经批准的云环境。")

st.divider()
st.caption("银行渠道战略经营工作台 · MVP | 数据分析用于辅助经营讨论，资源配置及对外经营决策须由授权人员审核。")
