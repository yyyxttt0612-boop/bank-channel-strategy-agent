from __future__ import annotations
import io
import pandas as pd
import plotly.express as px
import streamlit as st
from src.analytics import create_labels, grouped_performance, kpi_summary, monthly_trend, opportunity_table, scenario_projection
from src.data_io import validate_and_clean
from src.demo_data import make_demo_data

st.set_page_config(page_title="银行渠道战略经营 Agent", page_icon="📊", layout="wide")
st.title("银行渠道战略经营 Agent")
st.caption("MVP · 经营诊断 → 机会识别 → 情景推演 | 演示数据均为虚构数据")

with st.sidebar:
    st.header("数据来源")
    mode = st.radio("选择数据", ["虚构演示数据", "上传 CSV / Excel"], index=0)
    uploaded = st.file_uploader("上传销售明细", type=["csv", "xlsx"]) if mode == "上传 CSV / Excel" else None
    st.divider()
    st.caption("建议先用脱敏、聚合数据验证口径。未经公司批准，请勿上传客户个人信息或银行未公开资料。")

if mode == "上传 CSV / Excel":
    if uploaded is None:
        st.info("请上传 CSV 或 Excel 文件；也可切换到虚构演示数据查看工作台。")
        st.stop()
    try:
        raw = pd.read_csv(uploaded) if uploaded.name.lower().endswith(".csv") else pd.read_excel(uploaded)
        df, errors = validate_and_clean(raw)
    except Exception as exc:
        st.error(f"文件读取失败：{exc}")
        st.stop()
    if errors:
        st.error("数据校验发现问题")
        for err in errors:
            st.write(f"- {err}")
        st.stop()
    st.success(f"成功读取 {len(df):,} 行数据。上传数据尚未经过业务口径核验。")
else:
    df = make_demo_data()

if df.empty:
    st.warning("当前没有可分析的数据。")
    st.stop()

min_date, max_date = df.month.min().date(), df.month.max().date()
with st.sidebar:
    st.subheader("分析范围")
    date_range = st.date_input("月份范围", value=(min_date, max_date), min_value=min_date, max_value=max_date)
    if isinstance(date_range, tuple) and len(date_range) == 2:
        start, end = pd.Timestamp(date_range[0]), pd.Timestamp(date_range[1])
        df = df[df.month.between(start, end)]
    bank_options = ["全部"] + sorted(df.bank.dropna().astype(str).unique().tolist())
    selected_bank = st.selectbox("银行", bank_options)
    if selected_bank != "全部":
        df = df[df.bank == selected_bank]

if df.empty:
    st.warning("所选筛选条件下没有数据。")
    st.stop()

kpi = kpi_summary(df)
c1, c2, c3, c4 = st.columns(4)
c1.metric("累计销售额", f"{kpi['sales']:,.0f}")
c2.metric("累计净流入", f"{kpi['net_flow']:,.0f}")
c3.metric("最新期末保有估算", f"{kpi['aum']:,.0f}")
c4.metric("分支行数量", f"{kpi['branches']:,}")

tab_overview, tab_detail, tab_labels, tab_opps, tab_strategy, tab_data = st.tabs(
    ["经营总览", "多维分析", "历史画像", "增长机会", "战略情景", "数据说明"]
)

with tab_overview:
    st.subheader("月度销售与净流入")
    trend = monthly_trend(df)
    if not trend.empty:
        long = trend.melt(id_vars="month", value_vars=["sales_amount", "net_flow"], var_name="指标", value_name="金额")
        st.plotly_chart(px.line(long, x="month", y="金额", color="指标", markers=True), use_container_width=True)
    left, right = st.columns(2)
    with left:
        st.subheader("产品类型销售结构")
        mix = df.groupby("product_type", as_index=False).sales_amount.sum()
        st.plotly_chart(px.pie(mix, names="product_type", values="sales_amount", hole=0.45), use_container_width=True)
    with right:
        st.subheader("省份销售贡献")
        region = grouped_performance(df, "province").head(12)
        st.plotly_chart(px.bar(region, x="province", y="sales_amount", hover_data=["net_flow", "latest_aum"]), use_container_width=True)

with tab_detail:
    dimension = st.selectbox("分析维度", ["bank", "province", "branch", "product", "product_type"],
                             format_func=lambda x: {"bank":"银行","province":"省份","branch":"分支行","product":"产品","product_type":"产品类型"}[x])
    detail = grouped_performance(df, dimension)
    st.dataframe(detail, use_container_width=True, hide_index=True)
    st.download_button("下载当前维度分析 CSV", detail.to_csv(index=False).encode("utf-8-sig"),
                       file_name=f"performance_{dimension}.csv", mime="text/csv")

with tab_labels:
    dimension = st.selectbox("画像对象", ["bank", "province", "branch", "product", "product_type"],
                             format_func=lambda x: {"bank":"银行","province":"省份","branch":"分支行","product":"产品","product_type":"产品类型"}[x],
                             key="label_dimension")
    labels = create_labels(df, dimension)
    st.caption("标签是所选时间范围内的描述性规则结果，非永久属性，也不代表因果判断。")
    st.dataframe(labels, use_container_width=True, hide_index=True)
    st.download_button("下载画像标签 CSV", labels.to_csv(index=False).encode("utf-8-sig"),
                       file_name=f"labels_{dimension}.csv", mime="text/csv")

with tab_opps:
    dimension = st.selectbox("机会识别维度", ["province", "branch", "bank", "product"],
                             format_func=lambda x: {"bank":"银行","province":"省份","branch":"分支行","product":"产品"}[x])
    opps = opportunity_table(df, dimension)
    st.warning("机会分数是当前数据样本内的相对排序，不是外部市场容量或可实现销售额预测。产品准入、适当性、银行策略、客户需求和资源成本必须人工核实。")
    st.dataframe(opps, use_container_width=True, hide_index=True)
    st.download_button("下载机会清单 CSV", opps.to_csv(index=False).encode("utf-8-sig"),
                       file_name=f"opportunities_{dimension}.csv", mime="text/csv")

with tab_strategy:
    st.subheader("未来 2—3 年情景推演")
    st.caption("以下增长率为可调整的讨论假设，按最近 12 个月基数进行算术外推，不是统计预测。")
    years = st.slider("推演年数", 2, 3, 3)
    cautious = st.slider("谨慎情景净流入年变化率", -0.30, 0.10, 0.00, 0.01)
    base = st.slider("基准情景净流入年变化率", -0.10, 0.20, 0.05, 0.01)
    optimistic = st.slider("乐观情景净流入年变化率", 0.00, 0.35, 0.12, 0.01)
    scenarios = {
        "谨慎": (cautious, -0.02),
        "基准": (base, 0.04),
        "乐观": (optimistic, 0.09),
    }
    projection = scenario_projection(df, years=years, assumptions=scenarios)
    st.dataframe(projection, use_container_width=True, hide_index=True)
    st.plotly_chart(px.line(projection, x="year", y="projected_net_flow", color="scenario", markers=True),
                    use_container_width=True)
    st.info("请同时讨论关键假设、领先指标、风险阈值和情景切换条件。不要把市场涨跌贡献误认为渠道销售贡献。")

with tab_data:
    st.subheader("数据口径与治理提示")
    st.write("必需字段：date、bank、branch、province、product、product_type、sales_amount、redemption_amount、net_flow、end_aum。")
    st.write("支持部分中文列名映射；如果没有净流入字段，可由销售额减赎回额推导。")
    st.write("期末保有按各银行/分支行/产品组合的最新记录汇总，若源数据为月末存量快照，请先确认无重复快照。")
    st.write("当前版本未进行市场涨跌、分红、申赎确认日、跨币种、机构历史归属等复杂归因。")
    st.write("建议生产环境增加机构编码、产品代码、可售状态、上架天数、活动标识、网点数、客户经理覆盖、数据权限和数据质量字段。")

st.divider()
st.caption("银行渠道战略经营 Agent · MVP | 输出仅供内部分析讨论，所有经营决策须经授权人员审核。")
