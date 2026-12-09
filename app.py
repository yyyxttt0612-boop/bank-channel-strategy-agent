from __future__ import annotations

import html
import importlib
import io
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st
from reportlab.lib import colors as report_colors
from reportlab.lib.enums import TA_CENTER
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import mm
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.cidfonts import UnicodeCIDFont
from reportlab.platypus import (
    Flowable, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle,
)

# Reload analytics after GitHub hot updates in a warm Streamlit process.
import src.analytics as channel_analytics
channel_analytics = importlib.reload(channel_analytics)

create_labels = channel_analytics.create_labels
compare_periods = channel_analytics.compare_periods
customer_segment_performance = channel_analytics.customer_segment_performance
grouped_performance = channel_analytics.grouped_performance
kpi_summary = channel_analytics.kpi_summary
latest_month_comparison = channel_analytics.latest_month_comparison
management_metrics = channel_analytics.management_metrics
management_watchlist = channel_analytics.management_watchlist
monthly_trend = channel_analytics.monthly_trend
opportunity_levers = channel_analytics.opportunity_levers
opportunity_table = channel_analytics.opportunity_table
organization_performance = channel_analytics.organization_performance
scenario_projection = channel_analytics.scenario_projection
scenario_reference = channel_analytics.scenario_reference
product_channel_fit = channel_analytics.product_channel_fit
product_quality_opportunities = channel_analytics.product_quality_opportunities
channel_roi_by_bank = channel_analytics.channel_roi_by_bank
exclude_incomplete_month = channel_analytics.exclude_incomplete_month
duplicate_key_diagnostics = channel_analytics.duplicate_key_diagnostics
aum_bridge_reconciliation = channel_analytics.aum_bridge_reconciliation

from src.data_io import validate_and_clean, validate_and_clean_roi
from src.demo_data import make_demo_data


st.set_page_config(
    page_title="银行渠道战略经营工作台",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)

COLOR_SCALE = "#1f3a5f"
COLOR_QUALITY = "#2e7d6f"
COLOR_WARNING = "#a05a12"
COLOR_BASELINE = "#8a94a0"
COLOR_PALE = "#e8eef4"
px.defaults.template = "plotly_white"
px.defaults.color_discrete_sequence = [
    COLOR_SCALE, COLOR_QUALITY, COLOR_WARNING, COLOR_BASELINE
]
px.defaults.color_continuous_scale = [COLOR_PALE, COLOR_SCALE]

st.markdown(
    """
    <style>
      html, body, [class*="css"] { font-size: 14px; line-height: 1.7; }
      .stApp { background: #f7f8fa; color: #243243; }
      .block-container { max-width: 1580px; min-width: 0; padding-top: 1rem; padding-bottom: 3rem; }
      [data-testid="stHeader"] { background: rgba(247,248,250,0.96); }
      h1 { font-size: 22px !important; line-height: 1.35 !important; }
      h2 { font-size: 22px !important; line-height: 1.35 !important; }
      h3, [data-testid="stSubheader"] { font-size: 17px !important; line-height: 1.4 !important; }
      p, li, label, [data-testid="stMarkdownContainer"] { font-size: 14px; line-height: 1.7; }
      small, .stCaption, [data-testid="stCaptionContainer"] { font-size: 12px !important; line-height: 1.6; }
      [data-testid="stMetric"] {
        background: #ffffff; border: 1px solid #dfe4ea; border-radius: 8px;
        padding: 12px 14px; min-width: 0; box-shadow: none;
      }
      [data-testid="stMetricLabel"] { color: #526172; font-size: 12px; white-space: normal; overflow-wrap: anywhere; }
      [data-testid="stMetricValue"] {
        color: #172b45; font-weight: 700;
        font-size: clamp(16px, 2vw, 20px) !important;
        line-height: 1.3; white-space: normal; overflow-wrap: anywhere;
        text-overflow: clip !important; min-width: 0;
      }
      [data-testid="stDataFrame"] { max-width: 100%; min-width: 0; overflow-x: auto; }
      [data-testid="stDataEditor"] { max-width: 100%; min-width: 0; overflow-x: auto; }
      div[data-testid="stTabs"] button { font-weight: 600; font-size: 14px; }
      .hero {
        background: #1f3a5f; color: white; padding: 18px 22px;
        border-radius: 8px; margin-bottom: 12px;
      }
      .hero-kicker { color: #d7e0ea; font-size: 12px; letter-spacing: .06em; }
      .hero-title { color: white; font-size: 22px; font-weight: 700; margin: 4px 0; }
      .hero-sub { color: #e2e8ef; font-size: 14px; }
      .section-note { color: #566477; font-size: 12px; line-height: 1.7; }
      .path-chip {
        display: inline-block; color: #1f3a5f; background: #edf1f5;
        border: 1px solid #d7dfe7; padding: 4px 8px; border-radius: 6px;
        margin: 2px 4px 2px 0; font-size: 12px; font-weight: 600;
      }
      .tag {
        display: inline-block; padding: 4px 8px; margin: 3px 5px 3px 0;
        border-radius: 6px; background: #edf1f5; color: #24445f;
        border: 1px solid #dce3ea; font-size: 12px;
      }
      .tag-risk { background: #fbf1e4; color: #8a4d08; border-color: #ead5b7; }
      .tag-good { background: #eaf3f0; color: #2e7d6f; border-color: #cfe2dc; }
      .kpi-card {
        background: #fff; border: 1px solid #dfe4ea; border-radius: 8px;
        padding: 10px 12px; min-width: 0; min-height: 142px;
      }
      .kpi-label { color: #526172; font-size: 12px; font-weight: 600; }
      .kpi-value {
        color: #1f3a5f; font-size: clamp(16px, 2vw, 20px); font-weight: 700;
        line-height: 1.25; min-width: 0; white-space: normal; overflow-wrap: anywhere;
        text-overflow: clip;
      }
      .kpi-change { color: #596778; font-size: 12px; line-height: 1.45; min-height: 34px; }
      .judgment-card {
        background: #fff; border: 1px solid #dfe4ea; border-top: 3px solid #1f3a5f;
        border-radius: 8px; padding: 14px 15px; min-height: 260px; height: 100%;
        box-sizing: border-box; min-width: 0; display: flex; flex-direction: column;
      }
      .judgment-card.quality { border-top-color: #2e7d6f; }
      .judgment-card.warning { border-top-color: #a05a12; }
      .judgment-title { color: #526172; font-size: 12px; font-weight: 700; }
      .judgment-primary { display:flex; flex-direction:column; align-items:flex-start; gap:1px; margin:10px 0; }
      .judgment-value { color:#1f3a5f; font-size:22px; font-weight:700; line-height:1.25; }
      .judgment-unit { color:#667486; font-size:12px; font-weight:500; line-height:1.4; }
      .judgment-summary { color: #27384b; font-size: 14px; line-height: 1.7; min-height: 52px; }
      .judgment-evidence { color: #6c7785; font-size: 12px; line-height: 1.6; margin-top: auto; padding-top:10px; }
      .demo-watermark-strip { height:5px; background:#b56b24; border-radius:3px; margin:6px 0 10px; }
      .demo-watermark-label { color:#8b581f; font-size:11px; font-weight:700; letter-spacing:.05em; margin:0 0 8px; }
      .meta-strip { font-size: 12px; color: #526172; line-height: 1.6; }
      .tab-anchor-nav {
        position: sticky; top: 3.4rem; z-index: 20; display: flex; flex-wrap: wrap;
        gap: 6px 14px; padding: 8px 10px; margin: 4px 0 14px;
        background: rgba(255,255,255,0.96); border: 1px solid #dfe4ea; border-radius: 6px;
      }
      .tab-anchor-nav a { color: #1f3a5f; font-size: 12px; text-decoration: none; }
      .tab-anchor-nav a:hover { text-decoration: underline; }
      .subtle-card {
        background: white; border: 1px solid #dfe4ea; border-radius: 8px;
        padding: 12px 14px; min-height: 94px;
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
    """统一金额展示：万元、1位小数；负数使用会计括号。"""
    number = 0.0 if value is None or pd.isna(value) else float(value)
    formatted = f"{abs(number) / 10_000:,.1f} 万元"
    return f"({formatted})" if number < 0 else formatted


def _monthly_kpi_history(data: pd.DataFrame) -> pd.DataFrame:
    records = []
    org_keys = [column for column in ["bank", "province", "branch"] if column in data.columns]
    for month, group in data.groupby("month", sort=True):
        branches = group[org_keys].drop_duplicates().shape[0] if org_keys else 0
        records.append({
            "month": pd.Timestamp(month),
            "sales": float(group["sales_amount"].sum()),
            "redemption": float(group["redemption_amount"].sum()),
            "net_flow": float(group["net_flow"].sum()),
            "aum": float(group["end_aum"].sum()),
            "banks": int(group["bank"].nunique()),
            "branches": int(branches),
        })
    return pd.DataFrame(records).sort_values("month").set_index("month") if records else pd.DataFrame()


def _kpi_change_text(history: pd.DataFrame, field: str, kind: str = "money") -> str:
    if history.empty:
        return "缺少可比历史数据"
    latest_month = history.index.max()
    current = float(history.loc[latest_month, field])
    labels = []
    for label, offset in [("同比", 12), ("环比", 1)]:
        comparison_month = latest_month - pd.DateOffset(months=offset)
        if comparison_month not in history.index:
            labels.append(f"{label}样本不足")
            continue
        previous = float(history.loc[comparison_month, field])
        difference = current - previous
        if kind == "count":
            labels.append(f"{label} {difference:+,.0f} 家")
        elif previous > 0:
            labels.append(f"{label} {difference / previous:+.1%}")
        else:
            labels.append(f"{label}差额 {money(difference)}")
    return "  |  ".join(labels)


def _sparkline_figure(values: pd.Series, color: str) -> go.Figure:
    clean = pd.to_numeric(values, errors="coerce").dropna().tail(12)
    fig = go.Figure()
    if not clean.empty:
        fig.add_trace(go.Scatter(
            x=list(range(len(clean))), y=clean.tolist(), mode="lines",
            line=dict(color=color, width=2), hoverinfo="skip",
        ))
    fig.update_layout(
        height=20, margin=dict(l=0, r=0, t=0, b=0), showlegend=False,
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        xaxis=dict(visible=False, fixedrange=True),
        yaxis=dict(visible=False, fixedrange=True),
    )
    return fig


def render_kpi_cards(data: pd.DataFrame, summary: dict) -> None:
    history = _monthly_kpi_history(data)
    if history.empty:
        return
    latest_month = history.index.max()
    rate = summary["net_flow"] / summary["sales"] if summary["sales"] > 0 else 0.0
    redemption_rate = summary["redemption"] / summary["sales"] if summary["sales"] > 0 else 0.0
    specifications = [
        ("累计销售额", money(summary["sales"]), _kpi_change_text(history, "sales"),
         history["sales"], COLOR_SCALE),
        ("累计赎回额", money(summary["redemption"]),
         f"{_kpi_change_text(history, 'redemption')}  |  赎回率 {redemption_rate:.1%}",
         history["redemption"], COLOR_WARNING),
        ("累计净流入", money(summary["net_flow"]),
         f"{_kpi_change_text(history, 'net_flow')}  |  净流入率 {rate:.1%}",
         history["net_flow"], COLOR_QUALITY),
        ("最新期末保有", money(summary["aum"]), _kpi_change_text(history, "aum"),
         history["aum"], COLOR_SCALE),
        ("合作总行", f"{summary['banks']:,} 家", _kpi_change_text(history, "banks", "count"),
         history["banks"], COLOR_BASELINE),
        ("活跃分支机构", f"{summary['branches']:,} 家",
         _kpi_change_text(history, "branches", "count"),
         history["branches"], COLOR_BASELINE),
    ]
    st.markdown("### 核心经营指标｜数值、变化与近12期趋势")
    for row_index in range(2):
        columns = st.columns(3)
        for offset, column in enumerate(columns):
            label, value, change, series, color = specifications[row_index * 3 + offset]
            with column.container(border=True):
                st.markdown(f'<div class="kpi-label">{html.escape(label)}</div>', unsafe_allow_html=True)
                st.markdown(f'<div class="kpi-value">{html.escape(value)}</div>', unsafe_allow_html=True)
                st.markdown(f'<div class="kpi-change">{html.escape(change)}</div>', unsafe_allow_html=True)
                render_plotly_chart(
                    _sparkline_figure(series, color),
                    use_container_width=True,
                    config={"displayModeBar": False, "staticPlot": True},
                    key=f"kpi_sparkline_{row_index}_{offset}",
                )
    st.caption(f"趋势按当前筛选范围汇总，最多展示最近12个完整月度期间；统计截至 {latest_month:%Y-%m}。")


def render_section_nav(prefix: str, items: list[tuple[str, str]]) -> None:
    links = "".join(
        f'<a href="#{html.escape(prefix)}-{html.escape(anchor)}">{html.escape(label)}</a>'
        for anchor, label in items
    )
    st.markdown(f'<nav class="tab-anchor-nav">{links}</nav>', unsafe_allow_html=True)


def render_section_anchor(prefix: str, anchor: str) -> None:
    st.markdown(
        f'<div id="{html.escape(prefix)}-{html.escape(anchor)}"></div>',
        unsafe_allow_html=True,
    )


class _OnePagerTrendChart(Flowable):
    def __init__(
        self, trend: pd.DataFrame, width: float, height: float = 91,
        demo_watermark: bool = False,
    ):
        super().__init__()
        self.trend = trend.tail(12).copy()
        self.width = width
        self.height = height
        self.demo_watermark = demo_watermark

    def wrap(self, availWidth, availHeight):
        self.width = availWidth
        return self.width, self.height

    def draw(self):
        canvas = self.canv
        canvas.setFont("STSong-Light", 7)
        canvas.setFillColor(report_colors.HexColor("#1f3a5f"))
        canvas.drawString(0, self.height - 8, "近12个完整月份｜销售额柱形 + 净流入折线，金额单位：万元")
        if self.trend.empty:
            return
        sales = self.trend["sales_amount"].astype(float).to_numpy() / 10_000
        flows = self.trend["net_flow"].astype(float).to_numpy() / 10_000
        months = [pd.Timestamp(value).strftime("%y-%m") for value in self.trend["month"]]
        n = len(sales)
        left, right = 42, self.width - 8
        plot_width = max(right - left, 20)
        step = plot_width / max(n, 1)
        bar_width = min(step * 0.58, 16)
        max_sales = max(float(np.max(sales)), 0.01)
        max_flow = max(float(np.max(np.abs(flows))), 0.01)

        canvas.setStrokeColor(report_colors.HexColor("#d8dee6"))
        canvas.line(left, 48, right, 48)
        canvas.line(left, 14, right, 14)
        canvas.setFillColor(report_colors.HexColor("#1f3a5f"))
        canvas.setFont("STSong-Light", 6)
        canvas.drawString(0, 67, "销售额")
        canvas.drawString(0, 28, "净流入")
        canvas.setFont("Helvetica", 5.5)
        canvas.setFillColor(report_colors.HexColor("#677487"))

        points = []
        for i, (sale, flow) in enumerate(zip(sales, flows)):
            center_x = left + step * (i + 0.5)
            bar_height = sale / max_sales * 26
            canvas.setFillColor(report_colors.HexColor("#1f3a5f"))
            canvas.rect(center_x - bar_width / 2, 49, bar_width, bar_height, stroke=0, fill=1)
            flow_y = 14 + (flow / max_flow + 1) * 15
            points.append((center_x, flow_y))
            if i % max(1, n // 6) == 0 or i == n - 1:
                canvas.setFillColor(report_colors.HexColor("#677487"))
                canvas.drawCentredString(center_x, 3, months[i])

        canvas.setStrokeColor(report_colors.HexColor("#2e7d6f"))
        canvas.setLineWidth(1.6)
        for first, second in zip(points[:-1], points[1:]):
            canvas.line(first[0], first[1], second[0], second[1])
        canvas.setFillColor(report_colors.HexColor("#2e7d6f"))
        for x, y in points:
            canvas.circle(x, y, 1.8, stroke=0, fill=1)
        if self.demo_watermark:
            canvas.setFillColor(report_colors.HexColor("#8b581f"))
            canvas.setFont("STSong-Light", 5.5)
            canvas.drawRightString(self.width, 1, "演示数据")


class _OnePagerBankChart(Flowable):
    def __init__(
        self, bank_data: pd.DataFrame, width: float, height: float = 73,
        demo_watermark: bool = False,
    ):
        super().__init__()
        self.bank_data = bank_data.head(4).copy()
        self.width = width
        self.height = height
        self.demo_watermark = demo_watermark

    def wrap(self, availWidth, availHeight):
        self.width = availWidth
        return self.width, self.height

    def draw(self):
        canvas = self.canv
        canvas.setFont("STSong-Light", 7)
        canvas.setFillColor(report_colors.HexColor("#1f3a5f"))
        canvas.drawString(0, self.height - 8, "总行销售贡献｜前4家，单位：万元")
        if self.bank_data.empty:
            return
        max_value = max(float(self.bank_data["sales_amount"].max()), 1.0)
        left, right = 65, self.width - 56
        bar_width = max(right - left, 20)
        canvas.setFont("STSong-Light", 6.5)
        for index, row in enumerate(self.bank_data.itertuples(index=False)):
            y = self.height - 25 - index * 14
            amount = float(row.sales_amount)
            share = float(row.sales_share)
            canvas.setFillColor(report_colors.HexColor("#586677"))
            canvas.drawString(0, y + 2, str(row.bank)[:12])
            canvas.setFillColor(report_colors.HexColor("#e8eef4"))
            canvas.rect(left, y, bar_width, 7, stroke=0, fill=1)
            canvas.setFillColor(report_colors.HexColor("#1f3a5f"))
            canvas.rect(left, y, bar_width * amount / max_value, 7, stroke=0, fill=1)
            canvas.setFillColor(report_colors.HexColor("#526172"))
            canvas.setFont("Helvetica", 6)
            canvas.drawRightString(self.width, y + 1, f"{amount / 10_000:,.1f}万元 | {share:.1%}")
            canvas.setFont("STSong-Light", 6.5)
        if self.demo_watermark:
            canvas.setFillColor(report_colors.HexColor("#8b581f"))
            canvas.setFont("STSong-Light", 5.5)
            canvas.drawRightString(self.width, 0, "演示数据")


def build_monthly_onepager_pdf(
    data: pd.DataFrame,
    kpi: dict,
    decisions: pd.DataFrame,
    conclusions: list[str],
    data_cutoff: str,
    data_owner: str,
    next_update: str,
    demo_watermark: bool = False,
) -> bytes:
    """Create an A4 portrait one-page operating review PDF with vector charts and decision log."""
    pdfmetrics.registerFont(UnicodeCIDFont("STSong-Light"))
    pdfmetrics.registerFontFamily(
        "STSong-Light",
        normal="STSong-Light",
        bold="STSong-Light",
        italic="STSong-Light",
        boldItalic="STSong-Light",
    )
    buffer = io.BytesIO()
    page_width, page_height = A4
    doc = SimpleDocTemplate(
        buffer, pagesize=A4,
        leftMargin=10 * mm, rightMargin=10 * mm,
        topMargin=8 * mm, bottomMargin=8 * mm,
        title="银行渠道月度经营一页纸",
    )
    title_style = ParagraphStyle(
        "CNTitle", fontName="STSong-Light", fontSize=14, leading=17,
        alignment=TA_CENTER, textColor=report_colors.HexColor("#1f3a5f"),
        spaceAfter=3,
    )
    meta_style = ParagraphStyle(
        "CNMeta", fontName="STSong-Light", fontSize=6.7, leading=8.5,
        textColor=report_colors.HexColor("#586677"), alignment=TA_CENTER,
    )
    heading_style = ParagraphStyle(
        "CNHeading", fontName="STSong-Light", fontSize=8.2, leading=10,
        textColor=report_colors.HexColor("#1f3a5f"), spaceBefore=4, spaceAfter=3,
    )
    body_style = ParagraphStyle(
        "CNBody", fontName="STSong-Light", fontSize=7.1, leading=9.2,
        textColor=report_colors.HexColor("#334155"), wordWrap="CJK",
    )
    small_style = ParagraphStyle(
        "CNSmall", fontName="STSong-Light", fontSize=6.3, leading=8,
        textColor=report_colors.HexColor("#5f6d7c"), wordWrap="CJK",
    )
    story = [
        Paragraph(
            "银行渠道月度经营一页纸" + ("｜演示数据" if demo_watermark else ""),
            title_style,
        ),
        Paragraph(
            f"分析期间：{pd.Timestamp(data.month.min()):%Y-%m} 至 {pd.Timestamp(data.month.max()):%Y-%m}"
            f"｜数据截止：{data_cutoff}｜数据负责人：{data_owner}｜下次更新：{next_update}",
            meta_style,
        ),
        Spacer(1, 3),
    ]
    kpi_items = [
        ("累计销售额", money(kpi["sales"])),
        ("累计赎回额", money(kpi["redemption"])),
        ("累计净流入", money(kpi["net_flow"])),
        ("最新期末保有", money(kpi["aum"])),
        ("合作总行", f"{kpi['banks']:,} 家"),
        ("活跃分支机构", f"{kpi['branches']:,} 家"),
    ]
    kpi_cells = [
        Paragraph(f"<b>{label}</b><br/><font size='10'>{value}</font>", body_style)
        for label, value in kpi_items
    ]
    kpi_table = Table(
        [kpi_cells[:3], kpi_cells[3:]],
        colWidths=[(page_width - 20 * mm) / 3] * 3,
        rowHeights=[15 * mm, 15 * mm],
    )
    kpi_table.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, -1), report_colors.HexColor("#f4f6f8")),
        ("BOX", (0, 0), (-1, -1), 0.5, report_colors.HexColor("#dfe4ea")),
        ("INNERGRID", (0, 0), (-1, -1), 0.35, report_colors.HexColor("#dfe4ea")),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("LEFTPADDING", (0, 0), (-1, -1), 7),
        ("RIGHTPADDING", (0, 0), (-1, -1), 7),
    ]))
    story.extend([kpi_table, Paragraph("本期经营判断", heading_style)])
    for index, conclusion in enumerate(conclusions[:3], start=1):
        story.append(Paragraph(f"{index}. {html.escape(conclusion)}", body_style))
    story.extend([
        Paragraph("销售与净流入趋势", heading_style),
        _OnePagerTrendChart(
            monthly_trend(data), page_width - 20 * mm, 91,
            demo_watermark=demo_watermark,
        ),
        Paragraph("总行销售贡献", heading_style),
    ])
    bank_all = grouped_performance(data, "bank").sort_values(
        "sales_amount", ascending=False
    )
    bank_total = float(bank_all["sales_amount"].sum()) if not bank_all.empty else 0.0
    bank_data = bank_all.head(4).copy()
    bank_data["sales_share"] = (
        bank_data["sales_amount"] / bank_total if bank_total > 0 else 0.0
    )
    story.append(_OnePagerBankChart(
        bank_data, page_width - 20 * mm, 73,
        demo_watermark=demo_watermark,
    ))
    story.append(Paragraph("会议待决策事项", heading_style))

    decision_rows = [[
        Paragraph("事项", small_style),
        Paragraph("会议拟定结论", small_style),
        Paragraph("建议方案", small_style),
        Paragraph("责任人", small_style),
        Paragraph("完成日", small_style),
        Paragraph("状态", small_style),
    ]]
    for row in decisions.to_dict("records"):
        decision_rows.append([
            Paragraph(html.escape(str(row.get("待决策事项", ""))), small_style),
            Paragraph(html.escape(str(row.get("会议拟定结论", ""))), small_style),
            Paragraph(html.escape(str(row.get("建议方案", ""))), small_style),
            Paragraph(html.escape(str(row.get("牵头责任人 / 部门", ""))), small_style),
            Paragraph(html.escape(str(row.get("计划完成日期", ""))), small_style),
            Paragraph(html.escape(str(row.get("决策状态", ""))), small_style),
        ])
    decision_table = Table(
        decision_rows,
        colWidths=[31 * mm, 34 * mm, 62 * mm, 24 * mm, 20 * mm, 19 * mm],
        repeatRows=1,
    )
    decision_table.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), report_colors.HexColor("#e8eef4")),
        ("TEXTCOLOR", (0, 0), (-1, 0), report_colors.HexColor("#1f3a5f")),
        ("GRID", (0, 0), (-1, -1), 0.35, report_colors.HexColor("#dfe4ea")),
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ("LEFTPADDING", (0, 0), (-1, -1), 3),
        ("RIGHTPADDING", (0, 0), (-1, -1), 3),
        ("TOPPADDING", (0, 0), (-1, -1), 3),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 3),
    ]))
    story.extend([
        decision_table,
        Spacer(1, 4),
        Paragraph(
            "说明：净流入是期间流量，期末保有是时点存量；机会线索不等于市场潜力或产品适当性结论。"
            "本页为当前筛选范围的经营复盘摘要，最终资源配置由授权人员决策。",
            small_style,
        ),
    ])
    doc.build(story)
    return buffer.getvalue()


def render_judgment_card(
    column, title: str, primary: str, summary: str, evidence: str, variant: str = "scale"
) -> None:
    match = __import__("re").match(r"^([+\-]?[\d.,]+%?)\s+(.+)$", str(primary))
    if match:
        value_html = f'<div class="judgment-value">{html.escape(match.group(1))}</div><div class="judgment-unit">{html.escape(match.group(2))}</div>'
    else:
        value_html = f'<div class="judgment-value">{html.escape(str(primary))}</div>'
    safe = [html.escape(str(value)) for value in [title, summary, evidence]]
    column.markdown(
        f'<div class="judgment-card {variant}">'
        f'<div class="judgment-title">{safe[0]}</div>'
        f'<div class="judgment-primary">{value_html}</div>'
        f'<div class="judgment-summary">{safe[1]}</div>'
        f'<div class="judgment-evidence">{safe[2]}</div>'
        '</div>',
        unsafe_allow_html=True,
    )


def scenario_interval_figure(
    projection: pd.DataFrame, value_column: str, volatility: float, axis_title: str
) -> go.Figure:
    pivot = projection.pivot(index="year", columns="scenario", values=value_column).sort_index()
    years = pivot.index.tolist()
    base = pivot["基准"].astype(float)
    spread = base.abs() * max(float(volatility), 0.01) * np.sqrt(np.arange(1, len(base) + 1))
    upper = base + spread
    lower = base - spread
    scale_factor = 10_000.0

    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=years, y=(upper / scale_factor).tolist(), mode="lines",
        line=dict(color="#9aa9ba", width=1.4, dash="dot"),
        name="基准上沿（+1σ）", hoverinfo="skip",
    ))
    fig.add_trace(go.Scatter(
        x=years, y=(lower / scale_factor).tolist(), mode="lines",
        line=dict(color="#9aa9ba", width=1.4, dash="dot"),
        name="基准下沿（-1σ）", hoverinfo="skip",
    ))
    for scenario, name, color, dash in [
        ("谨慎", "谨慎｜虚线", "#9aa9ba", "dash"),
        ("基准", "基准｜实线", COLOR_SCALE, "solid"),
        ("乐观", "乐观｜点划线", "#5f82a8", "dashdot"),
    ]:
        fig.add_trace(go.Scatter(
            x=years, y=(pivot[scenario] / scale_factor).tolist(),
            mode="lines+markers", name=name,
            line=dict(color=color, width=2.5, dash=dash),
            marker=dict(size=7),
            hovertemplate=f"第%{{x}}年<br>{axis_title} %{{y:,.1f}} 万元<extra>{scenario}</extra>",
        ))
    fig.update_layout(
        height=340, margin=dict(t=42, l=45, r=15, b=35),
        xaxis=dict(tickmode="array", tickvals=years, ticktext=[f"第{int(year)}年" for year in years]),
        yaxis=dict(tickformat=",.1f"),
        yaxis_title="",
        legend=dict(orientation="h", y=1.18, x=0),
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        font=dict(size=12, color="#334155"),
    )
    fig.add_annotation(
        x=0, y=1.12, xref="paper", yref="paper", text=html.escape(axis_title),
        showarrow=False, xanchor="left", yanchor="bottom",
        font=dict(size=12, color="#526172"),
    )
    return fig


def compact_dataframe(data, primary_columns: list[str] | None = None, **kwargs) -> None:
    """Show at most five columns initially; remaining fields stay available in the table column chooser."""
    kwargs.setdefault("use_container_width", True)
    columns = list(data.columns) if hasattr(data, "columns") else []
    if len(columns) <= 5:
        st.dataframe(data, **kwargs)
        return
    visible = [
        column for column in (primary_columns or columns[:5])
        if column in columns
    ][:5]
    hidden = [column for column in columns if column not in visible]
    config = dict(kwargs.pop("column_config", {}) or {})
    for column in hidden:
        config.setdefault(column, None)
    kwargs.setdefault("column_order", [*visible, *hidden])
    st.dataframe(data, column_config=config, **kwargs)


def render_plotly_chart(figure, *args, **kwargs):
    """Render charts with a visible demo watermark on every plotted figure."""
    if st.session_state.get("_demo_data_active", False):
        figure.add_annotation(
            x=1, y=0, xref="paper", yref="paper", text="演示数据",
            showarrow=False, xanchor="right", yanchor="bottom",
            font=dict(size=10, color="#8b581f"),
            bgcolor="rgba(255,255,255,0.82)", bordercolor="#d9c49f",
            borderwidth=0.5, borderpad=2,
        )
    return st.plotly_chart(figure, *args, **kwargs)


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
    for col in [
        "累计销售额", "累计赎回额", "累计净流入", "最新期末保有",
        "期末保有", "净流入变化", "归因管理费收入", "渠道总成本",
    ]:
        if col in out:
            out[col] = out[col].map(lambda value: money(value) if pd.notna(value) else "—")
    for col in ["累计净流入率", "近12个月净流入率", "销售贡献占比", "赎回率"]:
        if col in out:
            out[col] = out[col].map(lambda v: f"{v:.1%}" if pd.notna(v) else "—")
    for col in ["近12个月销售同比"]:
        if col in out:
            out[col] = out[col].map(lambda v: f"{v:+.1%}" if pd.notna(v) else "样本不足")
    return out


def display_comparison_table(data: pd.DataFrame) -> pd.DataFrame:
    if data.empty:
        return data
    out = data.rename(columns={"环比/较上期变化率": "较上期变化率"}).copy()
    amount_columns = ["本期", "上期", "去年同期", "环比/较上期变化", "同比变化"]
    for col in amount_columns:
        if col in out:
            out[col] = out[col].map(lambda v: money(v) if pd.notna(v) else "—")
    for col in ["较上期变化率", "同比变化率"]:
        if col in out:
            out[col] = out[col].map(lambda v: f"{v:+.1%}" if pd.notna(v) else "样本不足")
    return out


def make_tree_chart(data: pd.DataFrame, metric: str = "sales_amount"):
    if data.empty:
        return None
    grouped = data.groupby(["bank", "province", "branch"], as_index=False, dropna=False)[metric].sum()
    if grouped.empty or grouped[metric].sum() <= 0:
        return None
    display_metric = "销售额（万元）" if metric == "sales_amount" else f"{metric}（万元）"
    grouped["amount_wan"] = grouped[metric] / 10_000
    fig = px.sunburst(
        grouped, path=["bank", "province", "branch"], values="amount_wan",
        color="amount_wan", color_continuous_scale=["#e8eef4", COLOR_SCALE], maxdepth=3,
        labels={"amount_wan": display_metric},
    )
    fig.update_traces(
        textinfo="label+percent entry",
        insidetextorientation="radial",
        hovertemplate=(
            "<b>%{label}</b><br>" + display_metric
            + "：%{value:,.1f}<br>占上级：%{percentParent:.1%}<extra></extra>"
        ),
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
            st.markdown("**必需字段：** 日期、总行、分支行、省份、产品、产品类型、销售额、赎回额、净流入、期末保有。")
            st.caption("增强分析可选：客群分类 / 年龄段 / 资产分层 / 风险偏好 / 客户来源、客户数 / 活跃客户 / 新增客户 / 客群保有，以及渠道费用 / 活动费用。")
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




def render_management_alerts(data: pd.DataFrame, topics: list[str], title: str = "经营预警与管理提示") -> None:
    """Show management signals as readable cards so long actions are never clipped in a narrow table."""
    attention = management_watchlist(data)
    if attention.empty:
        return
    relevant = attention[attention["关注事项"].isin(topics)].copy()
    if relevant.empty:
        st.caption("当前范围未触发本窗口的预设预警规则；未触发不代表没有潜在风险。")
        return
    st.markdown(f"#### {title}")
    for _, item in relevant.iterrows():
        with st.container(border=True):
            st.markdown(f"**{item['优先级']}｜{item['关注事项']}**")
            st.write(f"当前信号：{item['当前信号']}")
            st.write(f"管理动作：{item['管理动作']}")
            st.caption(
                f"下期监控：{item['下期监控指标']}｜判断依据：{item['判断依据']}"
            )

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


df_loaded, data_source_label = load_data()
if df_loaded.empty:
    st.warning("当前数据为空，没有可分析的记录。")
    st.stop()

st.sidebar.markdown("---")
st.sidebar.markdown("### 日期口径")
grain_label = st.sidebar.selectbox(
    "日期字段含义",
    ["自动识别", "月度汇总", "日度明细"],
    help=(
        "月度汇总的日期是月份标签；日度明细按实际交易日期记录。"
        "自动识别无法仅凭月初日期证明当月已经结账：当前月会按保守口径剔除；"
        "确认源文件是已结账的月度汇总时，请明确选择“月度汇总”。"
    ),
)
grain_value = {
    "自动识别": "auto",
    "月度汇总": "monthly",
    "日度明细": "daily",
}[grain_label]
df_raw, date_status = exclude_incomplete_month(df_loaded, grain_value)
identified_grain = "月份（YYYY-MM）" if date_status["grain"] == "monthly" else "交易日（YYYY-MM-DD）"
if grain_label == "自动识别":
    st.sidebar.info(f"当前识别为：{identified_grain}")
else:
    st.sidebar.caption(f"当前手动指定为：{identified_grain}")

if df_raw.empty:
    cutoff_label = (
        date_status["data_cutoff"].strftime("%Y-%m-%d")
        if date_status["data_cutoff"] is not None else "未知"
    )
    st.error(
        f"日度数据截至 {cutoff_label}，当前没有已结束的完整月份可供同比 / 环比分析。"
        "请补充完整月份，或在上方手动指定日期口径后重新校验。"
    )
    st.stop()

with st.sidebar.expander("数据更新责任与排期", expanded=False):
    data_owner = st.text_input(
        "数据负责人 / 岗位", value="渠道运营岗",
        placeholder="例如：渠道运营岗 / 数据运营岗",
        key="data_owner_input",
    )
    next_update_date = st.date_input(
        "下次更新日期", value=None, format="YYYY-MM-DD",
        key="next_update_date_input",
    )

min_date = df_raw["month"].min().date()
max_date = df_raw["month"].max().date()
st.sidebar.markdown("---")
st.sidebar.markdown("### 全局筛选")
date_range = st.sidebar.date_input(
    "统计期间", value=(min_date, max_date), min_value=min_date, max_value=max_date,
)
start_date, end_date = pd.Timestamp(min_date), pd.Timestamp(max_date)
if isinstance(date_range, (tuple, list)) and len(date_range) == 2:
    start_date, end_date = pd.Timestamp(date_range[0]), pd.Timestamp(date_range[1])
    df = df_raw[df_raw["month"].between(start_date, end_date)].copy()
else:
    df = df_raw.copy()

bank_list = sorted(df["bank"].dropna().astype(str).unique().tolist())
role_view = st.sidebar.radio(
    "角色工作视图", ["领导驾驶舱", "渠道经理", "数据管理员"],
    key="role_view_mode",
    help="仅用于页面入口与数据范围快捷选择，不等同企业身份认证或权限隔离。",
)
if role_view == "渠道经理":
    manager_bank = st.sidebar.selectbox(
        "我负责的总行范围", bank_list, key="manager_bank_scope"
    ) if bank_list else None
    selected_bank_global = manager_bank if manager_bank else "全部总行"
else:
    selected_bank_global = st.sidebar.selectbox("总行范围", ["全部总行", *bank_list])
# Reset nested organization selectors whenever the global date/bank scope changes.
global_scope_signature = (str(date_range), selected_bank_global)
if st.session_state.get("_global_scope_signature") != global_scope_signature:
    st.session_state["history_org_bank"] = "全部总行"
    st.session_state["history_org_province"] = "全部省份"
    st.session_state["history_org_branch"] = None
    st.session_state["_global_scope_signature"] = global_scope_signature
if selected_bank_global != "全部总行":
    df = df[df["bank"].astype(str) == selected_bank_global].copy()
if df.empty:
    st.warning("当前筛选条件下没有记录，请扩大统计期间或调整总行范围。")
    st.stop()

is_demo_data = "虚构演示数据" in data_source_label
st.session_state["_demo_data_active"] = bool(is_demo_data)
st.markdown(
    """
    <div class="hero">
      <div class="hero-kicker">BANK CHANNEL STRATEGY WORKBENCH</div>
      <div class="hero-title">银行渠道战略经营工作台</div>
      <div class="hero-sub">历史经营诊断 · 产品渠道表现 · 动态画像 · 增长机会 · 战略情景</div>
    </div>
    """,
    unsafe_allow_html=True,
)
if is_demo_data:
    st.markdown(
        '<div class="demo-watermark-strip"></div><div class="demo-watermark-label">演示数据｜仅用于功能演示，非真实银行经营数据</div>',
        unsafe_allow_html=True,
    )
if role_view == "渠道经理":
    st.caption("渠道经理视图：所有页面指标和机会清单均限定在当前选择的负责总行范围。")
elif role_view == "数据管理员":
    st.caption("数据管理员视图：数据质量与接入、字段模板和口径字典置于首位。")
else:
    st.caption("领导驾驶舱：默认进入经营总览，集中查看结论、核心指标和待决策事项。")
source_col, period_col, rows_col, cutoff_col, update_col = st.columns([1.55, 1.15, 0.75, 1.55, 1.5])
source_col.caption(f"当前数据：{data_source_label}")
period_col.caption(f"分析期间：{df['month'].min():%Y-%m} 至 {df['month'].max():%Y-%m}")
rows_col.caption(f"有效记录：{len(df):,} 行")
identified_grain = "月度汇总" if date_status["grain"] == "monthly" else "日度明细"
grain_origin = "自动识别为" if grain_label == "自动识别" else "手动指定为"
if date_status["excluded_month"] is not None:
    progress = date_status["excluded_month_calendar_progress"]
    progress_label = (
        f"{date_status['excluded_month_calendar_days']}/"
        f"{date_status['excluded_month_total_days']} 天"
    )
    cutoff_col.caption(
        f"日期字段：{grain_origin}{identified_grain}｜数据截止 "
        f"{date_status['data_cutoff']:%Y-%m-%d}｜"
        f"{date_status['excluded_month']:%Y-%m} 日历进度 {progress_label}"
        f"（{progress:.1%}）｜未完整月已剔除"
    )
elif date_status["grain"] == "monthly":
    cutoff_col.caption(
        f"日期字段：{grain_origin}{identified_grain}｜"
        f"最新完整月 {date_status['latest_complete_month']:%Y-%m}"
    )
else:
    cutoff_col.caption(
        f"日期字段：{grain_origin}{identified_grain}｜"
        f"数据截止 {date_status['data_cutoff']:%Y-%m-%d}｜"
        "最新月份已按完整月规则校验"
    )
next_update_label = next_update_date.strftime("%Y-%m-%d") if next_update_date else "待排期"
owner_label = data_owner.strip() if data_owner and data_owner.strip() else "渠道运营岗"
update_col.markdown(
    f'<div class="meta-strip">下次更新：{html.escape(next_update_label)}<br>'
    f'数据负责人：{html.escape(owner_label)}<br>更新节奏：每月5日前</div>',
    unsafe_allow_html=True,
)

tab_labels = (
    ["数据质量", "口径字典", "经营总览", "历史经营分析", "产品 × 渠道",
     "经营画像", "增长机会", "战略情景"]
    if role_view == "数据管理员"
    else (
        ["我的渠道", "增长机会", "产品 × 渠道", "经营画像", "历史经营分析",
         "战略情景", "数据质量", "口径字典"]
        if role_view == "渠道经理"
        else ["经营总览", "历史经营分析", "产品 × 渠道", "经营画像",
              "增长机会", "战略情景", "数据质量", "口径字典"]
    )
)
tab_lookup = dict(zip(tab_labels, st.tabs(tab_labels)))
tab_overview = tab_lookup["我的渠道" if role_view == "渠道经理" else "经营总览"]
tab_history = tab_lookup["历史经营分析"]
tab_product = tab_lookup["产品 × 渠道"]
tab_profile = tab_lookup["经营画像"]
tab_opportunity = tab_lookup["增长机会"]
tab_strategy = tab_lookup["战略情景"]
tab_quality = tab_lookup["数据质量"]
tab_dictionary = tab_lookup["口径字典"]

with tab_overview:
    st.subheader("我的渠道经营看板" if role_view == "渠道经理" else "经营总览")
    st.caption(
        "本页集中呈现本期判断、核心 KPI 与待决策事项；其他分析页只保留可展开的简要摘要。"
    )
    kpi = kpi_summary(df)
    render_kpi_cards(df, kpi)
    st.markdown("## 本期经营结论｜3 条判断 + 2 项待决策")
    st.caption(
        "先看本期最重要的经营判断和待决策事项。结论基于当前筛选范围和已提供字段；"
        "缺少银行内部数据、准入数据或费用归因时，不作越界推断。"
    )
    home_metrics = management_metrics(df)
    product_summary = grouped_performance(df, "product_type")
    if not product_summary.empty:
        product_summary["sales_share"] = product_summary.sales_amount / max(
            float(product_summary.sales_amount.sum()), 1.0
        )
        top_sales_type = product_summary.sort_values("sales_amount", ascending=False).iloc[0]
        flow_candidates = product_summary[product_summary.sales_amount > 0].dropna(
            subset=["net_flow_rate"]
        )
        top_flow_type = (
            flow_candidates.sort_values("net_flow_rate", ascending=False).iloc[0]
            if not flow_candidates.empty else None
        )
    else:
        top_sales_type = None
        top_flow_type = None
    low_share_quality = product_quality_opportunities(df)
    
    bridge = aum_bridge_reconciliation(df)
    branch_summary = organization_performance(df).sort_values(
        "sales_amount", ascending=False
    )
    flow_rate = home_metrics["net_flow_rate"] if home_metrics else 0.0
    redemption_rate = home_metrics["redemption_rate"] if home_metrics else 0.0
    
    latest_change_text = "最新完整月同比 / 环比样本不足"
    if home_metrics:
        change_parts = []
        if pd.notna(home_metrics["latest_month_yoy"]):
            change_parts.append(f"最新完整月销售同比 {home_metrics['latest_month_yoy']:+.1%}")
        if pd.notna(home_metrics["latest_month_mom"]):
            change_parts.append(f"环比 {home_metrics['latest_month_mom']:+.1%}")
        if change_parts:
            latest_change_text = "｜".join(change_parts)
    
    bridge_evidence = (
        (
            f"较上期期末 {'+' if bridge['begin_vs_previous_end_delta'] >= 0 else ''}{money(bridge['begin_vs_previous_end_delta'])}；"
            "期初保有与上期期末保有按组织 / 产品路径逐项匹配。"
        )
        if bridge["available"] and bridge.get("begin_vs_previous_end_delta") is not None
        else (
            "保有桥接字段齐备，但缺少可一一匹配的上期期末保有，无法比较期初差额。"
            if bridge["available"] else
            "缺少期初保有 / 投资损益 / 其他调整字段，暂不能解释保有变化。"
        )
    )
    summary_cols = st.columns(3)
    render_judgment_card(
        summary_cols[0],
        "判断 1｜增长与资金质量",
        f"{flow_rate:.1%} 净流入率",
        (
            f"累计净流入 {money(kpi['net_flow'])}，赎回 {money(kpi['redemption'])}；"
            f"期末保有 {money(kpi['aum'])} 是独立存量指标，不等同累计净流入。"
        ),
        f"{latest_change_text}。{bridge_evidence}",
        "quality",
    )
    
    if not low_share_quality.empty:
        lead_quality = low_share_quality.iloc[0]
        quality_primary = f"{lead_quality['net_flow_rate']:.1%} 净流入率"
        quality_summary = (
            f"{lead_quality['product_type']}销售占比 {lead_quality['sales_share']:.1%}，"
            f"净流入率 {lead_quality['net_flow_rate']:.1%}，"
            f"高于整体 {lead_quality['net_flow_rate_uplift']:.1%}。"
            "这是低占比、高质量的优先核查线索。"
        )
        quality_evidence = (
            f"销售贡献最高为 {top_sales_type['product_type']}（{top_sales_type.sales_share:.1%}）；"
            "筛查条件：销售占比 ≤15%、高于整体至少5个百分点、观察不少于3个月。"
        ) if top_sales_type is not None else "需继续核验准入、在售网点、客群适配与资源成本。"
    else:
        quality_primary = (
            f"{top_flow_type.net_flow_rate:.1%} 净流入率"
            if top_flow_type is not None else "样本不足"
        )
        quality_summary = (
            f"当前销售贡献最高为 {top_sales_type['product_type']}（{top_sales_type.sales_share:.1%}）。"
            if top_sales_type is not None else "当前产品样本不足，无法形成可靠的结构机会判断。"
        )
        quality_evidence = (
            f"净流入率最高为 {top_flow_type['product_type']}，但尚未同时满足低占比、高于整体5个百分点和至少3个月观察条件。"
            if top_flow_type is not None else
            "需要补充完整产品类型、销售与净流入数据。"
        )
    render_judgment_card(
        summary_cols[1],
        "判断 2｜产品结构与质量线索",
        quality_primary,
        quality_summary,
        quality_evidence + " 该线索不等于客户需求或适当性结论。",
        "quality",
    )
    
    bank_count = int(df["bank"].nunique())
    branch_count = int(len(branch_summary))
    if home_metrics and home_metrics["bank_concentration_informative"]:
        channel_primary = f"{home_metrics['bank_hhi']:.2f} HHI"
        channel_summary = (
            f"当前覆盖 {bank_count} 家总行、{branch_count} 家有销售分支机构；"
            f"最大一家总行贡献 {home_metrics['top_bank_share']:.1%}。"
        )
    else:
        channel_primary = "单一总行样本"
        channel_summary = f"当前覆盖 {bank_count} 家总行、{branch_count} 家有销售分支机构，无法评价总行间集中度。"
    if home_metrics and home_metrics["branch_concentration_informative"]:
        channel_evidence = (
            f"分支行 HHI {home_metrics['branch_hhi']:.2f}；"
            f"最大分支行销售占比 {branch_summary.iloc[0]['sales_share']:.1%}。"
        )
        if home_metrics["top3_branch_share_informative"]:
            channel_evidence += f"前三家分支行合计 {home_metrics['top3_branch_share']:.1%}。"
        else:
            channel_evidence += "有效分支样本少于6家，前三家份额不作判断。"
    else:
        channel_evidence = "当前有效分支机构不超过1家，无法评价分支间集中程度。"
    render_judgment_card(
        summary_cols[2],
        "判断 3｜渠道结构与覆盖",
        channel_primary,
        channel_summary,
        channel_evidence + " 有销售分支数不等于银行全部可售网点数。",
        "warning",
    )
    
    st.markdown("### 本期需要讨论 / 决策的两项重点")
    st.caption(
    "以下事项用于会议确认，不是系统自动批准的资源安排。默认只读；点击编辑后填写会议结论、责任人、计划完成日期和状态。"
    "当前记录保存在浏览会话中，尚未写入共享数据库。"
    )
    decision_specs = [
        {
            "key": "roi_pilot",
            "title": "决策 1｜是否在 2027 年第一季度启动渠道费用 ROI 试点",
            "basis": (
                "当前数据没有有效的渠道费用与归因管理费收入明细，增长机会排序不含成本效率，"
                "因此暂不能回答“有限资源先投哪家总行”。"
            ),
            "recommendation": (
                "建议同意小范围试点：先按总行 × 月度归集基金公司渠道归因管理费收入、代销佣金、"
                "渠道 / 活动 / 销售费用和人力成本，费用记录使用唯一 ID，并由财务确认分摊口径。"
            ),
            "options": [
                "同意：2027 Q1 启动小范围试点",
                "修改：先完成财务口径与样表验收，再启动",
                "暂缓：本季度不接入费用数据",
            ],
            "owner_placeholder": "建议牵头：渠道运营；协同：财务 / 人力",
        },
        {
            "key": "action_platform",
            "title": "决策 2｜是否确定跨成员共享的行动台账平台",
            "basis": (
                "当前行动清单仅支持会话内编辑与 CSV 导出，尚无多人写入、权限控制、状态流转和修改留痕。"
            ),
            "recommendation": (
                "建议优先评估飞书多维表格作为共享台账；如公司 IT 或数据安全要求不允许，"
                "则接入现有任务系统。平台确认前继续保留 CSV 过渡，不宣称已经实现协同。"
            ),
            "options": [
                "同意：以飞书多维表格作为目标平台",
                "修改：优先接入公司现有任务系统",
                "暂缓：保留 CSV 过渡方式",
            ],
            "owner_placeholder": "建议牵头：部门运营；协同：IT / 信息安全",
        },
    ]
    for decision in decision_specs:
        st.session_state.setdefault(
            f"decision_choice_{decision['key']}", "待会议确认"
        )
        st.session_state.setdefault(
            f"decision_owner_{decision['key']}", "渠道运营岗（待会议确认）"
        )
        st.session_state.setdefault(f"decision_due_{decision['key']}", "")
        st.session_state.setdefault(f"decision_status_{decision['key']}", "待部门确认")

    if not st.session_state.get("home_decisions_editing", False):
        if st.button("编辑会议决策", key="edit_home_decisions"):
            st.session_state["home_decisions_editing"] = True
            st.rerun()
        for decision in decision_specs:
            with st.container(border=True):
                st.markdown(f"**{decision['title']}**")
                st.write(f"当前依据：{decision['basis']}")
                st.caption(f"建议方案：{decision['recommendation']}")
                saved_choice = st.session_state[f"decision_choice_{decision['key']}"]
                saved_owner = st.session_state[f"decision_owner_{decision['key']}"]
                saved_due = st.session_state[f"decision_due_{decision['key']}"] or "待排期"
                saved_status = st.session_state[f"decision_status_{decision['key']}"]
                st.markdown(
                    f"**会议结论：** {saved_choice}  ｜  **责任人：** {saved_owner}  ｜  "
                    f"**计划完成：** {saved_due}  ｜  **状态：** {saved_status}"
                )
    else:
        with st.form("home_decisions_edit_form"):
            for decision in decision_specs:
                st.markdown(f"**{decision['title']}**")
                st.caption(f"当前依据：{decision['basis']}；建议：{decision['recommendation']}")
                decision_options = ["待会议确认", *decision["options"]]
                current_choice = st.session_state[f"decision_choice_{decision['key']}"]
                st.selectbox(
                    "会议结论", decision_options,
                    index=decision_options.index(current_choice)
                    if current_choice in decision_options else 0,
                    key=f"decision_choice_{decision['key']}",
                )
                owner_col, due_col, status_col = st.columns([1.2, 1, 1])
                owner_col.text_input(
                    "牵头责任人 / 部门",
                    key=f"decision_owner_{decision['key']}",
                )
                due_col.text_input(
                    "计划完成日期", placeholder="YYYY-MM-DD",
                    key=f"decision_due_{decision['key']}",
                )
                status_options = ["待部门确认", "已同意", "修改后同意", "暂缓"]
                current_status = st.session_state[f"decision_status_{decision['key']}"]
                status_col.selectbox(
                    "决策状态", status_options,
                    index=status_options.index(current_status),
                    key=f"decision_status_{decision['key']}",
                )
            save_decisions = st.form_submit_button("保存会议记录")
        if save_decisions:
            st.session_state["home_decisions_editing"] = False
            st.rerun()

    home_decisions = []
    for decision in decision_specs:
        home_decisions.append({
            "待决策事项": decision["title"],
            "当前依据": decision["basis"],
            "建议方案": decision["recommendation"],
            "会议拟定结论": st.session_state[f"decision_choice_{decision['key']}"],
            "牵头责任人 / 部门": st.session_state[f"decision_owner_{decision['key']}"],
            "计划完成日期": st.session_state[f"decision_due_{decision['key']}"] or "待排期",
            "决策状态": st.session_state[f"decision_status_{decision['key']}"],
        })

    edited_home_decisions = pd.DataFrame(home_decisions)
    st.download_button(
        "导出本期经营结论与会议决策记录",
        edited_home_decisions.to_csv(index=False).encode("utf-8-sig"),
        file_name="monthly_business_decisions.csv",
        mime="text/csv",
    )
    data_cutoff_label = (
        date_status["data_cutoff"].strftime("%Y-%m-%d")
        if date_status.get("data_cutoff") is not None
        else f"{df['month'].max():%Y-%m}"
    )
    onepager_conclusions = [
        (
            f"资金质量：累计净流入率 {flow_rate:.1%}，累计净流入 {money(kpi['net_flow'])}；"
            f"{latest_change_text}。{bridge_evidence}"
        ),
        f"产品结构：{quality_summary}",
        f"渠道结构：{channel_summary} {channel_evidence}",
    ]
    onepager_pdf = build_monthly_onepager_pdf(
        df, kpi, edited_home_decisions, onepager_conclusions,
        data_cutoff_label, owner_label, next_update_label,
        demo_watermark=is_demo_data,
    )
    st.download_button(
        "导出本月一页纸 PDF（A4 纵向）",
        data=onepager_pdf,
        file_name="bank_channel_monthly_onepager.pdf",
        mime="application/pdf",
        key="download_monthly_onepager_pdf",
    )
    st.caption(
        "当前可在本次会话内选择方案、填写责任人与日期并导出；"
        "飞书 / 任务系统尚未接入，跨成员共享和长期留存仍需平台配置与权限审批。"
    )
    
    
def render_collapsed_summary() -> None:
    with st.expander("本期 3 条判断、2 项待决策｜展开摘要", expanded=False):
        st.markdown(f"**增长与资金质量：** {flow_rate:.1%} 净流入率；{latest_change_text}。")
        st.markdown(f"**产品结构：** {quality_summary}")
        st.markdown(f"**渠道结构：** {channel_summary}")
        st.caption("完整判断卡和待决策记录请回到“经营总览”。")




with tab_history:
    render_collapsed_summary()
    st.subheader("历史经营总览")
    st.markdown(
        '<div class="section-note">同一窗口查看整体经营趋势、总行贡献、产品结构，并向下钻取总行、省份和分支行。</div>',
        unsafe_allow_html=True,
    )
    render_section_nav("history", [
        ("summary", "本页要点"), ("trend", "趋势"),
        ("structure", "结构"), ("details", "组织明细"),
    ])
    render_section_anchor("history", "summary")
    history_management = management_metrics(df)
    if history_management:
        summary_cols = st.columns(6)
        summary_cols[0].metric(
            "最新月销售同比",
            f"{history_management['latest_month_yoy']:+.1%}" if pd.notna(history_management["latest_month_yoy"]) else "样本不足",
        )
        summary_cols[1].metric(
            "最新月销售环比",
            f"{history_management['latest_month_mom']:+.1%}" if pd.notna(history_management["latest_month_mom"]) else "样本不足",
        )
        summary_cols[2].metric(
            f"总行 HHI｜{history_management['bank_count']} 家",
            f"{history_management['bank_hhi']:.2f}" if history_management["bank_concentration_informative"] else "单一总行",
        )
        summary_cols[3].metric(
            "前三家分支行销售占比",
            f"{history_management['top3_branch_share']:.1%}" if history_management["top3_branch_share_informative"] else "样本有限",
        )
        summary_cols[4].metric("累计净流入率", f"{history_management['net_flow_rate']:.1%}")
        summary_cols[5].metric("累计赎回率", f"{history_management['redemption_rate']:.1%}")
    render_management_alerts(
        df,
        ["资金留存与赎回", "高赎回压力", "合作银行集中度", "分支行贡献集中",
         "最新月销售同比下降", "最新月销售环比下降"],
        "本期先处理的经营风险",
    )
    render_section_anchor("history", "trend")
    trend = monthly_trend(df)
    if not trend.empty:
        st.markdown("#### 月度趋势｜销售额与净流入分图展示")
        trend_plot = trend.copy()
        trend_plot["sales_wan"] = trend_plot["sales_amount"] / 10_000
        trend_plot["net_flow_wan"] = trend_plot["net_flow"] / 10_000
        fig = make_subplots(
            rows=2, cols=1, shared_xaxes=True, vertical_spacing=0.10,
            row_heights=[0.5, 0.5],
            subplot_titles=("销售额趋势｜万元", "净流入趋势｜万元"),
        )
        fig.add_trace(
            go.Scatter(
                x=trend_plot["month"], y=trend_plot["sales_wan"], name="销售额",
                mode="lines+markers",
                line=dict(color=COLOR_SCALE, width=2.4),
                marker=dict(size=4, color=COLOR_SCALE),
                hovertemplate="%{x|%Y-%m}<br>销售额 %{y:,.1f} 万元<extra></extra>",
            ),
            row=1, col=1,
        )
        latest_net = trend_plot.iloc[-1]
        fig.add_trace(
            go.Scatter(
                x=trend_plot["month"], y=trend_plot["net_flow_wan"],
                name="净流入", mode="lines+markers",
                line=dict(color=COLOR_QUALITY, width=2.5),
                marker=dict(size=5, color=COLOR_QUALITY),
                hovertemplate="%{x|%Y-%m}<br>净流入 %{y:,.1f} 万元<extra></extra>",
            ),
            row=2, col=1,
        )
        fig.add_annotation(
            x=latest_net["month"], y=latest_net["net_flow_wan"],
            text=f"最新 {latest_net['net_flow_wan']:,.1f} 万元",
            showarrow=True, arrowhead=2, ax=-28, ay=-24,
            font=dict(size=10, color=COLOR_QUALITY),
            row=2, col=1,
        )
        fig.add_hline(y=0, line_dash="dot", line_color=COLOR_BASELINE, row=2, col=1)
        fig.update_yaxes(title_text="", tickformat=",.1f", row=1, col=1, zeroline=False)
        fig.update_yaxes(title_text="", tickformat=",.1f", row=2, col=1, zeroline=False)
        fig.update_xaxes(title_text="", tickformat="%Y-%m", row=2, col=1)
        fig.update_layout(
            height=520, margin=dict(t=58, l=35, r=15, b=36),
            legend_title_text="", showlegend=False,
            paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
            font=dict(size=12, color="#334155"),
        )
        render_plotly_chart(fig, use_container_width=True)

    history_scope = df_raw.copy()
    if selected_bank_global != "全部总行":
        history_scope = history_scope[history_scope["bank"].astype(str) == selected_bank_global]

    st.markdown("#### 最新月份同比 / 环比")
    latest_compare = compare_periods(history_scope, history_scope["month"].max(), history_scope["month"].max())
    if not latest_compare.empty:
        latest_view = display_comparison_table(latest_compare).rename(
            columns={"较上期变化率": "环比变化率", "同比变化率": "同比变化率"}
        )
        compact_dataframe(latest_view, use_container_width=True, hide_index=True)
        st.caption("最新月份环比比较上一个自然月，同比比较去年同一个自然月。若上年同期或上月数据缺失，会显示“样本不足”。")

    with st.expander("查看所选统计期间与上期、去年同期的整体比较"):
        selected_compare = compare_periods(history_scope, start_date, end_date)
        compact_dataframe(display_comparison_table(selected_compare), use_container_width=True, hide_index=True)
        st.caption("所选期间与紧邻的同长度期间、去年同一日历期间比较；保有比较使用各比较期末可获得的最新快照。")

    render_section_anchor("history", "structure")
    left, right = st.columns([1.15, 1])
    with left:
        st.markdown("#### 总行销售贡献")
        bank_perf = grouped_performance(df, "bank").sort_values("sales_amount")
        if not bank_perf.empty:
            bank_plot = bank_perf.copy()
            bank_plot["sales_wan"] = bank_plot["sales_amount"] / 10_000
            bank_fig = px.bar(
                bank_plot, x="sales_wan", y="bank", orientation="h",
                color="net_flow_rate", color_continuous_scale=["#e8f1ee", COLOR_QUALITY],
                labels={
                    "sales_wan": "累计销售额（万元）", "bank": "总行",
                    "net_flow_rate": "累计净流入率",
                },
            )
            bank_fig.update_traces(
                hovertemplate="总行 %{y}<br>累计销售额 %{x:,.1f} 万元<extra></extra>"
            )
            bank_fig.update_layout(
                height=max(260, 55 * len(bank_perf)), margin=dict(t=10, l=10, r=65, b=10),
                xaxis_tickformat=",.1f",
                coloraxis_showscale=False, paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
            )
            render_plotly_chart(bank_fig, use_container_width=True)
    with right:
        st.markdown("#### 产品类型销售结构")
        type_mix = df.groupby("product_type", as_index=False)["sales_amount"].sum()
        if not type_mix.empty:
            type_mix["sales_wan"] = type_mix["sales_amount"] / 10_000
            type_fig = px.pie(
                type_mix, names="product_type", values="sales_wan", hole=0.58,
                labels={"product_type": "产品类型", "sales_wan": "销售额（万元）"},
            )
            type_fig.update_traces(
                textposition="inside", textinfo="label+percent",
                hovertemplate="%{label}<br>销售额 %{value:,.1f} 万元<br>占比 %{percent}<extra></extra>",
            )
            type_fig.update_layout(height=330, margin=dict(t=10, l=10, r=10, b=10), showlegend=False)
            render_plotly_chart(type_fig, use_container_width=True)

    render_section_anchor("history", "details")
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
            p for p in [
                (selected_bank_global if org_bank == "全部总行" else org_bank),
                org_province,
            ] if p and not p.startswith("全部")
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

        org_compare_source = filter_scope(history_scope, org_bank, org_province, org_branch)
        with st.expander("当前组织范围｜同比 / 环比变化"):
            month_compare = compare_periods(
                org_compare_source,
                org_compare_source["month"].max(),
                org_compare_source["month"].max(),
            )
            compact_dataframe(display_comparison_table(month_compare), use_container_width=True, hide_index=True)
            selected_org_compare = compare_periods(org_compare_source, start_date, end_date)
            st.markdown("**所选期间与上期、去年同期比较**")
            compact_dataframe(display_comparison_table(selected_org_compare), use_container_width=True, hide_index=True)

        chart_col, rank_col = st.columns([1.05, 1])
        with chart_col:
            st.markdown("#### 总行 → 省份 → 分支行贡献结构")
            tree_fig = make_tree_chart(org_data, "sales_amount")
            if tree_fig is not None:
                render_plotly_chart(tree_fig, use_container_width=True)
            else:
                st.info("当前筛选范围内没有可用于组织结构图的正销售额。")
        with rank_col:
            st.markdown("#### 分支行表现排名")
            branch_view = organization_performance(org_data)
            if not branch_view.empty:
                branch_view = branch_view.sort_values("sales_amount", ascending=False).head(15).copy()
                branch_view["org_path"] = branch_view[["bank", "province", "branch"]].astype(str).agg(" / ".join, axis=1)
                branch_view = branch_view.sort_values("sales_amount")
                branch_view["sales_wan"] = branch_view["sales_amount"] / 10_000
                bfig = px.bar(
                    branch_view, x="sales_wan", y="org_path", orientation="h",
                    color="net_flow_rate", color_continuous_scale=["#e8f1ee", COLOR_QUALITY],
                    labels={
                        "sales_wan": "累计销售额（万元）",
                        "org_path": "总行 / 省份 / 分支行",
                        "net_flow_rate": "累计净流入率",
                    },
                    hover_data=["bank", "province", "branch", "net_flow", "latest_aum"],
                )
                bfig.update_traces(
                    hovertemplate="%{y}<br>累计销售额 %{x:,.1f} 万元<extra></extra>"
                )
                bfig.update_layout(
                    height=440, margin=dict(t=10, l=10, r=15, b=10),
                    xaxis_tickformat=",.1f",
                    coloraxis_showscale=False, paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                )
                render_plotly_chart(bfig, use_container_width=True)

        with st.expander("查看当前组织范围的完整明细与下载"):
            branch_table = display_performance_table(
                organization_performance(org_data).sort_values("sales_amount", ascending=False)
            )
            if not branch_table.empty:
                compact_dataframe(branch_table, use_container_width=True, hide_index=True)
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
                    product_mix["sales_wan"] = product_mix["sales_amount"] / 10_000
                    mix_fig = px.pie(
                        product_mix, names="product_type", values="sales_wan", hole=0.5,
                        labels={"product_type": "产品类型", "sales_wan": "销售额（万元）"},
                    )
                    mix_fig.update_traces(
                        hovertemplate="%{label}<br>销售额 %{value:,.1f} 万元<br>占比 %{percent}<extra></extra>"
                    )
                    render_plotly_chart(mix_fig, use_container_width=True)
            with c2:
                branch_trend = monthly_trend(org_data)
                branch_trend["sales_wan"] = branch_trend["sales_amount"] / 10_000
                branch_line = px.line(
                    branch_trend, x="month", y="sales_wan", markers=True,
                    color_discrete_sequence=[COLOR_SCALE],
                    labels={"month": "月份", "sales_wan": "销售额（万元）"},
                )
                branch_line.update_traces(
                    hovertemplate="%{x|%Y-%m}<br>销售额 %{y:,.1f} 万元<extra></extra>"
                )
                branch_line.update_layout(yaxis_tickformat=",.1f")
                render_plotly_chart(branch_line, use_container_width=True)

with tab_product:
    render_collapsed_summary()
    st.subheader("产品 × 渠道经营表现")
    st.markdown(
        '<div class="section-note">回答三个经营问题：各合作总行当前卖了哪些产品类型、哪些组合贡献规模且资金质量较好、哪些组合值得进一步试点验证。当前数据只能识别已发生业务的经营表现线索，不能直接判断客户需求、产品适当性或真实市场潜力。</div>',
        unsafe_allow_html=True,
    )
    render_section_nav("product", [
        ("combination", "组合结论"), ("products", "产品表现"),
        ("structure", "结构"), ("limits", "口径边界"),
    ])
    render_section_anchor("product", "combination")
    product_scope_col, product_dimension_col = st.columns([1, 1])
    with product_scope_col:
        product_bank_options = ["全部总行", *sorted(df["bank"].dropna().astype(str).unique().tolist())]
        product_bank = st.selectbox("观察总行范围", product_bank_options, key="product_bank")
    with product_dimension_col:
        product_dimension = st.radio(
            "产品分析粒度", ["产品类型", "具体产品"], horizontal=True, key="product_view"
        )
    product_data = df if product_bank == "全部总行" else df[df["bank"].astype(str) == product_bank]

    fit_signals = product_channel_fit(product_data)
    if not fit_signals.empty:
        st.markdown("#### 先看组合结论｜规模贡献 × 资金质量")
        signal_cols = st.columns(4)
        signal_cols[0].metric("观察组合数", f"{len(fit_signals):,}")
        signal_cols[1].metric(
            "核心经营组合", f"{int(fit_signals['operating_signal'].str.startswith('核心经营组合').sum()):,}"
        )
        signal_cols[2].metric(
            "高贡献但净流入承压",
            f"{int(fit_signals['operating_signal'].str.contains('净流入承压').sum()):,}",
        )
        signal_cols[3].metric(
            "补充组合候选",
            f"{int(fit_signals['operating_signal'].str.startswith('补充组合候选').sum()):,}",
        )
        fit_view = fit_signals[[
            "bank", "product_type", "sales_amount", "sales_share_in_bank",
            "net_flow_rate", "redemption_rate", "latest_aum", "active_branch_count",
            "active_months", "operating_signal", "suggested_action",
        ]].rename(columns={
            "bank": "合作总行", "product_type": "产品类型",
            "sales_amount": "累计销售额", "sales_share_in_bank": "本行销售占比",
            "net_flow_rate": "组合净流入率", "redemption_rate": "组合赎回率",
            "latest_aum": "最新期末保有", "active_branch_count": "有销售分支行数",
            "active_months": "有销售月份数", "operating_signal": "经营信号",
            "suggested_action": "建议核查动作",
        })
        fit_view["累计销售额"] = fit_view["累计销售额"].map(money)
        fit_view["最新期末保有"] = fit_view["最新期末保有"].map(money)
        fit_default_columns = [
            "合作总行", "产品类型", "累计销售额", "本行销售占比", "组合净流入率"
        ]
        fit_default = fit_view[fit_default_columns].style.format({
            "本行销售占比": lambda value: f"{value:.1%}" if pd.notna(value) else "样本不足",
            "组合净流入率": lambda value: f"{value:.1%}" if pd.notna(value) else "样本不足",
        }).bar(
            subset=["本行销售占比"], color=COLOR_SCALE, vmin=0, vmax=1,
            align="left", height=25, props=f"background-color: {COLOR_PALE};",
        ).bar(
            subset=["组合净流入率"],
            color=[COLOR_WARNING, COLOR_QUALITY], vmin=-1, vmax=1,
            align="zero", height=25, props=f"background-color: {COLOR_PALE};",
        )
        compact_dataframe(fit_default, use_container_width=True, hide_index=True)
        with st.expander("展开组合明细的其他经营字段与建议动作"):
            fit_detail = fit_view.copy()
            for column in ["本行销售占比", "组合净流入率", "组合赎回率"]:
                fit_detail[column] = fit_detail[column].map(
                    lambda value: f"{value:.1%}" if pd.notna(value) else "样本不足"
                )
            compact_dataframe(fit_detail, use_container_width=True, hide_index=True)
        st.caption(
            "判读规则是内部筛查线索：至少观察3个月；本行销售占比达到20%视作较高贡献；"
            "占比不高但净流入率高于本行整体至少5个百分点时列为补充组合候选。"
            "这些阈值需结合产品类型、季节性和本部门历史校准，不代表统一行业标准。"
        )
    else:
        st.info("当前筛选范围缺少产品类型、总行或经营指标字段，暂时无法形成产品 × 渠道组合分析。")

    render_section_anchor("product", "products")
    st.markdown("#### 单一产品 / 产品类型表现")
    dimension = "product_type" if product_dimension == "产品类型" else "product"
    product_perf = grouped_performance(product_data, dimension)
    if not product_perf.empty:
        product_plot = product_perf.copy()
        product_plot["sales_wan"] = product_plot["sales_amount"] / 10_000
        product_fig = px.bar(
            product_plot.sort_values("sales_amount"), x="sales_wan", y=dimension,
            orientation="h", color="net_flow_rate",
            color_continuous_scale=["#e8f1ee", COLOR_QUALITY],
            labels={
                "sales_wan": "累计销售额（万元）",
                dimension: product_dimension,
                "net_flow_rate": "累计净流入率",
            },
            hover_data=["net_flow", "latest_aum", "branches"],
        )
        product_fig.update_traces(
            hovertemplate="%{y}<br>累计销售额 %{x:,.1f} 万元<extra></extra>"
        )
        product_fig.update_layout(
            height=max(330, 42 * len(product_perf)), margin=dict(t=10, l=10, r=10, b=10),
            xaxis_tickformat=",.1f",
            coloraxis_showscale=False, paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        )
        render_plotly_chart(product_fig, use_container_width=True)
        with st.expander("查看产品经营明细"):
            compact_dataframe(display_performance_table(product_perf), use_container_width=True, hide_index=True)

    render_section_anchor("product", "structure")
    st.markdown("#### 总行内产品类型销售结构")
    st.caption("下图显示各合作总行内部的产品类型销售占比，便于看出产品组合是否过度集中；它不是产品适配度评分。")
    cross = product_data.pivot_table(
        index="bank", columns="product_type", values="sales_amount",
        aggfunc="sum", fill_value=0,
    )
    if not cross.empty:
        cross_share = cross.div(cross.sum(axis=1).replace(0, np.nan), axis=0).fillna(0) * 100
        heat = px.imshow(
            cross_share, aspect="auto", color_continuous_scale="Blues",
            labels={"x": "产品类型", "y": "合作总行", "color": "本行销售占比（%）"},
            text_auto=".1f",
        )
        heat.update_layout(
            height=max(250, 70 * len(cross_share)),
            margin=dict(t=10, l=10, r=10, b=10),
            coloraxis_colorbar=dict(ticksuffix="%"),
        )
        render_plotly_chart(heat, use_container_width=True)

    render_section_anchor("product", "limits")
    with st.expander("为什么这里不直接给出“产品与渠道适配度”结论？"):
        st.write(
            "真正的适配度需要同时知道银行已准入 / 可售的产品清单、有效可售网点、"
            "可触达客户的资产与风险偏好、客户需求、产品业绩竞争力及适当性约束。"
            "仅凭销售额、赎回额和净流入，只能观察已发生组合的经营结果，"
            "不能区分销售少究竟是需求不足、产品未准入、网点未覆盖还是团队未推动。"
        )
        st.write(
            "补齐准入与客户需求数据后，才适合进一步回答：哪些银行还可以增加哪些产品、"
            "哪些产品应先补准入、哪些产品组合值得做客群试点。"
        )

with tab_profile:
    render_collapsed_summary()
    st.subheader("动态经营画像")
    st.markdown(
        '<div class="section-note">从机构、产品和客群三个视角形成经营画像；标签展示规则、相对位置和触发依据，不将客群销售份额误认为客户渗透率。</div>',
        unsafe_allow_html=True,
    )
    render_section_nav("profile", [
        ("summary", "本页要点"), ("features", "经营特征"),
        ("customers", "客群"), ("rules", "口径规则"),
    ])
    render_management_alerts(
        df,
        ["客群数据缺口", "客群规模口径不完整", "客群资产口径不完整"],
        "客群经营判断的数据缺口",
    )
    profile_options = [
        ("总行", "bank"), ("省份", "province"), ("产品类型", "product_type")
    ]
    optional_profile_options = [
        ("客群分类", "customer_segment"),
        ("年龄分层", "customer_age_band"),
        ("资产分层", "customer_asset_band"),
        ("风险偏好", "risk_tolerance"),
        ("客户来源", "customer_source"),
    ]
    profile_options.extend([
        (label, field) for label, field in optional_profile_options
        if field in df.columns and df[field].notna().any()
    ])
    profile_label = st.selectbox(
        "画像对象", [label for label, _ in profile_options], key="profile_dimension"
    )
    profile_dimension = dict(profile_options)[profile_label]
    profiles = create_labels(df, profile_dimension)

    if not profiles.empty:
        profile_names = profiles[profile_dimension].astype(str).tolist()
        selected_profile = st.selectbox("选择观察对象", profile_names, key="profile_entity")
        profile = profiles[profiles[profile_dimension].astype(str) == selected_profile].iloc[0]

        render_section_anchor("profile", "summary")
        st.markdown(f"### {html.escape(selected_profile)}")
        meta = st.columns(4)
        meta[0].metric("累计销售额", money(profile.sales_amount))
        meta[1].metric(
            "近12个月销售同比",
            f"{profile.sales_growth:+.1%}" if pd.notna(profile.sales_growth) else "样本不足",
        )
        meta[2].metric(
            "近12个月净流入率",
            f"{profile.net_flow_rate_12m:.1%}" if pd.notna(profile.net_flow_rate_12m) else "样本不足",
        )
        meta[3].metric("最新期末保有", money(profile.latest_aum))

        st.markdown("#### 当前画像结论")
        st.write(profile.historical_tags)
        st.caption(
            f"画像对象：{selected_profile}；样本期间：{profile.tag_window_start} 至 {profile.tag_window_end}；"
            f"覆盖 {int(profile.sample_months)} 个月、{int(profile.sample_rows):,} 条记录。"
        )

        if profile_dimension in {
            "customer_segment", "customer_age_band", "customer_asset_band",
            "risk_tolerance", "customer_source",
        }:
            customer_metrics = st.columns(4)
            if "customer_count" in profile.index and pd.notna(profile.customer_count):
                customer_metrics[0].metric("最新客户数", f"{int(profile.customer_count):,}")
            else:
                customer_metrics[0].metric("最新客户数", "未提供")
            if "active_customer_count" in profile.index and pd.notna(profile.active_customer_count):
                customer_metrics[1].metric("活跃客户数", f"{int(profile.active_customer_count):,}")
            else:
                customer_metrics[1].metric("活跃客户数", "未提供")
            if "new_customer_count" in profile.index and pd.notna(profile.new_customer_count):
                customer_metrics[2].metric("新增客户数", f"{int(profile.new_customer_count):,}")
            else:
                customer_metrics[2].metric("新增客户数", "未提供")
            if "customer_asset_aum" in profile.index and pd.notna(profile.customer_asset_aum):
                customer_metrics[3].metric("客群资产保有", money(profile.customer_asset_aum))
            else:
                customer_metrics[3].metric("客群资产保有", "未提供")

        render_section_anchor("profile", "features")
        radar_col, category_col = st.columns([0.95, 1.25])
        with radar_col:
            radar_score_columns = [
                "scale_score", "growth_score", "flow_quality_score",
                "coverage_score", "diversification_score", "stability_score",
            ]
            radar_labels = [
                "规模贡献", "增长动能", "资金质量",
                "网点覆盖", "产品分散度", "经营稳定性",
            ]
            selected_scores = [
                float(profile[column]) for column in radar_score_columns
            ]
            peer_medians = [
                float(profiles[column].median()) for column in radar_score_columns
            ]
            peer_count = len(profiles)
            if peer_count < 5:
                selected_index = profiles.index[
                    profiles[profile_dimension].astype(str).eq(selected_profile)
                ][0]
                rank_values = []
                rank_medians = []
                for column in radar_score_columns:
                    ranks = profiles[column].rank(method="min", ascending=False)
                    rank_values.append(int(ranks.loc[selected_index]))
                    rank_medians.append(float(ranks.median()))
                st.markdown(f"#### 组内名次｜样本 n={peer_count}（不展示百分制分数）")
                radar_fig = go.Figure()
                radar_fig.add_trace(go.Bar(
                    y=radar_labels, x=rank_values, orientation="h",
                    name=selected_profile, marker_color=COLOR_SCALE,
                    text=[f"第 {value} / {peer_count}" for value in rank_values],
                    textposition="outside",
                ))
                for index, median_rank in enumerate(rank_medians):
                    radar_fig.add_shape(
                        type="line", x0=median_rank, x1=median_rank,
                        y0=index - 0.34, y1=index + 0.34,
                        xref="x", yref="y",
                        line=dict(color=COLOR_BASELINE, width=2, dash="dash"),
                    )
                radar_fig.add_trace(go.Scatter(
                    x=[None], y=[None], mode="lines",
                    name="组内名次中位数", line=dict(color=COLOR_BASELINE, dash="dash", width=2),
                ))
                radar_fig.update_layout(
                    height=340, margin=dict(t=10, l=10, r=55, b=10),
                    xaxis=dict(
                        title="组内排名（1为最高）",
                        range=[0, peer_count + 1],
                        dtick=1,
                    ),
                    yaxis=dict(autorange="reversed"),
                    legend=dict(orientation="h", y=-0.15),
                )
                render_plotly_chart(radar_fig, use_container_width=True)
                st.caption("样本少于5个对象时显示名次而非0–100分位；虚线为各指标组内名次中位数。")
            else:
                st.markdown(f"#### 经营特征雷达｜样本 n={peer_count}")
                closed_labels = radar_labels + [radar_labels[0]]
                radar_fig = go.Figure()
                radar_fig.add_trace(go.Scatterpolar(
                    r=selected_scores + [selected_scores[0]],
                    theta=closed_labels, fill="toself",
                    name=selected_profile,
                    line=dict(color=COLOR_SCALE, width=2),
                    fillcolor="rgba(31,58,95,0.10)",
                ))
                radar_fig.add_trace(go.Scatterpolar(
                    r=peer_medians + [peer_medians[0]],
                    theta=closed_labels, mode="lines",
                    name="组内中位数",
                    line=dict(color=COLOR_BASELINE, width=2, dash="dash"),
                ))
                radar_fig.update_layout(
                    height=360, margin=dict(t=20, l=25, r=25, b=20),
                    polar=dict(radialaxis=dict(visible=True, range=[0, 100])),
                    legend=dict(orientation="h", y=-0.12),
                )
                render_plotly_chart(radar_fig, use_container_width=True)
                st.caption("雷达数值为当前同组0–100分位；实线为选中对象，虚线为组内中位线。")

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
                st.markdown(f"**{label}**")
                st.markdown(profile_tag_html(value, risk=is_risk), unsafe_allow_html=True)
                st.markdown("")

        render_section_anchor("profile", "customers")
        if profile_dimension in {
            "customer_segment", "customer_age_band", "customer_asset_band",
            "risk_tolerance", "customer_source",
        }:
            st.markdown("#### 客群结构与经营贡献")
            customer_table = customer_segment_performance(df, profile_dimension)
            if not customer_table.empty:
                if "customer_count" in customer_table.columns and customer_table.customer_count.notna().any():
                    total_customer_count = float(customer_table.customer_count.sum())
                    customer_table["customer_share"] = (
                        customer_table.customer_count / total_customer_count
                        if total_customer_count else np.nan
                    )
                    customer_table["客户人数占比"] = customer_table.customer_share.map(
                        lambda v: f"{v:.1%}" if pd.notna(v) else "—"
                    )
                    customer_table["单客销售额"] = np.where(
                        customer_table.customer_count > 0,
                        customer_table.sales_amount / customer_table.customer_count,
                        np.nan,
                    )
                    st.caption("客户人数为最新聚合快照，销售额为所选期间累计值；单客销售额用于观察相对经营贡献，不等于客户资产或盈利能力。")
                else:
                    st.warning("当前只有带客群标签的销售记录，没有客户人数快照。下表只能解释客群销售贡献，不能解释客户人数占比、渗透率或客群空间。")
                compact_dataframe(customer_table, use_container_width=True, hide_index=True)

        render_section_anchor("profile", "rules")
        with st.expander("画像规则、数据依据与边界"):
            st.write("- 规模贡献：累计销售额和销售贡献占比的同组相对位置。")
            st.write("- 增长动能：最近12个月销售额与此前12个月比较；前期样本不足时不计算增长。")
            st.write("- 资金质量：最近12个月净流入额 / 最近12个月销售额，不代表基金投资收益。")
            st.write("- 风险预警：销售同比下降、净流出、赎回压力偏高、销售波动偏高和产品类型集中。")
            st.write("- 网点覆盖：有销售记录的分支机构路径数，不等于银行全部可售网点。")
            st.write("- 产品结构：按销售占比计算 HHI；集中、适中和分散标签均给出 HHI 和最大类型占比。")
            st.write("- 客群结构：客群类型、年龄段、资产层级、风险偏好和来源；客户数 / 客群保有只在上传相应聚合字段时计算。")
            st.write(
                f"- 画像区间：{profile.tag_window_start} 至 {profile.tag_window_end}；"
                f"样本 {int(profile.sample_rows):,} 行、{int(profile.sample_months)} 个月。"
            )
            st.warning(
                "请只上传经授权的聚合客群数据。不要上传客户姓名、证件号、手机号、账号等直接身份信息。"
            )
        with st.expander("查看同组画像全量清单 / 下载"):
            compact_dataframe(
                display_performance_table(profiles.sort_values("sales_amount", ascending=False)),
                use_container_width=True, hide_index=True,
            )
            st.download_button(
                "下载画像清单 CSV", profiles.to_csv(index=False).encode("utf-8-sig"),
                file_name=f"channel_profile_{profile_dimension}.csv", mime="text/csv",
            )
    else:
        st.warning("当前选择维度没有可用数据。")

with tab_quality:
    st.markdown("#### 数据接入向导｜模板下载")
    st.caption(
        "四类增强数据均以银行 / 产品 / 分支 / 月份为可追溯粒度。模板第一行是示例数据，"
        "正式导入前请删除示例行；金额单位为源系统原值，日期统一使用 YYYY-MM-DD。"
    )
    template_specs = [
        ("费用与收入归属", "data/channel_resource_roi_template.csv", "channel_resource_roi_template.csv",
         "按总行 × 月份，收入归因和全部成本项必填；cost_record_id全文件唯一，分摊方法与依据必填。"),
        ("产品准入 / 货架", "data/bank_product_shelf_template.csv", "bank_product_shelf_template.csv",
         "按银行 × 产品 × 有效期；bank、product、admission_status、shelf_status和生效日期必填。"),
        ("客群分层快照", "data/customer_segment_template.csv", "customer_segment_template.csv",
         "按月份 × 组织 × 客群；人数和资产必须是聚合值，不得含客户姓名、证件号或账号。"),
        ("网点可售覆盖", "data/branch_coverage_template.csv", "branch_coverage_template.csv",
         "按生效日 × 机构；bank、branch、province、branch_status、available_for_sale必填。"),
    ]
    template_cols = st.columns(4)
    for index, (label, source_path, file_name, note) in enumerate(template_specs):
        with template_cols[index]:
            st.markdown(f"**{label}**")
            st.caption(note)
            st.download_button(
                f"下载{label}模板",
                data=open(source_path, "rb").read(),
                file_name=file_name,
                mime="text/csv",
                key=f"download_onboarding_{index}",
            )
    field_guide = pd.DataFrame([
        {"数据表": "费用 / 收入归属", "字段": "period_end / bank / cost_record_id", "类型": "date / string", "必填": "是", "示例": "2026-11-30 / 示例银行A / COST-001", "校验": "日期可解析；银行名称需匹配销售表；ID唯一"},
        {"数据表": "费用 / 收入归属", "字段": "fund_channel_management_fee_income及5类成本", "类型": "decimal", "必填": "是", "示例": "120000 / 10000 / 5000 ...", "校验": "数字、非空；无发生额明确填0；成本不得为负"},
        {"数据表": "费用 / 收入归属", "字段": "allocation_method / allocation_basis", "类型": "string", "必填": "是", "示例": "总行直接归属 / 财务成本中心", "校验": "说明直接归属或核定分摊逻辑"},
        {"数据表": "产品准入 / 货架", "字段": "bank_id / product_id / admission_status / shelf_status", "类型": "string", "必填": "是", "示例": "BANK_A / PROD_B / 已准入 / 在售", "校验": "编码关联主数据；状态使用统一枚举"},
        {"数据表": "产品准入 / 货架", "字段": "effective_start_date / effective_end_date", "类型": "date", "必填": "是", "示例": "2026-01-01 / 2026-12-31", "校验": "起始日期不得晚于终止日期，区分生效期和失效期"},
        {"数据表": "客群分层快照", "字段": "period_end / bank_id / customer_segment", "类型": "date / string", "必填": "是", "示例": "2026-11-30 / BANK_A / 稳健配置客户", "校验": "月份快照；客群标签使用统一字典"},
        {"数据表": "客群分层快照", "字段": "customer_count / active_customer_count / customer_asset_aum", "类型": "integer / decimal", "必填": "建议必填", "示例": "800 / 560 / 65000000", "校验": "非负；明确活跃定义；按组织 × 客群 × 月去重"},
        {"数据表": "客群分层快照", "字段": "customer_age_band / customer_asset_band / risk_tolerance / customer_source", "类型": "string", "必填": "否", "示例": "35-49岁 / 中等资产 / 稳健型 / 代发薪", "校验": "仅传聚合分层；禁止个人身份信息"},
        {"数据表": "网点可售覆盖", "字段": "as_of_date / bank_id / branch_id / province", "类型": "date / string", "必填": "是", "示例": "2026-12-01 / BANK_A / BRANCH_A1 / 江苏", "校验": "机构编码稳定且存在组织路径"},
        {"数据表": "网点可售覆盖", "字段": "branch_status / available_for_sale / product_access_scope", "类型": "enum / string", "必填": "是", "示例": "正常 / 是 / 固收/权益/指数", "校验": "状态枚举统一；产品范围与准入表一致"},
    ])
    with st.expander("字段类型、必填项、示例行与校验规则", expanded=False):
        compact_dataframe(field_guide, primary_columns=["数据表", "字段", "类型", "必填", "示例"], use_container_width=True, hide_index=True)
        st.markdown("**校验规则**")
        compact_dataframe(
            field_guide[["数据表", "字段", "校验"]],
            primary_columns=["数据表", "字段", "校验"],
            use_container_width=True, hide_index=True,
        )
        st.caption("各表完整字段定义请以同名CSV模板列头为准；示例行仅用于展示格式，不可当作真实业务数据。")

    with st.expander("准入 / 客群 / 网点数据上传预校验", expanded=False):
        st.caption(
            "上传后检查字段、日期、非负数和主键重复，并暂存于本次浏览会话。"
            "这些辅助数据尚未并入机会评分或情景计算；需完成主数据映射与口径验收后再启用分析。"
        )
        auxiliary_specs = [
            {
                "key": "product_access", "title": "产品准入 / 货架表",
                "required": ["as_of_date", "effective_start_date", "effective_end_date", "bank", "product", "admission_status", "shelf_status"],
                "dates": ["as_of_date", "effective_start_date", "effective_end_date"],
                "numbers": ["total_quota", "used_quota", "remaining_quota", "eligible_branch_count", "available_branch_count"],
                "unique": ["bank", "product", "effective_start_date"],
            },
            {
                "key": "customer_segment", "title": "客群分层快照",
                "required": ["period_end", "bank", "customer_segment", "customer_count"],
                "dates": ["period_end"],
                "numbers": ["customer_count", "active_customer_count", "new_customer_count", "customer_asset_aum"],
                "unique": ["period_end", "bank", "branch", "customer_segment"],
            },
            {
                "key": "branch_coverage", "title": "网点可售覆盖表",
                "required": ["as_of_date", "bank", "province", "branch", "branch_status", "available_for_sale"],
                "dates": ["as_of_date"],
                "numbers": ["customer_manager_count"],
                "unique": ["as_of_date", "bank", "branch"],
            },
        ]
        for spec in auxiliary_specs:
            st.markdown(f"**{spec['title']}**")
            uploaded_aux = st.file_uploader(
                f"上传{spec['title']} CSV / Excel",
                type=["csv", "xlsx"],
                key=f"aux_upload_{spec['key']}",
            )
            if uploaded_aux is not None:
                try:
                    auxiliary_df = (
                        pd.read_csv(uploaded_aux)
                        if uploaded_aux.name.lower().endswith(".csv")
                        else pd.read_excel(uploaded_aux)
                    )
                    auxiliary_errors = []
                    missing_columns = [col for col in spec["required"] if col not in auxiliary_df.columns]
                    if missing_columns:
                        auxiliary_errors.append("缺少必填字段：" + "、".join(missing_columns))
                    for date_col in [col for col in spec["dates"] if col in auxiliary_df.columns]:
                        parsed = pd.to_datetime(auxiliary_df[date_col], errors="coerce")
                        if parsed.isna().any():
                            auxiliary_errors.append(f"{date_col} 存在空值或无法识别的日期")
                        auxiliary_df[date_col] = parsed
                    for numeric_col in [col for col in spec["numbers"] if col in auxiliary_df.columns]:
                        parsed = pd.to_numeric(auxiliary_df[numeric_col], errors="coerce")
                        invalid = auxiliary_df[numeric_col].notna() & parsed.isna()
                        if invalid.any():
                            auxiliary_errors.append(f"{numeric_col} 存在非数值内容")
                        if parsed.dropna().lt(0).any():
                            auxiliary_errors.append(f"{numeric_col} 不允许为负数")
                        auxiliary_df[numeric_col] = parsed
                    unique_columns = [col for col in spec["unique"] if col in auxiliary_df.columns]
                    if len(unique_columns) == len(spec["unique"]) and auxiliary_df.duplicated(unique_columns).any():
                        auxiliary_errors.append("业务键重复：" + " × ".join(unique_columns))
                    if auxiliary_errors:
                        for error in auxiliary_errors:
                            st.error(error)
                    else:
                        st.session_state.setdefault("validated_auxiliary_tables", {})[spec["key"]] = auxiliary_df.copy()
                        st.success(f"预校验通过：{len(auxiliary_df):,} 行；已暂存于本会话。")
                        compact_dataframe(auxiliary_df.head(5), use_container_width=True, hide_index=True)
                except Exception as exc:
                    st.error(f"{spec['title']}读取失败：{exc}")

    st.markdown("#### 渠道费用 ROI 接入｜首期按总行比较")
    st.caption(
        "只计算基金公司渠道归因管理费收入与渠道成本，不代表合作银行中收。"
        "总行级数据不自动复制分摊到分支行或产品。"
    )
    roi_by_bank = pd.DataFrame()
    roi_upload = st.file_uploader(
        "上传费用 / 收入归属 CSV 或 Excel", type=["csv", "xlsx"],
        key="channel_roi_upload",
    )
    if roi_upload is not None:
        try:
            raw_roi = (
                pd.read_csv(roi_upload)
                if roi_upload.name.lower().endswith(".csv")
                else pd.read_excel(roi_upload)
            )
            clean_roi, roi_errors = validate_and_clean_roi(raw_roi)
        except Exception as exc:
            clean_roi, roi_errors = pd.DataFrame(), [f"文件读取失败：{exc}"]
        if roi_errors:
            for error in roi_errors:
                st.error(error)
        else:
            roi_by_bank = channel_roi_by_bank(clean_roi, df["month"].min(), df["month"].max())
            if selected_bank_global != "全部总行":
                roi_by_bank = roi_by_bank[
                    roi_by_bank["bank"].astype(str) == selected_bank_global
                ].copy()
            if roi_by_bank.empty:
                st.warning("文件校验通过，但所选统计期间 / 总行范围内没有可用于计算的记录。")
            else:
                roi_view = roi_by_bank[[
                    "bank", "attributed_management_fee_income", "total_cost",
                    "net_contribution", "channel_roi", "cost_record_count",
                ]].rename(columns={
                    "bank": "总行",
                    "attributed_management_fee_income": "归因管理费收入",
                    "total_cost": "渠道总成本",
                    "net_contribution": "渠道净贡献",
                    "channel_roi": "渠道 ROI",
                    "cost_record_count": "费用记录数",
                })
                for column in ["归因管理费收入", "渠道总成本", "渠道净贡献"]:
                    roi_view[column] = roi_view[column].map(money)
                roi_view["渠道 ROI"] = roi_view["渠道 ROI"].map(
                    lambda value: f"{value:+.1%}" if pd.notna(value) else "成本为0，无法计算"
                )
                compact_dataframe(roi_view, use_container_width=True, hide_index=True)
                st.caption(
                    f"匹配期间：{roi_by_bank['period_start'].min():%Y-%m} 至 "
                    f"{roi_by_bank['period_end'].max():%Y-%m}。"
                    "渠道净贡献 = 归因管理费收入 - 渠道总成本；渠道 ROI = 渠道净贡献 / 渠道总成本。"
                )
            unmatched = sorted(
                set(clean_roi["bank"].astype(str)) - set(df["bank"].astype(str))
            )
            if unmatched:
                st.warning("费用表包含未匹配的总行名称：" + "、".join(unmatched) + "。请先统一名称 / 编码。")
    else:
        st.info("尚未接入渠道费用数据；当前无法评价单位资源投入产出。")

    st.markdown("#### 脏数据压力测试｜内置虚构样本")
    with st.expander("查看压力测试结果与下载原始样本", expanded=False):
        stress_sales_raw = pd.read_csv("data/quality_stress_sales_sample.csv")
        stress_sales_clean, stress_sales_errors = validate_and_clean(stress_sales_raw)
        stress_sales_diag = duplicate_key_diagnostics(stress_sales_clean)
        stress_roi_raw = pd.read_csv("data/quality_stress_roi_sample.csv")
        _, stress_roi_errors = validate_and_clean_roi(stress_roi_raw)
        stress_paths = stress_sales_clean[["branch", "bank", "province"]].drop_duplicates()
        stress_reused_names = int(
            stress_paths.groupby("branch")[["bank", "province"]].nunique().max(axis=1).gt(1).sum()
        ) if not stress_paths.empty else 0
        stress_cols = st.columns(4)
        stress_cols[0].metric("销售表校验提示", f"{len(stress_sales_errors)} 条")
        stress_cols[1].metric("整行重复", f"{stress_sales_diag['exact_duplicate_rows']} 行")
        stress_cols[2].metric("重名网点", f"{stress_reused_names} 个")
        stress_cols[3].metric("ROI校验提示", f"{len(stress_roi_errors)} 条")
        if stress_sales_errors:
            st.write("**销售表：**")
            for error in stress_sales_errors:
                st.warning(error)
        if stress_sales_diag["exact_duplicate_rows"]:
            st.warning(f"重复检查已触发：{stress_sales_diag['exact_duplicate_rows']} 行完全重复记录。")
        if stress_reused_names:
            st.warning(f"组织检查已触发：{stress_reused_names} 个分支行名称对应不同总行 / 省份路径。")
        for error in stress_roi_errors:
            st.warning(error)
        stress_download_cols = st.columns(2)
        stress_download_cols[0].download_button(
            "下载脏销售样本", data=open("data/quality_stress_sales_sample.csv", "rb").read(),
            file_name="quality_stress_sales_sample.csv", mime="text/csv",
        )
        stress_download_cols[1].download_button(
            "下载脏 ROI 样本", data=open("data/quality_stress_roi_sample.csv", "rb").read(),
            file_name="quality_stress_roi_sample.csv", mime="text/csv",
        )
    st.caption(
        "压力样本故意包含必需金额缺失、整行重复、跨机构同名网点与重复费用记录 ID；"
        "压力测试只验证校验规则能否触发，不代表真实数据分布。"
    )


with tab_opportunity:
    render_collapsed_summary()
    st.subheader("对象化增长机会与发力方向")
    st.markdown(
        '<div class="section-note">总分只用于筛选优先核查对象；真正的策略要看每个对象的短板、优势和数据证据，不同对象可以有不同发力方向。</div>',
        unsafe_allow_html=True,
    )
    render_section_nav("opportunity", [
        ("priority", "本页要点"), ("score", "排序依据"),
        ("actions", "对象动作"),
    ])
    render_section_anchor("opportunity", "priority")
    st.warning(
        "内部机会分不等于市场容量或可实现收入。低销售额、少网点只是差距线索；"
        "客群深耕、网点扩展和产品优化还需准入、客群规模、可售范围和资源成本验证。"
    )
    opp_dimension_label = st.selectbox(
        "比较对象", ["总行", "省份", "产品类型", "产品"], key="opportunity_dimension"
    )
    opp_dimension = {
        "总行": "bank", "省份": "province", "产品类型": "product_type", "产品": "product"
    }[opp_dimension_label]

    if roi_by_bank.empty:
        st.caption("费用 ROI 数据接入已统一移至“数据质量”页；增长机会相对评分不包含成本效率。")
    else:
        st.caption(
            "已在“数据质量”页载入费用归因数据；渠道 ROI 独立展示，不与机会相对评分混加。"
        )

    opps = opportunity_table(df, opp_dimension)
    levers = opportunity_levers(df, opp_dimension)
    if not opps.empty:
        render_section_anchor("opportunity", "priority")
        st.markdown("#### 先看优先核查对象与建议动作")
        priority_focus = opps.head(5).copy()
        focus_rows = []
        for _, focus_row in priority_focus.iterrows():
            entity_name = str(focus_row[opp_dimension])
            focus_levers = levers[levers[opp_dimension].astype(str) == entity_name].copy()
            if focus_levers.empty:
                lever_name, lever_action = "待补充策略依据", "先核实该对象的销售、净流入、可售范围和数据完整性"
            else:
                focus_levers["_priority_rank"] = focus_levers["建议优先级"].map(
                    {"P1": 0, "P2": 1, "P3": 2}
                ).fillna(3)
                lead_lever = focus_levers.sort_values(
                    ["_priority_rank", "发力方向"]
                ).iloc[0]
                lever_name = lead_lever["发力方向"]
                lever_action = lead_lever["具体动作"]
            focus_rows.append({
                "经营对象": entity_name,
                "核查优先级": focus_row["priority"],
                "主要经营信号": focus_row["interpretation"],
                "优先发力方向": lever_name,
                "建议先做什么": lever_action,
            })
        focus_view = pd.DataFrame(focus_rows)
        if not roi_by_bank.empty and opp_dimension == "bank":
            roi_lookup = roi_by_bank.set_index("bank")
            focus_view["渠道 ROI（费用样本）"] = focus_view["经营对象"].map(
                lambda name: (
                    f"{roi_lookup.loc[name, 'channel_roi']:+.1%}"
                    if name in roi_lookup.index and pd.notna(roi_lookup.loc[name, "channel_roi"])
                    else "未匹配 / 不可计算"
                )
            )
            focus_view["渠道净贡献"] = focus_view["经营对象"].map(
                lambda name: (
                    money(roi_lookup.loc[name, "net_contribution"])
                    if name in roi_lookup.index else "未匹配"
                )
            )
        for _, focus_item in focus_view.iterrows():
            with st.container(border=True):
                st.markdown(
                    f"**{focus_item['经营对象']}**  ·  {focus_item['核查优先级']}"
                )
                detail_cols = st.columns(2)
                detail_cols[0].caption("主要经营信号")
                detail_cols[0].write(focus_item["主要经营信号"])
                detail_cols[1].caption("优先发力方向")
                detail_cols[1].write(focus_item["优先发力方向"])
                st.caption(f"建议先做：{focus_item['建议先做什么']}")
                if "渠道 ROI（费用样本）" in focus_item.index:
                    st.caption(
                        f"独立渠道 ROI：{focus_item['渠道 ROI（费用样本）']}  ｜  "
                        f"渠道净贡献：{focus_item['渠道净贡献']}"
                    )
        with st.expander("查看优先核查对象横向明细 / 下载"):
            compact_dataframe(
                focus_view[["经营对象", "核查优先级", "优先发力方向"]],
                primary_columns=["经营对象", "核查优先级", "优先发力方向"],
                use_container_width=True, hide_index=True,
            )
            st.download_button(
                "下载优先核查对象明细",
                focus_view.to_csv(index=False).encode("utf-8-sig"),
                file_name="growth_priority_focus.csv", mime="text/csv",
            )
        st.caption(
            "按当前样本内的相对评分排序，只用于确定先核查谁；建议动作结合对象自身信号排序。"
            "这不是外部市场潜力排名，也不代表自动批准资源投入。"
            + (
                "渠道 ROI 为独立投入效率指标，不与机会分混加；小成本基数、漏计费用或归因不完整时可能失真。"
                if not roi_by_bank.empty and opp_dimension == "bank" else ""
            )
        )

        score_cols = st.columns(4)
        score_cols[0].metric("比较对象数量", f"{len(opps):,}")
        score_cols[1].metric("优先核查", f"{int((opps.priority == '优先核查').sum()):,}")
        score_cols[2].metric("备选", f"{int((opps.priority == '备选').sum()):,}")
        score_cols[3].metric("最高组内相对分", f"{opps.opportunity_score.max():.0f}")

        render_section_anchor("opportunity", "score")
        st.markdown("#### 排序依据｜内部相对评分拆解")
        weight_cols = st.columns(4)
        weight_cols[0].metric("规模差距", "25%")
        weight_cols[1].metric("增长动能", "30%")
        weight_cols[2].metric("净流入质量", "30%")
        weight_cols[3].metric("覆盖差距", "15%")
        st.caption(
            "总分 = 规模差距分 × 25% + 增长动能分 × 30% + 净流入质量分 × 30% + 覆盖差距分 × 15%。"
            "各分项为当前同组 0–100 分位。分数取整数用于排序阅读；"
            "只在当前筛选样本内有效，不可跨期直接比较，也不是市场容量或收入预测。"
            "增长或样本不足时使用中性分并标记数据状态。"
        )

        top = opps.head(15).sort_values("opportunity_score").copy()
        top["当前同组相对核查分"] = top["opportunity_score"].round(0).astype(int)
        opp_fig = px.bar(
            top, x="当前同组相对核查分", y=opp_dimension, orientation="h",
            color="priority", text="当前同组相对核查分",
            labels={"当前同组相对核查分": "当前筛选同组相对核查分（整数）", opp_dimension: opp_dimension_label, "priority": "核查优先级"},
        )
        opp_fig.update_traces(textposition="outside", cliponaxis=False)
        opp_fig.update_layout(
            height=max(330, 38 * len(top)), margin=dict(t=10, l=10, r=65, b=10),
            paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        )
        render_plotly_chart(opp_fig, use_container_width=True)

        render_section_anchor("opportunity", "actions")
        st.markdown("#### 选定对象｜查看完整动作依据与团队跟进")
        choices = opps[opp_dimension].astype(str).tolist()
        selected_opp_name = st.selectbox(
            "选择总行 / 区域 / 产品对象", choices, key="opportunity_entity"
        )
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
            st.metric("当前同组相对核查分", f"{selected_opp.opportunity_score:.0f} / 100")
            st.metric("建议核查级别", selected_opp.priority)
            st.write(selected_opp.interpretation)
            st.caption(
                f"{selected_opp.growth_data_status}；分数为当前筛选范围内的组内相对排序，"
                "会随统计期间、总行范围和比较对象变化，不是预测值，不可跨期比较。"
            )
        with detail_right:
            part_fig = px.bar(
                component_view, x="分项得分", y="评分因子", orientation="h",
                text="分项得分", range_x=[0, 100],
                labels={"分项得分": "同组分位得分", "评分因子": ""},
            )
            part_fig.update_layout(height=250, margin=dict(t=10, l=10, r=25, b=10))
            render_plotly_chart(part_fig, use_container_width=True)
            compact_dataframe(component_view, use_container_width=True, hide_index=True)

        entity_levers = levers[levers[opp_dimension].astype(str) == selected_opp_name].copy()
        if not entity_levers.empty:
            st.markdown("##### 该对象的策略动作清单")
            for _, lever in entity_levers.iterrows():
                with st.expander(f"{lever['发力方向']}｜{lever['建议优先级']}", expanded=False):
                    title_col, priority_col = st.columns([4, 1])
                    title_col.markdown(f"**{lever['发力方向']}**")
                    priority_col.markdown(f"**{lever['建议优先级']}**")
                    st.write(f"**经营依据：** {lever['经营依据']}")
                    st.write(f"**具体动作：** {lever['具体动作']}")
                    st.write(f"**核心监控：** {lever['核心监控指标']}")
                    st.caption(f"前置条件：{lever['前置条件']}")

            st.markdown("##### 将本对象机会转为团队行动")
            tracker_columns = [
                opp_dimension, "发力方向", "建议优先级", "具体动作", "核心监控指标"
            ]
            tracker = entity_levers[tracker_columns].rename(columns={
                opp_dimension: "经营对象",
            }).copy()
            tracker["责任人"] = ""
            tracker["计划完成日期"] = pd.NaT
            tracker["行动状态"] = "未开始"
            tracker["阶段复盘"] = ""
            tracker_config = {
                "责任人": st.column_config.TextColumn("责任人"),
                "计划完成日期": st.column_config.DateColumn("计划完成日期", format="YYYY-MM-DD"),
                "行动状态": st.column_config.SelectboxColumn(
                    "行动状态", options=["未开始", "进行中", "待协同", "已完成", "暂缓"], default="未开始"
                ),
                "阶段复盘": st.column_config.TextColumn("阶段复盘 / 下一步"),
            }
            edited_tracker = st.data_editor(
                tracker, column_config=tracker_config, use_container_width=True,
                hide_index=True, num_rows="dynamic",
                key=f"opportunity_action_tracker_{opp_dimension}_{selected_opp_name}",
            )
            st.download_button(
                "下载本对象团队行动清单",
                edited_tracker.to_csv(index=False).encode("utf-8-sig"),
                file_name="opportunity_action_tracker.csv", mime="text/csv",
                key=f"download_opportunity_action_tracker_{opp_dimension}",
            )
            st.caption(
                "当前为浏览会话内编辑并可导出的行动清单；跨成员共享和长期留存仍需接入团队数据库或任务系统。"
            )

        with st.expander("查看所有对象 × 发力方向矩阵"):
            for _, lever_row in levers.iterrows():
                with st.container(border=True):
                    st.markdown(
                        f"**{lever_row[opp_dimension]}｜{lever_row['发力方向']}**  ·  "
                        f"{lever_row['建议优先级']}"
                    )
                    st.write(lever_row["具体动作"])
                    st.caption(f"核心监控指标：{lever_row['核心监控指标']}")
            st.download_button(
                "下载对象化发力方向 CSV", levers.to_csv(index=False).encode("utf-8-sig"),
                file_name="growth_lever_actions.csv", mime="text/csv",
            )
        with st.expander("查看全量机会评分 / 下载"):
            compact_opps = opps[[
                opp_dimension, "opportunity_score", "priority",
                "sales_amount", "net_flow_rate_12m",
            ]].rename(columns={
                opp_dimension: "经营对象",
                "opportunity_score": "组内相对分",
                "priority": "核查优先级",
                "sales_amount": "累计销售额",
                "net_flow_rate_12m": "近12个月净流入率",
            })
            compact_opps["累计销售额"] = compact_opps["累计销售额"].map(money)
            compact_styler = compact_opps.style.format({
                "近12个月净流入率": lambda value: f"{value:.1%}" if pd.notna(value) else "样本不足",
            }).bar(
                subset=["近12个月净流入率"],
                color=[COLOR_WARNING, COLOR_QUALITY], vmin=-1, vmax=1,
                align="zero", height=25, props=f"background-color: {COLOR_PALE};",
            )
            compact_dataframe(compact_styler, use_container_width=True, hide_index=True)
            with st.expander("展开其他评分因子与经营依据"):
                view_cols = [
                    opp_dimension, "opportunity_score", "priority", "scale_gap_score",
                    "momentum_score", "flow_quality_score", "coverage_gap_score",
                    "sales_amount", "net_flow", "latest_aum", "branches",
                    "growth_data_status", "interpretation", "hard_gate_status",
                ]
                compact_dataframe(opps[view_cols], use_container_width=True, hide_index=True)
            st.download_button(
                "下载机会评分清单 CSV", opps.to_csv(index=False).encode("utf-8-sig"),
                file_name="growth_opportunities.csv", mime="text/csv",
            )

with tab_strategy:
    render_collapsed_summary()
    st.subheader("三年战略情景与行动路线")
    st.markdown(
        '<div class="section-note">先给出当前经营判断，再展开历史基数、外部信号和三种情景的推导过程。</div>',
        unsafe_allow_html=True,
    )
    render_section_nav("strategy", [
        ("history", "历史基数"), ("signals", "外部信号"),
        ("assumptions", "情景参数"), ("projection", "推演结果"),
        ("roadmap", "路线图"),
    ])
    render_section_anchor("strategy", "history")
    strategy_management = management_metrics(df)
    if strategy_management:
        strategy_cols = st.columns(5)
        strategy_cols[0].metric(
            f"总行 HHI｜{strategy_management['bank_count']} 家",
            f"{strategy_management['bank_hhi']:.2f}" if strategy_management["bank_concentration_informative"] else "单一总行",
        )
        strategy_cols[1].metric(
            "前三家分支行占比",
            f"{strategy_management['top3_branch_share']:.1%}" if strategy_management["top3_branch_share_informative"] else "样本有限",
        )
        strategy_cols[2].metric("产品类型 HHI", f"{strategy_management['product_hhi']:.2f}")
        strategy_cols[3].metric("累计净流入率", f"{strategy_management['net_flow_rate']:.1%}")
        strategy_cols[4].metric("累计赎回率", f"{strategy_management['redemption_rate']:.1%}")
    render_management_alerts(
        df,
        ["资金留存与赎回", "高赎回压力", "合作银行集中度", "分支行贡献集中",
         "产品结构集中", "最新月销售同比下降", "最新月销售环比下降",
         "客群数据缺口", "客群规模口径不完整", "客群资产口径不完整",
         "资源投入产出不可衡量"],
        "本期战略研判需要优先处理的事项",
    )

    st.markdown("#### 第一步｜确认经营基数与历史波动")
    ref = scenario_reference(df)
    mm = management_metrics(df)
    if ref:
        basis = pd.DataFrame([
            {"指标": "最近12个月销售额", "当前观察值": money(ref["recent_12m_sales"])},
            {"指标": "前12个月销售额", "当前观察值": money(ref["prior_12m_sales"])},
            {"指标": "最近12个月销售同比", "当前观察值": f"{ref['sales_yoy']:+.1%}" if pd.notna(ref["sales_yoy"]) else "历史样本不足"},
            {"指标": "最近12个月净流入", "当前观察值": money(ref["recent_12m_net_flow"])},
            {"指标": "最近12个月净流入率", "当前观察值": f"{ref['recent_12m_net_flow_rate']:.1%}" if pd.notna(ref["recent_12m_net_flow_rate"]) else "无法计算"},
            {"指标": "月度销售环比波动（标准差）", "当前观察值": f"{ref['sales_mom_volatility']:.1%}" if pd.notna(ref["sales_mom_volatility"]) else "样本不足"},
            {"指标": "月度净流入环比波动（标准差）", "当前观察值": f"{ref['net_flow_mom_volatility']:.1%}" if pd.notna(ref["net_flow_mom_volatility"]) else "样本不足"},
        ])
        compact_dataframe(basis, use_container_width=True, hide_index=True)
        if ref["months_in_recent_window"] < 12:
            st.warning("最近12个月窗口尚未覆盖完整12个月，当前经营基数不完整；不建议据此制定年度增长承诺。")
        if not ref["has_24m_comparison"]:
            st.warning("当前数据不足24个月，不能形成完整的最近12个月与此前12个月同比基准；请降低情景置信度，避免把年化假设当作趋势。")
    st.caption("最近12个月是推演基数。销售同比和月度波动用于校准情景范围，不构成统计预测，也不能替代对季节性、产品业绩和银行活动的分析。")

    render_section_anchor("strategy", "signals")
    st.markdown("#### 第二步｜录入外部环境事实与影响评估")
    st.write(
        "可导入外部市场 / 政策 / 宏观情报，也可在下表录入。需分别记录发布日期、生效 / 观察日期、适用产品、原始来源和量化影响。"
        "只有标记为“已核验并量化”的记录会改变情景增长率。"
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
    primary_signal_columns = [
        "publish_date", "effective_date", "signal_category",
        "signal_summary", "product_type_scope", "verification_status", "source_url",
    ]
    signal_config = {
        "publish_date": st.column_config.DateColumn("发布日期", format="YYYY-MM-DD", width="small"),
        "effective_date": st.column_config.DateColumn("生效 / 观察日", format="YYYY-MM-DD", width="small"),
        "signal_category": st.column_config.SelectboxColumn(
            "信号类别", options=["政策监管", "宏观经济", "权益市场", "债券利率", "银行经营", "客户需求", "竞争格局"],
            width="small",
        ),
        "signal_summary": st.column_config.TextColumn("变化摘要", width="medium"),
        "product_type_scope": st.column_config.SelectboxColumn("影响产品", options=product_types, width="small"),
        "verification_status": st.column_config.SelectboxColumn(
            "核验状态",
            options=["待核验", "来源已核验，影响待量化", "已核验并量化"],
            default="待核验", width="medium",
        ),
        "source_url": st.column_config.TextColumn("来源链接", width="medium"),
    }
    impact_columns = [column for column in SIGNAL_COLUMNS if column.endswith("_pp")]
    with st.expander("外部信号事实表｜7个核心字段", expanded=False):
        st.caption("可在此新增或删除信号行；下方量化参数会按行顺序跟随。")
        primary_edited = st.data_editor(
            signal_data[primary_signal_columns],
            column_config=signal_config, num_rows="dynamic",
            use_container_width=True, hide_index=True, key="external_signal_editor",
        )
    # Preserve original impact values for existing row indices and initialize newly
    # appended signal rows to zero assumptions before displaying the parameter editor.
    impact_input = signal_data[impact_columns].reindex(primary_edited.index).copy()
    impact_input = impact_input.reset_index(drop=True)
    impact_input = impact_input.fillna(0.0)
    impact_config = {
        column: st.column_config.NumberColumn(
            column, width="small",
            help="对年增长率的影响，单位百分点；正数上调，负数下调。",
            format="%.2f",
        )
        for column in impact_columns
    }
    with st.expander("外部影响量化参数｜谨慎 / 基准 / 乐观", expanded=False):
        impacts_edited = st.data_editor(
            impact_input, column_config=impact_config,
            num_rows="fixed", use_container_width=True, hide_index=True,
            key="external_signal_impacts_editor",
        )
    edited_signals = primary_edited.reset_index(drop=True).copy()
    impacts_edited = impacts_edited.reset_index(drop=True)
    edited_signals[impact_columns] = impacts_edited[impact_columns]
    signal_template_bytes = SIGNAL_TEMPLATE.to_csv(index=False).encode("utf-8-sig")
    st.download_button(
        "下载外部环境信号模板 CSV", signal_template_bytes,
        file_name="external_environment_signals_template.csv", mime="text/csv",
    )
    external_adjustments, verified_signals = calculate_external_adjustments(edited_signals, df)
    signal_count = int(
        edited_signals.get("signal_summary", pd.Series(dtype=str)).fillna("").astype(str).str.strip().ne("").sum()
    )
    verified_count = len(verified_signals)
    if verified_count:
        st.success(f"已将 {verified_count} 条已核验并量化的外部信号纳入情景；另有 {max(signal_count - verified_count, 0)} 条未纳入。")
        with st.expander("查看纳入情景的外部信号"):
            compact_dataframe(verified_signals, use_container_width=True, hide_index=True)
    elif signal_count:
        st.warning(
            f"当前有 {signal_count} 条外部信号，但均未完成影响量化。它们作为事实线索展示，不会自动调整增长率。"
        )
    else:
        st.warning("尚无外部环境信号；情景推演只使用历史经营基数和显式假设，不代表最新市场或政策判断。")

    with st.expander("当前外部环境观察｜4条待量化信号（展开）", expanded=False):
        st.caption("这些事实线索尚未完成影响量化，不自动改变情景增速。")
        st.markdown("#### 当前外部环境观察｜截至 2026-12-09")
        st.caption("以下为可公开核验的事实与需要结合渠道数据验证的经营假设。宏观指标不是基金销售预测。")
        env1, env2 = st.columns(2)
        with env1:
            st.markdown("**政策监管｜基金销售费用规则**")
            st.write("事实：公募基金销售费用新规自 2026-01-01 施行，涉及认申购费、销售服务费、赎回费和客户维护费支付比例安排。")
            st.write("经营含义：评估银行渠道收入结构、长持客户服务和产品结构调整；需结合合同、维护费和保有期限验证。")
            st.markdown("[证监会公告](https://www.csrc.gov.cn/csrc/c101954/c7606091/content.shtml)")
            st.markdown("**利率环境｜国债收益率曲线**")
            st.write("事实：中债 2026-12-08 国债收益率：1年 1.1488%、10年 1.5461%、30年 2.0214%。")
            st.write("经营含义：关注固收细分产品的销售、赎回、净流入和客户风险偏好变化；收益率水平不能直接推导基金产品收益。")
            st.markdown("[中债收益率曲线](https://yield.chinabond.com.cn/cbweb-cbrc-web/cbrc/showCbrc)")
        with env2:
            st.markdown("**居民价格｜2026年11月 CPI / PPI**")
            st.write("事实：国家统计局 2026-12-09 发布，11月 CPI 同比 +0.6%、环比 -0.2%；PPI 同比 +5.3%、环比 -0.3%。")
            st.write("经营含义：居民消费价格温和、工业品价格同比偏强但环比回落，需观察收入预期、风险偏好和区域差异，不能直接推导财富管理资金流。")
            st.markdown("[国家统计局 CPI](https://www.stats.gov.cn/sj/zxfb/202612/t20261209_1966050.html) · [PPI](https://www.stats.gov.cn/sj/zxfb/202612/t20261209_1966049.html)")
            st.markdown("**银行客群经营｜公开实践案例**")
            st.write("事实：中国银行 2026年财富节公开介绍了银发、教师、代发薪等客群，以及资产诊断、产品配置和投后陪伴场景。")
            st.write("经营含义：客群深耕可转化为差异化产品组合、场景活动和投后陪伴，但需先用本行渠道客群数据验证适配程度。")
            st.markdown("[中国银行公开案例](https://www.boc.cn/aboutboc/bi1/202610/t20261028_25701507.html)")


    render_section_anchor("strategy", "assumptions")
    st.markdown("#### 第三步｜形成谨慎 / 基准 / 乐观三种情景")
    sales_anchor = ref.get("sales_yoy", np.nan)
    net_anchor = ref.get("net_flow_yoy", np.nan)
    sales_vol = ref.get("sales_mom_volatility", np.nan)
    net_vol = ref.get("net_flow_mom_volatility", np.nan)
    sales_vol = float(sales_vol) if pd.notna(sales_vol) else 0.08
    net_vol = float(net_vol) if pd.notna(net_vol) else max(sales_vol, 0.08)
    sales_center = float(np.clip(sales_anchor, -0.20, 0.20)) if pd.notna(sales_anchor) else 0.03
    net_flow_amount_mode = ref.get("recent_12m_net_flow", 0.0) > 0
    net_center = (
        float(np.clip(net_anchor, -0.20, 0.20))
        if net_flow_amount_mode and pd.notna(net_anchor) else 0.00
    )
    net_slider_label = (
        "净流入额年增长率" if net_flow_amount_mode else "净流入率年度变化（百分点）"
    )
    net_basis_evidence = (
        (
            f"最近12个月净流入额同比锚点 {net_center:+.1%}"
            if pd.notna(net_anchor) else "净流入额同比基数不足，净流入额增速暂以0%为中性起点"
        )
        if net_flow_amount_mode else
        (
            f"最近12个月净流入率 {ref['recent_12m_net_flow_rate']:.1%}；"
            "情景参数表示净流入率年度百分点变化"
            if pd.notna(ref["recent_12m_net_flow_rate"]) else
            "最近12个月净流入率样本不足；情景参数表示净流入率年度百分点变化"
        )
    )

    def bounded_default(value, lower, upper):
        return round(float(np.clip(value, lower, upper)), 2)

    cautious_sales_default = bounded_default(sales_center - max(0.5 * sales_vol, 0.03), -0.30, 0.10)
    base_sales_default = bounded_default(sales_center, -0.10, 0.20)
    optimistic_sales_default = bounded_default(sales_center + max(0.5 * sales_vol, 0.03), 0.00, 0.35)
    if net_flow_amount_mode:
        cautious_net_default = bounded_default(net_center - max(0.5 * net_vol, 0.03), -0.30, 0.10)
        base_net_default = bounded_default(net_center, -0.10, 0.20)
        optimistic_net_default = bounded_default(net_center + max(0.5 * net_vol, 0.03), 0.00, 0.35)
    else:
        # For a zero or negative base, a rate delta is more meaningful than growth of a signed amount.
        cautious_net_default, base_net_default, optimistic_net_default = -0.03, 0.00, 0.03

    scenario_driver_rows = [
        {
            "情景驱动": "历史销售趋势",
            "当前证据": f"近12个月同比 {sales_center:+.1%}；月度环比波动 {sales_vol:.1%}",
            "谨慎假设": "销售趋势较历史锚点下移半个波动单位",
            "基准假设": "围绕历史同比锚点运行",
            "乐观假设": "在历史锚点上改善半个波动单位，须由试点验证",
        },
        {
            "情景驱动": "资金质量",
            "当前证据": f"近12个月净流入率 {ref['recent_12m_net_flow_rate']:.1%}" if pd.notna(ref["recent_12m_net_flow_rate"]) else "净流入率样本不足",
            "谨慎假设": "赎回压力上升、净流入率走弱",
            "基准假设": "净流入率大体稳定",
            "乐观假设": "靠客户陪伴和产品匹配改善净流入率",
        },
        {
            "情景驱动": "总行依赖",
            "当前证据": (
                f"总行样本 {strategy_management['bank_count']} 家；"
                f"HHI={strategy_management['bank_hhi']:.2f}，最大总行占比 {strategy_management['top_bank_share']:.1%}"
                + (f"，前三家占比 {strategy_management['top3_bank_share']:.1%}" if strategy_management["bank_count"] > 3 else "；总行不超过3家，不单看前三家占比")
            ),
            "谨慎假设": "核心合作行节奏放缓或准入 / 费用政策变化",
            "基准假设": "现有核心合作关系维持",
            "乐观假设": "核心行深耕并带动第二梯队贡献",
        },
        {
            "情景驱动": "产品结构",
            "当前证据": f"产品类型 HHI {strategy_management['product_hhi']:.2f}；最大类型占比 {strategy_management['top_product_share']:.1%}",
            "谨慎假设": "集中品类遇到业绩或需求逆风",
            "基准假设": "维持可售货架并做适度优化",
            "乐观假设": "多产品线适配客群，结构优化得到净流入验证",
        },
        {
            "情景驱动": "客群与资源",
            "当前证据": (
                "已具备客群人数" if strategy_management["customer_count_available"]
                else ("已有客群标签但缺客群人数" if strategy_management["customer_fields_present"] else "缺少客群分层字段")
            ) + ("；已记录部分费用字段" if strategy_management["resource_cost_available"] else "；缺少费用数据"),
            "谨慎假设": "不扩大未证明有效的客群 / 活动投入",
            "基准假设": "小范围做客群分层和网点效率试点",
            "乐观假设": "仅扩大已验证的高转化客群和高效率网点",
        },
        {
            "情景驱动": "外部环境",
            "当前证据": f"{verified_count} 条外部信号已核验并量化",
            "谨慎假设": "采用外部信号的谨慎影响值",
            "基准假设": "采用基准影响值；无量化信号时为零调整",
            "乐观假设": "采用外部信号的乐观影响值，且需经营数据验证传导",
        },
    ]
    compact_dataframe(pd.DataFrame(scenario_driver_rows), use_container_width=True, hide_index=True)
    st.caption("情景假设同时参考历史趋势、月度波动、渠道和产品集中度、客群 / 资源数据可得性及外部信号。未完成量化的外部事实不会直接改变增长参数。")

    years = st.slider("推演年数", 2, 3, 3, key="strategy_years")
    base_sales = st.slider(
        "基准增速｜销售年变化率",
        -0.10, 0.20, base_sales_default, 0.01, key="base_sales",
    )
    advanced_defaults = {
        "cautious_net": cautious_net_default,
        "cautious_sales": cautious_sales_default,
        "base_net": base_net_default,
        "optimistic_net": optimistic_net_default,
        "optimistic_sales": optimistic_sales_default,
    }
    advanced_custom_count = sum(
        1 for key, default in advanced_defaults.items()
        if key in st.session_state and not np.isclose(
            float(st.session_state[key]), float(default), atol=1e-9
        )
    )
    with st.expander(f"高级设置｜当前自定义 {advanced_custom_count}/5 项参数", expanded=False):
        advanced_columns = st.columns(3)
        with advanced_columns[0]:
            cautious_net = st.slider(
                f"谨慎｜{net_slider_label}", -0.30, 0.10,
                cautious_net_default, 0.01, key="cautious_net",
            )
            cautious_sales = st.slider(
                "谨慎｜销售年变化率", -0.30, 0.10,
                cautious_sales_default, 0.01, key="cautious_sales",
            )
        with advanced_columns[1]:
            base_net = st.slider(
                f"基准｜{net_slider_label}", -0.10, 0.20,
                base_net_default, 0.01, key="base_net",
            )
            st.caption("基准销售增速使用上方主控件；净流入假设留在高级设置。")
        with advanced_columns[2]:
            optimistic_net = st.slider(
                f"乐观｜{net_slider_label}", 0.00, 0.35,
                optimistic_net_default, 0.01, key="optimistic_net",
            )
            optimistic_sales = st.slider(
                "乐观｜销售年变化率", 0.00, 0.35,
                optimistic_sales_default, 0.01, key="optimistic_sales",
            )

    base_columns = st.columns(3)
    with base_columns[0]:
        st.markdown("**谨慎情景｜防守与修复**")
        st.write(
            f"依据：历史销售同比锚点 {sales_center:+.1%}，月度销售波动约 {sales_vol:.1%}；"
            f"{net_basis_evidence}。假设主要合作银行销售放缓、赎回压力抬升或产品优势减弱。"
        )
        st.write("策略：守住核心总行和存量保有；优先处理净流出、赎回和低效网点；控制未经验证的新区域和活动投入。")
    with base_columns[1]:
        st.markdown("**基准情景｜结构优化与选择性增长**")
        st.write(
            f"依据：销售同比锚点 {sales_center:+.1%}；{net_basis_evidence}。"
            "假设外部环境不出现重大单边冲击，渠道准入和资源维持现状。"
        )
        st.write("策略：挑选增长、净流入质量较好的银行 / 区域 / 产品试点；同步补充客群分层和网点效率指标；按季度复盘后复制。")
    with base_columns[2]:
        st.markdown("**乐观情景｜验证后扩张**")
        st.write(
            f"依据：在历史销售同比锚点上增加半个历史波动单位（销售约 {max(0.5 * sales_vol, 0.03):.1%}）；"
            f"{net_basis_evidence}。同时假设重点产品表现、银行合作意愿和客群转化均得到实际验证。"
        )
        st.write("策略：扩大通过准入与适当性审核的产品货架；复制高效网点和客群打法；增加资源必须与新增净流入、保有和客户质量挂钩。")

    assumptions = {
        "谨慎": (cautious_net, cautious_sales),
        "基准": (base_net, base_sales),
        "乐观": (optimistic_net, optimistic_sales),
    }
    projection = scenario_projection(
        df, years=years, assumptions=assumptions, external_adjustments=external_adjustments
    )
    render_section_anchor("strategy", "projection")
    if not projection.empty:
        effective = projection[projection.year == 1].copy()
        summary_cols = st.columns(3)
        for col, scenario_name in zip(summary_cols, ["谨慎", "基准", "乐观"]):
            row = effective[effective.scenario == scenario_name].iloc[0]
            col.metric(
                f"{scenario_name}｜有效{net_slider_label}",
                f"{row.effective_net_growth:+.1%}",
                delta=f"外部调整 {row.external_net_impact:+.1%}",
            )
        st.caption(
            "净流入基数为正时，按净流入额增长率复合推演；净流入基数为零或负时，改按净流入率年度百分点变化推演，避免对负数净流入套用普通增长率。"
            if not net_flow_amount_mode else
            "当前最近12个月净流入为正，按净流入额年增速复合推演；仍需留意产品结构和市场变化。"
        )
        with st.container(border=True):
            proj_fig = scenario_interval_figure(
                projection, "projected_net_flow", net_vol, "推演净流入额（万元）"
            )
            st.markdown("**净流入情景路径｜万元**")
            st.caption("基准为实线；谨慎 / 乐观为虚线；上下点线为历史波动敏感性边界。")
            render_plotly_chart(proj_fig, use_container_width=True)
        with st.container(border=True):
            sales_fig = scenario_interval_figure(
                projection, "projected_sales", sales_vol, "推演销售额（万元）"
            )
            st.markdown("**销售额情景路径｜万元**")
            st.caption("基准为实线；谨慎 / 乐观为虚线；上下点线为历史波动敏感性边界。")
            render_plotly_chart(sales_fig, use_container_width=True)
        st.caption(
            "上下点线按最近12个月月度环比变化标准差构造，仅作为基准路径的敏感性边界；"
            "不是置信区间、预测误差区间或概率覆盖范围。"
        )
        with st.expander("查看逐年推演、增长假设和外部调整拆解"):
            projection_view = projection.rename(columns={
                "scenario": "情景", "year": "年份",
                "projected_sales": "推演销售额",
                "projected_net_flow": "推演净流入额",
                "projected_net_flow_rate": "推演净流入率",
                "net_flow_projection_mode": "净流入推演方法",
                "assumption_net_growth": f"假设{net_slider_label}",
                "effective_net_growth": f"有效{net_slider_label}",
                "assumption_sales_growth": "假设销售年增长率",
                "effective_sales_growth": "有效销售年增长率",
                "external_net_impact": "外部净流入调整（百分点）",
                "external_sales_impact": "外部销售调整（百分点）",
                "base_net_flow_rate": "最近12个月基准净流入率",
                "base_window": "推演基数窗口",
                "base_months": "基数覆盖月份",
            })
            compact_dataframe(projection_view, use_container_width=True, hide_index=True)

    render_section_anchor("strategy", "roadmap")
    st.markdown("#### 第四步｜三年战略路线图")
    strategy_plan = pd.DataFrame([
        {"情景": "谨慎", "第一年｜稳住": "锁定净流出和高赎回对象；保核心总行、重点产品和客户；暂停低证据增量投入",
         "第二年｜修复": "调整低效网点与产品组合；开展重点客群留存和客户陪伴；复盘渠道费用",
         "第三年｜重配": "把资源向保有稳定、净流入改善、单位资源产出较好的机构重新配置"},
        {"情景": "基准", "第一年｜稳住": "选择2–3个重点对象试点客群深耕、产品优化和网点打法",
         "第二年｜修复": "复制试点结果；扩大到同类区域和分支行；建立客群经营与产品货架协同",
         "第三年｜重配": "按净流入、保有、活跃网点和客户质量调整银行 / 区域 / 产品资源"},
        {"情景": "乐观", "第一年｜稳住": "优先扩展已通过准入、合规和客群适配验证的试点",
         "第二年｜修复": "复制高质量增长组合；推进总行级联合经营、特色客群服务和分支行覆盖",
         "第三年｜重配": "固化重点银行战略合作机制；建设持续客群运营、投研陪伴和产品组合能力"},
    ])
    with st.expander("三年战略路线图｜按情景查看", expanded=False):
        for _, scenario_row in strategy_plan.iterrows():
            st.markdown(f"**{scenario_row['情景']}情景**")
            year_cols = st.columns(3)
            for year_col, year_label in zip(
                year_cols, ["第一年｜稳住", "第二年｜修复", "第三年｜重配"]
            ):
                year_col.caption(year_label)
                year_col.write(scenario_row[year_label])

    st.markdown("#### 战略发力矩阵｜按经营抓手拆解")
    strategy_pillars = pd.DataFrame([
        {
            "经营抓手": "核心总行与第二梯队",
            "谨慎情景": "保核心合作关系，识别合同 / 费用 / 准入变化；暂停低证据拓展",
            "基准情景": "为核心行制定联合经营计划，同时培育2–3家有明确准入和客群基础的第二梯队",
            "乐观情景": "把已验证的高效产品与客群方案扩展到更多分支机构，争取总行级联合经营资源",
            "复盘指标": "总行销售 / 净流入 / 保有贡献、第二梯队贡献、合作条件变化",
        },
        {
            "经营抓手": "客群深耕",
            "谨慎情景": "优先稳住高赎回和低活跃客群，强化投后陪伴，不以短期冲量拉新",
            "基准情景": "选择有客户人数、资产和适当性依据的2–3类重点客群，做产品与服务小试点",
            "乐观情景": "只有在客群转化、净流入和持有质量连续改善后，扩大客群运营和场景合作",
            "复盘指标": "客群人数、活跃率、新增客户、客群资产、分层净流入和持有期限",
        },
        {
            "经营抓手": "产品结构",
            "谨慎情景": "检查集中品类的业绩、风险和赎回；避免单一产品或单一市场风格依赖",
            "基准情景": "按银行准入与客群需求优化固收 / 权益 / 指数 / 养老产品组合",
            "乐观情景": "建立跨产品线组合方案，并以客户保有、净流入和风险适配结果决定扩面",
            "复盘指标": "类型销售 / 净流入 / 保有份额、产品准入覆盖、产品赎回率",
        },
        {
            "经营抓手": "分支行网络",
            "谨慎情景": "清理低效活动和无效网点投入，把人力转向高质量活跃网点",
            "基准情景": "用有效可售网点清单筛选试点，复制头部网点的客群、产品和客户经理打法",
            "乐观情景": "对达到转化和净流入门槛的网点逐批复制，不一次性全量铺开",
            "复盘指标": "有效可售网点数、活跃网点率、单网点销售、单网点净流入",
        },
        {
            "经营抓手": "资源与风险控制",
            "谨慎情景": "设预算上限和暂停条件，先守存量、解决赎回及合规问题",
            "基准情景": "小步投入，季度复盘单位新增净流入成本和负责人执行进度",
            "乐观情景": "在成本口径可审计、合规和适当性通过后，阶段性增加预算与人员",
            "复盘指标": "渠道 / 活动费用、投入工时、单位获客成本、单位净流入成本、合规事件",
        },
    ])
    with st.expander("五项战略发力矩阵｜按经营抓手查看", expanded=False):
        for _, pillar in strategy_pillars.iterrows():
            with st.container(border=True):
                st.markdown(f"**{pillar['经营抓手']}**")
                st.write(f"谨慎：{pillar['谨慎情景']}")
                st.write(f"基准：{pillar['基准情景']}")
                st.write(f"乐观：{pillar['乐观情景']}")
                st.caption(f"复盘指标：{pillar['复盘指标']}")

    st.markdown("#### 第五步｜回接前置机会与执行优先级")
    strategy_dimension_label = st.selectbox(
        "机会观察维度", ["总行", "省份", "产品类型", "产品"], key="strategy_opportunity_dimension"
    )
    strategy_dimension = {
        "总行": "bank", "省份": "province", "产品类型": "product_type", "产品": "product"
    }[strategy_dimension_label]
    strategy_opps = opportunity_table(df, strategy_dimension)
    strategy_levers = opportunity_levers(df, strategy_dimension)
    if not strategy_opps.empty:
        focus = strategy_opps.head(5).copy()
        st.markdown("**当前历史经营数据下优先核查的对象**")
        for _, focus_row in focus.iterrows():
            with st.container(border=True):
                st.markdown(
                    f"**{focus_row[strategy_dimension]}**  ·  {focus_row['priority']}  ·  "
                    f"同组分 {focus_row['opportunity_score']:.0f}"
                )
                st.write(focus_row["interpretation"])
        best_entities = set(focus[strategy_dimension].astype(str))
        best_levers = strategy_levers[strategy_levers[strategy_dimension].astype(str).isin(best_entities)]
        st.markdown("**对应的具体发力方向**")
        for _, lever_row in best_levers.iterrows():
            with st.container(border=True):
                st.markdown(
                    f"**{lever_row[strategy_dimension]}｜{lever_row['发力方向']}**  ·  "
                    f"{lever_row['建议优先级']}"
                )
                st.write(lever_row["具体动作"])
                st.caption(f"核心监控指标：{lever_row['核心监控指标']}")

    st.markdown("#### 第六步｜情景切换和管理层决策触发条件")
    st.markdown(
        """
        - **由基准转谨慎（建议预警线）：** 连续两个月净流入率为负、最新月销售同比下降超过10%，或核心总行 / 重点产品出现准入和合规限制时，冻结未经验证的扩张计划，优先做客户留存和资源止损。
        - **由基准转乐观（建议验证线）：** 连续两个季度销售和净流入均改善，活跃网点 / 活跃客户同步增长，且产品准入、适当性、合规和渠道资源均已确认，再分阶段扩大投入。
        - **由乐观回归基准：** 试点扩张后单网点销售、单位获客成本或净流入质量持续走弱时，暂停复制，先复盘产品 / 客群 / 团队执行。
        """
    )
    st.caption(
        "以上阈值是建议的经营预警规则，应由部门结合银行合同、季节性和自身历史波动校准。"
        "外部信号只有在来源、适用范围和影响数值均经过核验后才调整情景；情景结果是策略算术推演，不是统计预测或投资收益预测。"
    )

with tab_quality:
    render_collapsed_summary()
    st.subheader("数据质量与口径检查")
    render_section_nav("quality", [
        ("gaps", "关键缺口"), ("duplicates", "重复检查"),
        ("fields", "字段完整"), ("aum", "保有勾稽"),
    ])
    render_section_anchor("quality", "gaps")
    quality_management = management_metrics(df)
    if quality_management:
        quality_gaps = []
        if not quality_management["customer_fields_present"]:
            quality_gaps.append("缺少客群分类字段，暂不能做客群分层经营判断")
        elif not quality_management["customer_count_available"]:
            quality_gaps.append("已有客群标签，但缺少客户人数快照")
        elif not quality_management["customer_aum_available"]:
            quality_gaps.append("已有客户人数，但缺少客群资产保有快照")
        if not quality_management["resource_cost_available"]:
            quality_gaps.append("缺少有效费用数值，暂不能评价渠道 / 活动投入产出")
        st.markdown("#### 先看会影响经营结论的关键缺口")
        if quality_gaps:
            for gap in quality_gaps:
                st.warning(gap)
        else:
            st.success("客群人数 / 资产与费用字段已提供；仍需核验口径、去重粒度和可比性。")
    quality_1, quality_2, quality_3, quality_4 = st.columns(4)
    quality_1.metric("数据行数", f"{len(df):,}")
    quality_2.metric("总行数量", f"{df['bank'].nunique():,}")
    quality_3.metric("分支机构路径数", f"{organization_performance(df).shape[0]:,}")
    quality_4.metric("产品数量", f"{df['product'].nunique():,}")

    render_section_anchor("quality", "duplicates")
    duplicate_diagnostics = duplicate_key_diagnostics(df)
    key_columns = duplicate_diagnostics["key_columns"]
    exact_duplicate_count = duplicate_diagnostics["exact_duplicate_rows"]
    business_duplicate_count = duplicate_diagnostics["business_duplicate_rows"]
    branch_name_paths = df[["branch", "bank", "province"]].drop_duplicates()
    reused_branch_names = int(
        branch_name_paths.groupby("branch")[["bank", "province"]].nunique().max(axis=1).gt(1).sum()
    ) if not branch_name_paths.empty else 0

    if exact_duplicate_count:
        st.warning(
            f"发现 {exact_duplicate_count:,} 行完全重复记录，"
            f"其中重复多出的记录 {duplicate_diagnostics['exact_duplicate_excess_rows']:,} 行。"
            "这是整行字段值完全相同的记录，建议回查来源文件和导入批次。"
        )
    else:
        st.success("未发现整行字段完全相同的重复记录。")
    if business_duplicate_count > exact_duplicate_count:
        st.info(
            f"另有 {business_duplicate_count:,} 行命中相同自然业务键"
            f"（{duplicate_diagnostics['duplicate_key_count']:,} 个键），"
            "但整行字段并不完全相同。它可能是同日多笔交易、聚合粒度不足或真实重复，"
            "当前只列为待复核候选，不直接判定为重复导入。"
        )
    st.caption("自然业务键候选字段：" + (" × ".join(key_columns) if key_columns else "无可用字段"))
    st.caption(
        f"整行重复行数：{exact_duplicate_count:,}｜"
        f"自然键重复候选行数：{business_duplicate_count:,}"
    )
    if date_status["grain"] == "daily" and "transaction_id" not in df.columns:
        st.info("当前为日度数据且未提供交易流水号；同一自然键下多笔真实交易可能被标记为疑似重复，建议补充稳定交易 ID。")
    if reused_branch_names:
        st.info(
            f"发现 {reused_branch_names} 个分支行名称对应多个总行/省份路径。"
            "组织分析已按完整路径分别展示，不会仅凭分支行名称合并。"
        )

    render_section_anchor("quality", "fields")
    st.markdown("#### 字段完整性")
    required_fields = [
        "date", "bank", "province", "branch", "product", "product_type",
        "sales_amount", "redemption_amount", "net_flow", "end_aum",
    ]
    optional_fields = [
        "customer_segment", "customer_age_band", "customer_asset_band",
        "risk_tolerance", "customer_source", "customer_count",
        "active_customer_count", "new_customer_count", "customer_asset_aum",
        "channel_cost", "activity_cost", "sales_cost",
        "begin_aum", "investment_pnl", "other_aum_adjustments",
    ]
    all_fields = required_fields + optional_fields
    completeness = pd.DataFrame({
        "字段": all_fields,
        "字段类别": ["必需" if col in required_fields else "可选增强" for col in all_fields],
        "字段状态": [
            "已提供" if col in df.columns and df[col].notna().any()
            else ("列存在但无有效值" if col in df.columns else "未提供")
            for col in all_fields
        ],
        "非空记录数": [int(df[col].notna().sum()) if col in df.columns else 0 for col in all_fields],
        "完整率": [float(df[col].notna().mean()) if col in df.columns else 0.0 for col in all_fields],
    })
    completeness["完整率"] = completeness["完整率"].map(lambda v: f"{v:.1%}")
    compact_dataframe(completeness, use_container_width=True, hide_index=True)

    render_section_anchor("quality", "aum")
    st.markdown("#### 期末保有勾稽")
    bridge = aum_bridge_reconciliation(df)
    if bridge["available"]:
        bridge_rows = [
            {"勾稽项目": "期初保有", "金额": money(bridge["begin_aum"])},
            {"勾稽项目": "本期净流入", "金额": money(bridge["net_flow"])},
            {"勾稽项目": "投资损益", "金额": money(bridge["investment_pnl"])},
            {"勾稽项目": "其他保有调整", "金额": money(bridge["other_aum_adjustments"])},
            {"勾稽项目": "勾稽计算期末保有", "金额": money(bridge["reconciled_end_aum"])},
            {"勾稽项目": "实际期末保有", "金额": money(bridge["observed_end_aum"])},
        ]
        if bridge.get("begin_vs_previous_end_delta") is not None:
            bridge_rows.insert(1, {
                "勾稽项目": "较上期期末保有变化",
                "金额": money(bridge["begin_vs_previous_end_delta"]),
            })
        bridge_view = pd.DataFrame(bridge_rows)
        compact_dataframe(bridge_view, use_container_width=True, hide_index=True)
        st.caption(
            f"口径：{bridge['latest_month']:%Y-%m}，覆盖 {bridge['complete_rows']:,} 行。"
            "公式：期末保有 = 期初保有 + 净流入 + 投资损益 + 其他调整。"
        )
    else:
        missing_bridge = bridge["missing_fields"]
        st.warning(
            "当前尚不能完成保有勾稽。缺少或未完整提供字段："
            + ("、".join(missing_bridge) if missing_bridge else "最新月份存在空值")
            + "。因此不能把期末保有与累计净流入的差额直接解释为投资收益。"
        )

    st.markdown("#### 当前数据口径")
    st.write("- 历史分析、画像、机会和战略情景共用同一统计期间与总行筛选。")
    st.write("- 组织层级按总行 → 省份 → 分支行构建；有机构编码时建议同时提供 bank_id / branch_id。")
    st.write("- 期末保有按每条组织路径 × 产品的最新一期记录汇总，不能把月末存量快照逐月累加。")
    st.write("- 若要解释保有变化，需在同一统计粒度提供期初保有、净流入、投资损益和其他调整；未勾稽前不把保有与净流入差额当作收益。")
    st.write("- 如果上传的是交易流水而非月度汇总，销售与赎回可汇总，但期末保有必须先转换为期末快照口径。")
    st.write("- 当前版本没有自动识别机构更名、撤并、跨区域调整；历史组织归属需要时态机构维表支持。")
    st.caption(
        "安全提示：请只上传虚构数据或经公司批准、充分脱敏的数据。不要将客户个人信息、银行未公开资料或内部销售数据上传至未经批准的云环境。"
    )


with tab_dictionary:
    st.subheader("指标口径字典")
    st.caption("每项指标明确业务定义、计算公式、分子分母、缺失处理和不采用替代算法的原因。金额展示统一为万元、1位小数；计算仍使用原始金额精度。")
    metric_dictionary = pd.DataFrame([
        {"指标": "销售额", "定义与公式": "统计期间已确认的认购 / 申购金额求和", "分子 / 分母": "分子：销售金额合计；无分母", "缺失处理": "必需字段为空或无法转数值时阻止载入", "不采用的替代算法": "不以期末保有变化替代销售流量；保有含市场变动和转托管等因素"},
        {"指标": "赎回额", "定义与公式": "统计期间已确认赎回金额求和", "分子 / 分母": "分子：赎回金额合计；无分母", "缺失处理": "缺失视为数据缺口，不自动填0；无发生额应明确填0", "不采用的替代算法": "赎回是独立流量，不能与净流入或销售额混为一项"},
        {"指标": "净流入", "定义与公式": "净流入 = 销售额 - 赎回额（MVP默认）", "分子 / 分母": "分子：销售额减赎回额；无分母", "缺失处理": "源文件未提供净流入时可按销售额减赎回额补算", "不采用的替代算法": "不把期末保有差额当净流入；保有变化还包括投资损益与其他调整"},
        {"指标": "净流入率", "定义与公式": "净流入率 = 净流入额 / 销售额", "分子 / 分母": "分子：净流入额；分母：同期销售额", "缺失处理": "销售额为0或缺失时显示不可计算 / 样本不足", "不采用的替代算法": "不以净流入额除以期末保有；后者是存量分母、期间不匹配"},
        {"指标": "赎回率", "定义与公式": "赎回率 = 赎回额 / 销售额", "分子 / 分母": "分子：赎回额；分母：同期销售额", "缺失处理": "销售额为0时不计算", "不采用的替代算法": "不是客户赎回人数占比；没有客户数时不推断客户层面的赎回率"},
        {"指标": "期末保有", "定义与公式": "每条组织路径 × 产品组合取最新一期末快照后汇总", "分子 / 分母": "存量指标；无分母", "缺失处理": "期末快照缺失时显示样本不足，不将存量逐月累加", "不采用的替代算法": "不能用累计净流入替代期末保有；市场涨跌、分红和调整都会影响存量"},
        {"指标": "销售同比 / 环比", "定义与公式": "最新完整月对比去年同月 / 上一自然月", "分子 / 分母": "分子：本期销售额 - 对比期销售额；分母：对比期销售额", "缺失处理": "缺对比期或基数为0时显示样本不足", "不采用的替代算法": "不使用最近12个月合计冒充单月同比；不把缺失月份填为0"},
        {"指标": "总行 HHI", "定义与公式": "各总行销售占比平方和", "分子 / 分母": "每家总行销售额 / 同范围总销售额，再平方求和", "缺失处理": "单一总行样本不评价总行间集中度", "不采用的替代算法": "不以最大总行份额单独代表整体集中程度"},
        {"指标": "机会相对核查分", "定义与公式": "规模差距25% + 增长动能30% + 净流入质量30% + 覆盖差距15%", "分子 / 分母": "组内相对分位的加权和", "缺失处理": "增长样本不足时使用中性分并标记状态", "不采用的替代算法": "不是市场容量、收入或投资回报预测；不能跨筛选范围比较"},
        {"指标": "渠道 ROI", "定义与公式": "渠道净贡献 / 渠道总成本", "分子 / 分母": "净贡献 = 基金公司归因管理费收入 - 渠道总成本；分母为渠道总成本", "缺失处理": "缺费用、收入或归属依据不计算；成本为0时 ROI 不计算", "不采用的替代算法": "基金公司归因管理费收入不等于合作银行中收；不把销售额当渠道收入"},
        {"指标": "战略情景", "定义与公式": "最近12个月经营基数 × 显式年度假设逐年算术推演", "分子 / 分母": "正净流入基数按净流入额增速；非正基数按净流入率百分点变化", "缺失处理": "历史窗口不足时提示样本不完整", "不采用的替代算法": "不是统计预测或置信区间，不将历史波动线解释为概率区间"},
    ])
    compact_dataframe(metric_dictionary, use_container_width=True, hide_index=True)


st.divider()
st.caption(
    "银行渠道战略经营工作台 · 决策支持原型 | 分析事实、假设和建议分层展示；"
    "外部信号需核验来源与时点，经营资源和对外销售决策须由授权人员审核。"
)
