"""Canonical data import, field mapping and quality checks."""
from __future__ import annotations

import pandas as pd

REQUIRED_COLUMNS = [
    "date", "bank", "branch", "province", "product", "product_type",
    "sales_amount", "redemption_amount", "net_flow", "end_aum",
]
NUMERIC_COLUMNS = ["sales_amount", "redemption_amount", "net_flow", "end_aum"]
OPTIONAL_NUMERIC_COLUMNS = [
    "customer_count", "new_customer_count", "active_customer_count",
    "customer_asset_aum", "channel_cost", "activity_cost", "sales_cost",
    "begin_aum", "investment_pnl", "other_aum_adjustments",
]
OPTIONAL_CATEGORICAL_COLUMNS = [
    "customer_segment", "customer_age_band", "customer_asset_band",
    "risk_tolerance", "customer_source",
]
OPTIONAL_IDENTIFIER_COLUMNS = [
    "bank_id", "branch_id", "product_id", "transaction_id",
]
ALIASES = {
    "日期": "date", "月份": "date", "交易日期": "date",
    "银行": "bank", "银行名称": "bank", "总行": "bank",
    "分行": "branch", "分支行": "branch", "省份": "province", "地区": "province",
    "产品": "product", "基金名称": "product", "产品名称": "product",
    "产品类型": "product_type", "基金类型": "product_type",
    "销售额": "sales_amount", "认申购金额": "sales_amount",
    "赎回金额": "redemption_amount", "净流入": "net_flow", "净申购": "net_flow",
    "期末保有": "end_aum", "期末规模": "end_aum",
    "客群": "customer_segment", "客群类型": "customer_segment",
    "客群分类": "customer_segment", "客群分层": "customer_segment",
    "年龄段": "customer_age_band", "客户年龄段": "customer_age_band",
    "年龄分层": "customer_age_band",
    "资产分层": "customer_asset_band", "客户资产分层": "customer_asset_band",
    "资产区间": "customer_asset_band", "客群资产区间": "customer_asset_band",
    "风险偏好": "risk_tolerance", "风险承受能力": "risk_tolerance",
    "客户风险等级": "risk_tolerance",
    "客户来源": "customer_source", "客户来源渠道": "customer_source",
    "获客来源": "customer_source",
    "客户数": "customer_count", "客户数量": "customer_count",
    "客群客户数": "customer_count",
    "新增客户数": "new_customer_count", "新增客户": "new_customer_count",
    "活跃客户数": "active_customer_count", "活跃客户": "active_customer_count",
    "客群保有": "customer_asset_aum", "客群资产": "customer_asset_aum",
    "客群AUM": "customer_asset_aum", "客户资产保有": "customer_asset_aum",
    "渠道费用": "channel_cost", "渠道成本": "channel_cost",
    "活动费用": "activity_cost", "活动成本": "activity_cost",
    "销售成本": "sales_cost", "销售费用": "sales_cost",
    "期初保有": "begin_aum", "期初规模": "begin_aum",
    "投资损益": "investment_pnl", "投资收益": "investment_pnl",
    "其他保有调整": "other_aum_adjustments", "其他规模调整": "other_aum_adjustments",
    "总行编码": "bank_id", "银行编码": "bank_id",
    "分支行编码": "branch_id", "网点编码": "branch_id",
    "产品编码": "product_id", "交易流水号": "transaction_id",
}


def normalize_columns(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out.columns = [ALIASES.get(str(c).strip(), str(c).strip()).lower() for c in out.columns]
    if "net_flow" not in out.columns and {"sales_amount", "redemption_amount"}.issubset(out.columns):
        out["net_flow"] = (
            pd.to_numeric(out["sales_amount"], errors="coerce")
            - pd.to_numeric(out["redemption_amount"], errors="coerce")
        )
    return out


def validate_and_clean(df: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    out = normalize_columns(df)
    missing = [c for c in REQUIRED_COLUMNS if c not in out.columns]
    if missing:
        return out, ["缺少必需字段：" + ", ".join(missing)]

    errors: list[str] = []
    out["date"] = pd.to_datetime(out["date"], errors="coerce")
    for col in NUMERIC_COLUMNS:
        out[col] = pd.to_numeric(out[col], errors="coerce")
    for col in OPTIONAL_NUMERIC_COLUMNS:
        if col in out.columns:
            original_nonempty = out[col].notna()
            converted = pd.to_numeric(out[col], errors="coerce")
            invalid_count = int((original_nonempty & converted.isna()).sum())
            if invalid_count:
                errors.append(f"可选数值字段 {col} 有 {invalid_count} 行无法转换为数值。")
            out[col] = converted
    for col in [
        "bank", "branch", "province", "product", "product_type",
        *OPTIONAL_CATEGORICAL_COLUMNS, *OPTIONAL_IDENTIFIER_COLUMNS,
    ]:
        if col in out.columns:
            out[col] = out[col].astype("string").str.strip()

    if out["date"].isna().any():
        errors.append(f"有 {int(out['date'].isna().sum())} 行日期无法解析。")
    if out[NUMERIC_COLUMNS].isna().any().any():
        errors.append("部分必需数值字段为空或无法转换；请检查源文件。")
    if (out[["sales_amount", "redemption_amount", "end_aum"]] < 0).any().any():
        errors.append("销售额、赎回额、期末保有不应为负数，请检查源数据。")
    out = out.dropna(subset=["date", *NUMERIC_COLUMNS, "bank", "branch", "province", "product", "product_type"])
    out["month"] = out["date"].dt.to_period("M").dt.to_timestamp()
    if "data_status" not in out.columns:
        out["data_status"] = "USER_UPLOADED_UNVERIFIED"
    return out, errors
