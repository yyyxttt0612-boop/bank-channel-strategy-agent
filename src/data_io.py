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
ROI_REQUIRED_COLUMNS = ["period_end", "bank", "cost_record_id", "allocation_method", "allocation_basis"]
ROI_AMOUNT_COLUMNS = [
    "fund_channel_management_fee_income", "distribution_commission_cost",
    "channel_cost", "activity_cost", "sales_cost", "staff_cost",
]
ROI_NUMERIC_COLUMNS = [*ROI_AMOUNT_COLUMNS, "staff_hours"]
ROI_COST_COLUMNS = [
    "distribution_commission_cost", "channel_cost", "activity_cost", "sales_cost", "staff_cost",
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
    "归属期": "period_end", "期间截止日": "period_end",
    "渠道归因管理费收入": "fund_channel_management_fee_income",
    "基金公司渠道管理费收入": "fund_channel_management_fee_income",
    "银行代销佣金成本": "distribution_commission_cost",
    "渠道费用": "channel_cost", "活动费用": "activity_cost",
    "销售费用": "sales_cost", "人力成本": "staff_cost",
    "投入工时": "staff_hours", "分摊方法": "allocation_method",
    "分摊依据": "allocation_basis", "费用记录ID": "cost_record_id",
    "费用记录编号": "cost_record_id", "数据更新时间": "source_updated_at",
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



def validate_and_clean_roi(df: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    """Validate an attributed channel-income / resource-cost ledger before ROI aggregation."""
    out = normalize_columns(df)
    missing = [column for column in ROI_REQUIRED_COLUMNS + ROI_AMOUNT_COLUMNS if column not in out.columns]
    if missing:
        return out, ["费用 ROI 文件缺少字段：" + ", ".join(missing)]

    errors: list[str] = []
    out["period_end"] = pd.to_datetime(out["period_end"], errors="coerce")
    for column in ROI_NUMERIC_COLUMNS:
        if column not in out.columns:
            continue
        original_nonempty = out[column].notna()
        converted = pd.to_numeric(out[column], errors="coerce")
        invalid_count = int((original_nonempty & converted.isna()).sum())
        if invalid_count:
            errors.append(f"字段 {column} 有 {invalid_count} 行无法转换为数值。")
        out[column] = converted

    text_columns = [
        "bank", "bank_id", "branch", "branch_id", "product", "product_id",
        "activity_id", "cost_center", "allocation_method", "allocation_basis",
        "cost_record_id",
    ]
    for column in text_columns:
        if column in out.columns:
            out[column] = out[column].astype("string").str.strip()

    if out["period_end"].isna().any():
        errors.append(f"有 {int(out['period_end'].isna().sum())} 行归属期无法解析。")
    for column in ["bank", "cost_record_id", "allocation_method", "allocation_basis"]:
        empty = out[column].isna() | out[column].astype("string").str.strip().eq("")
        if empty.any():
            errors.append(f"字段 {column} 有 {int(empty.sum())} 行为空。")

    for column in ROI_AMOUNT_COLUMNS:
        if out[column].isna().any():
            errors.append(f"字段 {column} 有 {int(out[column].isna().sum())} 行为空；无发生额请明确填 0。")
    if "staff_hours" in out.columns and out["staff_hours"].isna().any():
        errors.append(
            f"字段 staff_hours 有 {int(out['staff_hours'].isna().sum())} 行为空；"
            "未采集工时时可统一填 0，并在分摊依据中说明。"
        )
    if out[ROI_COST_COLUMNS].lt(0).any().any():
        errors.append("代销佣金、渠道、活动、销售和人力成本不能为负数。")
    if "staff_hours" in out.columns and out["staff_hours"].lt(0).any():
        errors.append("投入工时不能为负数。")
    duplicated_ids = out["cost_record_id"].duplicated(keep=False)
    if duplicated_ids.any():
        errors.append(
            f"费用记录 ID 有 {int(duplicated_ids.sum())} 行重复；"
            "请确保每笔原始费用或分摊后费用只有一个唯一记录 ID，避免重复计费。"
        )

    out["period"] = out["period_end"].dt.to_period("M").dt.to_timestamp()
    if "source_updated_at" in out.columns:
        out["source_updated_at"] = pd.to_datetime(out["source_updated_at"], errors="coerce")
    if errors:
        return out, errors
    return out, []
