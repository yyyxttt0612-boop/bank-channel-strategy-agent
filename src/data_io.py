"""Canonical data import, field mapping and quality checks."""
from __future__ import annotations
import pandas as pd

REQUIRED_COLUMNS = [
    "date", "bank", "branch", "province", "product", "product_type",
    "sales_amount", "redemption_amount", "net_flow", "end_aum",
]
NUMERIC_COLUMNS = ["sales_amount", "redemption_amount", "net_flow", "end_aum"]
ALIASES = {
    "日期": "date", "月份": "date", "交易日期": "date",
    "银行": "bank", "银行名称": "bank", "总行": "bank",
    "分行": "branch", "分支行": "branch", "省份": "province", "地区": "province",
    "产品": "product", "基金名称": "product", "产品名称": "product",
    "产品类型": "product_type", "基金类型": "product_type",
    "销售额": "sales_amount", "认申购金额": "sales_amount",
    "赎回金额": "redemption_amount", "净流入": "net_flow", "净申购": "net_flow",
    "期末保有": "end_aum", "期末规模": "end_aum",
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
    for col in ["bank", "branch", "province", "product", "product_type"]:
        out[col] = out[col].astype("string").str.strip()
    if out["date"].isna().any():
        errors.append(f"有 {int(out['date'].isna().sum())} 行日期无法解析。")
    if out[NUMERIC_COLUMNS].isna().any().any():
        errors.append("部分数值字段为空或无法转换；请检查源文件。")
    if (out[["sales_amount", "redemption_amount", "end_aum"]] < 0).any().any():
        errors.append("销售额、赎回额、期末保有不应为负数，请检查源数据。")
    out = out.dropna(subset=["date", *NUMERIC_COLUMNS, "bank", "branch", "province", "product", "product_type"])
    out["month"] = out["date"].dt.to_period("M").dt.to_timestamp()
    if "data_status" not in out.columns:
        out["data_status"] = "USER_UPLOADED_UNVERIFIED"
    return out, errors
