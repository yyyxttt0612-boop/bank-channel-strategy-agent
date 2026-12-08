"""Deterministic synthetic data for demonstrations. Never represents real clients."""
from __future__ import annotations
import numpy as np
import pandas as pd

def make_demo_data(months: int = 36, seed: int = 17) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    banks = {
        "示例银行A": {"regions": ["江苏", "浙江", "广东", "四川", "山东", "湖北"], "scale": 1.25},
        "示例银行B": {"regions": ["北京", "上海", "浙江", "福建", "河南", "湖南"], "scale": 0.95},
        "示例银行C": {"regions": ["广东", "江苏", "安徽", "江西", "辽宁", "陕西"], "scale": 0.72},
    }
    products = [
        ("示例中短债A", "固收", 1.20), ("示例纯债B", "固收", 1.00),
        ("示例偏债混合C", "偏债混合", 0.82), ("示例均衡权益D", "权益", 0.70),
        ("示例宽基指数E", "指数", 0.62), ("示例养老目标F", "养老", 0.42),
    ]
    dates = pd.date_range(end=pd.Timestamp.today().to_period("M").to_timestamp(), periods=months, freq="MS")
    rows = []
    for bank, cfg in banks.items():
        for province in cfg["regions"]:
            for branch_no in range(1, 4):
                branch = f"{province}{branch_no}分行"
                branch_factor = float(rng.lognormal(0, 0.32))
                for product, product_type, factor in products:
                    base = 55_000 * cfg["scale"] * branch_factor * factor
                    trend = rng.normal(0.003, 0.004)
                    for idx, date in enumerate(dates):
                        cycle = 1 + 0.12 * np.sin(idx / 4.8) + 0.05 * np.cos(idx / 2.7)
                        if product_type == "权益":
                            cycle += 0.22 * np.sin(idx / 5.2)
                        if product_type == "固收":
                            cycle += 0.08 * np.cos(idx / 6.4)
                        sales = max(0.0, base * cycle * (1 + trend) ** idx * rng.lognormal(0, 0.28))
                        redemption_rate = np.clip(rng.normal(0.58 if product_type in ("固收", "养老") else 0.78, 0.13), 0.15, 1.25)
                        redemption = sales * redemption_rate
                        net_flow = sales - redemption
                        aum = max(0.0, base * 9 * (1 + trend) ** idx * cycle + net_flow * 2.4)
                        rows.append({
                            "date": date,
                            "month": date,  # Required by downstream monthly analytics and app filters.
                            "bank": bank, "branch": branch, "province": province,
                            "product": product, "product_type": product_type,
                            "sales_amount": round(sales, 2), "redemption_amount": round(redemption, 2),
                            "net_flow": round(net_flow, 2), "end_aum": round(aum, 2),
                            "data_status": "SYNTHETIC_DEMO",
                        })
    return pd.DataFrame(rows)
