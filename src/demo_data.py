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
    segments = ["高净值客户", "稳健配置客户", "成长型客户"]
    # Demo monthly summaries stop at the last completed month.
    last_completed_month = pd.Timestamp.today().to_period("M").to_timestamp() - pd.DateOffset(months=1)
    dates = pd.date_range(end=last_completed_month, periods=months, freq="MS")
    rows = []
    ending_aum_by_product: dict[tuple[str, str, str, str], float] = {}

    for bank, cfg in banks.items():
        for province in cfg["regions"]:
            for branch_no in range(1, 4):
                branch = f"{province}{branch_no}分行"
                branch_factor = float(rng.lognormal(0, 0.32))
                branch_customer_base = max(120, int(750 * cfg["scale"] * branch_factor))
                for idx, date in enumerate(dates):
                    # Segment-level customer counts are aggregate demonstration figures.
                    segment_customer_shares = np.array([0.18, 0.52, 0.30])
                    customer_counts = rng.multinomial(branch_customer_base, segment_customer_shares)
                    for product, product_type, factor in products:
                        base = 55_000 * cfg["scale"] * branch_factor * factor
                        trend = rng.normal(0.003, 0.004)
                        cycle = 1 + 0.12 * np.sin(idx / 4.8) + 0.05 * np.cos(idx / 2.7)
                        if product_type == "权益":
                            cycle += 0.22 * np.sin(idx / 5.2)
                        if product_type == "固收":
                            cycle += 0.08 * np.cos(idx / 6.4)
                        sales = max(
                            0.0,
                            base * cycle * (1 + trend) ** idx * rng.lognormal(0, 0.28)
                        )
                        redemption_rate = np.clip(
                            rng.normal(0.58 if product_type in ("固收", "养老") else 0.78, 0.13),
                            0.15, 1.25
                        )
                        redemption = sales * redemption_rate
                        net_flow = sales - redemption
                        product_key = (bank, province, branch, product)
                        begin_aum_total = ending_aum_by_product.get(product_key, base * 9)
                        monthly_return = float(np.clip(rng.normal(0.003, 0.012), -0.05, 0.05))
                        investment_pnl_total = begin_aum_total * monthly_return
                        other_adjustments_total = max(
                            0.0, -(begin_aum_total + net_flow + investment_pnl_total)
                        )
                        end_aum_total = (
                            begin_aum_total + net_flow + investment_pnl_total
                            + other_adjustments_total
                        )
                        ending_aum_by_product[product_key] = end_aum_total

                        if product_type in ("权益", "指数"):
                            sales_mix = np.array([0.28, 0.27, 0.45])
                        elif product_type in ("固收", "养老"):
                            sales_mix = np.array([0.22, 0.58, 0.20])
                        else:
                            sales_mix = np.array([0.22, 0.48, 0.30])
                        sales_mix = sales_mix / sales_mix.sum()

                        for segment_index, segment in enumerate(segments):
                            share = float(sales_mix[segment_index])
                            customer_count = int(customer_counts[segment_index])
                            active_count = int(round(customer_count * (0.62 + 0.05 * segment_index)))
                            new_count = int(round(customer_count * 0.035))
                            begin_aum_part = round(begin_aum_total * share, 2)
                            net_flow_part = round(net_flow * share, 2)
                            investment_pnl_part = round(investment_pnl_total * share, 2)
                            other_adjustments_part = round(other_adjustments_total * share, 2)
                            end_aum_part = round(
                                begin_aum_part + net_flow_part
                                + investment_pnl_part + other_adjustments_part, 2
                            )
                            rows.append({
                                "date": date,
                                "month": date,
                                "bank": bank, "branch": branch, "province": province,
                                "product": product, "product_type": product_type,
                                "customer_segment": segment,
                                "customer_age_band": ["50岁以上", "35-49岁", "18-34岁"][segment_index],
                                "customer_asset_band": ["较高资产", "中等资产", "基础资产"][segment_index],
                                "risk_tolerance": ["稳健型", "稳健型", "成长型"][segment_index],
                                "customer_source": ["存量转介", "代发薪/存量", "线上渠道"][segment_index],
                                "customer_count": customer_count,
                                "new_customer_count": new_count,
                                "active_customer_count": active_count,
                                "customer_asset_aum": end_aum_part,
                                "sales_amount": round(sales * share, 2),
                                "redemption_amount": round(redemption * share, 2),
                                "net_flow": net_flow_part,
                                "begin_aum": begin_aum_part,
                                "investment_pnl": investment_pnl_part,
                                "other_aum_adjustments": other_adjustments_part,
                                "end_aum": end_aum_part,
                                "data_status": "SYNTHETIC_DEMO",
                            })
    frame = pd.DataFrame(rows)
    if not frame.empty:
        segment_keys = ["month", "bank", "province", "branch", "customer_segment"]
        frame["customer_asset_aum"] = frame.groupby(
            segment_keys, dropna=False
        )["end_aum"].transform("sum")
    return frame
