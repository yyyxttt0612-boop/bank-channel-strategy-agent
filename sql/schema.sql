-- PostgreSQL reference schema. Adapt to enterprise data governance standards before production.
CREATE TABLE IF NOT EXISTS dim_bank (
    bank_id TEXT PRIMARY KEY,
    bank_name TEXT NOT NULL,
    bank_type TEXT,
    valid_from DATE NOT NULL,
    valid_to DATE,
    is_active BOOLEAN NOT NULL DEFAULT TRUE
);

CREATE TABLE IF NOT EXISTS dim_branch (
    branch_id TEXT PRIMARY KEY,
    bank_id TEXT NOT NULL REFERENCES dim_bank(bank_id),
    parent_branch_id TEXT,
    branch_name TEXT NOT NULL,
    branch_level TEXT NOT NULL,
    province TEXT,
    city TEXT,
    valid_from DATE NOT NULL,
    valid_to DATE,
    is_active BOOLEAN NOT NULL DEFAULT TRUE
);

CREATE TABLE IF NOT EXISTS dim_product (
    product_id TEXT PRIMARY KEY,
    product_name TEXT NOT NULL,
    product_type TEXT NOT NULL,
    risk_level TEXT,
    investment_style TEXT,
    lifecycle_status TEXT,
    valid_from DATE NOT NULL,
    valid_to DATE
);

CREATE TABLE IF NOT EXISTS fact_channel_sales_monthly (
    month DATE NOT NULL,
    bank_id TEXT NOT NULL REFERENCES dim_bank(bank_id),
    branch_id TEXT NOT NULL REFERENCES dim_branch(branch_id),
    product_id TEXT NOT NULL REFERENCES dim_product(product_id),
    sales_amount NUMERIC(20,2) NOT NULL DEFAULT 0,
    redemption_amount NUMERIC(20,2) NOT NULL DEFAULT 0,
    net_flow NUMERIC(20,2) NOT NULL DEFAULT 0,
    end_aum NUMERIC(20,2),
    available_branch_count INTEGER,
    active_branch_count INTEGER,
    product_available_days INTEGER,
    data_source TEXT NOT NULL,
    loaded_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    PRIMARY KEY (month, branch_id, product_id, data_source),
    CHECK (sales_amount >= 0),
    CHECK (redemption_amount >= 0),
    CHECK (end_aum IS NULL OR end_aum >= 0)
);

CREATE TABLE IF NOT EXISTS governance_data_quality_log (
    run_id BIGSERIAL PRIMARY KEY,
    dataset_name TEXT NOT NULL,
    rule_name TEXT NOT NULL,
    severity TEXT NOT NULL,
    affected_rows BIGINT NOT NULL DEFAULT 0,
    detail TEXT,
    checked_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE INDEX IF NOT EXISTS idx_sales_month_bank ON fact_channel_sales_monthly(month, bank_id);
CREATE INDEX IF NOT EXISTS idx_sales_month_branch ON fact_channel_sales_monthly(month, branch_id);
CREATE INDEX IF NOT EXISTS idx_sales_month_product ON fact_channel_sales_monthly(month, product_id);

-- Production extension points:
-- 1) bridge tables for organization/product historical mappings and bank-specific product access.
-- 2) row-level access policy tables for authorized user-to-bank/branch scopes.
-- 3) separate AUM valuation bridge to explain net flow, market movement, dividend and adjustments.
-- 4) immutable audit events for query, export, model output and human approval.
