-- Phase 1/2 PostgreSQL schema extension for bank-partner metrics, ROI, shelf,
-- annual targets and persistent team actions. Review with enterprise data governance
-- and finance teams before deployment.

CREATE TABLE IF NOT EXISTS fact_bank_partner_metrics_monthly (
    metric_id BIGSERIAL PRIMARY KEY,
    period_end DATE NOT NULL,
    bank_id TEXT NOT NULL,
    branch_id TEXT,
    product_id TEXT,
    customer_segment TEXT,
    bank_commission_income NUMERIC(20,2),
    bank_channel_fund_aum NUMERIC(20,2),
    bank_customer_total BIGINT,
    bank_customer_covered BIGINT,
    bank_deposit_increment NUMERIC(20,2),
    source_system TEXT NOT NULL,
    source_updated_at TIMESTAMPTZ,
    definition_version TEXT,
    allocation_method TEXT,
    loaded_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    CHECK (bank_customer_total IS NULL OR bank_customer_total >= 0),
    CHECK (bank_customer_covered IS NULL OR bank_customer_covered >= 0),
    CHECK (
        bank_customer_total IS NULL OR bank_customer_covered IS NULL
        OR bank_customer_covered <= bank_customer_total
    )
);

CREATE INDEX IF NOT EXISTS idx_partner_metrics_period_bank
    ON fact_bank_partner_metrics_monthly(period_end, bank_id);

CREATE TABLE IF NOT EXISTS fact_channel_resource_monthly (
    resource_record_id TEXT PRIMARY KEY,
    period_end DATE NOT NULL,
    bank_id TEXT,
    branch_id TEXT,
    product_id TEXT,
    activity_id TEXT,
    cost_center TEXT,
    fund_channel_management_fee_income NUMERIC(20,2),
    distribution_commission_cost NUMERIC(20,2),
    channel_cost NUMERIC(20,2),
    activity_cost NUMERIC(20,2),
    sales_cost NUMERIC(20,2),
    staff_cost NUMERIC(20,2),
    staff_hours NUMERIC(18,2),
    allocation_method TEXT NOT NULL,
    allocation_basis TEXT,
    source_updated_at TIMESTAMPTZ,
    loaded_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE INDEX IF NOT EXISTS idx_channel_resource_period_bank
    ON fact_channel_resource_monthly(period_end, bank_id);

CREATE TABLE IF NOT EXISTS bank_product_access (
    access_id BIGSERIAL PRIMARY KEY,
    bank_id TEXT NOT NULL,
    product_id TEXT NOT NULL,
    admission_status TEXT NOT NULL,
    shelf_status TEXT NOT NULL,
    effective_start_date DATE NOT NULL,
    effective_end_date DATE,
    total_quota NUMERIC(20,2),
    used_quota NUMERIC(20,2),
    remaining_quota NUMERIC(20,2),
    distribution_fee_rate NUMERIC(12,8),
    risk_level TEXT,
    eligible_customer_segment TEXT,
    eligible_branch_count INTEGER,
    available_branch_count INTEGER,
    source_system TEXT NOT NULL,
    source_updated_at TIMESTAMPTZ,
    loaded_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    CHECK (total_quota IS NULL OR total_quota >= 0),
    CHECK (used_quota IS NULL OR used_quota >= 0),
    CHECK (remaining_quota IS NULL OR remaining_quota >= 0)
);

CREATE INDEX IF NOT EXISTS idx_bank_product_access_asof
    ON bank_product_access(bank_id, product_id, effective_start_date, effective_end_date);

CREATE TABLE IF NOT EXISTS fact_annual_channel_target (
    target_id BIGSERIAL PRIMARY KEY,
    target_year INTEGER NOT NULL,
    target_quarter SMALLINT,
    bank_id TEXT,
    province TEXT,
    branch_id TEXT,
    product_id TEXT,
    product_type TEXT,
    sales_target NUMERIC(20,2),
    net_flow_target NUMERIC(20,2),
    end_aum_target NUMERIC(20,2),
    bank_commission_income_target NUMERIC(20,2),
    bank_channel_fund_aum_target NUMERIC(20,2),
    budget_amount NUMERIC(20,2),
    active_branch_target INTEGER,
    customer_coverage_target BIGINT,
    target_version TEXT NOT NULL,
    approval_status TEXT NOT NULL,
    approved_by TEXT,
    approved_at TIMESTAMPTZ,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    CHECK (target_quarter IS NULL OR target_quarter BETWEEN 1 AND 4)
);

CREATE TABLE IF NOT EXISTS team_action_tracker (
    action_id UUID PRIMARY KEY,
    title TEXT NOT NULL,
    workstream TEXT NOT NULL,
    entity_type TEXT,
    entity_id TEXT,
    evidence_snapshot JSONB NOT NULL DEFAULT '{}'::jsonb,
    action_description TEXT NOT NULL,
    owner_user_id TEXT,
    due_date DATE,
    status TEXT NOT NULL DEFAULT '待确认',
    monitoring_metrics JSONB NOT NULL DEFAULT '[]'::jsonb,
    review_note TEXT,
    created_by TEXT NOT NULL,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    updated_by TEXT,
    updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    version INTEGER NOT NULL DEFAULT 1
);

CREATE INDEX IF NOT EXISTS idx_team_action_owner_status_due
    ON team_action_tracker(owner_user_id, status, due_date);

CREATE TABLE IF NOT EXISTS team_action_audit (
    audit_id BIGSERIAL PRIMARY KEY,
    action_id UUID NOT NULL REFERENCES team_action_tracker(action_id),
    changed_by TEXT NOT NULL,
    changed_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    change_type TEXT NOT NULL,
    before_state JSONB,
    after_state JSONB
);

-- ROI definitions must be approved by Finance:
-- total_channel_cost = distribution_commission_cost + channel_cost
--                      + activity_cost + sales_cost + staff_cost
-- channel_net_contribution = fund_channel_management_fee_income
--                            - total_channel_cost
-- channel_roi = channel_net_contribution / total_channel_cost
-- Do not calculate ROI when any required cost or attributed-income component
-- is missing, has duplicated allocation grain, or lacks an approved allocation_method.
--
-- bank_deposit_increment is a partner-reported association metric. Do not describe
-- it as caused by fund sales without a bank-approved causal attribution design.
