-- TelekomMK billing system (simulated). The future services/mcp-billing server owns this schema.
-- `make seed` drops the schema and runs this file in one transaction, so it holds only CREATE
-- statements. All data is synthetic.
--
-- Money is integer whole MKD (denars), VAT included. Ids are assigned by the generator.

CREATE SCHEMA billing;

CREATE TABLE billing.plans (
    id               integer PRIMARY KEY,
    name             text    NOT NULL UNIQUE,
    monthly_price    integer NOT NULL CHECK (monthly_price > 0),
    data_gb          integer NOT NULL CHECK (data_gb >= 0),
    minutes          integer NOT NULL CHECK (minutes >= 0),
    roaming_included boolean NOT NULL,
    tenant_id        text
);
COMMENT ON COLUMN billing.plans.monthly_price IS 'Whole MKD, VAT included';
COMMENT ON COLUMN billing.plans.tenant_id IS
    'NULL: public catalog plan. Set: custom plan that only this B2B tenant may see and use';

CREATE TABLE billing.customers (
    id                 integer PRIMARY KEY,
    full_name          text    NOT NULL,
    email              text    NOT NULL UNIQUE,
    phone              text    NOT NULL UNIQUE,
    city               text    NOT NULL,
    segment            text    NOT NULL CHECK (segment IN ('B2C', 'B2B')),
    tenant_id          text    NOT NULL,
    preferred_language text    NOT NULL CHECK (preferred_language IN ('mk', 'sq', 'en'))
);
COMMENT ON COLUMN billing.customers.phone IS 'E.164, from the fictional block +389 70 000 xxx';
COMMENT ON COLUMN billing.customers.tenant_id IS
    '''b2c'' for every consumer; ''b2b-<company>'' shared by all lines of one business customer';

CREATE TABLE billing.subscriptions (
    id          integer PRIMARY KEY,
    customer_id integer NOT NULL REFERENCES billing.customers (id),
    plan_id     integer NOT NULL REFERENCES billing.plans (id),
    start_date  date    NOT NULL,
    end_date    date    CHECK (end_date > start_date)
);
COMMENT ON COLUMN billing.subscriptions.end_date IS 'NULL: the subscription is active';
CREATE UNIQUE INDEX subscriptions_one_active_per_customer
    ON billing.subscriptions (customer_id) WHERE end_date IS NULL;

CREATE TABLE billing.invoices (
    id          integer PRIMARY KEY,
    customer_id integer NOT NULL REFERENCES billing.customers (id),
    period      date    NOT NULL CHECK (extract(DAY FROM period) = 1),
    due_date    date    NOT NULL,
    total       integer NOT NULL CHECK (total >= 0),
    status      text    NOT NULL CHECK (status IN ('paid', 'unpaid', 'overdue')),
    line_items  jsonb   NOT NULL CHECK (jsonb_typeof(line_items) = 'array'),
    UNIQUE (customer_id, period)
);
COMMENT ON COLUMN billing.invoices.period IS 'First day of the billed month';
COMMENT ON COLUMN billing.invoices.total IS 'Whole MKD; equals the sum of line_items[*].amount';
COMMENT ON COLUMN billing.invoices.status IS
    'unpaid: issued and not yet due. overdue: still unpaid after due_date';
COMMENT ON COLUMN billing.invoices.line_items IS
    'Array of {"code": "plan_fee" | "roaming", "description": text, "amount": whole MKD}';

CREATE TABLE billing.usage (
    customer_id     integer       NOT NULL REFERENCES billing.customers (id),
    month           date          NOT NULL CHECK (extract(DAY FROM month) = 1),
    data_gb         numeric(6, 2) NOT NULL CHECK (data_gb >= 0),
    minutes         integer       NOT NULL CHECK (minutes >= 0),
    roaming_charges integer       NOT NULL CHECK (roaming_charges >= 0),
    PRIMARY KEY (customer_id, month)
);
COMMENT ON COLUMN billing.usage.roaming_charges IS 'Whole MKD, billed on the invoice of the same month';
