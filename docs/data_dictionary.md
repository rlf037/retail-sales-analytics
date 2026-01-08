# Data Dictionary

This document describes the schema and business meaning of all data fields used in the retail sales analytics project.

## Transaction Data (`sales_data.csv`)

The primary dataset containing individual transaction records from retail point-of-sale systems.

### Field Definitions

| Field Name | Data Type | Description | Example | Constraints |
|------------|-----------|-------------|---------|-------------|
| `transaction_id` | String | Unique identifier for each transaction | `TXN00001234` | Primary key, non-null |
| `transaction_date` | Datetime | Date and time when the transaction occurred | `2024-01-15 14:32:00` | Non-null |
| `customer_id` | String | Unique identifier for the customer | `CUST00512` | Nullable for anonymous transactions |
| `product_id` | String | Unique identifier for the product purchased | `PROD0042` | Non-null |
| `product_category` | String | High-level product category classification | `Electronics` | Non-null |
| `quantity` | Integer | Number of units purchased in the transaction | `3` | Non-null, > 0 |
| `unit_price` | Float | Price per unit in USD | `29.99` | Non-null, > 0 |
| `total_amount` | Float | Total transaction value (quantity × unit_price) | `89.97` | Non-null, derived |
| `store_id` | String | Identifier for the store location | `STORE001` | Non-null |
| `region` | String | Geographic region of the store | `North` | Non-null |
| `payment_method` | String | Method of payment used | `Credit Card` | Non-null |

### Business Rules

1. **Total Amount Calculation**: `total_amount` must equal `quantity × unit_price` within a 1% tolerance (to account for discounts/promotions)

2. **Valid Regions**: Currently supported regions are:
   - North
   - South
   - East
   - West
   - Central

3. **Payment Methods**: Accepted payment methods include:
   - Credit Card
   - Debit Card
   - Cash
   - Digital Wallet
   - Gift Card

4. **Product Categories**: Standard category taxonomy:
   - Electronics
   - Clothing
   - Home & Garden
   - Sports & Outdoors
   - Books & Media
   - Food & Beverage
   - Health & Beauty
   - Toys & Games

### Data Quality Notes

- **Missing Customer IDs**: Anonymous transactions (cash sales without loyalty card) will have null `customer_id`
- **Date Range**: Data available from January 2022 to present
- **Update Frequency**: Daily batch loads at 2:00 AM UTC
- **Historical Corrections**: Refunds are recorded as separate negative-quantity transactions

## Derived Features

The feature engineering module creates additional fields for analysis:

### Temporal Features

| Feature | Description | Source |
|---------|-------------|--------|
| `year` | Transaction year | `transaction_date` |
| `month` | Transaction month (1-12) | `transaction_date` |
| `day_of_week` | Day of week (0=Monday, 6=Sunday) | `transaction_date` |
| `is_weekend` | Binary indicator for weekend | `transaction_date` |
| `is_holiday` | Binary indicator for major holidays | `transaction_date` |
| `days_to_christmas` | Days until Christmas | `transaction_date` |

### Customer Features (RFM)

| Feature | Description | Source |
|---------|-------------|--------|
| `customer_recency_days` | Days since last purchase | `customer_id`, `transaction_date` |
| `customer_transaction_count` | Total number of purchases | `customer_id` |
| `customer_total_spend` | Lifetime spend | `customer_id`, `total_amount` |
| `customer_avg_order_value` | Average transaction value | Derived |
| `rfm_score` | Combined RFM score (3-15) | Derived |

### Rolling Metrics

| Feature | Description | Window |
|---------|-------------|--------|
| `total_amount_rolling_7d_mean` | 7-day rolling average sales | 7 days |
| `total_amount_rolling_30d_sum` | 30-day rolling total sales | 30 days |
| `quantity_lag_7` | Quantity from 7 periods ago | 7 periods |

## Data Lineage

```
[POS Systems] → [ETL Pipeline] → [Data Warehouse] → [Analytics Dataset]
                      ↓
              [Data Validation]
                      ↓
              [Quality Checks]
```

## Change Log

| Date | Change | Author |
|------|--------|--------|
| 2024-01-01 | Initial data dictionary | Analytics Team |
| 2024-03-15 | Added RFM features | Analytics Team |
| 2024-06-01 | Added rolling metrics | Analytics Team |
