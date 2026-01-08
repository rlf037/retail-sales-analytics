# Analysis Methodology

This document outlines the statistical methods, algorithms, and best practices used in this retail sales analytics project.

## Data Preprocessing Pipeline

### 1. Data Validation

Before any analysis, incoming data passes through validation checks:

```python
# Validation checks performed
- Schema validation (column names and types)
- Business rule validation (e.g., total_amount = quantity * unit_price)
- Range checks for numeric fields
- Foreign key integrity (valid store_id, product_id)
```

### 2. Missing Value Treatment

We employ a "smart" imputation strategy based on column characteristics:

| Column Type | Strategy | Rationale |
|-------------|----------|-----------|
| Numeric (continuous) | Median imputation | Robust to outliers |
| Categorical | Mode imputation | Most frequent value |
| ID fields | "UNKNOWN" placeholder | Preserves record |
| Derived fields | Re-calculate | Ensures consistency |

**Decision Tree for Missing Values:**
1. If missing rate > 50%: Drop the column
2. If missing rate > 10%: Log warning, apply strategy
3. If missing rate ≤ 10%: Apply strategy silently

### 3. Outlier Detection

We use multiple methods depending on the analysis context:

#### Interquartile Range (IQR) Method
```
Lower bound = Q1 - 1.5 × IQR
Upper bound = Q3 + 1.5 × IQR
```
**Use case**: General-purpose outlier detection

#### Z-Score Method
```
Outlier if |z-score| > 3
```
**Use case**: Normally distributed data

#### Modified Z-Score (MAD-based)
```
Modified Z = 0.6745 × (x - median) / MAD
```
**Use case**: Robust detection for skewed distributions

### 4. Feature Engineering

#### Temporal Features
- **Cyclical Encoding**: Day of week and month are encoded using sine/cosine transformations to preserve cyclical relationships:
  ```python
  day_sin = sin(2π × day_of_week / 7)
  day_cos = cos(2π × day_of_week / 7)
  ```

#### Customer Segmentation (RFM)
- **Recency**: Days since last purchase (lower is better)
- **Frequency**: Number of purchases (higher is better)
- **Monetary**: Total spend (higher is better)
- Each metric is binned into quintiles (1-5), creating combined scores from 3-15

## Statistical Analysis Methods

### Hypothesis Testing

#### Group Comparisons
| Scenario | Test | Assumptions |
|----------|------|-------------|
| 2 groups, normal data | Independent t-test | Normality, equal variance |
| 2 groups, non-normal | Mann-Whitney U | None |
| >2 groups, normal | One-way ANOVA | Normality, homoscedasticity |
| >2 groups, non-normal | Kruskal-Wallis | None |
| Categorical vs Categorical | Chi-square | Expected freq > 5 |

#### Normality Assessment
1. **Shapiro-Wilk Test**: For samples < 5000
2. **D'Agostino-Pearson**: For larger samples
3. **Visual QQ plots**: Always recommended

### Effect Size Metrics

We report effect sizes alongside p-values for practical significance:

| Test | Effect Size | Interpretation |
|------|-------------|----------------|
| t-test | Cohen's d | 0.2=small, 0.5=medium, 0.8=large |
| ANOVA | Eta-squared (η²) | 0.01=small, 0.06=medium, 0.14=large |
| Chi-square | Cramér's V | 0.1=small, 0.3=medium, 0.5=large |
| Correlation | r value | 0.1=small, 0.3=medium, 0.5=large |

### A/B Test Analysis

For A/B testing (e.g., promotion effectiveness), we follow this protocol:

1. **Power Analysis** (pre-test):
   - Minimum detectable effect: 5%
   - Power: 80%
   - Significance level: α = 0.05

2. **Test Execution**:
   - Random assignment validation
   - Novelty effect monitoring
   - Sample ratio mismatch detection

3. **Results Analysis**:
   - Point estimate with 95% CI
   - P-value for significance
   - Effect size for practical significance
   - Segmented analysis (by region, category, etc.)

## Time Series Analysis

### Seasonal Decomposition

We use STL (Seasonal and Trend decomposition using Loess) for:
- **Trend Component**: Long-term direction
- **Seasonal Component**: Recurring patterns (weekly, monthly)
- **Residual Component**: Random noise

### Aggregation Levels

| Level | Use Case |
|-------|----------|
| Hourly | Intraday patterns, staffing |
| Daily | Short-term trends, promotions |
| Weekly | Seasonal patterns, planning |
| Monthly | Reporting, budgeting |
| Quarterly | Strategic review |

## Visualization Standards

### Chart Selection Guide

| Data Type | Question | Recommended Chart |
|-----------|----------|-------------------|
| Time series | Trend over time | Line chart |
| Categorical | Compare categories | Bar chart |
| Distribution | Shape of data | Histogram/Box plot |
| Correlation | Relationship | Scatter plot |
| Composition | Parts of whole | Pie/Stacked bar |
| Multi-dimensional | Patterns | Heatmap |

### Formatting Standards

- **Colors**: Consistent palette across all visualizations
- **Labels**: Clear axis labels with units
- **Titles**: Descriptive but concise
- **Legend**: Only when multiple series
- **Grid**: Light grid for readability
- **Font**: Sans-serif, minimum 10pt

## Best Practices

### Reproducibility
- Set random seeds for all stochastic processes
- Version control for analysis code
- Document all parameter choices
- Store intermediate results

### Avoiding Common Pitfalls
1. **Simpson's Paradox**: Always check for confounding variables
2. **Multiple Comparisons**: Apply Bonferroni correction when testing many hypotheses
3. **Data Leakage**: Ensure temporal splits for forecasting validation
4. **Selection Bias**: Verify sample representativeness

## References

1. Tukey, J.W. (1977). Exploratory Data Analysis
2. Cohen, J. (1988). Statistical Power Analysis for the Behavioral Sciences
3. Cleveland, R.B., et al. (1990). STL: A Seasonal-Trend Decomposition
4. Few, S. (2012). Show Me the Numbers: Designing Tables and Graphs
