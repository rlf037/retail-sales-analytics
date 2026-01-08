"""
Feature Engineering Module

Provides feature extraction and transformation utilities specifically
designed for retail sales data. Implements domain-specific feature
engineering patterns commonly used in retail analytics and predictive modeling.

The FeatureEngineer class transforms raw transactional data into
analysis-ready features including:
    - Temporal features (day of week, seasonality indicators)
    - Aggregated customer metrics (RFM scores, lifetime value)
    - Product features (price tiers, category encodings)
    - Derived calculations (growth rates, moving averages)

Typical usage:
    engineer = FeatureEngineer(sales_df)
    enriched_df = (engineer
        .add_temporal_features()
        .add_customer_features()
        .add_product_features()
        .add_rolling_metrics(window_days=30)
        .get_features())
"""

import pandas as pd
import numpy as np
from typing import Optional, List, Dict, Union, Tuple
from datetime import datetime, timedelta
from dataclasses import dataclass
import logging

logger = logging.getLogger(__name__)


@dataclass
class FeatureMetadata:
    """
    Metadata container for tracking generated features.

    Useful for feature documentation, model interpretability,
    and automated feature selection.
    """
    name: str
    dtype: str
    category: str  # temporal, customer, product, derived
    description: str
    source_columns: List[str]
    created_at: datetime = None

    def __post_init__(self):
        self.created_at = datetime.now()


class FeatureEngineer:
    """
    Feature engineering toolkit for retail sales data.

    Implements the builder pattern to allow chaining of feature
    creation operations. Tracks all generated features with metadata
    for documentation and reproducibility.

    Args:
        data: Input DataFrame with sales transactions
        date_column: Name of the transaction date column
        customer_column: Name of the customer ID column
        amount_column: Name of the sales amount column

    Attributes:
        data: The DataFrame being enriched with features
        feature_metadata: Dictionary mapping feature names to metadata
        created_features: List of features added during this session

    Example:
        >>> engineer = FeatureEngineer(sales_df)
        >>> df_features = (engineer
        ...     .add_temporal_features()
        ...     .add_customer_features()
        ...     .add_lag_features(['total_amount'], lags=[7, 14, 30])
        ...     .get_features())
        >>> print(f"Added {len(engineer.created_features)} new features")
    """

    # Standard US holidays for retail (simplified)
    US_HOLIDAYS = [
        '01-01',  # New Year
        '07-04',  # Independence Day
        '11-25',  # Approximate Thanksgiving
        '12-25',  # Christmas
        '12-26',  # Day after Christmas (high return volume)
    ]

    # Retail-specific day categorizations
    WEEKEND_DAYS = [5, 6]  # Saturday, Sunday
    PAYDAY_DAYS = [1, 15]  # Common paydays

    def __init__(
        self,
        data: pd.DataFrame,
        date_column: str = 'transaction_date',
        customer_column: str = 'customer_id',
        amount_column: str = 'total_amount',
    ):
        """Initialize the feature engineer with a DataFrame."""
        self.data = data.copy()
        self.date_column = date_column
        self.customer_column = customer_column
        self.amount_column = amount_column

        # Ensure date column is datetime
        if date_column in self.data.columns:
            self.data[date_column] = pd.to_datetime(self.data[date_column])

        # Track feature metadata
        self.feature_metadata: Dict[str, FeatureMetadata] = {}
        self.created_features: List[str] = []

        logger.info(
            f"FeatureEngineer initialized with {len(data):,} rows, "
            f"{len(data.columns)} existing columns"
        )

    def add_temporal_features(
        self,
        include_cyclical: bool = True,
        include_holidays: bool = True,
    ) -> 'FeatureEngineer':
        """
        Extract temporal features from the date column.

        Creates a comprehensive set of time-based features including:
        - Basic components (year, month, day, hour, etc.)
        - Derived indicators (weekend, month start/end)
        - Cyclical encodings (for ML models)
        - Holiday flags

        Cyclical encoding transforms periodic features (like day of week)
        into sine/cosine pairs to preserve their cyclical nature for
        machine learning models.

        Args:
            include_cyclical: Add sine/cosine encoded versions
            include_holidays: Add holiday indicator flags

        Returns:
            self for method chaining
        """
        date_col = self.data[self.date_column]

        # Basic datetime components
        basic_features = {
            'year': date_col.dt.year,
            'month': date_col.dt.month,
            'day': date_col.dt.day,
            'day_of_week': date_col.dt.dayofweek,
            'day_of_year': date_col.dt.dayofyear,
            'week_of_year': date_col.dt.isocalendar().week.astype(int),
            'quarter': date_col.dt.quarter,
            'hour': date_col.dt.hour,
        }

        for name, values in basic_features.items():
            self.data[name] = values
            self._register_feature(
                name, 'int64', 'temporal',
                f'Extracted {name} from {self.date_column}',
                [self.date_column]
            )

        # Derived boolean indicators
        self.data['is_weekend'] = date_col.dt.dayofweek.isin(self.WEEKEND_DAYS).astype(int)
        self.data['is_month_start'] = date_col.dt.is_month_start.astype(int)
        self.data['is_month_end'] = date_col.dt.is_month_end.astype(int)
        self.data['is_quarter_start'] = date_col.dt.is_quarter_start.astype(int)
        self.data['is_quarter_end'] = date_col.dt.is_quarter_end.astype(int)

        # Payday indicator (1st and 15th of month)
        self.data['is_payday_period'] = date_col.dt.day.isin(
            self.PAYDAY_DAYS + [d + 1 for d in self.PAYDAY_DAYS]
        ).astype(int)

        for feat in ['is_weekend', 'is_month_start', 'is_month_end',
                     'is_quarter_start', 'is_quarter_end', 'is_payday_period']:
            self._register_feature(feat, 'int64', 'temporal', f'Boolean indicator: {feat}', [self.date_column])

        # Cyclical encoding for periodic features
        # This helps ML models understand that day 6 (Sunday) is close to day 0 (Monday)
        if include_cyclical:
            # Day of week (period = 7)
            self.data['day_of_week_sin'] = np.sin(2 * np.pi * self.data['day_of_week'] / 7)
            self.data['day_of_week_cos'] = np.cos(2 * np.pi * self.data['day_of_week'] / 7)

            # Month (period = 12)
            self.data['month_sin'] = np.sin(2 * np.pi * self.data['month'] / 12)
            self.data['month_cos'] = np.cos(2 * np.pi * self.data['month'] / 12)

            # Hour (period = 24)
            self.data['hour_sin'] = np.sin(2 * np.pi * self.data['hour'] / 24)
            self.data['hour_cos'] = np.cos(2 * np.pi * self.data['hour'] / 24)

            for feat in ['day_of_week_sin', 'day_of_week_cos', 'month_sin',
                        'month_cos', 'hour_sin', 'hour_cos']:
                self._register_feature(
                    feat, 'float64', 'temporal',
                    f'Cyclical encoding: {feat}', [self.date_column]
                )

        # Holiday flags
        if include_holidays:
            self.data['month_day'] = date_col.dt.strftime('%m-%d')
            self.data['is_holiday'] = self.data['month_day'].isin(self.US_HOLIDAYS).astype(int)

            # Holiday proximity (days until/since nearest holiday)
            self.data['days_to_christmas'] = self._days_to_event(date_col, 12, 25)
            self.data['days_to_black_friday'] = self._days_to_black_friday(date_col)

            self.data = self.data.drop(columns=['month_day'])

            for feat in ['is_holiday', 'days_to_christmas', 'days_to_black_friday']:
                self._register_feature(feat, 'int64', 'temporal', f'Holiday feature: {feat}', [self.date_column])

        logger.info(f"Added {len(basic_features) + 6} temporal features")
        return self

    def _days_to_event(
        self,
        dates: pd.Series,
        target_month: int,
        target_day: int,
    ) -> pd.Series:
        """Calculate days until a specific annual event."""
        def calc_days(dt):
            current_year = dt.year
            event_this_year = datetime(current_year, target_month, target_day)

            if dt.replace(tzinfo=None) <= event_this_year:
                return (event_this_year - dt.replace(tzinfo=None)).days
            else:
                event_next_year = datetime(current_year + 1, target_month, target_day)
                return (event_next_year - dt.replace(tzinfo=None)).days

        return dates.apply(lambda x: calc_days(x.to_pydatetime()) if pd.notna(x) else np.nan)

    def _days_to_black_friday(self, dates: pd.Series) -> pd.Series:
        """Calculate days until Black Friday (4th Friday of November)."""
        def get_black_friday(year):
            # Find 4th Friday of November
            nov_first = datetime(year, 11, 1)
            # Days until first Friday
            days_to_friday = (4 - nov_first.weekday()) % 7
            first_friday = nov_first + timedelta(days=days_to_friday)
            # 4th Friday
            return first_friday + timedelta(weeks=3)

        def calc_days(dt):
            bf_this_year = get_black_friday(dt.year)
            if dt.replace(tzinfo=None) <= bf_this_year:
                return (bf_this_year - dt.replace(tzinfo=None)).days
            else:
                bf_next_year = get_black_friday(dt.year + 1)
                return (bf_next_year - dt.replace(tzinfo=None)).days

        return dates.apply(lambda x: calc_days(x.to_pydatetime()) if pd.notna(x) else np.nan)

    def add_customer_features(
        self,
        recency_reference_date: Optional[datetime] = None,
    ) -> 'FeatureEngineer':
        """
        Add customer-level aggregate features (RFM-style).

        Creates features capturing customer purchase behavior:
        - Recency: Days since last purchase
        - Frequency: Number of purchases
        - Monetary: Total and average spend

        These features are computed at the customer level and then
        merged back to the transaction level.

        Args:
            recency_reference_date: Date to calculate recency from;
                                   defaults to max date in data

        Returns:
            self for method chaining
        """
        if self.customer_column not in self.data.columns:
            logger.warning(f"Customer column '{self.customer_column}' not found, skipping customer features")
            return self

        # Reference date for recency calculation
        reference_date = recency_reference_date or self.data[self.date_column].max()

        # Calculate customer-level metrics
        customer_metrics = self.data.groupby(self.customer_column).agg({
            self.date_column: ['min', 'max', 'count'],
            self.amount_column: ['sum', 'mean', 'std'],
            'quantity': ['sum', 'mean'] if 'quantity' in self.data.columns else {},
        })

        # Flatten column names
        customer_metrics.columns = [
            'customer_first_purchase',
            'customer_last_purchase',
            'customer_transaction_count',
            'customer_total_spend',
            'customer_avg_order_value',
            'customer_spend_std',
        ]

        if 'quantity' in self.data.columns:
            qty_metrics = self.data.groupby(self.customer_column)['quantity'].agg(['sum', 'mean'])
            customer_metrics['customer_total_quantity'] = qty_metrics['sum']
            customer_metrics['customer_avg_quantity'] = qty_metrics['mean']

        customer_metrics = customer_metrics.reset_index()

        # Calculate derived metrics
        customer_metrics['customer_recency_days'] = (
            reference_date - customer_metrics['customer_last_purchase']
        ).dt.days

        customer_metrics['customer_tenure_days'] = (
            customer_metrics['customer_last_purchase'] - customer_metrics['customer_first_purchase']
        ).dt.days

        customer_metrics['customer_purchase_frequency'] = np.where(
            customer_metrics['customer_tenure_days'] > 0,
            customer_metrics['customer_transaction_count'] / (customer_metrics['customer_tenure_days'] / 30),
            customer_metrics['customer_transaction_count']
        )

        # Fill NaN in std (single purchase customers)
        customer_metrics['customer_spend_std'] = customer_metrics['customer_spend_std'].fillna(0)

        # Create RFM scores (quintiles)
        # Higher score = better (more recent, more frequent, higher monetary)
        customer_metrics['rfm_recency_score'] = pd.qcut(
            customer_metrics['customer_recency_days'].rank(method='first'),
            q=5, labels=[5, 4, 3, 2, 1]  # Inverted because lower recency is better
        ).astype(int)

        customer_metrics['rfm_frequency_score'] = pd.qcut(
            customer_metrics['customer_transaction_count'].rank(method='first'),
            q=5, labels=[1, 2, 3, 4, 5]
        ).astype(int)

        customer_metrics['rfm_monetary_score'] = pd.qcut(
            customer_metrics['customer_total_spend'].rank(method='first'),
            q=5, labels=[1, 2, 3, 4, 5]
        ).astype(int)

        # Combined RFM score
        customer_metrics['rfm_score'] = (
            customer_metrics['rfm_recency_score'] +
            customer_metrics['rfm_frequency_score'] +
            customer_metrics['rfm_monetary_score']
        )

        # Drop intermediate date columns before merge
        customer_metrics = customer_metrics.drop(
            columns=['customer_first_purchase', 'customer_last_purchase']
        )

        # Merge back to main dataframe
        original_cols = set(self.data.columns)
        self.data = self.data.merge(customer_metrics, on=self.customer_column, how='left')

        # Register new features
        new_cols = set(self.data.columns) - original_cols
        for col in new_cols:
            dtype = str(self.data[col].dtype)
            self._register_feature(
                col, dtype, 'customer',
                f'Customer-level aggregate: {col}',
                [self.customer_column, self.date_column, self.amount_column]
            )

        logger.info(f"Added {len(new_cols)} customer features")
        return self

    def add_product_features(
        self,
        category_column: str = 'product_category',
        price_column: str = 'unit_price',
    ) -> 'FeatureEngineer':
        """
        Add product-related features.

        Creates features including:
        - Price tier classification
        - Category performance metrics
        - Product popularity indicators

        Args:
            category_column: Column containing product categories
            price_column: Column containing unit prices

        Returns:
            self for method chaining
        """
        # Price tier classification
        if price_column in self.data.columns:
            price_data = self.data[price_column].dropna()

            # Create price tiers based on percentiles
            tier_labels = ['budget', 'economy', 'mid_range', 'premium', 'luxury']
            self.data['price_tier'] = pd.qcut(
                self.data[price_column].rank(method='first'),
                q=5,
                labels=tier_labels
            )

            # Price relative to category average
            if category_column in self.data.columns:
                category_avg = self.data.groupby(category_column)[price_column].transform('mean')
                self.data['price_vs_category_avg'] = self.data[price_column] / category_avg
                self.data['price_vs_category_avg'] = self.data['price_vs_category_avg'].fillna(1)

                self._register_feature(
                    'price_vs_category_avg', 'float64', 'product',
                    'Unit price relative to category average',
                    [price_column, category_column]
                )

            self._register_feature(
                'price_tier', 'category', 'product',
                'Price tier based on percentiles',
                [price_column]
            )

        # Category-level features
        if category_column in self.data.columns:
            # Category transaction share
            category_counts = self.data[category_column].value_counts(normalize=True)
            self.data['category_popularity'] = self.data[category_column].map(category_counts)

            # Category average basket size
            if 'quantity' in self.data.columns:
                cat_qty = self.data.groupby(category_column)['quantity'].transform('mean')
                self.data['category_avg_quantity'] = cat_qty

                self._register_feature(
                    'category_avg_quantity', 'float64', 'product',
                    'Average quantity per transaction in category',
                    [category_column, 'quantity']
                )

            self._register_feature(
                'category_popularity', 'float64', 'product',
                'Category transaction share',
                [category_column]
            )

        logger.info("Added product features")
        return self

    def add_rolling_metrics(
        self,
        columns: Optional[List[str]] = None,
        windows: List[int] = [7, 14, 30],
        aggregations: List[str] = ['mean', 'sum', 'std'],
    ) -> 'FeatureEngineer':
        """
        Add rolling window aggregate features.

        Computes rolling statistics over specified time windows.
        Useful for capturing recent trends and momentum.

        Note: Data must be sorted by date before applying rolling calculations.

        Args:
            columns: Columns to compute rolling stats for
            windows: List of window sizes (in rows, assumed daily)
            aggregations: Aggregation functions to apply

        Returns:
            self for method chaining
        """
        columns = columns or [self.amount_column]

        # Sort by date to ensure proper rolling calculation
        self.data = self.data.sort_values(self.date_column).reset_index(drop=True)

        for col in columns:
            if col not in self.data.columns:
                logger.warning(f"Column '{col}' not found, skipping")
                continue

            for window in windows:
                for agg in aggregations:
                    feature_name = f'{col}_rolling_{window}d_{agg}'

                    if agg == 'mean':
                        self.data[feature_name] = self.data[col].rolling(window, min_periods=1).mean()
                    elif agg == 'sum':
                        self.data[feature_name] = self.data[col].rolling(window, min_periods=1).sum()
                    elif agg == 'std':
                        self.data[feature_name] = self.data[col].rolling(window, min_periods=1).std().fillna(0)
                    elif agg == 'min':
                        self.data[feature_name] = self.data[col].rolling(window, min_periods=1).min()
                    elif agg == 'max':
                        self.data[feature_name] = self.data[col].rolling(window, min_periods=1).max()

                    self._register_feature(
                        feature_name, 'float64', 'derived',
                        f'Rolling {window}-day {agg} of {col}',
                        [col, self.date_column]
                    )

        logger.info(f"Added rolling metrics for {len(columns)} columns")
        return self

    def add_lag_features(
        self,
        columns: Optional[List[str]] = None,
        lags: List[int] = [1, 7, 14, 30],
    ) -> 'FeatureEngineer':
        """
        Add lagged value features.

        Creates features containing past values of specified columns.
        Essential for time series forecasting models.

        Args:
            columns: Columns to create lags for
            lags: List of lag periods (in rows)

        Returns:
            self for method chaining
        """
        columns = columns or [self.amount_column]

        # Sort by date first
        self.data = self.data.sort_values(self.date_column).reset_index(drop=True)

        for col in columns:
            if col not in self.data.columns:
                logger.warning(f"Column '{col}' not found, skipping")
                continue

            for lag in lags:
                feature_name = f'{col}_lag_{lag}'
                self.data[feature_name] = self.data[col].shift(lag)

                self._register_feature(
                    feature_name, str(self.data[col].dtype), 'derived',
                    f'{col} value from {lag} periods ago',
                    [col]
                )

        logger.info(f"Added lag features for {len(columns)} columns")
        return self

    def add_growth_rates(
        self,
        columns: Optional[List[str]] = None,
        periods: List[int] = [1, 7, 30],
    ) -> 'FeatureEngineer':
        """
        Add period-over-period growth rate features.

        Calculates percentage change from previous periods.
        Useful for momentum and trend analysis.

        Args:
            columns: Columns to calculate growth for
            periods: List of period lengths for comparison

        Returns:
            self for method chaining
        """
        columns = columns or [self.amount_column]

        self.data = self.data.sort_values(self.date_column).reset_index(drop=True)

        for col in columns:
            if col not in self.data.columns:
                continue

            for period in periods:
                feature_name = f'{col}_growth_{period}d'
                # Calculate percentage change
                self.data[feature_name] = self.data[col].pct_change(periods=period)
                # Handle infinite values (division by zero)
                self.data[feature_name] = self.data[feature_name].replace([np.inf, -np.inf], np.nan)

                self._register_feature(
                    feature_name, 'float64', 'derived',
                    f'{period}-period percentage change in {col}',
                    [col]
                )

        logger.info(f"Added growth rate features")
        return self

    def _register_feature(
        self,
        name: str,
        dtype: str,
        category: str,
        description: str,
        source_columns: List[str],
    ) -> None:
        """Register a new feature with metadata."""
        self.feature_metadata[name] = FeatureMetadata(
            name=name,
            dtype=dtype,
            category=category,
            description=description,
            source_columns=source_columns,
        )
        self.created_features.append(name)

    def get_features(self) -> pd.DataFrame:
        """
        Return the DataFrame with all engineered features.

        Returns:
            DataFrame containing original data plus all new features
        """
        logger.info(
            f"Feature engineering complete: {len(self.created_features)} new features created"
        )
        return self.data

    def get_feature_summary(self) -> pd.DataFrame:
        """
        Get a summary DataFrame of all created features.

        Returns:
            DataFrame with feature metadata
        """
        if not self.feature_metadata:
            return pd.DataFrame()

        records = []
        for name, meta in self.feature_metadata.items():
            records.append({
                'feature': meta.name,
                'dtype': meta.dtype,
                'category': meta.category,
                'description': meta.description,
                'source_columns': ', '.join(meta.source_columns),
            })

        return pd.DataFrame(records)

    def get_feature_names_by_category(self, category: str) -> List[str]:
        """Get list of feature names for a specific category."""
        return [
            meta.name for meta in self.feature_metadata.values()
            if meta.category == category
        ]


if __name__ == '__main__':
    # Demonstration of feature engineering
    logging.basicConfig(level=logging.INFO)

    # Create sample data
    np.random.seed(42)
    n_rows = 5000

    sample_df = pd.DataFrame({
        'transaction_id': range(n_rows),
        'transaction_date': pd.date_range('2023-01-01', periods=n_rows, freq='3H'),
        'customer_id': [f'C{np.random.randint(1, 201):04d}' for _ in range(n_rows)],
        'product_category': np.random.choice(['Electronics', 'Clothing', 'Home', 'Sports'], n_rows),
        'quantity': np.random.randint(1, 5, n_rows),
        'unit_price': np.random.uniform(20, 200, n_rows),
    })
    sample_df['total_amount'] = sample_df['quantity'] * sample_df['unit_price']

    print(f"Original data: {sample_df.shape}")

    # Apply feature engineering
    engineer = FeatureEngineer(sample_df)
    enriched_df = (engineer
        .add_temporal_features()
        .add_customer_features()
        .add_product_features()
        .add_rolling_metrics(windows=[7, 14])
        .add_lag_features(lags=[1, 7])
        .add_growth_rates(periods=[1, 7])
        .get_features())

    print(f"\nEnriched data: {enriched_df.shape}")
    print(f"\nNew features by category:")
    summary = engineer.get_feature_summary()
    print(summary.groupby('category').size())
