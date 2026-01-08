"""
Data Cleaner Module

Provides comprehensive data cleaning and preprocessing functionality for
retail sales datasets. Implements various strategies for handling missing
values, outliers, duplicates, and data quality issues.

The DataCleaner class follows a pipeline pattern where multiple cleaning
operations can be chained together for a complete preprocessing workflow.

Typical usage:
    cleaner = DataCleaner(df)
    cleaned_df = (cleaner
        .handle_missing_values(strategy='smart')
        .remove_duplicates()
        .handle_outliers(method='iqr')
        .get_cleaned_data())
"""

import pandas as pd
import numpy as np
from typing import Optional, Dict, List, Union, Tuple, Literal
from dataclasses import dataclass, field
from datetime import datetime
import logging
import warnings

logger = logging.getLogger(__name__)


@dataclass
class CleaningReport:
    """
    Tracks all transformations applied during cleaning.

    Maintains an audit trail of what was changed, enabling:
    - Reproducibility of cleaning steps
    - Impact analysis of each transformation
    - Documentation for data governance
    """
    original_rows: int = 0
    final_rows: int = 0
    rows_removed: int = 0
    columns_removed: List[str] = field(default_factory=list)
    missing_values_imputed: Dict[str, int] = field(default_factory=dict)
    outliers_handled: Dict[str, int] = field(default_factory=dict)
    duplicates_removed: int = 0
    transformations: List[Dict] = field(default_factory=list)

    def add_transformation(self, name: str, details: Dict) -> None:
        """Record a transformation step."""
        self.transformations.append({
            'name': name,
            'timestamp': datetime.now().isoformat(),
            **details
        })


class DataCleaner:
    """
    Comprehensive data cleaning utility for retail analytics.

    Implements the builder pattern to allow chaining of cleaning operations.
    All transformations are logged to enable reproducibility and auditing.

    Args:
        data: Input DataFrame to clean
        inplace: If True, modify the original DataFrame; if False, work on a copy

    Attributes:
        data: The DataFrame being cleaned
        report: CleaningReport tracking all transformations

    Example:
        >>> cleaner = DataCleaner(sales_df)
        >>> clean_df = (cleaner
        ...     .remove_duplicates(subset=['transaction_id'])
        ...     .handle_missing_values(strategy='smart')
        ...     .handle_outliers(columns=['total_amount'], method='iqr')
        ...     .standardize_text_columns(['product_category', 'region'])
        ...     .get_cleaned_data())
        >>> print(cleaner.report)
    """

    # Define column-specific imputation strategies
    # These are sensible defaults for retail data
    DEFAULT_IMPUTATION_STRATEGIES = {
        'quantity': 'median',
        'unit_price': 'median',
        'total_amount': 'derived',  # Calculate from quantity * unit_price
        'product_category': 'mode',
        'region': 'mode',
        'payment_method': 'mode',
        'customer_id': 'unknown',
    }

    def __init__(self, data: pd.DataFrame, inplace: bool = False):
        """Initialize the cleaner with a DataFrame."""
        self.data = data if inplace else data.copy()
        self.report = CleaningReport(original_rows=len(data))
        self._original_columns = list(data.columns)

        logger.info(f"DataCleaner initialized with {len(data):,} rows")

    def remove_duplicates(
        self,
        subset: Optional[List[str]] = None,
        keep: Literal['first', 'last', False] = 'first',
    ) -> 'DataCleaner':
        """
        Remove duplicate rows from the dataset.

        In retail data, duplicates can occur due to:
        - System errors causing double-submission
        - ETL pipeline issues
        - Data integration from multiple sources

        Args:
            subset: Columns to consider for identifying duplicates.
                    If None, uses all columns.
            keep: Which duplicate to keep ('first', 'last', or False for none)

        Returns:
            self for method chaining
        """
        initial_count = len(self.data)

        # Identify duplicates before removal for reporting
        duplicate_mask = self.data.duplicated(subset=subset, keep=keep)
        duplicate_count = duplicate_mask.sum()

        if duplicate_count > 0:
            self.data = self.data[~duplicate_mask].reset_index(drop=True)

            self.report.duplicates_removed += duplicate_count
            self.report.add_transformation(
                'remove_duplicates',
                {
                    'rows_removed': duplicate_count,
                    'subset': subset,
                    'keep': keep,
                }
            )

            logger.info(f"Removed {duplicate_count:,} duplicate rows")
        else:
            logger.info("No duplicate rows found")

        return self

    def handle_missing_values(
        self,
        strategy: Literal['drop', 'fill', 'smart'] = 'smart',
        fill_value: Optional[Union[str, int, float]] = None,
        columns: Optional[List[str]] = None,
        threshold: float = 0.5,
    ) -> 'DataCleaner':
        """
        Handle missing values using the specified strategy.

        Strategy options:
            'drop': Remove rows with any missing values
            'fill': Fill with a specified value
            'smart': Apply column-specific imputation strategies

        The 'smart' strategy is recommended for retail data as it:
        - Uses median for numeric columns (robust to outliers)
        - Uses mode for categorical columns
        - Handles derived columns (e.g., total_amount = quantity * unit_price)

        Args:
            strategy: Imputation strategy to use
            fill_value: Value for 'fill' strategy (ignored for others)
            columns: Specific columns to handle; None means all
            threshold: For 'smart' strategy, drop columns with more missing
                      than this fraction

        Returns:
            self for method chaining
        """
        target_columns = columns or self.data.columns.tolist()
        imputation_counts = {}

        if strategy == 'drop':
            # Simply drop rows with missing values in target columns
            initial_count = len(self.data)
            self.data = self.data.dropna(subset=target_columns)
            rows_dropped = initial_count - len(self.data)

            self.report.add_transformation(
                'handle_missing',
                {'strategy': 'drop', 'rows_dropped': rows_dropped}
            )
            logger.info(f"Dropped {rows_dropped:,} rows with missing values")

        elif strategy == 'fill':
            # Fill all missing with specified value
            if fill_value is None:
                raise ValueError("fill_value required for 'fill' strategy")

            for col in target_columns:
                missing_count = self.data[col].isna().sum()
                if missing_count > 0:
                    self.data[col] = self.data[col].fillna(fill_value)
                    imputation_counts[col] = missing_count

            self.report.missing_values_imputed.update(imputation_counts)
            self.report.add_transformation(
                'handle_missing',
                {'strategy': 'fill', 'fill_value': fill_value, 'counts': imputation_counts}
            )

        elif strategy == 'smart':
            # Apply intelligent, column-specific imputation
            imputation_counts = self._smart_imputation(target_columns, threshold)

            self.report.missing_values_imputed.update(imputation_counts)
            self.report.add_transformation(
                'handle_missing',
                {'strategy': 'smart', 'counts': imputation_counts}
            )

        return self

    def _smart_imputation(
        self,
        columns: List[str],
        threshold: float,
    ) -> Dict[str, int]:
        """
        Apply intelligent imputation based on column characteristics.

        This method examines each column and chooses the most appropriate
        imputation method based on:
        - Data type (numeric, categorical, datetime)
        - Distribution characteristics
        - Business logic (e.g., derived columns)

        Args:
            columns: Columns to impute
            threshold: Drop columns with missing rate above this

        Returns:
            Dictionary of column -> imputed count
        """
        imputation_counts = {}
        columns_to_drop = []

        for col in columns:
            missing_count = self.data[col].isna().sum()

            if missing_count == 0:
                continue

            missing_rate = missing_count / len(self.data)

            # Drop columns with too many missing values
            if missing_rate > threshold:
                columns_to_drop.append(col)
                logger.warning(
                    f"Column '{col}' has {missing_rate:.1%} missing - marking for removal"
                )
                continue

            # Get imputation strategy for this column
            col_strategy = self.DEFAULT_IMPUTATION_STRATEGIES.get(col)

            if col_strategy == 'derived' and col == 'total_amount':
                # Special case: derive from other columns
                self.data[col] = self.data[col].fillna(
                    self.data['quantity'] * self.data['unit_price']
                )
            elif col_strategy == 'unknown':
                # Fill with placeholder for ID columns
                self.data[col] = self.data[col].fillna('UNKNOWN')
            elif pd.api.types.is_numeric_dtype(self.data[col]):
                # Numeric columns: use median (robust to outliers)
                median_val = self.data[col].median()
                self.data[col] = self.data[col].fillna(median_val)
                logger.debug(f"Filled '{col}' with median: {median_val}")
            elif pd.api.types.is_datetime64_any_dtype(self.data[col]):
                # Datetime columns: forward fill then backward fill
                self.data[col] = self.data[col].ffill().bfill()
            else:
                # Categorical/string columns: use mode
                mode_val = self.data[col].mode()
                if len(mode_val) > 0:
                    self.data[col] = self.data[col].fillna(mode_val.iloc[0])
                    logger.debug(f"Filled '{col}' with mode: {mode_val.iloc[0]}")

            imputation_counts[col] = missing_count

        # Remove columns marked for dropping
        if columns_to_drop:
            self.data = self.data.drop(columns=columns_to_drop)
            self.report.columns_removed.extend(columns_to_drop)
            logger.info(f"Dropped {len(columns_to_drop)} columns with excessive missing values")

        return imputation_counts

    def handle_outliers(
        self,
        columns: Optional[List[str]] = None,
        method: Literal['iqr', 'zscore', 'percentile'] = 'iqr',
        action: Literal['remove', 'cap', 'flag'] = 'cap',
        threshold: float = 1.5,
    ) -> 'DataCleaner':
        """
        Detect and handle outliers in numeric columns.

        Retail data often contains outliers due to:
        - Bulk orders (legitimate but unusual quantities)
        - Data entry errors
        - Special promotions or discounts

        Methods:
            'iqr': Interquartile Range method (Q1 - 1.5*IQR to Q3 + 1.5*IQR)
            'zscore': Z-score method (values beyond threshold standard deviations)
            'percentile': Percentile-based (values outside 1st-99th percentile)

        Actions:
            'remove': Delete rows containing outliers
            'cap': Cap values at the boundary (winsorization)
            'flag': Add a boolean column flagging outliers

        Args:
            columns: Numeric columns to check; None means all numeric
            method: Detection method
            action: How to handle detected outliers
            threshold: Sensitivity threshold (method-specific)

        Returns:
            self for method chaining
        """
        # Default to all numeric columns
        if columns is None:
            columns = self.data.select_dtypes(include=[np.number]).columns.tolist()

        outlier_counts = {}

        for col in columns:
            if col not in self.data.columns:
                logger.warning(f"Column '{col}' not found, skipping")
                continue

            if not pd.api.types.is_numeric_dtype(self.data[col]):
                logger.warning(f"Column '{col}' is not numeric, skipping")
                continue

            # Detect outliers based on method
            lower_bound, upper_bound = self._get_outlier_bounds(col, method, threshold)

            # Create outlier mask
            outlier_mask = (self.data[col] < lower_bound) | (self.data[col] > upper_bound)
            outlier_count = outlier_mask.sum()

            if outlier_count == 0:
                continue

            outlier_counts[col] = outlier_count

            # Handle outliers based on action
            if action == 'remove':
                self.data = self.data[~outlier_mask]
                logger.info(f"Removed {outlier_count} outliers from '{col}'")

            elif action == 'cap':
                # Winsorize: cap values at bounds
                self.data.loc[self.data[col] < lower_bound, col] = lower_bound
                self.data.loc[self.data[col] > upper_bound, col] = upper_bound
                logger.info(
                    f"Capped {outlier_count} outliers in '{col}' "
                    f"to [{lower_bound:.2f}, {upper_bound:.2f}]"
                )

            elif action == 'flag':
                # Add flag column
                flag_col = f'{col}_is_outlier'
                self.data[flag_col] = outlier_mask
                logger.info(f"Flagged {outlier_count} outliers in '{col}'")

        if outlier_counts:
            self.report.outliers_handled.update(outlier_counts)
            self.report.add_transformation(
                'handle_outliers',
                {'method': method, 'action': action, 'threshold': threshold, 'counts': outlier_counts}
            )

        return self

    def _get_outlier_bounds(
        self,
        column: str,
        method: str,
        threshold: float,
    ) -> Tuple[float, float]:
        """
        Calculate outlier boundaries for a column.

        Args:
            column: Column name
            method: Detection method
            threshold: Sensitivity parameter

        Returns:
            Tuple of (lower_bound, upper_bound)
        """
        col_data = self.data[column].dropna()

        if method == 'iqr':
            q1 = col_data.quantile(0.25)
            q3 = col_data.quantile(0.75)
            iqr = q3 - q1
            lower = q1 - (threshold * iqr)
            upper = q3 + (threshold * iqr)

        elif method == 'zscore':
            mean = col_data.mean()
            std = col_data.std()
            lower = mean - (threshold * std)
            upper = mean + (threshold * std)

        elif method == 'percentile':
            # Default to 1st and 99th percentile
            lower = col_data.quantile(0.01)
            upper = col_data.quantile(0.99)

        else:
            raise ValueError(f"Unknown outlier detection method: {method}")

        return lower, upper

    def standardize_text_columns(
        self,
        columns: List[str],
        lowercase: bool = True,
        strip_whitespace: bool = True,
        remove_special_chars: bool = False,
    ) -> 'DataCleaner':
        """
        Standardize text columns for consistency.

        Text standardization is crucial for:
        - Accurate grouping and aggregation
        - Consistent joins across datasets
        - Clean visualizations

        Args:
            columns: Text columns to standardize
            lowercase: Convert to lowercase
            strip_whitespace: Remove leading/trailing whitespace
            remove_special_chars: Remove non-alphanumeric characters

        Returns:
            self for method chaining
        """
        for col in columns:
            if col not in self.data.columns:
                logger.warning(f"Column '{col}' not found, skipping")
                continue

            # Convert to string first
            self.data[col] = self.data[col].astype(str)

            if strip_whitespace:
                self.data[col] = self.data[col].str.strip()

            if lowercase:
                self.data[col] = self.data[col].str.lower()

            if remove_special_chars:
                self.data[col] = self.data[col].str.replace(
                    r'[^a-zA-Z0-9\s]', '', regex=True
                )

        self.report.add_transformation(
            'standardize_text',
            {
                'columns': columns,
                'lowercase': lowercase,
                'strip_whitespace': strip_whitespace,
                'remove_special_chars': remove_special_chars,
            }
        )

        return self

    def validate_business_rules(
        self,
        rules: Optional[Dict[str, callable]] = None,
    ) -> 'DataCleaner':
        """
        Apply business rule validations and fix violations.

        Common retail business rules:
        - Quantity must be positive
        - Unit price must be positive
        - Total amount should equal quantity * unit_price

        Args:
            rules: Custom validation rules as column -> validation function

        Returns:
            self for method chaining
        """
        violations_fixed = {}

        # Default business rules for retail data
        default_rules = {
            'quantity_positive': lambda df: df['quantity'] > 0,
            'price_positive': lambda df: df['unit_price'] > 0,
            'amount_consistent': lambda df: np.isclose(
                df['total_amount'],
                df['quantity'] * df['unit_price'],
                rtol=0.01  # Allow 1% tolerance for rounding
            ),
        }

        rules = rules or default_rules

        for rule_name, rule_func in rules.items():
            try:
                valid_mask = rule_func(self.data)
                invalid_count = (~valid_mask).sum()

                if invalid_count > 0:
                    violations_fixed[rule_name] = invalid_count
                    logger.warning(
                        f"Business rule '{rule_name}': {invalid_count} violations found"
                    )

                    # Apply fixes for known rules
                    if rule_name == 'quantity_positive':
                        self.data.loc[~valid_mask, 'quantity'] = 1
                    elif rule_name == 'price_positive':
                        self.data.loc[~valid_mask, 'unit_price'] = self.data['unit_price'].median()
                    elif rule_name == 'amount_consistent':
                        self.data['total_amount'] = self.data['quantity'] * self.data['unit_price']

            except Exception as e:
                logger.error(f"Error applying rule '{rule_name}': {e}")

        self.report.add_transformation(
            'validate_business_rules',
            {'violations_fixed': violations_fixed}
        )

        return self

    def get_cleaned_data(self) -> pd.DataFrame:
        """
        Return the cleaned DataFrame and finalize the report.

        Returns:
            The cleaned DataFrame
        """
        self.report.final_rows = len(self.data)
        self.report.rows_removed = self.report.original_rows - self.report.final_rows

        logger.info(
            f"Cleaning complete: {self.report.original_rows:,} -> {self.report.final_rows:,} rows "
            f"({self.report.rows_removed:,} removed)"
        )

        return self.data

    def get_report(self) -> CleaningReport:
        """Return the cleaning report."""
        return self.report


if __name__ == '__main__':
    # Demonstration of the data cleaning pipeline
    logging.basicConfig(level=logging.INFO)

    # Create sample data with quality issues
    np.random.seed(42)
    sample_df = pd.DataFrame({
        'transaction_id': range(1000),
        'quantity': np.concatenate([np.random.randint(1, 10, 950), [-5, 0, 100, 200, 150] * 10]),
        'unit_price': np.concatenate([np.random.uniform(10, 100, 980), [np.nan] * 20]),
        'product_category': np.concatenate([
            np.random.choice(['Electronics', 'Clothing', 'ELECTRONICS', 'clothing '], 990),
            [np.nan] * 10
        ]),
    })
    sample_df['total_amount'] = sample_df['quantity'] * sample_df['unit_price']

    print("Original data shape:", sample_df.shape)
    print("\nApplying cleaning pipeline...")

    cleaner = DataCleaner(sample_df)
    cleaned_df = (cleaner
        .remove_duplicates()
        .handle_missing_values(strategy='smart')
        .handle_outliers(columns=['quantity', 'unit_price'], method='iqr', action='cap')
        .standardize_text_columns(['product_category'])
        .get_cleaned_data())

    print("\nCleaned data shape:", cleaned_df.shape)
    print("\nCleaning report:")
    print(f"  - Rows removed: {cleaner.report.rows_removed}")
    print(f"  - Duplicates removed: {cleaner.report.duplicates_removed}")
    print(f"  - Missing values imputed: {cleaner.report.missing_values_imputed}")
    print(f"  - Outliers handled: {cleaner.report.outliers_handled}")
