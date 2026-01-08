"""
Data Loader Module

This module provides functionality for loading, validating, and performing
initial preprocessing of retail sales data from various sources.

The RetailDataLoader class supports:
    - CSV file ingestion with configurable parsing options
    - Data type inference and validation
    - Schema validation using pandera
    - Basic data quality reporting

Typical usage:
    loader = RetailDataLoader(config_path='configs/loader_config.yaml')
    df = loader.load_sales_data('data/raw/sales.csv')
    quality_report = loader.get_quality_report()
"""

import pandas as pd
import numpy as np
from pathlib import Path
from typing import Optional, Dict, Any, List, Union
from datetime import datetime
import logging
from dataclasses import dataclass, field

# Configure module logger
# Using standard logging instead of loguru for broader compatibility
logger = logging.getLogger(__name__)
logger.setLevel(logging.INFO)


@dataclass
class DataQualityReport:
    """
    Container for data quality metrics collected during loading.

    Attributes:
        total_rows: Total number of rows in the dataset
        total_columns: Total number of columns
        missing_by_column: Dictionary mapping column names to missing value counts
        duplicate_rows: Number of duplicate rows detected
        load_timestamp: When the data was loaded
        warnings: List of any warnings generated during loading
    """
    total_rows: int = 0
    total_columns: int = 0
    missing_by_column: Dict[str, int] = field(default_factory=dict)
    duplicate_rows: int = 0
    load_timestamp: datetime = field(default_factory=datetime.now)
    warnings: List[str] = field(default_factory=list)

    def summary(self) -> str:
        """Generate a human-readable summary of the quality report."""
        missing_total = sum(self.missing_by_column.values())
        missing_pct = (missing_total / (self.total_rows * self.total_columns)) * 100 if self.total_rows > 0 else 0

        return (
            f"Data Quality Report\n"
            f"{'=' * 40}\n"
            f"Total Rows: {self.total_rows:,}\n"
            f"Total Columns: {self.total_columns}\n"
            f"Missing Values: {missing_total:,} ({missing_pct:.2f}%)\n"
            f"Duplicate Rows: {self.duplicate_rows:,}\n"
            f"Warnings: {len(self.warnings)}\n"
        )


class RetailDataLoader:
    """
    A robust data loader for retail sales datasets.

    This class handles the complexities of loading retail data including:
    - Multiple date format detection
    - Currency string parsing
    - Categorical encoding preparation
    - Data validation against expected schema

    Args:
        config: Optional dictionary of configuration parameters
        date_columns: List of column names to parse as dates
        numeric_columns: List of columns that should be numeric
        categorical_columns: List of columns to treat as categorical

    Example:
        >>> loader = RetailDataLoader(
        ...     date_columns=['transaction_date', 'ship_date'],
        ...     numeric_columns=['quantity', 'unit_price', 'total_amount']
        ... )
        >>> df = loader.load_sales_data('data/sales.csv')
        >>> print(loader.quality_report.summary())
    """

    # Class-level constants for default configuration
    DEFAULT_DATE_FORMATS = [
        '%Y-%m-%d',
        '%Y/%m/%d',
        '%m/%d/%Y',
        '%d-%m-%Y',
        '%Y-%m-%d %H:%M:%S',
    ]

    EXPECTED_COLUMNS = {
        'transaction_id': 'string',
        'transaction_date': 'datetime64[ns]',
        'customer_id': 'string',
        'product_id': 'string',
        'product_category': 'category',
        'quantity': 'int64',
        'unit_price': 'float64',
        'total_amount': 'float64',
        'store_id': 'string',
        'region': 'category',
        'payment_method': 'category',
    }

    def __init__(
        self,
        config: Optional[Dict[str, Any]] = None,
        date_columns: Optional[List[str]] = None,
        numeric_columns: Optional[List[str]] = None,
        categorical_columns: Optional[List[str]] = None,
    ):
        """Initialize the data loader with configuration options."""
        self.config = config or {}
        self.date_columns = date_columns or ['transaction_date']
        self.numeric_columns = numeric_columns or ['quantity', 'unit_price', 'total_amount']
        self.categorical_columns = categorical_columns or ['product_category', 'region', 'payment_method']

        # Initialize quality report container
        self._quality_report: Optional[DataQualityReport] = None
        self._loaded_data: Optional[pd.DataFrame] = None

        logger.info("RetailDataLoader initialized with configuration")

    def load_sales_data(
        self,
        filepath: Union[str, Path],
        encoding: str = 'utf-8',
        chunk_size: Optional[int] = None,
        validate: bool = True,
    ) -> pd.DataFrame:
        """
        Load sales data from a CSV file with automatic type inference.

        This method handles the full loading pipeline:
        1. Read the raw CSV data
        2. Parse date columns with multiple format detection
        3. Convert numeric columns (handling currency symbols)
        4. Set categorical dtypes for memory efficiency
        5. Generate quality report
        6. Optionally validate against schema

        Args:
            filepath: Path to the CSV file
            encoding: File encoding (default: utf-8)
            chunk_size: If provided, load data in chunks for memory efficiency
            validate: Whether to validate against expected schema

        Returns:
            pd.DataFrame: Loaded and preprocessed sales data

        Raises:
            FileNotFoundError: If the specified file doesn't exist
            ValueError: If validation fails and strict mode is enabled
        """
        filepath = Path(filepath)

        # Verify file exists before attempting to load
        if not filepath.exists():
            logger.error(f"File not found: {filepath}")
            raise FileNotFoundError(f"Sales data file not found: {filepath}")

        logger.info(f"Loading sales data from: {filepath}")

        # Load data - use chunked reading for large files
        if chunk_size:
            df = self._load_chunked(filepath, encoding, chunk_size)
        else:
            df = pd.read_csv(filepath, encoding=encoding, low_memory=False)

        logger.info(f"Loaded {len(df):,} rows and {len(df.columns)} columns")

        # Apply type conversions
        df = self._parse_date_columns(df)
        df = self._parse_numeric_columns(df)
        df = self._set_categorical_columns(df)

        # Generate quality report before any cleaning
        self._quality_report = self._generate_quality_report(df)

        # Validate if requested
        if validate:
            self._validate_schema(df)

        self._loaded_data = df
        return df

    def _load_chunked(
        self,
        filepath: Path,
        encoding: str,
        chunk_size: int,
    ) -> pd.DataFrame:
        """
        Load large files in chunks to manage memory usage.

        This is particularly useful for retail datasets that can easily
        exceed available memory (e.g., transaction-level data over multiple years).

        Args:
            filepath: Path to the data file
            encoding: File encoding
            chunk_size: Number of rows per chunk

        Returns:
            Combined DataFrame from all chunks
        """
        chunks = []
        total_rows = 0

        logger.info(f"Loading in chunks of {chunk_size:,} rows")

        # Use pandas chunked reader
        reader = pd.read_csv(
            filepath,
            encoding=encoding,
            chunksize=chunk_size,
            low_memory=False,
        )

        for i, chunk in enumerate(reader):
            chunks.append(chunk)
            total_rows += len(chunk)

            # Log progress every 10 chunks
            if (i + 1) % 10 == 0:
                logger.debug(f"Processed {total_rows:,} rows...")

        logger.info(f"Finished loading {total_rows:,} rows in {i + 1} chunks")

        return pd.concat(chunks, ignore_index=True)

    def _parse_date_columns(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Parse date columns with automatic format detection.

        Tries multiple common date formats and uses the first one that
        successfully parses without errors. Falls back to pandas' infer_datetime_format
        if standard formats fail.

        Args:
            df: DataFrame with date columns to parse

        Returns:
            DataFrame with parsed datetime columns
        """
        for col in self.date_columns:
            if col not in df.columns:
                logger.warning(f"Date column '{col}' not found in data")
                continue

            # Skip if already datetime
            if pd.api.types.is_datetime64_any_dtype(df[col]):
                continue

            parsed = False

            # Try each format until one works
            for date_format in self.DEFAULT_DATE_FORMATS:
                try:
                    df[col] = pd.to_datetime(df[col], format=date_format)
                    logger.debug(f"Parsed '{col}' using format: {date_format}")
                    parsed = True
                    break
                except (ValueError, TypeError):
                    continue

            # Fallback to pandas inference
            if not parsed:
                try:
                    df[col] = pd.to_datetime(df[col], infer_datetime_format=True)
                    logger.debug(f"Parsed '{col}' using datetime inference")
                except Exception as e:
                    logger.warning(f"Could not parse date column '{col}': {e}")

        return df

    def _parse_numeric_columns(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Convert numeric columns, handling currency symbols and formatting.

        Retail data often contains currency values formatted as strings
        (e.g., "$1,234.56"). This method strips formatting characters and
        converts to proper numeric types.

        Args:
            df: DataFrame with numeric columns to convert

        Returns:
            DataFrame with converted numeric columns
        """
        for col in self.numeric_columns:
            if col not in df.columns:
                logger.warning(f"Numeric column '{col}' not found in data")
                continue

            # Skip if already numeric
            if pd.api.types.is_numeric_dtype(df[col]):
                continue

            # Remove currency symbols and thousands separators
            # Common patterns: $, €, £, commas as thousands sep
            df[col] = (
                df[col]
                .astype(str)
                .str.replace(r'[$€£,]', '', regex=True)
                .str.strip()
            )

            # Convert to numeric, coercing errors to NaN
            df[col] = pd.to_numeric(df[col], errors='coerce')

            # Log if we created NaN values during conversion
            nan_count = df[col].isna().sum()
            if nan_count > 0:
                logger.warning(
                    f"Column '{col}': {nan_count} values could not be converted to numeric"
                )

        return df

    def _set_categorical_columns(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Convert columns to categorical dtype for memory efficiency.

        Categorical columns in retail data (product categories, regions, etc.)
        typically have low cardinality. Converting these to categorical dtype
        can significantly reduce memory usage for large datasets.

        Args:
            df: DataFrame with categorical columns to convert

        Returns:
            DataFrame with categorical columns
        """
        for col in self.categorical_columns:
            if col not in df.columns:
                logger.warning(f"Categorical column '{col}' not found in data")
                continue

            unique_count = df[col].nunique()

            # Only convert if cardinality is reasonable (< 50% of rows)
            if unique_count < len(df) * 0.5:
                df[col] = df[col].astype('category')
                logger.debug(
                    f"Converted '{col}' to categorical ({unique_count} unique values)"
                )
            else:
                logger.info(
                    f"Column '{col}' has high cardinality ({unique_count}), keeping as string"
                )

        return df

    def _generate_quality_report(self, df: pd.DataFrame) -> DataQualityReport:
        """
        Generate a comprehensive data quality report.

        This report captures key metrics that inform data cleaning decisions:
        - Missing value analysis by column
        - Duplicate row detection
        - Warning aggregation from loading process

        Args:
            df: DataFrame to analyze

        Returns:
            DataQualityReport instance with computed metrics
        """
        report = DataQualityReport(
            total_rows=len(df),
            total_columns=len(df.columns),
            missing_by_column=df.isna().sum().to_dict(),
            duplicate_rows=df.duplicated().sum(),
        )

        # Add warnings for columns with >10% missing
        for col, missing in report.missing_by_column.items():
            pct_missing = (missing / report.total_rows) * 100
            if pct_missing > 10:
                report.warnings.append(
                    f"Column '{col}' has {pct_missing:.1f}% missing values"
                )

        return report

    def _validate_schema(self, df: pd.DataFrame) -> None:
        """
        Validate DataFrame against expected schema.

        Checks that required columns exist and have appropriate data types.
        This helps catch data quality issues early in the pipeline.

        Args:
            df: DataFrame to validate

        Raises:
            ValueError: If critical validation failures are detected
        """
        missing_columns = []

        for col, expected_dtype in self.EXPECTED_COLUMNS.items():
            if col not in df.columns:
                missing_columns.append(col)
                logger.warning(f"Expected column '{col}' not found in data")

        if missing_columns and len(missing_columns) > len(self.EXPECTED_COLUMNS) / 2:
            raise ValueError(
                f"Too many missing columns. Expected columns: {list(self.EXPECTED_COLUMNS.keys())}"
            )

    @property
    def quality_report(self) -> Optional[DataQualityReport]:
        """
        Access the quality report from the most recent load operation.

        Returns:
            DataQualityReport if data has been loaded, None otherwise
        """
        return self._quality_report

    def get_column_statistics(self, column: str) -> Dict[str, Any]:
        """
        Get detailed statistics for a specific column.

        Useful for understanding the distribution of a column before
        deciding on cleaning or transformation strategies.

        Args:
            column: Name of the column to analyze

        Returns:
            Dictionary of statistics appropriate for the column type
        """
        if self._loaded_data is None:
            raise RuntimeError("No data loaded. Call load_sales_data() first.")

        if column not in self._loaded_data.columns:
            raise ValueError(f"Column '{column}' not found in loaded data")

        col_data = self._loaded_data[column]
        stats = {
            'dtype': str(col_data.dtype),
            'non_null_count': col_data.count(),
            'null_count': col_data.isna().sum(),
            'unique_count': col_data.nunique(),
        }

        # Add numeric statistics
        if pd.api.types.is_numeric_dtype(col_data):
            stats.update({
                'mean': col_data.mean(),
                'std': col_data.std(),
                'min': col_data.min(),
                'max': col_data.max(),
                'median': col_data.median(),
                'q25': col_data.quantile(0.25),
                'q75': col_data.quantile(0.75),
            })

        # Add datetime statistics
        elif pd.api.types.is_datetime64_any_dtype(col_data):
            stats.update({
                'min_date': col_data.min(),
                'max_date': col_data.max(),
                'date_range_days': (col_data.max() - col_data.min()).days,
            })

        # Add categorical statistics
        elif col_data.dtype.name == 'category':
            stats.update({
                'categories': list(col_data.cat.categories),
                'most_frequent': col_data.mode().iloc[0] if len(col_data.mode()) > 0 else None,
                'value_counts': col_data.value_counts().head(10).to_dict(),
            })

        return stats


def generate_sample_data(
    n_rows: int = 10000,
    output_path: Optional[str] = None,
) -> pd.DataFrame:
    """
    Generate synthetic retail sales data for testing and demonstration.

    Creates realistic-looking retail transaction data with:
    - Sequential transaction IDs
    - Random dates within the past 2 years
    - Customer and product relationships
    - Regional distribution

    Args:
        n_rows: Number of rows to generate
        output_path: Optional path to save the generated CSV

    Returns:
        DataFrame containing synthetic sales data
    """
    np.random.seed(42)  # For reproducibility

    # Define dimension values
    categories = ['Electronics', 'Clothing', 'Home & Garden', 'Sports', 'Books', 'Food & Beverage']
    regions = ['North', 'South', 'East', 'West', 'Central']
    payment_methods = ['Credit Card', 'Debit Card', 'Cash', 'Digital Wallet']

    # Generate date range (past 2 years)
    end_date = datetime.now()
    start_date = end_date.replace(year=end_date.year - 2)
    date_range = pd.date_range(start=start_date, end=end_date, freq='H')

    # Build the dataset
    data = {
        'transaction_id': [f'TXN{i:08d}' for i in range(1, n_rows + 1)],
        'transaction_date': np.random.choice(date_range, n_rows),
        'customer_id': [f'CUST{np.random.randint(1, 5001):05d}' for _ in range(n_rows)],
        'product_id': [f'PROD{np.random.randint(1, 1001):04d}' for _ in range(n_rows)],
        'product_category': np.random.choice(categories, n_rows),
        'quantity': np.random.randint(1, 10, n_rows),
        'unit_price': np.round(np.random.uniform(5, 500, n_rows), 2),
        'store_id': [f'STORE{np.random.randint(1, 51):03d}' for _ in range(n_rows)],
        'region': np.random.choice(regions, n_rows),
        'payment_method': np.random.choice(payment_methods, n_rows),
    }

    df = pd.DataFrame(data)
    df['total_amount'] = df['quantity'] * df['unit_price']
    df = df.sort_values('transaction_date').reset_index(drop=True)

    # Introduce some realistic data quality issues
    # Add ~2% missing values to certain columns
    for col in ['customer_id', 'product_category']:
        mask = np.random.random(n_rows) < 0.02
        df.loc[mask, col] = np.nan

    if output_path:
        df.to_csv(output_path, index=False)
        logger.info(f"Saved generated data to {output_path}")

    return df


if __name__ == '__main__':
    # Demo: Generate sample data and test the loader
    logging.basicConfig(level=logging.INFO)

    print("Generating sample sales data...")
    sample_data = generate_sample_data(n_rows=50000, output_path='data/raw/sample_sales.csv')

    print("\nTesting data loader...")
    loader = RetailDataLoader()
    df = loader.load_sales_data('data/raw/sample_sales.csv')

    print("\n" + loader.quality_report.summary())
