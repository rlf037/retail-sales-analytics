"""
Unit tests for the data_loader module.

Tests cover:
- File loading functionality
- Data type parsing
- Quality report generation
- Error handling
"""

import pytest
import pandas as pd
import numpy as np
from pathlib import Path
from datetime import datetime
import tempfile
import os

from src.data_loader import RetailDataLoader, DataQualityReport, generate_sample_data


class TestRetailDataLoader:
    """Test suite for RetailDataLoader class."""

    @pytest.fixture
    def sample_csv_file(self, tmp_path):
        """Create a temporary CSV file for testing."""
        df = pd.DataFrame({
            'transaction_id': ['TXN001', 'TXN002', 'TXN003'],
            'transaction_date': ['2024-01-15', '2024-01-16', '2024-01-17'],
            'customer_id': ['CUST001', 'CUST002', 'CUST003'],
            'product_id': ['PROD001', 'PROD002', 'PROD003'],
            'product_category': ['Electronics', 'Clothing', 'Home & Garden'],
            'quantity': [2, 1, 3],
            'unit_price': [99.99, 49.99, 29.99],
            'total_amount': [199.98, 49.99, 89.97],
            'store_id': ['STORE001', 'STORE001', 'STORE002'],
            'region': ['North', 'South', 'East'],
            'payment_method': ['Credit Card', 'Cash', 'Debit Card'],
        })

        filepath = tmp_path / "test_sales.csv"
        df.to_csv(filepath, index=False)
        return filepath

    @pytest.fixture
    def loader(self):
        """Create a RetailDataLoader instance."""
        return RetailDataLoader()

    def test_loader_initialization(self, loader):
        """Test that loader initializes with default values."""
        assert loader.date_columns == ['transaction_date']
        assert 'quantity' in loader.numeric_columns
        assert 'product_category' in loader.categorical_columns
        assert loader._quality_report is None

    def test_load_sales_data_basic(self, loader, sample_csv_file):
        """Test basic data loading functionality."""
        df = loader.load_sales_data(sample_csv_file)

        assert isinstance(df, pd.DataFrame)
        assert len(df) == 3
        assert 'transaction_id' in df.columns

    def test_date_column_parsing(self, loader, sample_csv_file):
        """Test that date columns are properly parsed."""
        df = loader.load_sales_data(sample_csv_file)

        assert pd.api.types.is_datetime64_any_dtype(df['transaction_date'])
        assert df['transaction_date'].iloc[0].year == 2024

    def test_numeric_column_parsing(self, loader, sample_csv_file):
        """Test that numeric columns are properly converted."""
        df = loader.load_sales_data(sample_csv_file)

        assert pd.api.types.is_numeric_dtype(df['quantity'])
        assert pd.api.types.is_numeric_dtype(df['unit_price'])
        assert pd.api.types.is_numeric_dtype(df['total_amount'])

    def test_categorical_column_conversion(self, loader, sample_csv_file):
        """Test that categorical columns are converted correctly."""
        df = loader.load_sales_data(sample_csv_file)

        # Should be converted to category dtype
        assert df['product_category'].dtype.name == 'category'
        assert df['region'].dtype.name == 'category'

    def test_quality_report_generated(self, loader, sample_csv_file):
        """Test that quality report is generated after loading."""
        loader.load_sales_data(sample_csv_file)

        report = loader.quality_report
        assert report is not None
        assert isinstance(report, DataQualityReport)
        assert report.total_rows == 3
        assert report.total_columns > 0

    def test_file_not_found_error(self, loader):
        """Test that FileNotFoundError is raised for missing files."""
        with pytest.raises(FileNotFoundError):
            loader.load_sales_data('/nonexistent/path/data.csv')

    def test_currency_parsing(self, tmp_path):
        """Test parsing of currency-formatted values."""
        df = pd.DataFrame({
            'transaction_id': ['TXN001'],
            'transaction_date': ['2024-01-15'],
            'unit_price': ['$99.99'],
            'total_amount': ['$199.98'],
            'quantity': [2],
        })
        filepath = tmp_path / "currency_test.csv"
        df.to_csv(filepath, index=False)

        loader = RetailDataLoader(
            numeric_columns=['unit_price', 'total_amount', 'quantity']
        )
        result = loader.load_sales_data(filepath, validate=False)

        assert pd.api.types.is_numeric_dtype(result['unit_price'])
        assert result['unit_price'].iloc[0] == pytest.approx(99.99)

    def test_get_column_statistics(self, loader, sample_csv_file):
        """Test column statistics retrieval."""
        loader.load_sales_data(sample_csv_file)

        stats = loader.get_column_statistics('quantity')

        assert 'dtype' in stats
        assert 'non_null_count' in stats
        assert 'mean' in stats  # Numeric column should have mean
        assert stats['non_null_count'] == 3

    def test_column_statistics_before_load_raises_error(self, loader):
        """Test that getting stats before loading raises RuntimeError."""
        with pytest.raises(RuntimeError):
            loader.get_column_statistics('quantity')


class TestDataQualityReport:
    """Test suite for DataQualityReport dataclass."""

    def test_report_initialization(self):
        """Test default report initialization."""
        report = DataQualityReport()

        assert report.total_rows == 0
        assert report.total_columns == 0
        assert report.duplicate_rows == 0
        assert isinstance(report.missing_by_column, dict)
        assert isinstance(report.warnings, list)

    def test_report_summary(self):
        """Test report summary generation."""
        report = DataQualityReport(
            total_rows=1000,
            total_columns=10,
            missing_by_column={'col1': 50, 'col2': 100},
            duplicate_rows=5,
        )

        summary = report.summary()

        assert 'Data Quality Report' in summary
        assert '1,000' in summary  # Formatted number
        assert '10' in summary


class TestGenerateSampleData:
    """Test suite for generate_sample_data function."""

    def test_generates_correct_row_count(self):
        """Test that correct number of rows are generated."""
        df = generate_sample_data(n_rows=500)
        assert len(df) == 500

    def test_generates_expected_columns(self):
        """Test that expected columns are present."""
        df = generate_sample_data(n_rows=100)

        expected_columns = [
            'transaction_id', 'transaction_date', 'customer_id',
            'product_id', 'product_category', 'quantity',
            'unit_price', 'total_amount', 'store_id', 'region',
            'payment_method'
        ]

        for col in expected_columns:
            assert col in df.columns

    def test_total_amount_calculated_correctly(self):
        """Test that total_amount = quantity * unit_price."""
        df = generate_sample_data(n_rows=100)

        calculated = df['quantity'] * df['unit_price']
        # Allow for small floating point differences
        assert np.allclose(df['total_amount'], calculated, rtol=1e-10)

    def test_saves_to_file_when_path_provided(self, tmp_path):
        """Test that data is saved when output_path is provided."""
        output_file = tmp_path / "generated_data.csv"
        df = generate_sample_data(n_rows=100, output_path=str(output_file))

        assert output_file.exists()
        loaded_df = pd.read_csv(output_file)
        assert len(loaded_df) == 100

    def test_data_has_missing_values(self):
        """Test that generated data includes some missing values."""
        df = generate_sample_data(n_rows=1000)

        # Should have ~2% missing in customer_id and product_category
        assert df['customer_id'].isna().sum() > 0
        assert df['product_category'].isna().sum() > 0


if __name__ == '__main__':
    pytest.main([__file__, '-v'])
