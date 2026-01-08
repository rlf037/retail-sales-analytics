"""
Unit tests for the data_cleaner module.

Tests cover:
- Duplicate removal
- Missing value handling
- Outlier detection and treatment
- Text standardization
- Business rule validation
"""

import pytest
import pandas as pd
import numpy as np

from src.data_cleaner import DataCleaner, CleaningReport


class TestDataCleaner:
    """Test suite for DataCleaner class."""

    @pytest.fixture
    def sample_df(self):
        """Create sample DataFrame with various data quality issues."""
        np.random.seed(42)
        return pd.DataFrame({
            'transaction_id': [1, 2, 2, 3, 4, 5],  # Duplicate ID
            'quantity': [2, 3, 3, -1, 5, 100],  # Negative and outlier
            'unit_price': [10.0, np.nan, 20.0, 30.0, 40.0, 50.0],  # Missing value
            'total_amount': [20.0, 60.0, 60.0, -30.0, 200.0, 5000.0],
            'product_category': ['Electronics', 'CLOTHING', ' clothing ', 'Home', None, 'Books'],
            'region': ['North', 'South', 'South', 'East', 'West', 'North'],
        })

    @pytest.fixture
    def cleaner(self, sample_df):
        """Create a DataCleaner instance."""
        return DataCleaner(sample_df)

    def test_cleaner_initialization(self, cleaner, sample_df):
        """Test cleaner initialization."""
        assert len(cleaner.data) == len(sample_df)
        assert cleaner.report.original_rows == 6

    def test_remove_duplicates_default(self, sample_df):
        """Test duplicate removal with default settings."""
        cleaner = DataCleaner(sample_df)
        cleaner.remove_duplicates()

        assert len(cleaner.data) == 5  # One duplicate removed
        assert cleaner.report.duplicates_removed == 1

    def test_remove_duplicates_with_subset(self, sample_df):
        """Test duplicate removal with specific columns."""
        cleaner = DataCleaner(sample_df)
        cleaner.remove_duplicates(subset=['transaction_id'])

        assert len(cleaner.data) == 5

    def test_remove_duplicates_keep_last(self, sample_df):
        """Test duplicate removal keeping last occurrence."""
        cleaner = DataCleaner(sample_df)
        cleaner.remove_duplicates(subset=['transaction_id'], keep='last')

        # Should keep the last occurrence of duplicate
        assert len(cleaner.data) == 5

    def test_handle_missing_drop(self, sample_df):
        """Test dropping rows with missing values."""
        cleaner = DataCleaner(sample_df)
        cleaner.handle_missing_values(strategy='drop', columns=['unit_price'])

        # Should drop the row with missing unit_price
        assert cleaner.data['unit_price'].isna().sum() == 0

    def test_handle_missing_fill(self, sample_df):
        """Test filling missing values with constant."""
        cleaner = DataCleaner(sample_df)
        cleaner.handle_missing_values(strategy='fill', fill_value=0, columns=['unit_price'])

        assert cleaner.data['unit_price'].isna().sum() == 0
        assert 0 in cleaner.data['unit_price'].values

    def test_handle_missing_smart(self, sample_df):
        """Test smart imputation strategy."""
        cleaner = DataCleaner(sample_df)
        cleaner.handle_missing_values(strategy='smart')

        # Should fill numeric with median, categorical with mode
        assert cleaner.data['unit_price'].isna().sum() == 0
        assert cleaner.data['product_category'].isna().sum() == 0

    def test_handle_outliers_iqr_cap(self, sample_df):
        """Test outlier capping using IQR method."""
        cleaner = DataCleaner(sample_df)
        initial_max = cleaner.data['quantity'].max()

        cleaner.handle_outliers(columns=['quantity'], method='iqr', action='cap')

        # The outlier (100) should be capped
        assert cleaner.data['quantity'].max() < initial_max

    def test_handle_outliers_zscore(self, sample_df):
        """Test outlier detection using z-score method."""
        cleaner = DataCleaner(sample_df)
        cleaner.handle_outliers(columns=['total_amount'], method='zscore', action='flag')

        # Should add flag column
        assert 'total_amount_is_outlier' in cleaner.data.columns

    def test_handle_outliers_remove(self, sample_df):
        """Test outlier removal."""
        cleaner = DataCleaner(sample_df)
        initial_count = len(cleaner.data)

        cleaner.handle_outliers(columns=['quantity'], method='iqr', action='remove')

        assert len(cleaner.data) < initial_count

    def test_standardize_text_lowercase(self, sample_df):
        """Test text standardization to lowercase."""
        cleaner = DataCleaner(sample_df)
        cleaner.standardize_text_columns(['product_category'])

        categories = cleaner.data['product_category'].dropna().unique()
        for cat in categories:
            assert cat == cat.lower()

    def test_standardize_text_strip_whitespace(self, sample_df):
        """Test whitespace stripping."""
        cleaner = DataCleaner(sample_df)
        cleaner.standardize_text_columns(['product_category'])

        # ' clothing ' should become 'clothing'
        assert 'clothing' in cleaner.data['product_category'].values

    def test_validate_business_rules(self):
        """Test business rule validation."""
        df = pd.DataFrame({
            'quantity': [2, -1, 3],
            'unit_price': [10.0, 20.0, -5.0],
            'total_amount': [20.0, -20.0, -15.0],
        })

        cleaner = DataCleaner(df)
        cleaner.validate_business_rules()

        # Negative quantities should be fixed
        assert (cleaner.data['quantity'] > 0).all()

    def test_method_chaining(self, sample_df):
        """Test that methods can be chained."""
        cleaner = DataCleaner(sample_df)
        result = (cleaner
            .remove_duplicates()
            .handle_missing_values(strategy='smart')
            .handle_outliers(method='iqr', action='cap')
            .get_cleaned_data())

        assert isinstance(result, pd.DataFrame)

    def test_get_cleaned_data_updates_report(self, sample_df):
        """Test that get_cleaned_data finalizes the report."""
        cleaner = DataCleaner(sample_df)
        cleaner.remove_duplicates()
        cleaner.get_cleaned_data()

        assert cleaner.report.final_rows > 0
        assert cleaner.report.rows_removed >= 0


class TestCleaningReport:
    """Test suite for CleaningReport dataclass."""

    def test_add_transformation(self):
        """Test adding transformation to report."""
        report = CleaningReport(original_rows=100)
        report.add_transformation('test_transform', {'param': 'value'})

        assert len(report.transformations) == 1
        assert report.transformations[0]['name'] == 'test_transform'
        assert 'timestamp' in report.transformations[0]

    def test_report_tracks_changes(self):
        """Test that report tracks all changes."""
        df = pd.DataFrame({
            'a': [1, 1, 2, 3],
            'b': [np.nan, 1, 2, 3],
        })

        cleaner = DataCleaner(df)
        cleaner.remove_duplicates()
        cleaner.handle_missing_values(strategy='drop')
        cleaner.get_cleaned_data()

        report = cleaner.report
        assert report.duplicates_removed == 1
        assert report.rows_removed >= 1


if __name__ == '__main__':
    pytest.main([__file__, '-v'])
