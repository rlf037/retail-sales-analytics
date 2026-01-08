"""
Unit tests for the visualizations module.

Tests cover:
- Visualizer initialization
- Plot generation (monthly trends, distributions, heatmaps)
- Figure management
- Export functionality
"""

import pytest
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from datetime import datetime, timedelta

from src.visualizations import SalesVisualizer


class TestSalesVisualizer:
    """Test suite for SalesVisualizer class."""

    @pytest.fixture
    def sample_df(self):
        """Create sample DataFrame for visualization testing."""
        np.random.seed(42)
        n_rows = 500

        dates = pd.date_range('2023-01-01', periods=n_rows, freq='D')
        return pd.DataFrame({
            'transaction_date': dates,
            'customer_id': [f'C{i % 50:04d}' for i in range(n_rows)],
            'product_category': np.random.choice(
                ['Electronics', 'Clothing', 'Home', 'Sports', 'Books'], n_rows
            ),
            'quantity': np.random.randint(1, 10, n_rows),
            'unit_price': np.random.uniform(10, 200, n_rows),
            'total_amount': np.random.uniform(50, 500, n_rows),
            'region': np.random.choice(['North', 'South', 'East', 'West'], n_rows),
        })

    @pytest.fixture
    def visualizer(self, sample_df):
        """Create SalesVisualizer instance."""
        return SalesVisualizer(sample_df)

    def test_visualizer_initialization(self, visualizer, sample_df):
        """Test visualizer initialization."""
        assert len(visualizer.data) == len(sample_df)
        assert visualizer.date_column == 'transaction_date'
        assert visualizer.amount_column == 'total_amount'
        assert len(visualizer.figures) == 0

    def test_date_column_conversion(self, visualizer):
        """Test that date column is converted to datetime."""
        assert pd.api.types.is_datetime64_any_dtype(
            visualizer.data[visualizer.date_column]
        )

    def test_plot_monthly_trends_returns_figure(self, visualizer):
        """Test monthly trends plot generation."""
        fig = visualizer.plot_monthly_trends()

        assert fig is not None
        assert isinstance(fig, plt.Figure)
        assert len(visualizer.figures) == 1

        plt.close(fig)

    def test_plot_monthly_trends_with_trend_line(self, visualizer):
        """Test monthly trends with trend line overlay."""
        fig = visualizer.plot_monthly_trends(show_trend_line=True)

        # Check that trend line is in the legend
        ax = fig.axes[0]
        legend_texts = [t.get_text() for t in ax.get_legend().get_texts()]
        assert any('Trend' in text for text in legend_texts)

        plt.close(fig)

    def test_plot_monthly_trends_custom_column(self, visualizer):
        """Test monthly trends with custom value column."""
        fig = visualizer.plot_monthly_trends(
            value_column='quantity',
            aggregation='mean'
        )

        assert fig is not None
        plt.close(fig)

    def test_plot_category_distribution_bar(self, visualizer):
        """Test category distribution bar chart."""
        fig = visualizer.plot_category_distribution(chart_type='bar')

        assert fig is not None
        ax = fig.axes[0]
        # Should have bars
        assert len(ax.patches) > 0

        plt.close(fig)

    def test_plot_category_distribution_pie(self, visualizer):
        """Test category distribution pie chart."""
        fig = visualizer.plot_category_distribution(chart_type='pie')

        assert fig is not None
        plt.close(fig)

    def test_plot_category_distribution_top_n(self, visualizer):
        """Test category distribution with top N limit."""
        fig = visualizer.plot_category_distribution(top_n=3)

        assert fig is not None
        ax = fig.axes[0]
        # Should have at most 3 bars
        assert len(ax.patches) <= 3

        plt.close(fig)

    def test_plot_sales_heatmap(self, visualizer):
        """Test sales heatmap generation."""
        fig = visualizer.plot_sales_heatmap()

        assert fig is not None
        assert isinstance(fig, plt.Figure)

        plt.close(fig)

    def test_plot_regional_comparison(self, visualizer):
        """Test regional comparison plot."""
        fig = visualizer.plot_regional_comparison()

        assert fig is not None
        # Should have 2 subplots
        assert len(fig.axes) == 2

        plt.close(fig)

    def test_plot_customer_segments(self, visualizer):
        """Test customer segmentation visualization."""
        fig = visualizer.plot_customer_segments()

        assert fig is not None
        # Should have 3 subplots
        assert len(fig.axes) == 3

        plt.close(fig)

    def test_create_executive_dashboard(self, visualizer):
        """Test executive dashboard creation."""
        fig = visualizer.create_executive_dashboard()

        assert fig is not None
        # Dashboard has multiple subplots
        assert len(fig.axes) > 1

        plt.close(fig)

    def test_dashboard_save_to_file(self, visualizer, tmp_path):
        """Test saving dashboard to file."""
        output_path = tmp_path / "dashboard.png"
        fig = visualizer.create_executive_dashboard(save_path=str(output_path))

        assert output_path.exists()
        plt.close(fig)

    def test_save_all_figures(self, visualizer, tmp_path):
        """Test saving all generated figures."""
        # Generate some figures
        visualizer.plot_monthly_trends()
        visualizer.plot_category_distribution()

        saved_paths = visualizer.save_all_figures(str(tmp_path))

        assert len(saved_paths) == 2
        for path in saved_paths:
            assert Path(path).exists()

        # Clean up
        for fig in visualizer.figures:
            plt.close(fig)

    def test_figures_tracked(self, visualizer):
        """Test that generated figures are tracked."""
        visualizer.plot_monthly_trends()
        visualizer.plot_category_distribution()
        visualizer.plot_sales_heatmap()

        assert len(visualizer.figures) == 3

        # Clean up
        for fig in visualizer.figures:
            plt.close(fig)

    def test_custom_figsize(self, visualizer):
        """Test custom figure size."""
        custom_size = (20, 10)
        fig = visualizer.plot_monthly_trends(figsize=custom_size)

        actual_size = fig.get_size_inches()
        assert actual_size[0] == pytest.approx(custom_size[0])
        assert actual_size[1] == pytest.approx(custom_size[1])

        plt.close(fig)


class TestVisualizerEdgeCases:
    """Test edge cases and error handling."""

    def test_empty_dataframe(self):
        """Test handling of empty DataFrame."""
        empty_df = pd.DataFrame(columns=['transaction_date', 'total_amount'])
        visualizer = SalesVisualizer(empty_df)

        # Should not crash
        assert visualizer is not None

    def test_missing_column(self):
        """Test handling of missing columns."""
        df = pd.DataFrame({
            'other_date': pd.date_range('2023-01-01', periods=10),
            'amount': range(10),
        })

        # Should handle missing default columns gracefully
        visualizer = SalesVisualizer(
            df,
            date_column='other_date',
            amount_column='amount'
        )
        assert visualizer is not None


# Import Path for test
from pathlib import Path


if __name__ == '__main__':
    pytest.main([__file__, '-v'])
