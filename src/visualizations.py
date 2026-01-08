"""
Visualizations Module

Provides a comprehensive suite of visualization functions for retail sales
analytics. Built on top of matplotlib, seaborn, and plotly to offer both
static and interactive chart options.

The SalesVisualizer class encapsulates common retail visualization patterns:
- Time series analysis (trends, seasonality)
- Distribution analysis (histograms, box plots)
- Categorical comparisons (bar charts, heatmaps)
- Geographic visualization (choropleth maps)
- Customer segmentation (scatter plots, clustering viz)

Design Philosophy:
    - Consistent styling across all visualizations
    - Sensible defaults with full customization options
    - Export-ready figures for reports and presentations
    - Interactive options for exploratory analysis

Typical usage:
    viz = SalesVisualizer(sales_df)
    viz.plot_monthly_trends('total_amount')
    viz.plot_category_comparison()
    viz.save_dashboard('reports/sales_dashboard.html')
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import seaborn as sns
from typing import Optional, List, Dict, Tuple, Union, Any
from pathlib import Path
import logging
from datetime import datetime
import warnings

# Attempt to import plotly for interactive visualizations
try:
    import plotly.express as px
    import plotly.graph_objects as go
    from plotly.subplots import make_subplots
    PLOTLY_AVAILABLE = True
except ImportError:
    PLOTLY_AVAILABLE = False
    warnings.warn("Plotly not installed. Interactive visualizations will be unavailable.")

logger = logging.getLogger(__name__)


class SalesVisualizer:
    """
    Comprehensive visualization toolkit for retail sales analysis.

    This class provides methods for creating publication-quality visualizations
    commonly used in retail analytics. All methods support both matplotlib
    (static) and plotly (interactive) backends where applicable.

    Args:
        data: DataFrame containing sales data
        date_column: Name of the datetime column
        amount_column: Name of the sales amount column
        style: Matplotlib style to use (default: 'seaborn-v0_8-whitegrid')
        color_palette: Seaborn color palette name

    Attributes:
        data: The sales DataFrame
        style_config: Dictionary of styling parameters
        figures: List of generated figure objects

    Example:
        >>> viz = SalesVisualizer(sales_df, date_column='transaction_date')
        >>> fig = viz.plot_monthly_trends('total_amount')
        >>> viz.plot_category_distribution(top_n=10)
        >>> viz.create_executive_dashboard()
    """

    # Default color schemes for different visualization types
    CATEGORICAL_COLORS = [
        '#2E86AB', '#A23B72', '#F18F01', '#C73E1D', '#3B1F2B',
        '#95C623', '#5D5179', '#FF6B6B', '#4ECDC4', '#45B7D1'
    ]

    SEQUENTIAL_CMAP = 'Blues'
    DIVERGING_CMAP = 'RdYlGn'

    def __init__(
        self,
        data: pd.DataFrame,
        date_column: str = 'transaction_date',
        amount_column: str = 'total_amount',
        style: str = 'seaborn-v0_8-whitegrid',
        color_palette: str = 'husl',
    ):
        """Initialize the visualizer with data and styling options."""
        self.data = data.copy()
        self.date_column = date_column
        self.amount_column = amount_column

        # Configure matplotlib styling
        try:
            plt.style.use(style)
        except OSError:
            plt.style.use('seaborn-v0_8')
            logger.warning(f"Style '{style}' not found, using 'seaborn-v0_8'")

        sns.set_palette(color_palette)

        # Store style configuration for consistent look
        self.style_config = {
            'figure_facecolor': '#FFFFFF',
            'axes_facecolor': '#F8F9FA',
            'grid_color': '#E0E0E0',
            'title_fontsize': 14,
            'label_fontsize': 11,
            'tick_fontsize': 10,
            'legend_fontsize': 10,
        }

        # Track generated figures for batch operations
        self.figures: List[plt.Figure] = []

        # Ensure date column is datetime
        if date_column in self.data.columns:
            self.data[date_column] = pd.to_datetime(self.data[date_column])

        logger.info(f"SalesVisualizer initialized with {len(data):,} records")

    def plot_monthly_trends(
        self,
        value_column: Optional[str] = None,
        aggregation: str = 'sum',
        show_trend_line: bool = True,
        show_yoy_comparison: bool = False,
        figsize: Tuple[int, int] = (14, 6),
        interactive: bool = False,
    ) -> Union[plt.Figure, Any]:
        """
        Plot monthly sales trends with optional trend line and YoY comparison.

        Creates a time series visualization showing monthly aggregated values.
        Optionally overlays a trend line (linear regression) and can display
        year-over-year comparisons for seasonality analysis.

        Args:
            value_column: Column to aggregate (defaults to amount_column)
            aggregation: Aggregation method ('sum', 'mean', 'count', 'median')
            show_trend_line: Whether to overlay a linear trend line
            show_yoy_comparison: Show year-over-year comparison
            figsize: Figure dimensions (width, height)
            interactive: Use plotly for interactive chart

        Returns:
            matplotlib Figure or plotly Figure object

        Raises:
            ValueError: If date_column is not properly formatted
        """
        value_column = value_column or self.amount_column

        # Aggregate data by month
        monthly_data = (
            self.data
            .set_index(self.date_column)
            .resample('M')[value_column]
            .agg(aggregation)
            .reset_index()
        )
        monthly_data.columns = ['month', 'value']

        if interactive and PLOTLY_AVAILABLE:
            return self._plot_monthly_trends_plotly(
                monthly_data, value_column, aggregation, show_trend_line
            )

        # Create matplotlib figure
        fig, ax = plt.subplots(figsize=figsize)

        # Main line plot
        ax.plot(
            monthly_data['month'],
            monthly_data['value'],
            marker='o',
            markersize=6,
            linewidth=2,
            color=self.CATEGORICAL_COLORS[0],
            label=f'Monthly {aggregation.title()}'
        )

        # Add trend line using numpy polyfit
        if show_trend_line and len(monthly_data) > 2:
            # Convert dates to numeric for regression
            x_numeric = np.arange(len(monthly_data))
            z = np.polyfit(x_numeric, monthly_data['value'], 1)
            p = np.poly1d(z)

            ax.plot(
                monthly_data['month'],
                p(x_numeric),
                linestyle='--',
                linewidth=2,
                color=self.CATEGORICAL_COLORS[1],
                alpha=0.7,
                label=f'Trend (slope: {z[0]:,.2f}/month)'
            )

        # Year-over-year comparison overlay
        if show_yoy_comparison:
            self._add_yoy_overlay(ax, monthly_data)

        # Formatting
        ax.set_xlabel('Month', fontsize=self.style_config['label_fontsize'])
        ax.set_ylabel(
            f'{value_column} ({aggregation})',
            fontsize=self.style_config['label_fontsize']
        )
        ax.set_title(
            f'Monthly {value_column.replace("_", " ").title()} Trend',
            fontsize=self.style_config['title_fontsize'],
            fontweight='bold'
        )

        # Format x-axis dates
        ax.xaxis.set_major_formatter(mdates.DateFormatter('%b %Y'))
        ax.xaxis.set_major_locator(mdates.MonthLocator(interval=2))
        plt.xticks(rotation=45, ha='right')

        # Add grid and legend
        ax.grid(True, alpha=0.3)
        ax.legend(loc='upper left', fontsize=self.style_config['legend_fontsize'])

        # Format y-axis with thousands separator
        ax.yaxis.set_major_formatter(
            plt.FuncFormatter(lambda x, p: f'{x:,.0f}')
        )

        plt.tight_layout()
        self.figures.append(fig)

        return fig

    def _plot_monthly_trends_plotly(
        self,
        monthly_data: pd.DataFrame,
        value_column: str,
        aggregation: str,
        show_trend_line: bool,
    ) -> Any:
        """Create interactive monthly trends plot with plotly."""
        fig = go.Figure()

        # Main line
        fig.add_trace(go.Scatter(
            x=monthly_data['month'],
            y=monthly_data['value'],
            mode='lines+markers',
            name=f'Monthly {aggregation.title()}',
            line=dict(color=self.CATEGORICAL_COLORS[0], width=2),
            marker=dict(size=8),
            hovertemplate='%{x|%b %Y}<br>Value: %{y:,.2f}<extra></extra>'
        ))

        # Trend line
        if show_trend_line and len(monthly_data) > 2:
            x_numeric = np.arange(len(monthly_data))
            z = np.polyfit(x_numeric, monthly_data['value'], 1)
            p = np.poly1d(z)

            fig.add_trace(go.Scatter(
                x=monthly_data['month'],
                y=p(x_numeric),
                mode='lines',
                name=f'Trend (slope: {z[0]:,.2f}/month)',
                line=dict(color=self.CATEGORICAL_COLORS[1], width=2, dash='dash'),
            ))

        fig.update_layout(
            title=f'Monthly {value_column.replace("_", " ").title()} Trend',
            xaxis_title='Month',
            yaxis_title=f'{value_column} ({aggregation})',
            hovermode='x unified',
            template='plotly_white',
        )

        return fig

    def _add_yoy_overlay(self, ax: plt.Axes, monthly_data: pd.DataFrame) -> None:
        """Add year-over-year comparison to existing plot."""
        monthly_data['year'] = monthly_data['month'].dt.year
        monthly_data['month_num'] = monthly_data['month'].dt.month

        years = sorted(monthly_data['year'].unique())

        if len(years) < 2:
            logger.warning("Need at least 2 years of data for YoY comparison")
            return

        # Use secondary y-axis for YoY growth rate
        ax2 = ax.twinx()

        for i, year in enumerate(years[1:], 1):
            current = monthly_data[monthly_data['year'] == year].set_index('month_num')['value']
            previous = monthly_data[monthly_data['year'] == years[i-1]].set_index('month_num')['value']

            yoy_growth = ((current - previous) / previous * 100).dropna()

            if not yoy_growth.empty:
                ax2.bar(
                    yoy_growth.index,
                    yoy_growth.values,
                    alpha=0.3,
                    color=self.CATEGORICAL_COLORS[i + 1],
                    label=f'{year} YoY Growth %'
                )

        ax2.set_ylabel('YoY Growth %', fontsize=self.style_config['label_fontsize'])
        ax2.axhline(y=0, color='gray', linestyle='-', linewidth=0.5)

    def plot_category_distribution(
        self,
        category_column: str = 'product_category',
        value_column: Optional[str] = None,
        top_n: int = 10,
        chart_type: str = 'bar',
        figsize: Tuple[int, int] = (12, 6),
        show_percentages: bool = True,
    ) -> plt.Figure:
        """
        Visualize sales distribution across categories.

        Creates bar charts or pie charts showing the breakdown of sales
        by category. Useful for identifying top-performing categories
        and understanding the product mix.

        Args:
            category_column: Column containing category labels
            value_column: Column to aggregate (defaults to amount_column)
            top_n: Number of top categories to display
            chart_type: 'bar', 'barh' (horizontal), or 'pie'
            figsize: Figure dimensions
            show_percentages: Display percentage labels on bars

        Returns:
            matplotlib Figure object
        """
        value_column = value_column or self.amount_column

        # Aggregate by category
        category_totals = (
            self.data
            .groupby(category_column)[value_column]
            .sum()
            .sort_values(ascending=False)
            .head(top_n)
        )

        # Calculate percentages
        total = category_totals.sum()
        percentages = (category_totals / total * 100).round(1)

        fig, ax = plt.subplots(figsize=figsize)

        if chart_type == 'pie':
            # Pie chart
            wedges, texts, autotexts = ax.pie(
                category_totals,
                labels=category_totals.index,
                autopct='%1.1f%%' if show_percentages else '',
                colors=self.CATEGORICAL_COLORS[:len(category_totals)],
                explode=[0.02] * len(category_totals),
                startangle=90,
            )
            ax.set_title(
                f'{value_column.replace("_", " ").title()} by {category_column.replace("_", " ").title()}',
                fontsize=self.style_config['title_fontsize'],
                fontweight='bold'
            )

        elif chart_type == 'barh':
            # Horizontal bar chart (good for long category names)
            bars = ax.barh(
                range(len(category_totals)),
                category_totals.values,
                color=self.CATEGORICAL_COLORS[:len(category_totals)]
            )
            ax.set_yticks(range(len(category_totals)))
            ax.set_yticklabels(category_totals.index)
            ax.set_xlabel(value_column.replace('_', ' ').title())
            ax.invert_yaxis()  # Highest at top

            if show_percentages:
                for i, (bar, pct) in enumerate(zip(bars, percentages)):
                    ax.text(
                        bar.get_width() + total * 0.01,
                        bar.get_y() + bar.get_height() / 2,
                        f'{pct}%',
                        va='center',
                        fontsize=self.style_config['tick_fontsize']
                    )

        else:
            # Vertical bar chart
            bars = ax.bar(
                range(len(category_totals)),
                category_totals.values,
                color=self.CATEGORICAL_COLORS[:len(category_totals)]
            )
            ax.set_xticks(range(len(category_totals)))
            ax.set_xticklabels(category_totals.index, rotation=45, ha='right')
            ax.set_ylabel(value_column.replace('_', ' ').title())

            if show_percentages:
                for bar, pct in zip(bars, percentages):
                    ax.text(
                        bar.get_x() + bar.get_width() / 2,
                        bar.get_height() + total * 0.005,
                        f'{pct}%',
                        ha='center',
                        fontsize=self.style_config['tick_fontsize']
                    )

        if chart_type != 'pie':
            ax.set_title(
                f'Top {top_n} {category_column.replace("_", " ").title()} by {value_column.replace("_", " ").title()}',
                fontsize=self.style_config['title_fontsize'],
                fontweight='bold'
            )
            ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda x, p: f'{x/1e6:.1f}M' if x >= 1e6 else f'{x/1e3:.0f}K' if x >= 1e3 else f'{x:.0f}'))

        plt.tight_layout()
        self.figures.append(fig)

        return fig

    def plot_sales_heatmap(
        self,
        x_column: str = 'day_of_week',
        y_column: str = 'hour',
        value_column: Optional[str] = None,
        aggregation: str = 'sum',
        figsize: Tuple[int, int] = (12, 8),
        cmap: str = 'YlOrRd',
    ) -> plt.Figure:
        """
        Create a heatmap showing sales patterns across two dimensions.

        Commonly used for:
        - Day of week vs hour of day (peak shopping times)
        - Month vs product category (seasonal patterns)
        - Region vs product category (geographic preferences)

        Args:
            x_column: Column for x-axis (will be pivoted)
            y_column: Column for y-axis (will be pivoted)
            value_column: Column to aggregate
            aggregation: Aggregation method
            figsize: Figure dimensions
            cmap: Colormap name

        Returns:
            matplotlib Figure object
        """
        value_column = value_column or self.amount_column

        # Create temporary columns for time-based analysis
        df_temp = self.data.copy()

        if x_column == 'day_of_week' and x_column not in df_temp.columns:
            df_temp['day_of_week'] = df_temp[self.date_column].dt.day_name()

        if y_column == 'hour' and y_column not in df_temp.columns:
            df_temp['hour'] = df_temp[self.date_column].dt.hour

        if x_column == 'month' and x_column not in df_temp.columns:
            df_temp['month'] = df_temp[self.date_column].dt.month_name()

        # Create pivot table
        pivot_data = df_temp.pivot_table(
            values=value_column,
            index=y_column,
            columns=x_column,
            aggfunc=aggregation,
            fill_value=0
        )

        # Reorder days of week if applicable
        if x_column == 'day_of_week':
            day_order = ['Monday', 'Tuesday', 'Wednesday', 'Thursday', 'Friday', 'Saturday', 'Sunday']
            pivot_data = pivot_data.reindex(columns=[d for d in day_order if d in pivot_data.columns])

        fig, ax = plt.subplots(figsize=figsize)

        # Create heatmap
        sns.heatmap(
            pivot_data,
            ax=ax,
            cmap=cmap,
            annot=True,
            fmt='.0f',
            linewidths=0.5,
            cbar_kws={'label': f'{value_column} ({aggregation})'},
            annot_kws={'size': 8}
        )

        ax.set_title(
            f'{value_column.replace("_", " ").title()} Heatmap: {y_column.replace("_", " ").title()} vs {x_column.replace("_", " ").title()}',
            fontsize=self.style_config['title_fontsize'],
            fontweight='bold'
        )

        plt.tight_layout()
        self.figures.append(fig)

        return fig

    def plot_regional_comparison(
        self,
        region_column: str = 'region',
        metrics: Optional[List[str]] = None,
        figsize: Tuple[int, int] = (14, 6),
    ) -> plt.Figure:
        """
        Compare key metrics across different regions.

        Creates a grouped bar chart comparing multiple metrics
        (total sales, average order value, transaction count, etc.)
        across geographic regions.

        Args:
            region_column: Column containing region labels
            metrics: List of columns to compare; defaults to common metrics
            figsize: Figure dimensions

        Returns:
            matplotlib Figure object
        """
        metrics = metrics or [self.amount_column, 'quantity']

        # Aggregate by region
        regional_stats = self.data.groupby(region_column).agg({
            col: 'sum' for col in metrics
        }).reset_index()

        # Normalize for comparison (z-score)
        regional_normalized = regional_stats.copy()
        for col in metrics:
            mean = regional_stats[col].mean()
            std = regional_stats[col].std()
            regional_normalized[f'{col}_norm'] = (regional_stats[col] - mean) / std if std > 0 else 0

        fig, axes = plt.subplots(1, 2, figsize=figsize)

        # Left plot: Absolute values
        x = np.arange(len(regional_stats))
        width = 0.8 / len(metrics)

        for i, metric in enumerate(metrics):
            offset = (i - len(metrics)/2 + 0.5) * width
            bars = axes[0].bar(
                x + offset,
                regional_stats[metric],
                width,
                label=metric.replace('_', ' ').title(),
                color=self.CATEGORICAL_COLORS[i]
            )

        axes[0].set_xticks(x)
        axes[0].set_xticklabels(regional_stats[region_column], rotation=45, ha='right')
        axes[0].set_title('Absolute Values by Region', fontsize=self.style_config['title_fontsize'])
        axes[0].legend()
        axes[0].yaxis.set_major_formatter(plt.FuncFormatter(lambda x, p: f'{x/1e6:.1f}M' if x >= 1e6 else f'{x/1e3:.0f}K'))

        # Right plot: Normalized comparison (radar-like horizontal bars)
        norm_cols = [f'{m}_norm' for m in metrics]
        y_positions = np.arange(len(regional_stats))

        for i, (region, row) in enumerate(regional_normalized.iterrows()):
            for j, norm_col in enumerate(norm_cols):
                axes[1].barh(
                    y_positions[i] + (j - len(norm_cols)/2 + 0.5) * 0.15,
                    row[norm_col],
                    height=0.15,
                    color=self.CATEGORICAL_COLORS[j],
                    alpha=0.8,
                    label=metrics[j].replace('_', ' ').title() if i == 0 else ''
                )

        axes[1].set_yticks(y_positions)
        axes[1].set_yticklabels(regional_stats[region_column])
        axes[1].set_xlabel('Z-Score (Normalized)')
        axes[1].set_title('Normalized Comparison', fontsize=self.style_config['title_fontsize'])
        axes[1].axvline(x=0, color='gray', linestyle='-', linewidth=0.5)
        axes[1].legend(loc='lower right')

        plt.tight_layout()
        self.figures.append(fig)

        return fig

    def plot_customer_segments(
        self,
        customer_column: str = 'customer_id',
        value_column: Optional[str] = None,
        n_segments: int = 4,
        figsize: Tuple[int, int] = (14, 5),
    ) -> plt.Figure:
        """
        Visualize customer segments based on purchase behavior.

        Creates RFM-like segmentation visualization showing:
        - Purchase frequency distribution
        - Monetary value distribution
        - Segment breakdown

        Args:
            customer_column: Column containing customer identifiers
            value_column: Column for monetary value
            n_segments: Number of segments to create
            figsize: Figure dimensions

        Returns:
            matplotlib Figure object
        """
        value_column = value_column or self.amount_column

        # Calculate customer-level metrics
        customer_metrics = self.data.groupby(customer_column).agg({
            value_column: ['sum', 'mean', 'count'],
            self.date_column: ['min', 'max']
        })
        customer_metrics.columns = ['total_spend', 'avg_order', 'order_count', 'first_order', 'last_order']
        customer_metrics = customer_metrics.reset_index()

        # Calculate recency (days since last order)
        max_date = self.data[self.date_column].max()
        customer_metrics['recency_days'] = (max_date - customer_metrics['last_order']).dt.days

        # Create simple segments based on total spend
        customer_metrics['segment'] = pd.qcut(
            customer_metrics['total_spend'],
            q=n_segments,
            labels=[f'Segment {i+1}' for i in range(n_segments)]
        )

        fig, axes = plt.subplots(1, 3, figsize=figsize)

        # Plot 1: Spend distribution by segment
        sns.boxplot(
            data=customer_metrics,
            x='segment',
            y='total_spend',
            ax=axes[0],
            palette=self.CATEGORICAL_COLORS[:n_segments]
        )
        axes[0].set_title('Total Spend by Segment')
        axes[0].set_ylabel('Total Spend')
        axes[0].yaxis.set_major_formatter(plt.FuncFormatter(lambda x, p: f'${x/1e3:.0f}K'))

        # Plot 2: Frequency distribution
        sns.boxplot(
            data=customer_metrics,
            x='segment',
            y='order_count',
            ax=axes[1],
            palette=self.CATEGORICAL_COLORS[:n_segments]
        )
        axes[1].set_title('Order Frequency by Segment')
        axes[1].set_ylabel('Number of Orders')

        # Plot 3: Segment sizes
        segment_counts = customer_metrics['segment'].value_counts().sort_index()
        axes[2].pie(
            segment_counts,
            labels=segment_counts.index,
            autopct='%1.1f%%',
            colors=self.CATEGORICAL_COLORS[:n_segments],
            startangle=90
        )
        axes[2].set_title('Segment Distribution')

        plt.tight_layout()
        self.figures.append(fig)

        return fig

    def create_executive_dashboard(
        self,
        figsize: Tuple[int, int] = (16, 12),
        save_path: Optional[str] = None,
    ) -> plt.Figure:
        """
        Generate a comprehensive executive dashboard.

        Creates a multi-panel figure containing:
        - KPI summary cards
        - Monthly trend
        - Category breakdown
        - Regional comparison

        Args:
            figsize: Dashboard dimensions
            save_path: Optional path to save the figure

        Returns:
            matplotlib Figure object
        """
        fig = plt.figure(figsize=figsize)

        # Create grid layout
        gs = fig.add_gridspec(3, 3, hspace=0.3, wspace=0.3)

        # Top row: KPI cards (spans 3 columns)
        ax_kpi = fig.add_subplot(gs[0, :])
        self._draw_kpi_cards(ax_kpi)

        # Middle row: Trend (2 cols) and Category (1 col)
        ax_trend = fig.add_subplot(gs[1, :2])
        ax_category = fig.add_subplot(gs[1, 2])

        # Bottom row: Region (2 cols) and Segment (1 col)
        ax_region = fig.add_subplot(gs[2, :2])
        ax_segment = fig.add_subplot(gs[2, 2])

        # Populate trend chart
        monthly_data = (
            self.data
            .set_index(self.date_column)
            .resample('M')[self.amount_column]
            .sum()
        )
        ax_trend.plot(monthly_data.index, monthly_data.values, marker='o', linewidth=2, color=self.CATEGORICAL_COLORS[0])
        ax_trend.fill_between(monthly_data.index, monthly_data.values, alpha=0.3, color=self.CATEGORICAL_COLORS[0])
        ax_trend.set_title('Monthly Sales Trend', fontweight='bold')
        ax_trend.set_ylabel('Sales')
        ax_trend.xaxis.set_major_formatter(mdates.DateFormatter('%b %Y'))
        ax_trend.yaxis.set_major_formatter(plt.FuncFormatter(lambda x, p: f'${x/1e6:.1f}M'))

        # Category pie chart
        if 'product_category' in self.data.columns:
            cat_data = self.data.groupby('product_category')[self.amount_column].sum().sort_values(ascending=False).head(5)
            ax_category.pie(cat_data, labels=cat_data.index, autopct='%1.0f%%', colors=self.CATEGORICAL_COLORS[:5])
            ax_category.set_title('Top 5 Categories', fontweight='bold')

        # Regional bar chart
        if 'region' in self.data.columns:
            region_data = self.data.groupby('region')[self.amount_column].sum().sort_values(ascending=False)
            ax_region.bar(region_data.index, region_data.values, color=self.CATEGORICAL_COLORS[:len(region_data)])
            ax_region.set_title('Sales by Region', fontweight='bold')
            ax_region.set_ylabel('Sales')
            ax_region.yaxis.set_major_formatter(plt.FuncFormatter(lambda x, p: f'${x/1e6:.1f}M'))

        # Customer segment distribution
        if 'customer_id' in self.data.columns:
            cust_spend = self.data.groupby('customer_id')[self.amount_column].sum()
            ax_segment.hist(cust_spend, bins=50, color=self.CATEGORICAL_COLORS[0], edgecolor='white')
            ax_segment.set_title('Customer Spend Distribution', fontweight='bold')
            ax_segment.set_xlabel('Total Spend')
            ax_segment.set_ylabel('Customers')

        # Add title to entire dashboard
        fig.suptitle(
            'Sales Analytics Executive Dashboard',
            fontsize=16,
            fontweight='bold',
            y=0.98
        )

        if save_path:
            plt.savefig(save_path, dpi=150, bbox_inches='tight', facecolor='white')
            logger.info(f"Dashboard saved to {save_path}")

        self.figures.append(fig)
        return fig

    def _draw_kpi_cards(self, ax: plt.Axes) -> None:
        """Draw KPI summary cards on the given axes."""
        ax.set_xlim(0, 10)
        ax.set_ylim(0, 2)
        ax.axis('off')

        # Calculate KPIs
        total_revenue = self.data[self.amount_column].sum()
        total_orders = len(self.data)
        avg_order_value = total_revenue / total_orders if total_orders > 0 else 0
        unique_customers = self.data['customer_id'].nunique() if 'customer_id' in self.data.columns else 0

        kpis = [
            ('Total Revenue', f'${total_revenue/1e6:.2f}M', self.CATEGORICAL_COLORS[0]),
            ('Total Orders', f'{total_orders:,}', self.CATEGORICAL_COLORS[1]),
            ('Avg Order Value', f'${avg_order_value:.2f}', self.CATEGORICAL_COLORS[2]),
            ('Unique Customers', f'{unique_customers:,}', self.CATEGORICAL_COLORS[3]),
        ]

        for i, (label, value, color) in enumerate(kpis):
            x_pos = 1.25 + i * 2.5
            # Draw card background
            rect = plt.Rectangle((x_pos - 1, 0.2), 2, 1.6, facecolor=color, alpha=0.1, edgecolor=color, linewidth=2)
            ax.add_patch(rect)
            # Add text
            ax.text(x_pos, 1.3, value, ha='center', va='center', fontsize=18, fontweight='bold', color=color)
            ax.text(x_pos, 0.6, label, ha='center', va='center', fontsize=11, color='#666666')

    def save_all_figures(
        self,
        output_dir: str,
        format: str = 'png',
        dpi: int = 150,
    ) -> List[str]:
        """
        Save all generated figures to disk.

        Args:
            output_dir: Directory to save figures
            format: Image format (png, pdf, svg)
            dpi: Resolution for raster formats

        Returns:
            List of saved file paths
        """
        output_path = Path(output_dir)
        output_path.mkdir(parents=True, exist_ok=True)

        saved_paths = []

        for i, fig in enumerate(self.figures):
            filepath = output_path / f'figure_{i+1:02d}.{format}'
            fig.savefig(filepath, dpi=dpi, bbox_inches='tight', facecolor='white')
            saved_paths.append(str(filepath))
            logger.info(f"Saved figure to {filepath}")

        return saved_paths


if __name__ == '__main__':
    # Demo: Generate visualizations with sample data
    logging.basicConfig(level=logging.INFO)

    # Create sample data
    np.random.seed(42)
    n_rows = 10000

    sample_df = pd.DataFrame({
        'transaction_id': range(n_rows),
        'transaction_date': pd.date_range('2022-01-01', periods=n_rows, freq='H'),
        'customer_id': [f'C{np.random.randint(1, 501):04d}' for _ in range(n_rows)],
        'product_category': np.random.choice(
            ['Electronics', 'Clothing', 'Home & Garden', 'Sports', 'Books'],
            n_rows
        ),
        'quantity': np.random.randint(1, 5, n_rows),
        'unit_price': np.random.uniform(20, 200, n_rows),
        'region': np.random.choice(['North', 'South', 'East', 'West'], n_rows),
    })
    sample_df['total_amount'] = sample_df['quantity'] * sample_df['unit_price']

    print("Creating visualizations...")
    viz = SalesVisualizer(sample_df)

    # Generate various plots
    viz.plot_monthly_trends()
    viz.plot_category_distribution()
    viz.plot_sales_heatmap()
    viz.plot_regional_comparison()

    print(f"\nGenerated {len(viz.figures)} figures")
    plt.show()
