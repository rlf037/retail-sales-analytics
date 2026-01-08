"""
Retail Sales Analytics Package

A comprehensive toolkit for analyzing retail sales data, providing utilities
for data loading, cleaning, visualization, and statistical analysis.

Modules:
    data_loader: Functions for loading and validating sales data
    data_cleaner: Data preprocessing and cleaning utilities
    feature_engineering: Feature creation and transformation
    visualizations: Plotting and visualization functions
    statistical_analysis: Statistical tests and analysis tools
    report_generator: Automated report generation

Example usage:
    >>> from src import RetailDataLoader, SalesVisualizer
    >>> loader = RetailDataLoader()
    >>> data = loader.load_sales_data('path/to/data.csv')
    >>> viz = SalesVisualizer(data)
    >>> viz.plot_monthly_trends()
"""

__version__ = "1.0.0"
__author__ = "Data Analytics Team"

from .data_loader import RetailDataLoader
from .data_cleaner import DataCleaner
from .feature_engineering import FeatureEngineer
from .visualizations import SalesVisualizer
from .statistical_analysis import StatisticalAnalyzer

__all__ = [
    "RetailDataLoader",
    "DataCleaner",
    "FeatureEngineer",
    "SalesVisualizer",
    "StatisticalAnalyzer",
]
