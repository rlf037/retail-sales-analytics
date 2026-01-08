# Retail Sales Analytics

A comprehensive data analysis project for exploring, visualizing, and deriving insights from retail sales data. This project demonstrates professional-grade exploratory data analysis (EDA), statistical analysis, and visualization techniques commonly used in retail analytics.

## Project Overview

This project analyzes synthetic retail sales data to uncover:
- Sales trends and seasonality patterns
- Customer segmentation insights
- Product performance metrics
- Regional sales distribution
- Time-series forecasting indicators

## Project Structure

```
retail-sales-analytics/
├── README.md
├── requirements.txt
├── setup.py
├── src/
│   ├── __init__.py
│   ├── data_loader.py          # Data ingestion utilities
│   ├── data_cleaner.py         # Data preprocessing and cleaning
│   ├── feature_engineering.py  # Feature creation and transformation
│   ├── visualizations.py       # Plotting and visualization functions
│   ├── statistical_analysis.py # Statistical tests and analysis
│   └── report_generator.py     # Automated report generation
├── data/
│   ├── raw/                    # Original, immutable data
│   ├── processed/              # Cleaned, transformed data
│   └── external/               # External reference data
├── notebooks/
│   ├── 01_data_exploration.ipynb
│   ├── 02_data_cleaning.ipynb
│   ├── 03_eda_visualization.ipynb
│   └── 04_statistical_analysis.ipynb
├── tests/
│   ├── __init__.py
│   ├── test_data_loader.py
│   ├── test_data_cleaner.py
│   └── test_visualizations.py
└── docs/
    ├── data_dictionary.md
    └── analysis_methodology.md
```

## Installation

### Prerequisites
- Python 3.9+
- pip or conda package manager

### Setup

1. Clone the repository:
```bash
git clone https://github.com/rlf037/retail-sales-analytics.git
cd retail-sales-analytics
```

2. Create and activate a virtual environment:
```bash
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
```

3. Install dependencies:
```bash
pip install -r requirements.txt
```

4. Install the package in development mode:
```bash
pip install -e .
```

## Usage

### Quick Start

```python
from src.data_loader import RetailDataLoader
from src.visualizations import SalesVisualizer

# Load and prepare data
loader = RetailDataLoader()
df = loader.load_sales_data('data/raw/sales_data.csv')

# Generate visualizations
viz = SalesVisualizer(df)
viz.plot_monthly_trends()
viz.plot_category_distribution()
```

### Running the Analysis Pipeline

```bash
python -m src.main --config configs/analysis_config.yaml
```

### Jupyter Notebooks

Launch Jupyter and explore the notebooks in order:
```bash
jupyter notebook notebooks/
```

## Key Features

### Data Processing
- Automated data validation and quality checks
- Configurable missing value imputation strategies
- Outlier detection using IQR and Z-score methods
- Date/time feature extraction

### Visualizations
- Interactive time-series plots with Plotly
- Geographic sales heatmaps
- Customer cohort analysis charts
- Product affinity matrices

### Statistical Analysis
- Hypothesis testing for A/B experiments
- Correlation analysis with significance testing
- Seasonal decomposition (STL)
- Distribution fitting and goodness-of-fit tests

## Data Sources

This project uses synthetic retail data generated to mimic real-world patterns. The data includes:
- Transaction records (500K+ rows)
- Product catalog (1,000+ SKUs)
- Customer demographics
- Store location data

See `docs/data_dictionary.md` for detailed field descriptions.

## Configuration

Analysis parameters can be customized via YAML configuration files in the `configs/` directory. Key settings include:
- Date range filters
- Aggregation granularity
- Visualization themes
- Statistical test parameters

## Testing

Run the test suite:
```bash
pytest tests/ -v --cov=src
```

## Contributing

1. Fork the repository
2. Create a feature branch (`git checkout -b feature/new-analysis`)
3. Commit your changes (`git commit -am 'Add new analysis module'`)
4. Push to the branch (`git push origin feature/new-analysis`)
5. Open a Pull Request

## License

This project is licensed under the MIT License - see the LICENSE file for details.

## Acknowledgments

- Inspired by real-world retail analytics challenges
- Built with the PyData ecosystem
- Visualization patterns adapted from Edward Tufte's principles
