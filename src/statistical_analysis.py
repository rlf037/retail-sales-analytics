"""
Statistical Analysis Module

Provides statistical testing and analysis functions for retail sales data.
Implements common hypothesis tests, correlation analysis, and distribution
fitting techniques used in retail analytics.

The StatisticalAnalyzer class supports:
    - Hypothesis testing (t-tests, chi-square, ANOVA)
    - Correlation analysis with significance testing
    - Distribution fitting and goodness-of-fit tests
    - Time series decomposition
    - A/B test analysis

Typical usage:
    analyzer = StatisticalAnalyzer(sales_df)
    results = analyzer.compare_groups('region', 'total_amount')
    correlations = analyzer.correlation_matrix(['amount', 'quantity', 'price'])
"""

import pandas as pd
import numpy as np
from scipy import stats
from scipy.stats import (
    ttest_ind, mannwhitneyu, chi2_contingency,
    f_oneway, pearsonr, spearmanr, shapiro,
    normaltest, kstest
)
from typing import Optional, List, Dict, Tuple, Union, Any
from dataclasses import dataclass, field
from enum import Enum
import logging
import warnings

# Optional imports for advanced analysis
try:
    from statsmodels.tsa.seasonal import seasonal_decompose
    from statsmodels.stats.proportion import proportions_ztest
    from statsmodels.stats.power import TTestIndPower
    STATSMODELS_AVAILABLE = True
except ImportError:
    STATSMODELS_AVAILABLE = False

logger = logging.getLogger(__name__)


class TestType(Enum):
    """Enumeration of available statistical tests."""
    TTEST_IND = "independent_t_test"
    TTEST_PAIRED = "paired_t_test"
    MANNWHITNEY = "mann_whitney_u"
    ANOVA = "one_way_anova"
    CHI_SQUARE = "chi_square"
    PEARSON = "pearson_correlation"
    SPEARMAN = "spearman_correlation"


@dataclass
class TestResult:
    """
    Container for statistical test results.

    Provides a standardized format for all test outputs,
    including test statistics, p-values, and interpretation.
    """
    test_name: str
    test_statistic: float
    p_value: float
    alpha: float = 0.05
    effect_size: Optional[float] = None
    confidence_interval: Optional[Tuple[float, float]] = None
    sample_sizes: Dict[str, int] = field(default_factory=dict)
    additional_info: Dict[str, Any] = field(default_factory=dict)

    @property
    def is_significant(self) -> bool:
        """Check if the result is statistically significant."""
        return self.p_value < self.alpha

    @property
    def interpretation(self) -> str:
        """Generate human-readable interpretation of the result."""
        significance = "statistically significant" if self.is_significant else "not statistically significant"
        effect_desc = ""

        if self.effect_size is not None:
            if abs(self.effect_size) < 0.2:
                effect_desc = " with negligible effect size"
            elif abs(self.effect_size) < 0.5:
                effect_desc = " with small effect size"
            elif abs(self.effect_size) < 0.8:
                effect_desc = " with medium effect size"
            else:
                effect_desc = " with large effect size"

        return f"Result is {significance} (p={self.p_value:.4f}, α={self.alpha}){effect_desc}"

    def to_dict(self) -> Dict[str, Any]:
        """Convert result to dictionary for serialization."""
        return {
            'test_name': self.test_name,
            'test_statistic': self.test_statistic,
            'p_value': self.p_value,
            'is_significant': self.is_significant,
            'effect_size': self.effect_size,
            'confidence_interval': self.confidence_interval,
            'interpretation': self.interpretation,
            **self.additional_info,
        }


class StatisticalAnalyzer:
    """
    Statistical analysis toolkit for retail sales data.

    Provides methods for hypothesis testing, correlation analysis,
    and distribution analysis commonly used in retail analytics.

    Args:
        data: DataFrame containing sales data
        alpha: Default significance level for hypothesis tests

    Attributes:
        data: The sales DataFrame
        alpha: Significance level for tests
        results_history: List of TestResult objects from all analyses

    Example:
        >>> analyzer = StatisticalAnalyzer(sales_df, alpha=0.05)
        >>> result = analyzer.compare_groups('region', 'total_amount')
        >>> print(result.interpretation)
        >>> corr_matrix = analyzer.correlation_matrix()
    """

    def __init__(self, data: pd.DataFrame, alpha: float = 0.05):
        """Initialize the analyzer with data and significance level."""
        self.data = data.copy()
        self.alpha = alpha
        self.results_history: List[TestResult] = []

        logger.info(f"StatisticalAnalyzer initialized with {len(data):,} rows, α={alpha}")

    def compare_groups(
        self,
        group_column: str,
        value_column: str,
        test_type: str = 'auto',
        alternative: str = 'two-sided',
    ) -> TestResult:
        """
        Compare means/distributions between groups.

        Automatically selects appropriate test based on:
        - Number of groups (2 -> t-test, >2 -> ANOVA)
        - Data normality (parametric vs non-parametric)

        Args:
            group_column: Column defining the groups to compare
            value_column: Numeric column to compare across groups
            test_type: 'auto', 'ttest', 'mannwhitney', or 'anova'
            alternative: 'two-sided', 'greater', or 'less'

        Returns:
            TestResult with test statistics and interpretation

        Raises:
            ValueError: If columns don't exist or data is invalid
        """
        # Validate inputs
        if group_column not in self.data.columns:
            raise ValueError(f"Group column '{group_column}' not found")
        if value_column not in self.data.columns:
            raise ValueError(f"Value column '{value_column}' not found")

        # Get groups
        groups = self.data.groupby(group_column)[value_column].apply(list).to_dict()
        n_groups = len(groups)

        if n_groups < 2:
            raise ValueError(f"Need at least 2 groups, found {n_groups}")

        group_names = list(groups.keys())
        group_data = [np.array(groups[g]) for g in group_names]

        # Remove NaN values
        group_data = [g[~np.isnan(g)] for g in group_data]
        sample_sizes = {str(name): len(data) for name, data in zip(group_names, group_data)}

        logger.info(f"Comparing {n_groups} groups: {group_names}")

        # Auto-select test type
        if test_type == 'auto':
            if n_groups == 2:
                # Check normality of both groups
                is_normal = all(self._check_normality(g)[0] for g in group_data if len(g) >= 8)
                test_type = 'ttest' if is_normal else 'mannwhitney'
            else:
                test_type = 'anova'

        # Run the appropriate test
        if test_type == 'ttest':
            result = self._run_ttest(group_data[0], group_data[1], alternative)
        elif test_type == 'mannwhitney':
            result = self._run_mannwhitney(group_data[0], group_data[1], alternative)
        elif test_type == 'anova':
            result = self._run_anova(group_data)
        else:
            raise ValueError(f"Unknown test type: {test_type}")

        result.sample_sizes = sample_sizes
        result.additional_info['groups'] = group_names

        # Add descriptive statistics
        result.additional_info['group_means'] = {
            str(name): np.mean(data) for name, data in zip(group_names, group_data)
        }
        result.additional_info['group_stds'] = {
            str(name): np.std(data) for name, data in zip(group_names, group_data)
        }

        self.results_history.append(result)
        return result

    def _run_ttest(
        self,
        group1: np.ndarray,
        group2: np.ndarray,
        alternative: str,
    ) -> TestResult:
        """Run independent samples t-test."""
        stat, p_value = ttest_ind(group1, group2, alternative=alternative)

        # Calculate Cohen's d effect size
        pooled_std = np.sqrt(
            ((len(group1) - 1) * np.var(group1) + (len(group2) - 1) * np.var(group2))
            / (len(group1) + len(group2) - 2)
        )
        effect_size = (np.mean(group1) - np.mean(group2)) / pooled_std if pooled_std > 0 else 0

        # Calculate confidence interval for difference in means
        se = np.sqrt(np.var(group1)/len(group1) + np.var(group2)/len(group2))
        diff_mean = np.mean(group1) - np.mean(group2)
        ci = (diff_mean - 1.96 * se, diff_mean + 1.96 * se)

        return TestResult(
            test_name=TestType.TTEST_IND.value,
            test_statistic=stat,
            p_value=p_value,
            alpha=self.alpha,
            effect_size=effect_size,
            confidence_interval=ci,
        )

    def _run_mannwhitney(
        self,
        group1: np.ndarray,
        group2: np.ndarray,
        alternative: str,
    ) -> TestResult:
        """Run Mann-Whitney U test (non-parametric)."""
        stat, p_value = mannwhitneyu(group1, group2, alternative=alternative)

        # Calculate rank-biserial correlation as effect size
        n1, n2 = len(group1), len(group2)
        effect_size = 1 - (2 * stat) / (n1 * n2)

        return TestResult(
            test_name=TestType.MANNWHITNEY.value,
            test_statistic=stat,
            p_value=p_value,
            alpha=self.alpha,
            effect_size=effect_size,
        )

    def _run_anova(self, groups: List[np.ndarray]) -> TestResult:
        """Run one-way ANOVA."""
        stat, p_value = f_oneway(*groups)

        # Calculate eta-squared as effect size
        # Sum of squares between groups / total sum of squares
        grand_mean = np.mean(np.concatenate(groups))
        ss_between = sum(len(g) * (np.mean(g) - grand_mean)**2 for g in groups)
        ss_total = sum(np.sum((g - grand_mean)**2) for g in groups)
        effect_size = ss_between / ss_total if ss_total > 0 else 0

        return TestResult(
            test_name=TestType.ANOVA.value,
            test_statistic=stat,
            p_value=p_value,
            alpha=self.alpha,
            effect_size=effect_size,
            additional_info={'n_groups': len(groups)},
        )

    def correlation_matrix(
        self,
        columns: Optional[List[str]] = None,
        method: str = 'pearson',
        include_pvalues: bool = True,
    ) -> Dict[str, pd.DataFrame]:
        """
        Compute correlation matrix with optional p-values.

        Args:
            columns: Columns to include; defaults to all numeric columns
            method: 'pearson' or 'spearman'
            include_pvalues: Whether to compute p-values for each correlation

        Returns:
            Dictionary with 'correlations' and optionally 'pvalues' DataFrames
        """
        # Select numeric columns
        if columns is None:
            columns = self.data.select_dtypes(include=[np.number]).columns.tolist()

        subset = self.data[columns].dropna()

        if method == 'pearson':
            corr_matrix = subset.corr(method='pearson')
            corr_func = pearsonr
        elif method == 'spearman':
            corr_matrix = subset.corr(method='spearman')
            corr_func = spearmanr
        else:
            raise ValueError(f"Unknown method: {method}")

        result = {'correlations': corr_matrix}

        # Compute p-values matrix
        if include_pvalues:
            n_cols = len(columns)
            pvalues = pd.DataFrame(
                np.zeros((n_cols, n_cols)),
                index=columns,
                columns=columns
            )

            for i, col1 in enumerate(columns):
                for j, col2 in enumerate(columns):
                    if i != j:
                        _, pval = corr_func(subset[col1], subset[col2])
                        pvalues.iloc[i, j] = pval
                    else:
                        pvalues.iloc[i, j] = 0

            result['pvalues'] = pvalues

        logger.info(f"Computed {method} correlation matrix for {len(columns)} columns")
        return result

    def test_correlation(
        self,
        column1: str,
        column2: str,
        method: str = 'pearson',
    ) -> TestResult:
        """
        Test correlation between two numeric variables.

        Args:
            column1: First variable
            column2: Second variable
            method: 'pearson' or 'spearman'

        Returns:
            TestResult with correlation coefficient and p-value
        """
        valid_data = self.data[[column1, column2]].dropna()

        if method == 'pearson':
            stat, p_value = pearsonr(valid_data[column1], valid_data[column2])
            test_name = TestType.PEARSON.value
        else:
            stat, p_value = spearmanr(valid_data[column1], valid_data[column2])
            test_name = TestType.SPEARMAN.value

        result = TestResult(
            test_name=test_name,
            test_statistic=stat,
            p_value=p_value,
            alpha=self.alpha,
            effect_size=stat,  # Correlation coefficient is the effect size
            sample_sizes={'n': len(valid_data)},
        )

        self.results_history.append(result)
        return result

    def chi_square_test(
        self,
        column1: str,
        column2: str,
    ) -> TestResult:
        """
        Perform chi-square test of independence between two categorical variables.

        Args:
            column1: First categorical variable
            column2: Second categorical variable

        Returns:
            TestResult with chi-square statistic and p-value
        """
        # Create contingency table
        contingency = pd.crosstab(self.data[column1], self.data[column2])

        chi2, p_value, dof, expected = chi2_contingency(contingency)

        # Calculate Cramer's V as effect size
        n = contingency.sum().sum()
        min_dim = min(contingency.shape) - 1
        cramers_v = np.sqrt(chi2 / (n * min_dim)) if min_dim > 0 else 0

        result = TestResult(
            test_name=TestType.CHI_SQUARE.value,
            test_statistic=chi2,
            p_value=p_value,
            alpha=self.alpha,
            effect_size=cramers_v,
            additional_info={
                'degrees_of_freedom': dof,
                'contingency_table': contingency.to_dict(),
            }
        )

        self.results_history.append(result)
        return result

    def _check_normality(
        self,
        data: np.ndarray,
        test: str = 'shapiro',
    ) -> Tuple[bool, float]:
        """
        Check if data follows a normal distribution.

        Args:
            data: Array of values to test
            test: 'shapiro' or 'normaltest'

        Returns:
            Tuple of (is_normal, p_value)
        """
        if len(data) < 8:
            # Not enough data for normality test
            return True, 1.0

        if len(data) > 5000:
            # Sample for large datasets (Shapiro-Wilk limit)
            data = np.random.choice(data, 5000, replace=False)

        try:
            if test == 'shapiro':
                stat, p_value = shapiro(data)
            else:
                stat, p_value = normaltest(data)

            return p_value > self.alpha, p_value
        except Exception as e:
            logger.warning(f"Normality test failed: {e}")
            return True, 1.0

    def test_normality(
        self,
        column: str,
        test: str = 'shapiro',
    ) -> Dict[str, Any]:
        """
        Test if a column follows a normal distribution.

        Args:
            column: Column to test
            test: 'shapiro', 'normaltest', or 'ks'

        Returns:
            Dictionary with test results and descriptive statistics
        """
        data = self.data[column].dropna().values

        if test == 'shapiro':
            stat, p_value = shapiro(data[:5000])  # Limit for large samples
            test_name = "Shapiro-Wilk"
        elif test == 'normaltest':
            stat, p_value = normaltest(data)
            test_name = "D'Agostino-Pearson"
        elif test == 'ks':
            # Kolmogorov-Smirnov test against normal distribution
            standardized = (data - np.mean(data)) / np.std(data)
            stat, p_value = kstest(standardized, 'norm')
            test_name = "Kolmogorov-Smirnov"
        else:
            raise ValueError(f"Unknown test: {test}")

        is_normal = p_value > self.alpha

        return {
            'test_name': test_name,
            'statistic': stat,
            'p_value': p_value,
            'is_normal': is_normal,
            'alpha': self.alpha,
            'sample_size': len(data),
            'skewness': float(stats.skew(data)),
            'kurtosis': float(stats.kurtosis(data)),
            'interpretation': f"Data {'appears' if is_normal else 'does not appear'} to be normally distributed (p={p_value:.4f})"
        }

    def ab_test_analysis(
        self,
        group_column: str,
        metric_column: str,
        control_group: str,
        treatment_group: str,
        metric_type: str = 'continuous',
    ) -> Dict[str, Any]:
        """
        Perform A/B test analysis.

        Provides comprehensive A/B test results including:
        - Statistical significance
        - Effect size
        - Confidence intervals
        - Sample size adequacy
        - Power analysis (if statsmodels available)

        Args:
            group_column: Column identifying control/treatment groups
            metric_column: The metric to compare
            control_group: Label for control group
            treatment_group: Label for treatment group
            metric_type: 'continuous' or 'proportion'

        Returns:
            Dictionary with comprehensive A/B test results
        """
        # Filter to relevant groups
        control_data = self.data[self.data[group_column] == control_group][metric_column].dropna()
        treatment_data = self.data[self.data[group_column] == treatment_group][metric_column].dropna()

        n_control = len(control_data)
        n_treatment = len(treatment_data)

        results = {
            'control_group': control_group,
            'treatment_group': treatment_group,
            'n_control': n_control,
            'n_treatment': n_treatment,
        }

        if metric_type == 'continuous':
            # Continuous metric analysis
            control_mean = control_data.mean()
            treatment_mean = treatment_data.mean()
            control_std = control_data.std()
            treatment_std = treatment_data.std()

            # Relative lift
            lift = (treatment_mean - control_mean) / control_mean * 100 if control_mean != 0 else 0

            results.update({
                'control_mean': control_mean,
                'treatment_mean': treatment_mean,
                'control_std': control_std,
                'treatment_std': treatment_std,
                'absolute_difference': treatment_mean - control_mean,
                'relative_lift_pct': lift,
            })

            # Run t-test
            test_result = self._run_ttest(
                control_data.values,
                treatment_data.values,
                'two-sided'
            )

        else:
            # Proportion metric analysis
            control_successes = control_data.sum()
            treatment_successes = treatment_data.sum()
            control_rate = control_successes / n_control
            treatment_rate = treatment_successes / n_treatment

            lift = (treatment_rate - control_rate) / control_rate * 100 if control_rate != 0 else 0

            results.update({
                'control_rate': control_rate,
                'treatment_rate': treatment_rate,
                'control_successes': int(control_successes),
                'treatment_successes': int(treatment_successes),
                'relative_lift_pct': lift,
            })

            # Run proportion z-test
            if STATSMODELS_AVAILABLE:
                count = np.array([treatment_successes, control_successes])
                nobs = np.array([n_treatment, n_control])
                stat, p_value = proportions_ztest(count, nobs)

                test_result = TestResult(
                    test_name='proportions_z_test',
                    test_statistic=stat,
                    p_value=p_value,
                    alpha=self.alpha,
                )
            else:
                # Fallback to chi-square
                contingency = pd.crosstab(
                    self.data[group_column],
                    self.data[metric_column]
                )
                chi2, p_value, _, _ = chi2_contingency(contingency)

                test_result = TestResult(
                    test_name='chi_square',
                    test_statistic=chi2,
                    p_value=p_value,
                    alpha=self.alpha,
                )

        # Add test results
        results.update({
            'test_name': test_result.test_name,
            'test_statistic': test_result.test_statistic,
            'p_value': test_result.p_value,
            'is_significant': test_result.is_significant,
            'effect_size': test_result.effect_size,
            'confidence_interval': test_result.confidence_interval,
        })

        # Add power analysis if available
        if STATSMODELS_AVAILABLE and metric_type == 'continuous':
            try:
                power_analysis = TTestIndPower()
                achieved_power = power_analysis.solve_power(
                    effect_size=abs(test_result.effect_size) if test_result.effect_size else 0.2,
                    nobs1=n_control,
                    ratio=n_treatment / n_control,
                    alpha=self.alpha,
                )
                results['statistical_power'] = achieved_power
            except Exception:
                pass

        # Interpretation
        if test_result.is_significant:
            direction = "increase" if results.get('relative_lift_pct', 0) > 0 else "decrease"
            results['interpretation'] = (
                f"Statistically significant {direction} of {abs(results.get('relative_lift_pct', 0)):.1f}% "
                f"(p={test_result.p_value:.4f})"
            )
        else:
            results['interpretation'] = (
                f"No statistically significant difference detected (p={test_result.p_value:.4f})"
            )

        return results

    def seasonal_decomposition(
        self,
        date_column: str,
        value_column: str,
        period: int = 7,
        model: str = 'additive',
    ) -> Dict[str, pd.Series]:
        """
        Decompose time series into trend, seasonal, and residual components.

        Requires statsmodels. Falls back to simple moving average if unavailable.

        Args:
            date_column: Column with dates
            value_column: Column with values
            period: Seasonal period (e.g., 7 for weekly, 12 for monthly)
            model: 'additive' or 'multiplicative'

        Returns:
            Dictionary with 'trend', 'seasonal', 'residual' series
        """
        # Prepare time series
        ts_data = self.data.set_index(date_column)[value_column].sort_index()

        # Resample to regular frequency if needed
        ts_data = ts_data.resample('D').sum()
        ts_data = ts_data.interpolate()

        if STATSMODELS_AVAILABLE:
            try:
                decomposition = seasonal_decompose(
                    ts_data,
                    model=model,
                    period=period,
                    extrapolate_trend='freq'
                )
                return {
                    'observed': decomposition.observed,
                    'trend': decomposition.trend,
                    'seasonal': decomposition.seasonal,
                    'residual': decomposition.resid,
                }
            except Exception as e:
                logger.warning(f"Seasonal decomposition failed: {e}")

        # Fallback: Simple decomposition using moving averages
        trend = ts_data.rolling(window=period, center=True).mean()
        detrended = ts_data - trend
        seasonal = detrended.groupby(detrended.index.dayofweek).transform('mean')
        residual = ts_data - trend - seasonal

        return {
            'observed': ts_data,
            'trend': trend,
            'seasonal': seasonal,
            'residual': residual,
        }

    def get_results_summary(self) -> pd.DataFrame:
        """Get a summary DataFrame of all test results."""
        if not self.results_history:
            return pd.DataFrame()

        records = [r.to_dict() for r in self.results_history]
        return pd.DataFrame(records)


if __name__ == '__main__':
    # Demonstration of statistical analysis
    logging.basicConfig(level=logging.INFO)

    # Create sample data
    np.random.seed(42)
    n_rows = 2000

    sample_df = pd.DataFrame({
        'transaction_date': pd.date_range('2023-01-01', periods=n_rows, freq='4H'),
        'region': np.random.choice(['North', 'South', 'East', 'West'], n_rows),
        'product_category': np.random.choice(['Electronics', 'Clothing', 'Home'], n_rows),
        'quantity': np.random.poisson(3, n_rows),
        'total_amount': np.concatenate([
            np.random.normal(100, 20, n_rows // 2),  # North/South
            np.random.normal(120, 25, n_rows // 2),  # East/West
        ]),
        'is_converted': np.random.binomial(1, 0.15, n_rows),
    })

    print("Statistical Analysis Demo")
    print("=" * 50)

    analyzer = StatisticalAnalyzer(sample_df)

    # Compare regions
    print("\n1. Comparing total_amount across regions:")
    result = analyzer.compare_groups('region', 'total_amount')
    print(f"   Test: {result.test_name}")
    print(f"   p-value: {result.p_value:.4f}")
    print(f"   {result.interpretation}")

    # Correlation analysis
    print("\n2. Correlation Matrix:")
    corr_results = analyzer.correlation_matrix(['quantity', 'total_amount'])
    print(corr_results['correlations'])

    # Normality test
    print("\n3. Normality Test for total_amount:")
    normality = analyzer.test_normality('total_amount')
    print(f"   {normality['interpretation']}")

    # Chi-square test
    print("\n4. Chi-Square Test (region vs product_category):")
    chi_result = analyzer.chi_square_test('region', 'product_category')
    print(f"   p-value: {chi_result.p_value:.4f}")
    print(f"   Cramer's V: {chi_result.effect_size:.4f}")
