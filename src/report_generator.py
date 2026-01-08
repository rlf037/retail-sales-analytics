"""
Report Generator Module

Automates the generation of analytics reports in various formats.
Combines data, visualizations, and analysis results into professional
documents suitable for stakeholder communication.

Supported output formats:
    - HTML (interactive, email-friendly)
    - PDF (print-ready)
    - Markdown (documentation)

Typical usage:
    generator = ReportGenerator(sales_df, analysis_results)
    generator.add_section('Executive Summary', summary_text)
    generator.add_visualization(monthly_trend_fig)
    generator.add_table(regional_stats_df)
    generator.generate('reports/monthly_report.html')
"""

import pandas as pd
import numpy as np
from pathlib import Path
from typing import Optional, List, Dict, Any, Union
from datetime import datetime
from dataclasses import dataclass, field
import json
import base64
from io import BytesIO
import logging

logger = logging.getLogger(__name__)


@dataclass
class ReportSection:
    """Container for a single report section."""
    title: str
    content_type: str  # 'text', 'table', 'visualization', 'metric_card'
    content: Any
    description: Optional[str] = None
    order: int = 0


class ReportGenerator:
    """
    Professional report generator for retail analytics.

    Builds structured reports from data, visualizations, and analysis
    results. Supports multiple output formats with consistent styling.

    Args:
        data: Primary DataFrame for the report
        title: Report title
        author: Report author name
        date: Report date (defaults to today)

    Attributes:
        sections: List of ReportSection objects
        metadata: Report metadata dictionary

    Example:
        >>> generator = ReportGenerator(sales_df, title="Q4 Sales Report")
        >>> generator.add_executive_summary(kpis)
        >>> generator.add_section("Regional Analysis", regional_fig)
        >>> generator.generate("reports/q4_report.html")
    """

    # CSS styling for HTML reports
    HTML_STYLES = """
    <style>
        :root {
            --primary-color: #2E86AB;
            --secondary-color: #A23B72;
            --background-color: #F8F9FA;
            --text-color: #333333;
            --border-color: #DEE2E6;
        }

        body {
            font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif;
            line-height: 1.6;
            color: var(--text-color);
            max-width: 1200px;
            margin: 0 auto;
            padding: 20px;
            background-color: #FFFFFF;
        }

        .report-header {
            text-align: center;
            padding: 30px;
            background: linear-gradient(135deg, var(--primary-color), var(--secondary-color));
            color: white;
            border-radius: 8px;
            margin-bottom: 30px;
        }

        .report-header h1 {
            margin: 0;
            font-size: 2.5em;
        }

        .report-meta {
            margin-top: 15px;
            opacity: 0.9;
        }

        .section {
            margin-bottom: 40px;
            padding: 25px;
            background: var(--background-color);
            border-radius: 8px;
            border-left: 4px solid var(--primary-color);
        }

        .section h2 {
            color: var(--primary-color);
            margin-top: 0;
            padding-bottom: 10px;
            border-bottom: 2px solid var(--border-color);
        }

        .metric-cards {
            display: grid;
            grid-template-columns: repeat(auto-fit, minmax(200px, 1fr));
            gap: 20px;
            margin: 20px 0;
        }

        .metric-card {
            background: white;
            padding: 20px;
            border-radius: 8px;
            text-align: center;
            box-shadow: 0 2px 4px rgba(0,0,0,0.1);
        }

        .metric-value {
            font-size: 2em;
            font-weight: bold;
            color: var(--primary-color);
        }

        .metric-label {
            color: #666;
            margin-top: 5px;
        }

        .metric-change {
            font-size: 0.9em;
            margin-top: 5px;
        }

        .metric-change.positive { color: #28a745; }
        .metric-change.negative { color: #dc3545; }

        table {
            width: 100%;
            border-collapse: collapse;
            margin: 20px 0;
            background: white;
        }

        th, td {
            padding: 12px;
            text-align: left;
            border-bottom: 1px solid var(--border-color);
        }

        th {
            background: var(--primary-color);
            color: white;
        }

        tr:hover {
            background: #f5f5f5;
        }

        .visualization {
            text-align: center;
            margin: 20px 0;
        }

        .visualization img {
            max-width: 100%;
            border-radius: 8px;
            box-shadow: 0 2px 8px rgba(0,0,0,0.1);
        }

        .insight-box {
            background: #E3F2FD;
            padding: 15px;
            border-radius: 8px;
            margin: 15px 0;
            border-left: 4px solid #2196F3;
        }

        .insight-box h4 {
            margin: 0 0 10px 0;
            color: #1976D2;
        }

        .footer {
            text-align: center;
            padding: 20px;
            color: #666;
            font-size: 0.9em;
            border-top: 1px solid var(--border-color);
            margin-top: 40px;
        }
    </style>
    """

    def __init__(
        self,
        data: Optional[pd.DataFrame] = None,
        title: str = "Analytics Report",
        author: str = "Analytics Team",
        date: Optional[datetime] = None,
    ):
        """Initialize the report generator."""
        self.data = data
        self.title = title
        self.author = author
        self.date = date or datetime.now()

        self.sections: List[ReportSection] = []
        self.metadata: Dict[str, Any] = {
            'title': title,
            'author': author,
            'generated_at': self.date.isoformat(),
            'data_rows': len(data) if data is not None else 0,
        }

        self._section_counter = 0

        logger.info(f"ReportGenerator initialized: '{title}'")

    def add_section(
        self,
        title: str,
        content: Any,
        content_type: str = 'auto',
        description: Optional[str] = None,
    ) -> 'ReportGenerator':
        """
        Add a section to the report.

        Automatically detects content type if not specified:
        - str -> 'text'
        - pd.DataFrame -> 'table'
        - matplotlib.Figure -> 'visualization'
        - dict with 'metrics' key -> 'metric_card'

        Args:
            title: Section title
            content: Section content
            content_type: Type of content ('text', 'table', 'visualization', 'metric_card')
            description: Optional section description

        Returns:
            self for method chaining
        """
        # Auto-detect content type
        if content_type == 'auto':
            if isinstance(content, str):
                content_type = 'text'
            elif isinstance(content, pd.DataFrame):
                content_type = 'table'
            elif hasattr(content, 'savefig'):  # matplotlib Figure
                content_type = 'visualization'
            elif isinstance(content, dict) and 'metrics' in content:
                content_type = 'metric_card'
            else:
                content_type = 'text'
                content = str(content)

        self._section_counter += 1
        section = ReportSection(
            title=title,
            content_type=content_type,
            content=content,
            description=description,
            order=self._section_counter,
        )

        self.sections.append(section)
        logger.info(f"Added section: '{title}' ({content_type})")

        return self

    def add_executive_summary(
        self,
        kpis: Dict[str, Dict[str, Any]],
        summary_text: Optional[str] = None,
    ) -> 'ReportGenerator':
        """
        Add an executive summary section with KPI cards.

        Args:
            kpis: Dictionary of KPI definitions with structure:
                  {'KPI Name': {'value': X, 'change': Y, 'format': '$'}}
            summary_text: Optional narrative summary text

        Returns:
            self for method chaining
        """
        content = {'metrics': kpis, 'summary': summary_text}

        return self.add_section(
            'Executive Summary',
            content,
            content_type='metric_card',
        )

    def add_table(
        self,
        df: pd.DataFrame,
        title: str,
        description: Optional[str] = None,
        max_rows: int = 50,
    ) -> 'ReportGenerator':
        """
        Add a data table section.

        Args:
            df: DataFrame to display
            title: Table section title
            description: Optional description
            max_rows: Maximum rows to display

        Returns:
            self for method chaining
        """
        # Truncate if needed
        if len(df) > max_rows:
            df = df.head(max_rows)
            description = (description or '') + f" (Showing first {max_rows} of {len(df)} rows)"

        return self.add_section(title, df, 'table', description)

    def add_visualization(
        self,
        figure: Any,
        title: str,
        description: Optional[str] = None,
    ) -> 'ReportGenerator':
        """
        Add a visualization section.

        Args:
            figure: Matplotlib figure or plotly figure
            title: Visualization section title
            description: Optional description

        Returns:
            self for method chaining
        """
        return self.add_section(title, figure, 'visualization', description)

    def add_insight(
        self,
        title: str,
        insight_text: str,
        supporting_data: Optional[Dict] = None,
    ) -> 'ReportGenerator':
        """
        Add an insight callout section.

        Args:
            title: Insight title
            insight_text: Main insight narrative
            supporting_data: Optional supporting metrics

        Returns:
            self for method chaining
        """
        content = {
            'type': 'insight',
            'text': insight_text,
            'data': supporting_data or {},
        }

        return self.add_section(title, content, 'insight')

    def generate(
        self,
        output_path: str,
        format: str = 'auto',
    ) -> str:
        """
        Generate the report file.

        Args:
            output_path: Path for the output file
            format: Output format ('html', 'markdown', 'auto')
                   'auto' detects from file extension

        Returns:
            Path to generated file
        """
        output_path = Path(output_path)

        # Auto-detect format from extension
        if format == 'auto':
            ext = output_path.suffix.lower()
            format = {'.html': 'html', '.htm': 'html', '.md': 'markdown'}.get(ext, 'html')

        # Create output directory if needed
        output_path.parent.mkdir(parents=True, exist_ok=True)

        # Generate content based on format
        if format == 'html':
            content = self._generate_html()
        elif format == 'markdown':
            content = self._generate_markdown()
        else:
            raise ValueError(f"Unsupported format: {format}")

        # Write to file
        output_path.write_text(content, encoding='utf-8')

        logger.info(f"Report generated: {output_path}")
        return str(output_path)

    def _generate_html(self) -> str:
        """Generate HTML report content."""
        sections_html = []

        for section in sorted(self.sections, key=lambda s: s.order):
            section_html = self._render_section_html(section)
            sections_html.append(section_html)

        html = f"""
        <!DOCTYPE html>
        <html lang="en">
        <head>
            <meta charset="UTF-8">
            <meta name="viewport" content="width=device-width, initial-scale=1.0">
            <title>{self.title}</title>
            {self.HTML_STYLES}
        </head>
        <body>
            <div class="report-header">
                <h1>{self.title}</h1>
                <div class="report-meta">
                    <span>Author: {self.author}</span> |
                    <span>Generated: {self.date.strftime('%B %d, %Y')}</span>
                </div>
            </div>

            {''.join(sections_html)}

            <div class="footer">
                <p>Report generated automatically by Analytics Pipeline</p>
                <p>Data as of {self.date.strftime('%Y-%m-%d %H:%M:%S')}</p>
            </div>
        </body>
        </html>
        """

        return html

    def _render_section_html(self, section: ReportSection) -> str:
        """Render a single section to HTML."""
        content_html = ''

        if section.content_type == 'text':
            # Plain text content
            paragraphs = section.content.split('\n\n')
            content_html = ''.join(f'<p>{p}</p>' for p in paragraphs)

        elif section.content_type == 'table':
            # DataFrame table
            df = section.content
            content_html = df.to_html(
                classes='data-table',
                index=False,
                border=0,
                na_rep='-'
            )

        elif section.content_type == 'visualization':
            # Matplotlib figure to embedded image
            fig = section.content
            content_html = self._figure_to_html(fig)

        elif section.content_type == 'metric_card':
            # KPI metric cards
            content_html = self._render_metric_cards(section.content)

        elif section.content_type == 'insight':
            # Insight callout box
            data = section.content
            content_html = f"""
            <div class="insight-box">
                <h4>Key Insight</h4>
                <p>{data.get('text', '')}</p>
            </div>
            """

        description_html = f'<p class="section-description">{section.description}</p>' if section.description else ''

        return f"""
        <div class="section">
            <h2>{section.title}</h2>
            {description_html}
            {content_html}
        </div>
        """

    def _figure_to_html(self, fig: Any) -> str:
        """Convert matplotlib figure to embedded HTML image."""
        try:
            buffer = BytesIO()
            fig.savefig(buffer, format='png', dpi=150, bbox_inches='tight', facecolor='white')
            buffer.seek(0)
            image_data = base64.b64encode(buffer.read()).decode()
            return f'<div class="visualization"><img src="data:image/png;base64,{image_data}" alt="Visualization"></div>'
        except Exception as e:
            logger.warning(f"Could not embed figure: {e}")
            return '<p class="error">Visualization could not be rendered</p>'

    def _render_metric_cards(self, content: Dict) -> str:
        """Render KPI metric cards."""
        metrics = content.get('metrics', {})
        summary = content.get('summary', '')

        cards_html = []
        for name, data in metrics.items():
            value = data.get('value', 0)
            change = data.get('change')
            fmt = data.get('format', '')

            # Format value
            if fmt == '$':
                if abs(value) >= 1e6:
                    formatted_value = f'${value/1e6:.1f}M'
                elif abs(value) >= 1e3:
                    formatted_value = f'${value/1e3:.1f}K'
                else:
                    formatted_value = f'${value:.2f}'
            elif fmt == '%':
                formatted_value = f'{value:.1f}%'
            elif fmt == ',':
                formatted_value = f'{value:,.0f}'
            else:
                formatted_value = str(value)

            # Format change
            change_html = ''
            if change is not None:
                change_class = 'positive' if change >= 0 else 'negative'
                change_symbol = '+' if change >= 0 else ''
                change_html = f'<div class="metric-change {change_class}">{change_symbol}{change:.1f}% vs prior period</div>'

            cards_html.append(f"""
            <div class="metric-card">
                <div class="metric-value">{formatted_value}</div>
                <div class="metric-label">{name}</div>
                {change_html}
            </div>
            """)

        summary_html = f'<p>{summary}</p>' if summary else ''

        return f"""
        <div class="metric-cards">
            {''.join(cards_html)}
        </div>
        {summary_html}
        """

    def _generate_markdown(self) -> str:
        """Generate Markdown report content."""
        lines = [
            f'# {self.title}',
            '',
            f'**Author:** {self.author}',
            f'**Generated:** {self.date.strftime("%B %d, %Y")}',
            '',
            '---',
            '',
        ]

        for section in sorted(self.sections, key=lambda s: s.order):
            lines.append(f'## {section.title}')
            lines.append('')

            if section.description:
                lines.append(f'*{section.description}*')
                lines.append('')

            if section.content_type == 'text':
                lines.append(section.content)

            elif section.content_type == 'table':
                lines.append(section.content.to_markdown(index=False))

            elif section.content_type == 'metric_card':
                metrics = section.content.get('metrics', {})
                for name, data in metrics.items():
                    value = data.get('value', 0)
                    change = data.get('change')
                    lines.append(f'- **{name}:** {value}' + (f' ({change:+.1f}%)' if change else ''))

            lines.append('')

        lines.extend([
            '---',
            '',
            f'*Report generated automatically on {self.date.strftime("%Y-%m-%d %H:%M:%S")}*',
        ])

        return '\n'.join(lines)


if __name__ == '__main__':
    # Demonstration
    logging.basicConfig(level=logging.INFO)

    import matplotlib.pyplot as plt

    # Create sample data
    sample_df = pd.DataFrame({
        'Region': ['North', 'South', 'East', 'West'],
        'Sales': [125000, 98000, 145000, 112000],
        'Orders': [1250, 980, 1450, 1120],
    })

    # Create sample visualization
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.bar(sample_df['Region'], sample_df['Sales'])
    ax.set_ylabel('Sales ($)')
    ax.set_title('Sales by Region')

    # Build report
    generator = ReportGenerator(
        data=sample_df,
        title="Q4 2024 Sales Report",
        author="Analytics Team"
    )

    # Add sections
    generator.add_executive_summary({
        'Total Revenue': {'value': 480000, 'change': 12.5, 'format': '$'},
        'Total Orders': {'value': 4800, 'change': 8.3, 'format': ','},
        'Avg Order Value': {'value': 100, 'change': 3.8, 'format': '$'},
    }, summary_text="Strong Q4 performance driven by holiday season sales.")

    generator.add_section(
        "Overview",
        "This report provides a comprehensive analysis of sales performance across regions."
    )

    generator.add_visualization(fig, "Regional Sales Distribution")

    generator.add_table(sample_df, "Sales by Region", "Summary of regional performance")

    # Generate report
    output_path = generator.generate("sample_report.html")
    print(f"Report generated: {output_path}")

    plt.close(fig)
