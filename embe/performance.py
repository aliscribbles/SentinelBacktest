"""
Performance analytics and tear sheet generation for EMBE.

Computes key risk-adjusted metrics and generates professional-grade
visual reports (matplotlib + optional Plotly).
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from typing import Dict, Optional

from embe.config import cfg

try:
    import plotly.graph_objects as go
    from plotly.subplots import make_subplots
    HAS_PLOTLY = True
except ImportError:
    HAS_PLOTLY = False


class PerformanceTearSheet:
    """
    Generates a professional tear sheet from a backtest equity curve.

    Metrics
    -------
    - Sharpe Ratio (annualized): (mean(R − Rf) / std(R)) × √252
    - Sortino Ratio (annualized): (mean(R − Rf) / downside_std) × √252
    - Max Drawdown: maximum peak-to-trough decline
    - CAGR: Compound Annual Growth Rate
    - Win Rate: fraction of profitable trades
    - Profit Factor: gross profits / gross losses
    - Total Return: final equity / initial equity − 1

    Parameters
    ----------
    equity_curve : pd.DataFrame
        Must have a 'total' column and 'returns' column.
        As produced by NaivePortfolio.get_equity_curve().
    trade_log : pd.DataFrame, optional
        Trade log for win rate and profit factor.
    risk_free_rate : float
        Annual risk-free rate (default: 0.02 = 2%).
    """

    def __init__(self, equity_curve: pd.DataFrame,
                 trade_log: Optional[pd.DataFrame] = None,
                 risk_free_rate: float = None):
        self.equity = equity_curve
        self.trade_log = trade_log
        self.risk_free_rate = risk_free_rate if risk_free_rate is not None else cfg.RISK_FREE_RATE

        # Daily risk-free rate
        self._rf_daily = (1 + self.risk_free_rate) ** (1 / cfg.TRADING_DAYS) - 1

        # Clean returns series
        self.returns = self.equity['returns'].dropna()

    def calculate_sharpe_ratio(self) -> float:
        """
        Annualized Sharpe Ratio.

        Sharpe = (mean(R − Rf) / std(R)) × √252
        """
        if len(self.returns) < 2 or self.returns.std() == 0:
            return 0.0

        excess = self.returns - self._rf_daily
        return (excess.mean() / excess.std()) * np.sqrt(cfg.TRADING_DAYS)

    def calculate_sortino_ratio(self) -> float:
        """
        Annualized Sortino Ratio — penalizes only downside volatility.

        Sortino = (mean(R − Rf) / downside_std) × √252
        """
        if len(self.returns) < 2:
            return 0.0

        excess = self.returns - self._rf_daily
        downside = excess[excess < 0]

        if len(downside) == 0 or downside.std() == 0:
            return float('inf') if excess.mean() > 0 else 0.0

        return (excess.mean() / downside.std()) * np.sqrt(cfg.TRADING_DAYS)

    def calculate_max_drawdown(self) -> float:
        """
        Maximum peak-to-trough decline in the equity curve.

        Returns
        -------
        float
            Max drawdown as a negative fraction (e.g., -0.15 = -15%).
        """
        if 'total' not in self.equity.columns or len(self.equity) < 2:
            return 0.0

        total = self.equity['total']
        rolling_max = total.cummax()
        drawdown = (total - rolling_max) / rolling_max
        return drawdown.min()

    def calculate_cagr(self) -> float:
        """
        Compound Annual Growth Rate.

        CAGR = (final / initial) ^ (252 / N) − 1
        """
        if len(self.equity) < 2:
            return 0.0

        total = self.equity['total']
        initial = total.iloc[0]
        final = total.iloc[-1]
        n_days = len(self.equity)

        if initial <= 0 or n_days <= 1:
            return 0.0

        return (final / initial) ** (cfg.TRADING_DAYS / n_days) - 1

    def calculate_win_rate(self) -> float:
        """
        Win rate from the trade log.
        Requires paired buy/sell trades to compute P&L per trade.
        """
        if self.trade_log is None or self.trade_log.empty:
            return 0.0

        # Simple: count periods with positive returns
        if len(self.returns) == 0:
            return 0.0

        winning = (self.returns > 0).sum()
        total = len(self.returns[self.returns != 0])
        return winning / total if total > 0 else 0.0

    def calculate_profit_factor(self) -> float:
        """
        Profit Factor = gross profits / gross losses.
        """
        if len(self.returns) < 2:
            return 0.0

        gains = self.returns[self.returns > 0].sum()
        losses = abs(self.returns[self.returns < 0].sum())

        if losses == 0:
            return float('inf') if gains > 0 else 0.0

        return gains / losses

    def calculate_metrics(self) -> Dict:
        """
        Compute all performance metrics.

        Returns
        -------
        dict
            All metrics as a dictionary.
        """
        total = self.equity['total']
        total_return = (total.iloc[-1] / total.iloc[0] - 1) if len(total) > 0 else 0.0

        metrics = {
            'Total Return': f"{total_return:.2%}",
            'CAGR': f"{self.calculate_cagr():.2%}",
            'Sharpe Ratio': f"{self.calculate_sharpe_ratio():.3f}",
            'Sortino Ratio': f"{self.calculate_sortino_ratio():.3f}",
            'Max Drawdown': f"{self.calculate_max_drawdown():.2%}",
            'Win Rate': f"{self.calculate_win_rate():.2%}",
            'Profit Factor': f"{self.calculate_profit_factor():.3f}",
            'Total Trades': len(self.trade_log) if self.trade_log is not None else 0,
            'Final Equity': f"${total.iloc[-1]:,.2f}" if len(total) > 0 else "$0.00",
        }
        return metrics

    def plot_results(self, save_path: Optional[str] = None):
        """
        Generate a 3-panel matplotlib tear sheet:
        1. Equity Curve
        2. Drawdown
        3. Return Distribution

        Parameters
        ----------
        save_path : str, optional
            If provided, save the figure to this path instead of showing.
        """
        fig, (ax1, ax2, ax3) = plt.subplots(
            3, 1, figsize=(14, 12),
            gridspec_kw={'height_ratios': [3, 2, 2]}
        )
        fig.suptitle('EMBE Performance Tear Sheet', fontsize=16, fontweight='bold')

        # --- Panel 1: Equity Curve ---
        total = self.equity['total']
        ax1.plot(total.index, total.values, color='#2196F3', linewidth=1.5,
                 label='Portfolio Value')
        ax1.fill_between(total.index, total.iloc[0], total.values,
                         alpha=0.1, color='#2196F3')
        ax1.set_title('Equity Curve', fontsize=12)
        ax1.set_ylabel('Portfolio Value ($)')
        ax1.legend(loc='upper left')
        ax1.grid(True, alpha=0.3)

        # --- Panel 2: Drawdown ---
        rolling_max = total.cummax()
        drawdown = (total - rolling_max) / rolling_max
        ax2.fill_between(drawdown.index, 0, drawdown.values,
                         color='#F44336', alpha=0.4, label='Drawdown')
        ax2.plot(drawdown.index, drawdown.values, color='#D32F2F', linewidth=0.8)
        ax2.set_title('Drawdown', fontsize=12)
        ax2.set_ylabel('Drawdown (%)')
        ax2.legend(loc='lower left')
        ax2.grid(True, alpha=0.3)

        # --- Panel 3: Return Distribution ---
        returns = self.returns.dropna()
        ax3.hist(returns, bins=50, color='#4CAF50', alpha=0.7,
                 edgecolor='#388E3C', linewidth=0.5)
        ax3.axvline(returns.mean(), color='#FF9800', linestyle='--',
                    linewidth=1.5, label=f'Mean: {returns.mean():.4f}')
        ax3.axvline(0, color='grey', linestyle='-', linewidth=0.8)
        ax3.set_title('Daily Return Distribution', fontsize=12)
        ax3.set_xlabel('Return')
        ax3.set_ylabel('Frequency')
        ax3.legend(loc='upper right')
        ax3.grid(True, alpha=0.3)

        plt.tight_layout()

        if save_path:
            plt.savefig(save_path, dpi=150, bbox_inches='tight')
            print(f"Tear sheet saved to: {save_path}")
        else:
            plt.show()

    def plot_interactive(self):
        """
        Generate an interactive Plotly tear sheet.
        Falls back gracefully if Plotly is not installed.
        """
        if not HAS_PLOTLY:
            print("Plotly not installed. Use plot_results() for matplotlib charts.")
            return

        total = self.equity['total']
        rolling_max = total.cummax()
        drawdown = (total - rolling_max) / rolling_max

        fig = make_subplots(
            rows=2, cols=1,
            shared_xaxes=True,
            vertical_spacing=0.08,
            subplot_titles=('Equity Curve', 'Drawdown'),
            row_heights=[0.6, 0.4],
        )

        # Equity curve
        fig.add_trace(
            go.Scatter(
                x=total.index, y=total.values,
                mode='lines', name='Portfolio Value',
                line=dict(color='#2196F3', width=2),
                fill='tozeroy', fillcolor='rgba(33,150,243,0.1)',
            ),
            row=1, col=1,
        )

        # Drawdown
        fig.add_trace(
            go.Scatter(
                x=drawdown.index, y=drawdown.values,
                mode='lines', name='Drawdown',
                line=dict(color='#F44336', width=1),
                fill='tozeroy', fillcolor='rgba(244,67,54,0.3)',
            ),
            row=2, col=1,
        )

        fig.update_layout(
            title='EMBE Interactive Tear Sheet',
            template='plotly_dark',
            height=700,
            showlegend=True,
        )

        fig.show()

    def print_report(self):
        """Print a formatted summary of all metrics."""
        metrics = self.calculate_metrics()
        print("\n" + "=" * 50)
        print("  EMBE PERFORMANCE REPORT")
        print("=" * 50)
        for key, value in metrics.items():
            print(f"  {key:<20s} {value!s:>15s}")
        print("=" * 50 + "\n")
