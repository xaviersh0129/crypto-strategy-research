"""Robustness checks for one tuned strategy: re-run the backtest with each parameter moved -20%..+20%
(does performance fall off a cliff next to the chosen values?) and break PnL down by volatility/trend regime.

Example: return-momentum z-score strategy on XMRUSDT 15-minute candles.
"""
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
from multiprocessing import Pool
from functools import partial

def zscore(series, window):
    mean = series.rolling(window).mean()
    std = series.rolling(window).std()
    return (series - mean) / std

def rmr_signal_function(df, params):
    df['momentum'] = df['close'].diff().ewm(span=params['window'], adjust=False).mean()
    df['zscore'] = zscore(df['momentum'], params['window'])
    df['longcond'] = params['LONG'] & (df['zscore'].shift(1) <= -params['threshold']) & (df['zscore'] > -params['threshold'])
    df['shortcond'] = params['SHORT'] & (df['zscore'].shift(1) >= params['threshold']) & (df['zscore'] < params['threshold'])
    return df

class ParameterSensitivity:
    def __init__(self, df_price, strategy_params, signal_function=rmr_signal_function):
        self.raw_df = df_price.copy()
        self.params = strategy_params.copy()
        self.signal_function = signal_function
        self.results = {}
        print("Running baseline strategy backtest...")
        self.df = self._run_strategy_with_params(self.params)
        self.original_metrics = self._calculate_strategy_metrics(self.df)
        print("Baseline analysis complete.")

    def _run_strategy_with_params(self, params):
        df = self.raw_df.copy()
        sl = params['sl']
        tp = params['tp']
        capital = params['CAPITAL']
        slippage = params['SLIPPAGE']
        trading_fee = params['TRADING_FEE']

        df = self.signal_function(df, params)

        position = 0
        entry_price = None
        position_list = []
        entry_price_list = []

        for _, row in df.iterrows():
            if position > 0 and (row['close'] < entry_price * (1 - sl) or row['close'] > entry_price * (1 + tp)):
                position, entry_price = 0, None
            elif position < 0 and (row['close'] > entry_price * (1 + sl) or row['close'] < entry_price * (1 - tp)):
                position, entry_price = 0, None

            if row['longcond'] and position <= 0:
                entry_price = row['close'] * (1 + slippage)
                position = capital / entry_price
            elif row['shortcond'] and position >= 0:
                entry_price = row['close'] * (1 - slippage)
                position = -capital / entry_price

            position_list.append(position)
            entry_price_list.append(entry_price)

        df['position'] = position_list
        df['entry_price'] = entry_price_list
        df['position'] = df['position'].ffill().fillna(0)
        df['pct'] = df['close'].pct_change()
        df['trade'] = abs(df['position'] - df['position'].shift(1)) * df['close']
        df['pnl'] = df['position'].shift(1) * df['pct'] * df['close'].shift(1) - (trading_fee * df['trade'])
        df['cumpnl'] = df['pnl'].cumsum()
        df['cumpnl_max'] = df['cumpnl'].cummax()
        df['dd'] = df['cumpnl'] - df['cumpnl_max']

        print(f"Total df['cumpnl']: {df['cumpnl'].iloc[-1]:.2f}")
        return df.fillna(0)

    def _calculate_strategy_metrics(self, df):
        if df['pnl'].std() == 0 or len(df) == 0:
            return {
                'sharpe_ratio': 0, 'annual_return': 0, 'max_drawdown': 0, 'calmar_ratio': 0,
                'trade_count': 0
            }

        interval_in_1y = self.params['INTERVAL_IN_1Y']
        sharpe_ratio = (df['pnl'].mean() / df['pnl'].std()) * np.sqrt(interval_in_1y) if df['pnl'].std() > 0 else 0

        total_days = (df.index[-1] - df.index[0]).days
        if total_days > 0:
            annual_factor = 365.25 / total_days
            total_return = df['cumpnl'].iloc[-1] / self.params['CAPITAL']
            annual_return = (1 + total_return) ** annual_factor - 1
        else:
            annual_return = 0

        max_drawdown = df['dd'].min()
        calmar_ratio = abs(annual_return / (max_drawdown / self.params['CAPITAL'])) if max_drawdown < 0 else np.inf

        trade_count = (df['trade'] > 0).sum()

        return {
            'sharpe_ratio': sharpe_ratio,
            'annual_return': annual_return,
            'max_drawdown': max_drawdown,
            'calmar_ratio': calmar_ratio,
            'trade_count': trade_count
        }

    def _run_single_param(self, param_name, value):
        mod_params = self.params.copy()
        mod_params[param_name] = value
        mod_df = self._run_strategy_with_params(mod_params)
        metrics = self._calculate_strategy_metrics(mod_df)
        metrics['param_value'] = value
        return metrics

    def parameter_sensitivity_analysis(self):
        print("Running Parameter Sensitivity Analysis...")
        param_ranges = {
            'window': np.linspace(self.params['window'] * 0.8, self.params['window'] * 1.2, 5, dtype=int),
            'threshold': np.linspace(self.params['threshold'] * 0.8, self.params['threshold'] * 1.2, 5),
            'sl': np.linspace(self.params['sl'] * 0.8, self.params['sl'] * 1.2, 5),
            'tp': np.linspace(self.params['tp'] * 0.8, self.params['tp'] * 1.2, 5)
        }

        sensitivity_results = {}
        with Pool() as pool:
            for param_name, param_values in param_ranges.items():
                if param_name in self.params:
                    # Create partial function with fixed param_name
                    run_func = partial(self._run_single_param, param_name)
                    # Map param_values to run_func in parallel
                    param_metrics = pool.map(run_func, param_values)
                    sensitivity_results[param_name] = pd.DataFrame(param_metrics)

        self.results['parameter_sensitivity'] = sensitivity_results
        return sensitivity_results

    def market_regime_analysis(self):
        print("Running Market Regime Analysis...")
        df = self.df.copy()
        df['volatility'] = df['close'].pct_change().rolling(30).std()
        df['trend'] = df['close'].rolling(50).apply(lambda x: np.polyfit(range(len(x)), x, 1)[0], raw=False)

        vol_q = df['volatility'].quantile([0.33, 0.66])
        trend_q = df['trend'].quantile([0.33, 0.66])

        conditions = [
            (df['volatility'] <= vol_q.iloc[0]),
            (df['volatility'] > vol_q.iloc[1]),
            (df['trend'] >= trend_q.iloc[1]),
            (df['trend'] <= trend_q.iloc[0]),
        ]
        regime_names = ['Low Vol', 'High Vol', 'Bull Trend', 'Bear Trend']
        df['regime'] = np.select(conditions, regime_names, default='Sideways')

        regime_performance = df.groupby('regime')['pnl'].agg(['sum', 'mean', 'std', 'count'])
        regime_performance['sharpe'] = (regime_performance['mean'] / regime_performance['std']) * np.sqrt(self.params['INTERVAL_IN_1Y'])

        self.results['market_regime'] = regime_performance.fillna(0)
        return self.results['market_regime']

    def plot_parameter_sensitivity(self):
        if 'parameter_sensitivity' not in self.results:
            print("Run parameter_sensitivity_analysis first.")
            return

        data = self.results['parameter_sensitivity']
        fig = make_subplots(rows=len(data), cols=1, subplot_titles=[f"Sensitivity to {p.title()}" for p in data.keys()])

        for i, (param, df) in enumerate(data.items(), 1):
            fig.add_trace(go.Scatter(x=df['param_value'], y=df['sharpe_ratio'], name='Sharpe Ratio'), row=i, col=1)
            fig.add_trace(go.Scatter(x=df['param_value'], y=df['calmar_ratio'], name='Calmar Ratio'), row=i, col=1)
            fig.add_vline(x=self.params[param], line_width=2, line_dash="dash", line_color="red", row=i, col=1)
            fig.update_xaxes(title_text=param.title(), row=i, col=1)

        fig.update_layout(height=300*len(data), title_text="Parameter Sensitivity Analysis", showlegend=False)
        fig.show()

    def plot_market_regime_performance(self):
        if 'market_regime' not in self.results:
            print("Run market_regime_analysis first.")
            return

        regime_data = self.results['market_regime']
        fig = px.bar(regime_data, y='sharpe', color='sharpe',
                     title='Sharpe Ratio by Market Regime',
                     labels={'sharpe': 'Annualized Sharpe Ratio', 'regime': 'Market Regime'},
                     color_continuous_scale=px.colors.sequential.Viridis)
        fig.show()

def example_usage_specialized():
    try:
        import os
        data_file = os.environ.get("DATA_FILE", os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data", "raw", "XMRUSDT15.csv"))
        df = pd.read_csv(data_file)
        df['time'] = pd.to_datetime(df['start_time'], unit='ms')
        df.set_index('time', inplace=True)
        df = df[['close', 'volume']]
        df['pct'] = df['close'].pct_change()
        df.dropna(inplace=True)
    except FileNotFoundError:
        print("ERROR: 'XMRUSDT15.csv' not found.")
        return

    # Illustrative parameters, not a tuned or live configuration.
    strategy_params = {
        "strategy_name": "RMR_XMR15_example",
        "window": 150,
        "threshold": 2.5,
        "sl": 0.08,
        "tp": 0.02,
        "TRADING_FEE": 0.06 / 100,
        "INTERVAL_IN_1Y": (365.25 * 24 * 60) / 15,
        "CAPITAL": 1000,
        "SLIPPAGE": 0.1 / 100,
        "LONG": True,
        "SHORT": True
    }

    analysis = ParameterSensitivity(df, strategy_params, signal_function=rmr_signal_function)
    analysis.parameter_sensitivity_analysis()
    analysis.market_regime_analysis()
    print("\n--- Generating Plots ---")
    analysis.plot_parameter_sensitivity()
    analysis.plot_market_regime_performance()

if __name__ == "__main__":
    example_usage_specialized()