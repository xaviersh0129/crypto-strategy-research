"""Signal: z-score of perpetual-futures open interest (positioning / crowding).

Originally designed as open interest relative to market cap; in practice the market-cap term is negligible
(see process_data), so the series tested is the open-interest level. Kept as tested.

Enter long when the z-score crosses back up through -threshold, short when it crosses back down through +threshold.
Exits: trailing stop (sl) or take profit (tp). Costs: 0.06% fee per side and 0.1% slippage.

Parameter search on the first 80% of the data only (the last 20% is held out), scored with 3-fold
TimeSeriesSplit: validation Sharpe, penalised for the gap between train and validation Sharpe and for
instability across folds. A minimum trade count per year screens out sparse parameter sets.

Input: data/raw/combined_SOL.csv with columns time, close, oi, mc (hourly; price and OI from Bybit/Binance
perpetuals, market cap from TradingView CRYPTOCAP). Override with the DATA_FILE environment variable.
"""
import os
import optuna
import numpy as np
import pandas as pd
import multiprocessing
import itertools
import math
import numba
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import TimeSeriesSplit

if __name__ == '__main__':
    multiprocessing.set_start_method("spawn", force=True)

# Constants
MIN_TRADE_COUNT = 50
TRADING_FEE = 0.06 / 100
INTERVAL_IN_1Y = 8760  # 60-minute intervals per year
CAPITAL = 1000
SLIPPAGE = 0.1 / 100  # Increased for crypto trading
LONG = True
SHORT = True

# Load data
DATA_FILE = os.environ.get("DATA_FILE", os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data", "raw", "combined_SOL.csv"))
df = pd.read_csv(DATA_FILE)
df['time'] = pd.to_datetime(df['time'])
df.set_index('time', inplace=True)
df = df[['close','oi','mc']]
df['pct'] = df['close'].pct_change()
df.dropna(inplace= True)

# Split the dataframe into training and unseen test data
split_index = int(len(df) * 0.8)
df_train, df_unseen_test = df.iloc[:split_index], df.iloc[split_index:]

# **Define parameter search space ONCE**
param_ranges = {
    'window': np.arange(800, 1201, 5),
    'threshold': np.arange(0.05, 0.51, 0.05),
    'tp': np.arange(0.01, 0.51, 0.01),
    'sl': np.arange(0.01, 0.11, 0.01)
}

# Compute total number of parameter combinations
total_combinations = np.prod([len(v) for v in param_ranges.values()])
print(f"Total parameter combinations: {total_combinations}")

#Extra Functions
def zscore(series, window):
    mean = series.rolling(window).mean()
    std = series.rolling(window).std()
    z = (series - mean) / std
    return z

def compute_linearity(cum_pnl):
    x = np.arange(len(cum_pnl)).reshape(-1, 1)
    y = cum_pnl.values.reshape(-1, 1)
    model = LinearRegression().fit(x, y)
    r_squared = model.score(x, y)
    return r_squared

# Numba-optimized trade processing
@numba.njit
def process_trades_trailing_stop(long_cond, short_cond, close, tp, sl):
    n = len(close)
    position = np.zeros(n)
    entry_price = np.zeros(n)
    trailing_stop = np.zeros(n)
    
    current_position = 0.0
    current_entry_price = 0.0
    current_trailing_stop = 0.0

    for i in range(n):
        if current_position > 0:  # Long position
            # Update trailing stop to the highest price seen minus the trailing stop percentage
            highest_since_entry = max(current_trailing_stop / (1 - sl), close[i])
            current_trailing_stop = highest_since_entry * (1 - sl)
            
            # Check exit conditions: trailing stop hit or take profit hit
            if close[i] <= current_trailing_stop or close[i] >= current_entry_price * (1 + tp):
                current_position, current_entry_price, current_trailing_stop = 0.0, 0.0, 0.0
                
        elif current_position < 0:  # Short position
            # Update trailing stop to the lowest price seen plus the trailing stop percentage
            lowest_since_entry = min(current_trailing_stop / (1 + sl), close[i])
            current_trailing_stop = lowest_since_entry * (1 + sl)
            
            # Check exit conditions: trailing stop hit or take profit hit
            if close[i] >= current_trailing_stop or close[i] <= current_entry_price * (1 - tp):
                current_position, current_entry_price, current_trailing_stop = 0.0, 0.0, 0.0

        # Entry conditions
        if long_cond[i] and current_position <= 0:
            current_entry_price = close[i] * (1 + SLIPPAGE)
            current_position = CAPITAL / current_entry_price
            # Initialize trailing stop for long position
            current_trailing_stop = current_entry_price * (1 - sl)
            
        elif short_cond[i] and current_position >= 0:
            current_entry_price = close[i] * (1 - SLIPPAGE)
            current_position = -CAPITAL / current_entry_price
            # Initialize trailing stop for short position
            current_trailing_stop = current_entry_price * (1 + sl)

        position[i] = current_position
        entry_price[i] = current_entry_price
        trailing_stop[i] = current_trailing_stop

    return position, entry_price, trailing_stop

# Process Data
def process_data(params, df):
    df = df.copy()
    # Note: close/mc is ~1e-9 while oi is ~1e7 (contracts), so this series is effectively -OI.
    # The tested signal is therefore a z-score of the open-interest level, not OI relative to market cap.
    # An OI-to-market-cap version (oi * close / mc) is a different signal and would need its own search.
    df['oimc'] = df['close']/df['mc'] - df['oi']
    df['zscore'] = zscore(df['oimc'], params['window'])

    # Create shifted columns
    df['longcond'] = LONG and (df['zscore'].shift(1) <= -params['threshold']) & (df['zscore'] > -params['threshold'])
    df['shortcond'] = SHORT and (df['zscore'].shift(1) >= params['threshold']) & (df['zscore'] < params['threshold'])

    long_cond, short_cond, close = df['longcond'].values.astype(bool), df['shortcond'].values.astype(bool), df['close'].values

    # Updated function call with trailing stop
    df['position'], df['entry_price'], df['trailing_stop'] = process_trades_trailing_stop(
        long_cond, short_cond, close, params['tp'], params['sl']
    )
    
    df['position'] = df['position'].ffill().fillna(0)
    df['trade'] = abs(df['position'] - df['position'].shift(1)) * df['close']
    df['pnl'] = (df['position'].shift(1) * df['close'].shift(1) * df['pct']) - TRADING_FEE * df['trade']

    pnl_std = df['pnl'].std()
    sharpe_ratio = df['pnl'].mean() / (pnl_std + 1e-10) * math.sqrt(INTERVAL_IN_1Y)
    trade_count = (df['trade'] > 0).sum()
    r_squared = compute_linearity(df['pnl'].cumsum().fillna(0))

    return sharpe_ratio, trade_count, r_squared

def evaluate_params_cv(params, df, n_splits=3, weight_diff=0.5, beta=0.5):
    """Evaluate the given parameter set via TimeSeriesSplit cross-validation.
    This function focuses on the validation performance (Sharpe ratio) while penalizing overfitting by applying a multiplicative penalty based on the discrepancy between training and validation Sharpe values. The final score is computed as the mean of these penalized Sharpe ratios across folds, further adjusted by penalizing high variability across folds.
    
    Args:
        params (dict): The strategy parameters to evaluate.
        df (pd.DataFrame): The dataframe containing the time series data.
        n_splits (int): Number of splits for TimeSeriesSplit. Default is 5.
        weight_diff (float): Penalty weight for the absolute difference between training and validation Sharpe ratios.
        beta (float): Penalty multiplier for the standard deviation across folds.
    
    Returns:
        float or None: The overall composite score (higher is better) or None if there are not enough valid folds.
    """
    tscv = TimeSeriesSplit(n_splits=n_splits)
    fold_scores = []
    
    for train_idx, val_idx in tscv.split(df):
        train_data = df.iloc[train_idx]
        val_data = df.iloc[val_idx]
        
        # Compute training period (in years) and required trade count
        train_period_years = (train_data.index.max() - train_data.index.min()).days / 365.25
        required_train_trade_count = MIN_TRADE_COUNT * train_period_years
        
        train_sharpe, train_trade, train_r2 = process_data(params, train_data)
        if train_trade < required_train_trade_count:
            break
        
        val_sharpe, val_trade, val_r2 = process_data(params, val_data.copy())
        
        # Apply a multiplicative penalty factor based on the discrepancy between train and validation Sharpe
        penalty_factor = max(0, 1 - weight_diff * abs(train_sharpe - val_sharpe) / (val_sharpe + 1e-6))
        composite_sharpe = val_sharpe * penalty_factor
        fold_scores.append(composite_sharpe)
    
    if len(fold_scores) < n_splits:
        return None
    
    mean_score = np.mean(fold_scores)
    std_score = np.std(fold_scores)
    overall_score = mean_score - beta * std_score
    return overall_score

def objective(trial):
    params = {
        'window': trial.suggest_int('window', param_ranges['window'][0], param_ranges['window'][-1], step=5),
        'threshold': trial.suggest_float('threshold', param_ranges['threshold'][0], param_ranges['threshold'][-1], step=0.05),
        'tp': trial.suggest_float('tp', param_ranges['tp'][0], param_ranges['tp'][-1], step=0.01),
        'sl': trial.suggest_float('sl', param_ranges['sl'][0], param_ranges['sl'][-1], step=0.01)
    }
    result = evaluate_params_cv(params, df_train, n_splits=3)
    return result if result is not None else -np.inf

# Worker function for multiprocessing
def worker(params, df):
    sharpe = evaluate_params_cv(params, df, n_splits=3)
    if sharpe is None:
        return None
    return {**params, 'sharpe': sharpe}

def grid_search(df_train):
    param_combinations = [dict(zip(param_ranges.keys(), values)) for values in itertools.product(*param_ranges.values())]
    results = []
    
    # Use multiprocessing Pool
    with multiprocessing.Pool(processes=multiprocessing.cpu_count()) as pool:
        # Map the worker function to parameter combinations and collect results
        results = pool.starmap(worker, [(params, df_train) for params in param_combinations])
    
    # Filter out None results and convert to DataFrame
    results = [res for res in results if res is not None]
    return pd.DataFrame(results)

# **Run Optimization (Grid Search or Optuna)**
if __name__ == '__main__':
    limit = 500000
    if total_combinations < limit:
        print(f"Using Grid Search since total combinations < {limit}...")
        results_df = grid_search(df_train)
    else:
        print(f"Using Optuna for optimization since total combinations >= {limit}...")
        study = optuna.create_study(direction="maximize", sampler=optuna.samplers.QMCSampler())
        # Initial parameters
        initial_params = {
            'window': 35,
            'threshold': 2.95,
            'tp': 0.36,
            'sl': 0.1
        }
        print(f"Enqueuing initial trial with parameters: {initial_params}")
        study.enqueue_trial(initial_params)
        study.optimize(objective, n_trials=10000, n_jobs=multiprocessing.cpu_count())

        # Use 'sharpe' instead of 'score'
        results_df = pd.DataFrame([{
            **trial.params,
            'sharpe': trial.value if trial.value != -np.inf else None
        } for trial in study.trials])
        
    # Remove duplicates & keep the top 50 unique parameter sets
    results_df = results_df.dropna(subset=['sharpe']).drop_duplicates(subset=['window', 'threshold', 'tp', 'sl']).nlargest(50, 'sharpe')

    from pathlib import Path

    # Get the directory of the current script
    current_folder = Path(__file__).parent
    current_folder.mkdir(parents=True, exist_ok=True)  # create folder if it doesn't exist

    # Determine output file
    if LONG and SHORT:
        output_file = "top_50_params.csv"
    elif LONG:
        output_file = "top_50_paramsL.csv"
    elif SHORT:
        output_file = "top_50_paramsS.csv"

    # Full save path
    output_path = current_folder / output_file
    results_df.to_csv(output_path, index=False)

    print("Optimization completed. Results saved.")