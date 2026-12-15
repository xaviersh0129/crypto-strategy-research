"""Walk-forward portfolio construction across strategies, with robustness diagnostics.

Each step: choose a subset of strategies on a 90-day training window (forward or backward selection,
equal or inverse-volatility weights), then score it on the next 30 days. Roll forward 30 days and repeat.
Diagnostics: bootstrap confidence intervals for the per-step Sharpe ratios, significance tests between
methods, selection stability (Jaccard similarity across steps), concentration (HHI) limits, and simple
stress scenarios.

Input: PNL_DIR (default portfolio/pnl/) with one CSV per strategy, columns time, pnl.
"""
import os
import glob
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
from collections import Counter
import warnings
import scipy.stats as stats
from scipy.stats import ttest_ind
import matplotlib.pyplot as plt
import seaborn as sns

# === CONFIGURABLE PARAMETERS ===
INTERVAL_IN_1Y = 365 * 24  # annualization factor for hourly data
REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FOLDER_PATH = os.environ.get("PNL_DIR", os.path.join(REPO_ROOT, "portfolio", "pnl"))  # one CSV of hourly PnL per strategy
EXPORT_PATH = os.environ.get("OUT_DIR", os.path.join(REPO_ROOT, "portfolio", "output"))
COMMON_FREQ = '1h'
WINDOW_SIZE_DAYS = 90      # rolling train window size
TEST_SIZE_DAYS = 30        # test window size
STEP_SIZE_DAYS = 30        # sliding step
ZERO_RATIO_THRESHOLD = 0.9

# Robustness parameters
MIN_STRATEGIES = 2         # minimum strategies required
MAX_CONCENTRATION = 0.4    # maximum weight per strategy
MIN_SELECTION_FREQUENCY = 0.3  # minimum frequency for strategy to be considered stable
SIGNIFICANCE_LEVEL = 0.05  # for statistical tests

# Stress test scenarios
STRESS_SCENARIOS = {
    'market_crash': {'multiplier': 0.5}, # All strategies lose 50%
    'high_volatility': {'vol_multiplier': 2.0}, # Volatility doubles
    'correlation_spike': {'correlation_factor': 0.5} # Increase correlation to market
}


# === VALIDATION FUNCTIONS ===
def validate_parameters():
    """Validate key parameters for robustness"""
    warnings_list = []
    
    if WINDOW_SIZE_DAYS < 60:
        warnings_list.append("Training window might be too short for stable estimates")
    
    if TEST_SIZE_DAYS < 15:
        warnings_list.append("Test window might be too short for reliable validation")
    
    if STEP_SIZE_DAYS >= WINDOW_SIZE_DAYS:
        warnings_list.append("Step size should be smaller than window size for proper overlap")
    
    if WINDOW_SIZE_DAYS / TEST_SIZE_DAYS < 2:
        warnings_list.append("Training window should be at least 2x test window size")
    
    return warnings_list

def validate_data_quality(df):
    """Comprehensive data quality checks"""
    quality_issues = []
    
    for col in df.columns:
        # Check for excessive zeros
        zero_ratio = (df[col] == 0).sum() / len(df)
        if zero_ratio > ZERO_RATIO_THRESHOLD:
            quality_issues.append(f"{col}: {zero_ratio:.1%} zero returns")
        
        # Check for outliers using modified z-score (more robust)
        median = df[col].median()
        mad = np.median(np.abs(df[col] - median))
        if mad > 0:
            modified_z_scores = 0.6745 * (df[col] - median) / mad
            outliers = np.abs(modified_z_scores) > 3.5
            outlier_count = outliers.sum()
            outlier_ratio = outlier_count / len(df)
            if outlier_count > 0:
                quality_issues.append(f"{col}: {outlier_count} outliers ({outlier_ratio:.1%}) detected")
        
        # Check for constant values
        if df[col].nunique() == 1:
            quality_issues.append(f"{col}: constant values detected")
    
    return quality_issues

# === ROBUSTNESS ANALYSIS FUNCTIONS ===
def bootstrap_confidence_interval(data, n_bootstrap=1000, confidence=0.95):
    """Bootstrap confidence interval for Sharpe ratio"""
    # Filter out NaN values from the numpy array
    data_clean = data[~np.isnan(data)]

    if len(data_clean) < 10:  # Need minimum sample size
        return 0, 0
    
    bootstrapped_sharpes = []
    
    for _ in range(n_bootstrap):
        sample = np.random.choice(data_clean, size=len(data_clean), replace=True)
        if np.std(sample) > 0:
            sharpe = np.mean(sample) / np.std(sample) * np.sqrt(INTERVAL_IN_1Y)
            bootstrapped_sharpes.append(sharpe)
    
    if not bootstrapped_sharpes:
        return 0, 0
    
    alpha = 1 - confidence
    lower = np.percentile(bootstrapped_sharpes, 100 * alpha/2)
    upper = np.percentile(bootstrapped_sharpes, 100 * (1 - alpha/2))
    return lower, upper

def test_method_significance(results_dict, alpha=SIGNIFICANCE_LEVEL):
    """Test if differences between methods are statistically significant"""
    method_names = list(results_dict.keys())
    significance_matrix = pd.DataFrame(index=method_names, columns=method_names)
    p_value_matrix = pd.DataFrame(index=method_names, columns=method_names)
    
    for i, method1 in enumerate(method_names):
        for j, method2 in enumerate(method_names):
            if i != j:
                sharpes1 = results_dict[method1]['sharpes_per_step']
                sharpes2 = results_dict[method2]['sharpes_per_step']
                
                if len(sharpes1) > 1 and len(sharpes2) > 1:
                    _, p_value = ttest_ind(sharpes1, sharpes2)
                    significance_matrix.loc[method1, method2] = p_value < alpha
                    p_value_matrix.loc[method1, method2] = p_value
                else:
                    significance_matrix.loc[method1, method2] = False
                    p_value_matrix.loc[method1, method2] = np.nan
            else:
                significance_matrix.loc[method1, method2] = False
                p_value_matrix.loc[method1, method2] = np.nan
    
    return significance_matrix, p_value_matrix

def stability_analysis(all_results, window_size=5):
    """Analyze stability of strategy selection over time"""
    stability_scores = {}
    selection_frequency = {}
    
    for weight_mode in all_results:
        for selection_method in all_results[weight_mode]:
            key = f"{weight_mode}_{selection_method}"
            selected_strategies = all_results[weight_mode][selection_method]['selected_strategies_per_step']
            
            if len(selected_strategies) < 2:
                stability_scores[key] = 0
                selection_frequency[key] = {}
                continue
            
            # Calculate selection frequency for each strategy
            all_selected = [s for sublist in selected_strategies for s in sublist]
            total_steps = len(selected_strategies)
            freq_dict = {}
            
            for strategy in set(all_selected):
                frequency = sum(1 for step_strategies in selected_strategies if strategy in step_strategies)
                freq_dict[strategy] = frequency / total_steps
            
            selection_frequency[key] = freq_dict
            
            # Calculate Jaccard similarity between consecutive steps
            similarities = []
            for i in range(len(selected_strategies) - 1):
                set1 = set(selected_strategies[i])
                set2 = set(selected_strategies[i + 1])
                if len(set1.union(set2)) > 0:
                    jaccard = len(set1.intersection(set2)) / len(set1.union(set2))
                    similarities.append(jaccard)
            
            stability_scores[key] = np.mean(similarities) if similarities else 0
    
    return stability_scores, selection_frequency

def detect_market_regime(returns, lookback=252):
    """Enhanced market regime detection"""
    if len(returns) < lookback:
        return 'insufficient_data'
    
    recent_returns = returns.tail(lookback)
    historical_returns = returns
    
    # Volatility regime
    recent_vol = recent_returns.std() * np.sqrt(INTERVAL_IN_1Y)
    historical_vol = historical_returns.std() * np.sqrt(INTERVAL_IN_1Y)
    
    # Trend regime
    recent_trend = recent_returns.mean() * INTERVAL_IN_1Y
    
    # Classify regime
    if recent_vol > historical_vol * 1.5:
        vol_regime = 'high_volatility'
    elif recent_vol < historical_vol * 0.7:
        vol_regime = 'low_volatility'
    else:
        vol_regime = 'normal_volatility'
    
    trend_regime = 'bullish' if recent_trend > 0 else 'bearish'
    
    return f"{vol_regime}_{trend_regime}"

def stress_test_portfolio(df, selected_strategies, weights, stress_scenarios):
    """Test portfolio performance under stress scenarios"""
    if not selected_strategies:
        return {}
    
    stress_results = {}
    
    for scenario_name, scenario_params in stress_scenarios.items():
        if scenario_name == 'market_crash':
            # Simulate market crash: all strategies lose 50% with high correlation
            stressed_returns = df[selected_strategies] * scenario_params['multiplier']
        elif scenario_name == 'high_volatility':
            # Increase volatility by factor
            base_returns = df[selected_strategies]
            stressed_returns = base_returns * scenario_params['vol_multiplier']
        elif scenario_name == 'correlation_spike':
            # Simulate correlation spike
            base_returns = df[selected_strategies]
            mean_return = base_returns.mean(axis=1)
            # Make all strategies more correlated to market
            stressed_returns = base_returns * 0.7 + mean_return.values.reshape(-1, 1) * 0.3
        else:
            continue
        
        # Calculate portfolio performance
        if weights and len(weights) > 0:
            weight_series = pd.Series(weights, index=selected_strategies)
            portfolio_returns = (stressed_returns * weight_series).sum(axis=1)
        else:
            portfolio_returns = stressed_returns.mean(axis=1)
        
        # Calculate metrics
        cumulative = portfolio_returns.cumsum()
        running_max = cumulative.expanding().max()
        drawdown = cumulative - running_max
        
        stress_results[scenario_name] = {
            'total_return': portfolio_returns.sum(),
            'max_drawdown': drawdown.min(),
            'volatility': portfolio_returns.std() * np.sqrt(INTERVAL_IN_1Y),
            'sharpe_ratio': (portfolio_returns.mean() / portfolio_returns.std() * np.sqrt(INTERVAL_IN_1Y)) if portfolio_returns.std() > 0 else 0
        }
    
    return stress_results

def calculate_concentration_risk(weights):
    """Calculate Herfindahl-Hirschman Index for concentration risk"""
    if not weights:
        return 0
    
    weight_values = list(weights.values())
    hhi = sum(w**2 for w in weight_values)
    return hhi

def apply_concentration_limits(weights, max_weight=MAX_CONCENTRATION):
    """Apply concentration limits to weights"""
    if not weights:
        return weights
    
    # Cap individual weights
    total_excess = 0
    capped_weights = {}
    
    for strategy, weight in weights.items():
        if weight > max_weight:
            capped_weights[strategy] = max_weight
            total_excess += weight - max_weight
        else:
            capped_weights[strategy] = weight
    
    # Redistribute excess weight proportionally to uncapped strategies
    if total_excess > 0:
        uncapped_strategies = [s for s, w in capped_weights.items() if w < max_weight]
        if uncapped_strategies:
            uncapped_total = sum(capped_weights[s] for s in uncapped_strategies)
            if uncapped_total > 0:
                for strategy in uncapped_strategies:
                    additional_weight = (capped_weights[strategy] / uncapped_total) * total_excess
                    capped_weights[strategy] = min(capped_weights[strategy] + additional_weight, max_weight)
    
    # Renormalize to ensure sum = 1
    total_weight = sum(capped_weights.values())
    if total_weight > 0:
        capped_weights = {s: w / total_weight for s, w in capped_weights.items()}
    
    return capped_weights

# === ORIGINAL FUNCTIONS (ENHANCED) ===
def load_and_preprocess_csv(file):
    """
    Loads a CSV file, preprocesses it to extract strategy PnL,
    and resamples it to a common frequency.
    """
    strategy_name = os.path.splitext(os.path.basename(file))[0]
    
    try:
        df = pd.read_csv(file)
    except Exception as e:
        warnings.warn(f"Error loading {file}: {str(e)}")
        return None, None

    # Check for 'Date/Time' and 'Profit USDT' columns (for backtest results)
    if 'Date/Time' in df.columns:
        df['time'] = pd.to_datetime(df['Date/Time'])
        # Filter for 'Exit' type if present, otherwise keep all
        if 'Type' in df.columns:
            df = df[df['Type'].str.contains('Exit', na=False)]
        if 'Profit USDT' in df.columns:
            df = df[['time', 'Profit USDT']].rename(columns={'Profit USDT': strategy_name})
        else:
            warnings.warn(f"Skipping {file}: 'Profit USDT' column not found.")
            return None, None
    # Check for 'time' and 'pnl' columns (for combined PnL files)
    elif 'time' in df.columns and 'pnl' in df.columns:
        df['time'] = pd.to_datetime(df['time'])
        df = df[['time', 'pnl']].rename(columns={'pnl': strategy_name})
    else:
        # If expected columns are not found, return None
        warnings.warn(f"Skipping {file}: Required columns 'Date/Time'/'Profit USDT' or 'time'/'pnl' not found.")
        return None, None

    if df.empty:
        warnings.warn(f"Skipping {file}: No data after preprocessing.")
        return None, None

    df.set_index('time', inplace=True)
    
    # Determine original frequency for resampling
    orig_freq = '15min' if strategy_name.endswith('15') else '1h'
    
    # Resample to common frequency if different
    if orig_freq != COMMON_FREQ:
        df = df.resample(COMMON_FREQ).sum(min_count=1)
    
    return df[[strategy_name]], strategy_name

def calculate_sharpe_equal(df):
    """Calculates Sharpe Ratio for an equally weighted portfolio."""
    if df.empty or df.shape[1] == 0:
        return 0.0
    pnl = df.mean(axis=1)
    mean_return = pnl.mean()
    volatility = pnl.std()
    return 0.0 if volatility == 0 else (mean_return / volatility) * np.sqrt(INTERVAL_IN_1Y)

def calculate_sharpe_risk_parity(df):
    """Calculates Sharpe Ratio for a risk parity weighted portfolio."""
    if df.empty or df.shape[1] == 0:
        return 0.0
    std = df.std()
    if std.eq(0).any():
        return 0.0  
    
    # Inverse volatility for risk parity weights
    rp = std.mean() / std
    weights = rp / rp.sum()
    pnl = (df * weights).sum(axis=1)
    mean_return = pnl.mean()
    volatility = pnl.std()
    return 0.0 if volatility == 0 else (mean_return / volatility) * np.sqrt(INTERVAL_IN_1Y)

def get_sharpe(df, weight_mode):
    """Returns Sharpe Ratio based on the specified weighting mode."""
    return calculate_sharpe_equal(df) if weight_mode == 'equal' else calculate_sharpe_risk_parity(df)

def train_weights(train_df, selected, weight_mode):
    """Portfolio weights estimated on the TRAINING window only (equal or inverse-volatility)."""
    if weight_mode == 'equal':
        return pd.Series(1 / len(selected), index=selected)
    std = train_df[selected].std()
    if std.eq(0).any():
        return pd.Series(1 / len(selected), index=selected)
    inv = 1 / std
    return inv / inv.sum()

def out_of_sample_sharpe(train_df, test_df, selected, weight_mode):
    """Sharpe on the TEST window of a subset chosen, and weighted, using the training window."""
    if not selected:
        return 0.0
    w = train_weights(train_df, selected, weight_mode)
    pnl = (test_df[selected] * w).sum(axis=1)
    vol = pnl.std()
    return 0.0 if vol == 0 else (pnl.mean() / vol) * np.sqrt(INTERVAL_IN_1Y)

def backward_selection(train_df, test_df, strategy_names, weight_mode):
    """Backward elimination on the training window; returns the subset and its out-of-sample Sharpe.

    The private version scored candidate subsets on test_df, which leaks the test window into the
    choice. Here every choice uses train_df only, and test_df is used once to score the final subset.
    """
    selected = strategy_names.copy()
    best_sharpe = get_sharpe(train_df[selected], weight_mode)

    while len(selected) > MIN_STRATEGIES:
        candidates = {}
        for t in selected:
            reduced = [s for s in selected if s != t]
            candidates[t] = get_sharpe(train_df[reduced], weight_mode)
        ticker_to_remove, new_sharpe = max(candidates.items(), key=lambda x: x[1])
        if new_sharpe > best_sharpe + 1e-6:
            selected.remove(ticker_to_remove)
            best_sharpe = new_sharpe
        else:
            break

    return selected, out_of_sample_sharpe(train_df, test_df, selected, weight_mode)

def forward_selection(train_df, test_df, strategy_names, weight_mode):
    """Forward selection on the training window; returns the subset and its out-of-sample Sharpe."""
    selected = []
    remaining = strategy_names.copy()
    best_sharpe = 0.0

    while remaining:
        candidates = {t: get_sharpe(train_df[selected + [t]], weight_mode) for t in remaining}
        ticker_to_add, new_sharpe = max(candidates.items(), key=lambda x: x[1])
        if new_sharpe > best_sharpe + 1e-6:
            selected.append(ticker_to_add)
            remaining.remove(ticker_to_add)
            best_sharpe = new_sharpe
        else:
            break

    return selected, out_of_sample_sharpe(train_df, test_df, selected, weight_mode)

def compute_final_weights(df, selected, weight_mode):
    """Enhanced weight computation with concentration limits"""
    if not selected:
        return {}
    
    selected_in_df = [s for s in selected if s in df.columns]
    if not selected_in_df:
        return {}

    if weight_mode == 'equal':
        weights = {s: 1 / len(selected_in_df) for s in selected_in_df}
    else:  # risk_parity
        std = df[selected_in_df].std()
        valid_for_rp = [s for s in selected_in_df if std[s] > 0]
        
        if not valid_for_rp:
            warnings.warn("All selected strategies have zero standard deviation for risk parity. Falling back to equal weighting.")
            weights = {s: 1 / len(selected_in_df) for s in selected_in_df}
        else:
            std_for_rp = df[valid_for_rp].std()
            inv_std = std_for_rp.mean() / std_for_rp
            rp_weights = inv_std / inv_std.sum()
            
            weights = {s: 0.0 for s in selected_in_df}
            for s, w in rp_weights.to_dict().items():
                weights[s] = w
    
    # Apply concentration limits
    weights = apply_concentration_limits(weights)
    
    return weights

def calculate_performance_metrics(df, selected, weights, weight_mode):
    """Enhanced performance metrics calculation"""
    if not selected:
        return {
            'total_return': 0.0, 'annualized_return': 0.0, 'volatility': 0.0,
            'sharpe_ratio': 0.0, 'max_drawdown': 0.0, 'win_rate': 0.0,
            'num_strategies': 0, 'calmar_ratio': 0.0, 'sortino_ratio': 0.0
        }

    valid_selected = [s for s in selected if s in df.columns]
    if not valid_selected:
        return {
            'total_return': 0.0, 'annualized_return': 0.0, 'volatility': 0.0,
            'sharpe_ratio': 0.0, 'max_drawdown': 0.0, 'win_rate': 0.0,
            'num_strategies': 0, 'calmar_ratio': 0.0, 'sortino_ratio': 0.0
        }

    if weight_mode == 'equal':
        portfolio_returns = df[valid_selected].mean(axis=1)
    else:
        filtered_weights = {s: weights.get(s, 0.0) for s in valid_selected}
        portfolio_weights_series = pd.Series(filtered_weights, index=valid_selected)
        portfolio_returns = (df[valid_selected] * portfolio_weights_series).sum(axis=1)
    
    # Basic metrics
    total_return = portfolio_returns.sum()
    mean_return = portfolio_returns.mean()
    volatility = portfolio_returns.std()
    sharpe = 0.0 if volatility == 0 else (mean_return / volatility) * np.sqrt(INTERVAL_IN_1Y)
    
    # Drawdown metrics
    cumulative = portfolio_returns.cumsum()
    running_max = cumulative.expanding().max()
    drawdown = cumulative - running_max
    max_drawdown = drawdown.min()
    
    # Additional metrics
    calmar_ratio = (mean_return * INTERVAL_IN_1Y) / abs(max_drawdown) if max_drawdown != 0 else 0
    
    # Sortino ratio (downside deviation)
    negative_returns = portfolio_returns[portfolio_returns < 0]
    downside_deviation = negative_returns.std() if len(negative_returns) > 0 else 0
    sortino_ratio = (mean_return / downside_deviation) * np.sqrt(INTERVAL_IN_1Y) if downside_deviation > 0 else 0
    
    # Win rate
    positive_returns = (portfolio_returns > 0).sum()
    total_trades = len(portfolio_returns[portfolio_returns != 0])
    win_rate = positive_returns / total_trades if total_trades > 0 else 0
    
    return {
        'total_return': total_return,
        'annualized_return': mean_return * INTERVAL_IN_1Y,
        'volatility': volatility * np.sqrt(INTERVAL_IN_1Y),
        'sharpe_ratio': sharpe,
        'max_drawdown': max_drawdown,
        'win_rate': win_rate,
        'num_strategies': len(valid_selected),
        'calmar_ratio': calmar_ratio,
        'sortino_ratio': sortino_ratio
    }

# === MAIN EXECUTION ===
def main():
    os.makedirs(EXPORT_PATH, exist_ok=True)
    print("=" * 80)
    print("🚀 ENHANCED ROBUST STRATEGY SELECTOR")
    print("=" * 80)
    
    # Parameter validation
    param_warnings = validate_parameters()
    if param_warnings:
        print("\n⚠️  Parameter Warnings:")
        for warning in param_warnings:
            print(f"  - {warning}")
    
    # Load strategy data
    print(f"\n📂 Loading strategy data from: {FOLDER_PATH}")
    csv_files = glob.glob(os.path.join(FOLDER_PATH, "*.csv"))
    dfs, strategy_names = [], []
    
    for file in csv_files:
        df, name = load_and_preprocess_csv(file)
        if df is not None:
            dfs.append(df)
            strategy_names.append(name)

    if not dfs:
        print(f"❌ No valid strategy data found in {FOLDER_PATH}. Exiting.")
        return

    print(f"✅ Loaded {len(dfs)} strategies: {', '.join(strategy_names)}")

    # Align time index
    end_date = datetime.today().date()
    start_date = end_date - timedelta(days=365 * 4)
    date_range = pd.date_range(start=start_date, end=end_date, freq=COMMON_FREQ)

    df_combined = pd.DataFrame(index=date_range)
    for df in dfs:
        df_combined = df_combined.merge(df, left_index=True, right_index=True, how='left')
    df_combined.fillna(0, inplace=True)

    # Data quality validation
    print("\n🔍 Data Quality Analysis:")
    quality_issues = validate_data_quality(df_combined)
    if quality_issues:
        print("  Issues found:")
        for issue in quality_issues[:5]:  # Show first 5 issues
            print(f"    - {issue}")
        if len(quality_issues) > 5:
            print(f"    ... and {len(quality_issues) - 5} more issues")
    else:
        print("  ✅ No major data quality issues detected")

    # Filter valid strategies
    initial_valid_strategies = [
        s for s in strategy_names
        if s in df_combined.columns and df_combined[s].replace(0, np.nan).dropna().shape[0] > 0
    ]
    
    if not initial_valid_strategies:
        print("❌ No strategies with non-zero data points found. Exiting.")
        return

    df_combined = df_combined[initial_valid_strategies]
    strategy_names = initial_valid_strategies

    print(f"📊 Using {len(strategy_names)} valid strategies for analysis")

    # Walk-forward validation setup
    WINDOW_SIZE = WINDOW_SIZE_DAYS * 24
    TEST_SIZE = TEST_SIZE_DAYS * 24
    STEP_SIZE = STEP_SIZE_DAYS * 24

    all_results = {
        'equal': {
            'forward': {'sharpes_per_step': [], 'selected_strategies_per_step': []},
            'backward': {'sharpes_per_step': [], 'selected_strategies_per_step': []}
        },
        'risk_parity': {
            'forward': {'sharpes_per_step': [], 'selected_strategies_per_step': []},
            'backward': {'sharpes_per_step': [], 'selected_strategies_per_step': []}
        }
    }

    print(f"\n🔄 Starting Walk-Forward Validation...")
    print(f"    Training window: {WINDOW_SIZE_DAYS} days")
    print(f"    Test window: {TEST_SIZE_DAYS} days")
    print(f"    Step size: {STEP_SIZE_DAYS} days")

    step_count = 0
    for start_idx in range(0, len(df_combined) - WINDOW_SIZE - TEST_SIZE + 1, STEP_SIZE):
        train_df = df_combined.iloc[start_idx : start_idx + WINDOW_SIZE]
        test_df = df_combined.iloc[start_idx + WINDOW_SIZE : start_idx + WINDOW_SIZE + TEST_SIZE]

        if train_df.empty or test_df.empty:
            continue

        # Filter strategies with sufficient data
        train_std = train_df.std()
        current_valid_strategies = [s for s in strategy_names if s in train_std.index and train_std[s] > 0]

        if len(current_valid_strategies) < MIN_STRATEGIES:
            continue

        step_count += 1
        print(f"    Step {step_count}: {len(current_valid_strategies)} strategies")

        # Process each method
        for weight_mode in ['equal', 'risk_parity']:
            # Backward Selection
            selected_bwd, sharpe_bwd = backward_selection(
                train_df[current_valid_strategies], 
                test_df[current_valid_strategies], 
                current_valid_strategies, 
                weight_mode
            )
            all_results[weight_mode]['backward']['sharpes_per_step'].append(sharpe_bwd)
            all_results[weight_mode]['backward']['selected_strategies_per_step'].append(selected_bwd)

            # Forward Selection
            selected_fwd, sharpe_fwd = forward_selection(
                train_df[current_valid_strategies], 
                test_df[current_valid_strategies], 
                current_valid_strategies, 
                weight_mode
            )
            all_results[weight_mode]['forward']['sharpes_per_step'].append(sharpe_fwd)
            all_results[weight_mode]['forward']['selected_strategies_per_step'].append(selected_fwd)

    print(f"✅ Walk-Forward Validation Complete ({step_count} steps)")

    # === ROBUSTNESS ANALYSIS ===
    print("\n" + "=" * 80)
    print("🔍 ROBUSTNESS ANALYSIS")
    print("=" * 80)

    # Flatten results for analysis
    flattened_results = {}
    for weight_mode in all_results:
        for selection_method in all_results[weight_mode]:
            key = f"{weight_mode}_{selection_method}"
            flattened_results[key] = all_results[weight_mode][selection_method]

    # 1. Statistical Significance Testing
    print("\n📊 Statistical Significance Testing:")
    significance_matrix, p_value_matrix = test_method_significance(flattened_results)
    print("    Methods with significant differences (p < 0.05):")
    for method1 in significance_matrix.index:
        significant_differences = significance_matrix.loc[method1][significance_matrix.loc[method1] == True]
        if len(significant_differences) > 0:
            print(f"      {method1}: {', '.join(significant_differences.index.tolist())}")

    # 2. Stability Analysis
    print("\n🎯 Strategy Selection Stability:")
    stability_scores, selection_frequency = stability_analysis(all_results)
    print("    Method stability scores (higher = more stable):")
    for method, score in sorted(stability_scores.items(), key=lambda x: -x[1]):
        print(f"      {method}: {score:.3f}")

    # 3. Market Regime Analysis
    print("\n🌊 Market Regime Analysis:")
    portfolio_returns = df_combined.mean(axis=1) # Using average of all strategies for market regime
    regime = detect_market_regime(portfolio_returns)
    print(f"    Current market regime: {regime}")

    # 4. Stress Testing (using the last test window's selected strategies and weights)
    print("\n⚠️ Stress Testing (on the last validated portfolio):")
    # Ensure there's at least one step completed to get the last test_df
    if step_count > 0:
        final_test_df = df_combined.iloc[start_idx + WINDOW_SIZE : start_idx + WINDOW_SIZE + TEST_SIZE]
    else:
        final_test_df = pd.DataFrame() # Empty DataFrame if no steps were completed
        print("  No walk-forward steps completed, skipping stress testing.")
    
    stress_test_results = {}
    if not final_test_df.empty:
        for weight_mode in ['equal', 'risk_parity']:
            for selection_method in ['forward', 'backward']:
                key = f"{weight_mode}_{selection_method}"
                last_selected_strategies = all_results[weight_mode][selection_method]['selected_strategies_per_step'][-1] if all_results[weight_mode][selection_method]['selected_strategies_per_step'] else []
                
                if last_selected_strategies:
                    # Need to compute weights for the last selected strategies
                    final_weights = compute_final_weights(final_test_df, last_selected_strategies, weight_mode)
                    
                    print(f"  --- {key} Portfolio ---")
                    scenario_results = stress_test_portfolio(final_test_df, last_selected_strategies, final_weights, STRESS_SCENARIOS)
                    stress_test_results[key] = scenario_results
                    for scenario, metrics in scenario_results.items():
                        print(f"    Scenario: {scenario}")
                        print(f"      Total Return: {metrics['total_return']:.2f}")
                        print(f"      Max Drawdown: {metrics['max_drawdown']:.2f}")
                        print(f"      Volatility (Ann.): {metrics['volatility']:.2f}")
                        print(f"      Sharpe Ratio (Ann.): {metrics['sharpe_ratio']:.2f}")
                else:
                    print(f"  --- {key} Portfolio: No strategies selected in last step. Skipping stress test. ---")
    else:
        print("  Stress testing skipped due to empty final test DataFrame.")


    # 5. Bootstrap Confidence Intervals for overall Sharpe Ratios
    print("\n📈 Bootstrap Confidence Intervals for Sharpe Ratios (95% CI):")
    for method, data in flattened_results.items():
        sharpes = data['sharpes_per_step']
        if sharpes:
            lower, upper = bootstrap_confidence_interval(np.array(sharpes))
            print(f"    {method}: ({lower:.2f}, {upper:.2f})")
        else:
            print(f"    {method}: Insufficient data for CI")
            
    # === FINAL RECOMMENDATION ===
    print("\n" + "=" * 80)
    print("🏆 FINAL RECOMMENDATION")
    print("=" * 80)

    # Enhanced scoring system considering multiple factors
    method_scores = {}
    recommendation_details = {}

    for method, data in flattened_results.items():
        if not data['sharpes_per_step']:
            continue
        
        avg_sharpe = np.mean(data['sharpes_per_step'])
        
        # Stability bonus: Higher stability means higher bonus
        stability_bonus = stability_scores.get(method, 0) * 2  # Scaled bonus
        
        # Consistency penalty: Higher std dev in Sharpe means higher penalty
        consistency_penalty = np.std(data['sharpes_per_step']) * 0.5 # Scaled penalty
        
        # Number of strategies penalty/bonus (encourage diversification but not too many)
        avg_num_strategies = np.mean([len(s) for s in data['selected_strategies_per_step'] if s]) if data['selected_strategies_per_step'] else 0
        num_strategies_penalty_bonus = 0
        if avg_num_strategies > MIN_STRATEGIES:
            num_strategies_penalty_bonus += min(avg_num_strategies / len(strategy_names), 0.2) # Up to 20% bonus for diversification
        elif avg_num_strategies < MIN_STRATEGIES:
             num_strategies_penalty_bonus -= 0.5 # Significant penalty if below minimum
        
        # Concentration risk penalty (if applicable, based on last step's weights)
        concentration_penalty = 0
        hhi = 'N/A' # Initialize HHI to N/A
        last_selected = data['selected_strategies_per_step'][-1] if data['selected_strategies_per_step'] else []
        if last_selected and not final_test_df.empty: # Ensure final_test_df exists and strategies are selected
            last_weights = compute_final_weights(final_test_df, last_selected, method.split('_')[0])
            hhi = calculate_concentration_risk(last_weights)
            if hhi != 0 and hhi > (1 / MIN_STRATEGIES) * 1.5: # Penalty if HHI is too high relative to minimum diversification
                concentration_penalty = (hhi - (1 / MIN_STRATEGIES)) * 5 # Scaled penalty
                
        # Combine into a final score (adjust weights as needed)
        # Note: Sharpe can be negative, so it's a direct component.
        # Other components are adjustments.
        overall_score = avg_sharpe + stability_bonus - consistency_penalty + num_strategies_penalty_bonus - concentration_penalty
        method_scores[method] = overall_score
        
        recommendation_details[method] = {
            'Average Sharpe': avg_sharpe,
            'Stability Score': stability_scores.get(method, 0),
            'Sharpe Std Dev': np.std(data['sharpes_per_step']) if data['sharpes_per_step'] else 0,
            'Avg Num Strategies': avg_num_strategies,
            'HHI (Last Step)': hhi
        }
        
    if not method_scores:
        print("Could not generate a recommendation due to insufficient data or selection issues.")
        return

    best_method = max(method_scores, key=method_scores.get)
    
    print(f"\nBased on comprehensive analysis, the **{best_method}** approach is recommended.")
    print("This recommendation considers not only average performance (Sharpe ratio) but also consistency,")
    print("stability of strategy selection, and diversification.")
    
    print("\n--- Detailed Recommendation Breakdown ---")
    for method, score in sorted(method_scores.items(), key=lambda x: -x[1]):
        details = recommendation_details[method]
        print(f"\nMethod: **{method}** (Overall Score: {score:.3f})")
        print(f"  - Average Sharpe: {details['Average Sharpe']:.3f}")
        print(f"  - Stability (Jaccard Index): {details['Stability Score']:.3f}")
        print(f"  - Sharpe Ratio Consistency (Std Dev): {details['Sharpe Std Dev']:.3f}")
        print(f"  - Average Number of Strategies Selected: {details['Avg Num Strategies']:.1f}")
        print(f"  - HHI (Concentration Risk - Last Step): {details['HHI (Last Step)']:.3f}" if details['HHI (Last Step)'] != 'N/A' else "  - HHI (Concentration Risk - Last Step): N/A")

    # Optionally, save results or generate visualizations
    
    # Save results to CSV (average sharpe per method)
    results_df = pd.DataFrame({
        'Method': list(flattened_results.keys()),
        'Average_Sharpe': [np.mean(v['sharpes_per_step']) if v['sharpes_per_step'] else 0 for v in flattened_results.values()],
        'Sharpe_Std_Dev': [np.std(v['sharpes_per_step']) if v['sharpes_per_step'] else 0 for v in flattened_results.values()],
        'Stability_Score': [stability_scores.get(k,0) for k in flattened_results.keys()]
    })
    results_df.set_index('Method', inplace=True)
    results_df.to_csv(os.path.join(EXPORT_PATH, "robustness_summary.csv"))
    print(f"\nResults summary exported to: {os.path.join(EXPORT_PATH, 'robustness_summary.csv')}")

    # Plotting Sharpe Ratios over time for each method
    plt.figure(figsize=(12, 6))
    for method, data in flattened_results.items():
        plt.plot(data['sharpes_per_step'], label=method)
    plt.title('Sharpe Ratio per Walk-Forward Step')
    plt.xlabel('Step')
    plt.ylabel('Sharpe Ratio')
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(os.path.join(EXPORT_PATH, "sharpe_ratio_over_time.png"))
    print(f"Sharpe ratio plot exported to: {os.path.join(EXPORT_PATH, 'sharpe_ratio_over_time.png')}")
    # plt.show() # Uncomment to display plot during execution

    print("\nAnalysis complete. Consider reviewing the generated CSV and plots for deeper insights.")
    print("=" * 80)


if __name__ == "__main__":
    main()
