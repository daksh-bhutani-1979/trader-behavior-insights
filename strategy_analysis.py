import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
import logging
from config import LOGGING_CONFIG, PLOT_STYLE, FIGURE_SIZE, DPI

logging.basicConfig(**LOGGING_CONFIG)
logger = logging.getLogger(__name__)

def run_strategy_simulation(df_merged: pd.DataFrame, model_results: dict, champion_model: str):
    """Compare multiple trading strategies against a random baseline."""
    logger.info("Running strategy simulation")
    
    # 1. Prepare Data
    # We use the test set for simulation to avoid look-ahead bias
    test_data = model_results['data_splits']
    X_test = test_data['X_test']
    y_test = test_data['y_test']
    
    # Get the original merged dataframe rows corresponding to test set
    df_test = df_merged.loc[X_test.index].copy()
    
    # Get model probabilities
    model_data = model_results[champion_model]['model']
    if champion_model == 'logistic_regression':
        model, scaler = model_data
        X_test_scaled = scaler.transform(X_test)
        probs = model.predict_proba(X_test_scaled)[:, 1]
    else:
        # For RF and XGBoost
        probs = model_data.predict_proba(X_test)[:, 1]
    
    df_test['model_prob'] = probs
    df_test['is_profit'] = y_test
    
    # 2. Define Strategies
    strategies = {
        'Baseline (Random)': df_test.sample(frac=0.5, random_state=42),
        'Strategy A (Fear)': df_test[df_test['classification'].isin(['Fear', 'Extreme Fear'])],
        'Strategy B (Greed)': df_test[df_test['classification'] == 'Extreme Greed'],
        'Strategy C (Model)': df_test[df_test['model_prob'] >= 0.7] # High confidence threshold
    }
    
    results = []
    plt.figure(figsize=FIGURE_SIZE)
    plt.style.use(PLOT_STYLE)
    
    for name, s_df in strategies.items():
        if len(s_df) == 0:
            continue
            
        s_df = s_df.sort_values('date')
        total_pnl = s_df['Closed PnL'].sum()
        win_rate = (s_df['Closed PnL'] > 0).mean() * 100
        num_trades = len(s_df)
        
        results.append({
            'Strategy': name,
            'Total PnL': total_pnl,
            'Win Rate': win_rate,
            'Trades': num_trades
        })
        
        # Cumulative PnL for chart
        cum_pnl = s_df['Closed PnL'].cumsum()
        plt.plot(range(len(cum_pnl)), cum_pnl.values, label=f"{name} (Win: {win_rate:.1f}%)")
        
    plt.title("Cumulative PnL Comparison Across Strategies", fontsize=14, fontweight='bold')
    plt.xlabel("Trade Number")
    plt.ylabel("Cumulative PnL ($)")
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    save_path = Path("analysis_outputs/strategy_pnl_comparison.png")
    plt.savefig(save_path, dpi=DPI, bbox_inches='tight')
    plt.close()
    
    return pd.DataFrame(results), save_path

def analyze_confidence_thresholds(model_results: dict, champion_model: str):
    """Analyze win rate and trade count at various model confidence levels."""
    logger.info("Analyzing model probability thresholds")
    
    test_data = model_results['data_splits']
    X_test = test_data['X_test']
    y_test = test_data['y_test']
    
    model_data = model_results[champion_model]['model']
    if champion_model == 'logistic_regression':
        model, scaler = model_data
        X_test_scaled = scaler.transform(X_test)
        probs = model.predict_proba(X_test_scaled)[:, 1]
    else:
        probs = model_data.predict_proba(X_test)[:, 1]
        
    thresholds = [0.5, 0.6, 0.7, 0.8, 0.9]
    analysis = []
    
    for t in thresholds:
        mask = probs >= t
        t_y = y_test[mask]
        
        if len(t_y) > 0:
            win_rate = t_y.mean() * 100
            analysis.append({
                'Threshold': f"{int(t*100)}%+",
                'Win Rate': win_rate,
                'Trade Count': len(t_y)
            })
            
    df_analysis = pd.DataFrame(analysis)
    
    if df_analysis.empty:
        logger.warning("No trades met any confidence threshold. Skipping plot.")
        return df_analysis, None
    
    # Plotting
    fig, ax1 = plt.subplots(figsize=FIGURE_SIZE)
    plt.style.use(PLOT_STYLE)
    
    ax1.set_xlabel('Confidence Threshold')
    ax1.set_ylabel('Win Rate (%)', color='tab:blue')
    ax1.plot(df_analysis['Threshold'], df_analysis['Win Rate'], marker='o', color='tab:blue', linewidth=3)
    ax1.tick_params(axis='y', labelcolor='tab:blue')
    ax1.set_ylim(min(df_analysis['Win Rate'])-5, 100)
    
    ax2 = ax1.twinx()
    ax2.set_ylabel('Trade Count', color='tab:red')
    ax2.bar(df_analysis['Threshold'], df_analysis['Trade Count'], color='tab:red', alpha=0.3)
    ax2.tick_params(axis='y', labelcolor='tab:red')
    
    plt.title("Model Confidence vs Trading Quality", fontsize=14, fontweight='bold')
    fig.tight_layout()
    
    save_path = Path("analysis_outputs/confidence_threshold_analysis.png")
    plt.savefig(save_path, dpi=DPI, bbox_inches='tight')
    plt.close()
    
    return df_analysis, save_path

def plot_lift_chart(model_results: dict, champion_model: str):
    """Generate a lift chart showing cumulative win rate by confidence percentile."""
    logger.info("Generating model lift chart")
    
    test_data = model_results['data_splits']
    X_test = test_data['X_test']
    y_test = test_data['y_test']
    
    model_data = model_results[champion_model]['model']
    if champion_model == 'logistic_regression':
        model, scaler = model_data
        X_test_scaled = scaler.transform(X_test)
        probs = model.predict_proba(X_test_scaled)[:, 1]
    else:
        probs = model_data.predict_proba(X_test)[:, 1]
        
    # Sort trades by confidence
    df_lift = pd.DataFrame({'prob': probs, 'actual': y_test})
    df_lift = df_lift.sort_values('prob', ascending=False).reset_index(drop=True)
    
    # Cumulative Win Rate
    df_lift['cum_wins'] = df_lift['actual'].cumsum()
    df_lift['cum_trades'] = range(1, len(df_lift) + 1)
    df_lift['cum_win_rate'] = (df_lift['cum_wins'] / df_lift['cum_trades']) * 100
    
    # Baseline win rate (from whole dataset)
    baseline_win_rate = y_test.mean() * 100
    
    plt.figure(figsize=FIGURE_SIZE)
    plt.style.use(PLOT_STYLE)
    
    # Plot cumulative win rate (top X% of trades)
    percentiles = np.linspace(0, 100, len(df_lift))
    plt.plot(percentiles, df_lift['cum_win_rate'], color='green', linewidth=3, label='Model Guided')
    plt.axhline(y=baseline_win_rate, color='red', linestyle='--', label=f'Baseline ({baseline_win_rate:.1f}%)')
    
    plt.title("Trading Strategy Lift Chart", fontsize=14, fontweight='bold')
    plt.xlabel("Percentage of Trades Taken (Highest Confidence First)")
    plt.ylabel("Cumulative Win Rate (%)")
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    save_path = Path("analysis_outputs/trading_lift_chart.png")
    plt.savefig(save_path, dpi=DPI, bbox_inches='tight')
    plt.close()
    
    return save_path

def run_complete_strategy_analysis(df_merged: pd.DataFrame, model_results: dict, champion_model: str):
    """Execute all business impact analysis steps."""
    
    # 1. Strategy Simulation
    strategy_results, sim_chart = run_strategy_simulation(df_merged, model_results, champion_model)
    
    if strategy_results.empty:
        print("  [WARN] No strategies produced any trades. Skipping strategy analysis.")
        return
        
    print("\n  Strategy Simulation Performance:")
    print(f"  {'Strategy':<20} {'PnL':>12} {'Win Rate':>10} {'Trades':>8}")
    print("  " + "-" * 53)
    
    # Identify best strategy for lift calculation
    best_strategy = strategy_results.sort_values('Total PnL', ascending=False).iloc[0]
    
    # Calculate lift against baseline
    baseline_rows = strategy_results.loc[strategy_results['Strategy'] == 'Baseline (Random)', 'Total PnL']
    if len(baseline_rows.values) == 0:
        print("  [WARN] Baseline strategy produced no trades, skipping lift calculation")
        baseline_pnl = 0
        lift = 0
    else:
        baseline_pnl = baseline_rows.values[0]
        lift = (best_strategy['Total PnL'] / baseline_pnl - 1) * 100 if baseline_pnl != 0 else 0
    
    for _, row in strategy_results.iterrows():
        pnl_val = row['Total PnL']
        print(f"  {row['Strategy']:<20} ${pnl_val:>11.2f} {row['Win Rate']:>9.1f}% {int(row['Trades']):>8,}")
        
    print(f"\n  [OK] Verdict: {best_strategy['Strategy']} outperforms Baseline by {lift:.1f}% in total PnL")
    
    # 2. Confidence Thresholds
    threshold_results, thresh_chart = analyze_confidence_thresholds(model_results, champion_model)
    print("\n  Confidence Threshold Analysis:")
    print(f"  {'Confidence':<12} {'Win Rate':>10} {'Trade Count':>12}")
    print("  " + "-" * 37)
    for _, row in threshold_results.iterrows():
        print(f"  {row['Threshold']:<12} {row['Win Rate']:>9.1f}% {int(row['Trade Count']):>12,}")
        
    # 3. Lift Chart
    lift_chart = plot_lift_chart(model_results, champion_model)
    
    print("\n  Impact Visualizations Generated:")
    print(f"  [OK] strategy_pnl_comparison.png")
    print(f"  [OK] confidence_threshold_analysis.png")
    print(f"  [OK] trading_lift_chart.png")

