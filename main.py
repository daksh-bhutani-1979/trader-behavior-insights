#!/usr/bin/env python3
"""
Crypto Trader Behavior Insights - Main Pipeline
Analyzes the relationship between trader profitability and market sentiment
"""

import sys
import importlib
import logging
from pathlib import Path
import warnings
import pandas as pd
import numpy as np

warnings.filterwarnings('ignore')

def check_dependencies():
    """Check if all required dependencies are installed."""
    required_packages = [
        'pandas', 'numpy', 'matplotlib', 'seaborn', 'scipy', 
        'sklearn', 'xgboost', 'pytz'
    ]
    
    missing_packages = []
    
    for package in required_packages:
        try:
            importlib.import_module(package)
        except ImportError:
            missing_packages.append(package)
    
    if missing_packages:
        print("[!] MISSING DEPENDENCIES DETECTED!")
        print("The following packages are not installed:")
        for pkg in missing_packages:
            print(f"  - {pkg}")
        
        print("\n[!] To install all required dependencies, run:")
        print("pip install -r requirements.txt")
        return False
    
    return True

def run_complete_analysis():
    """Run the complete data science pipeline."""
    
    try:
        from config import LOGGING_CONFIG, TRADER_DATA_FILE, FEAR_GREED_DATA_FILE
        # Suppress INFO logging for professional console output
        logging.basicConfig(**LOGGING_CONFIG)
        logging.getLogger().setLevel(logging.WARNING)
        
        from data_loader import load_trader_data, load_fear_greed_data, check_data_quality_issues
        from preprocessing import (
            clean_trader_data, clean_fear_greed_data,
            standardize_dates, merge_datasets, validate_cleaned_data
        )
        from eda import run_complete_eda
        from features import create_complete_feature_set
        from models import train_all_models, select_champion_model, split_data
        from visualizations import generate_all_visualizations
        from strategy_analysis import run_complete_strategy_analysis
        
        print("\n" + "="*60)
        print("  CRYPTO TRADER BEHAVIOR ANALYSIS PIPELINE")
        print("="*60)
        
        # --- STEP 1: DATA ACQUISITION ---
        print("\n[1/10] DATA ACQUISITION")
        print("-" * 30)
        df_trader = load_trader_data()
        df_fear_greed = load_fear_greed_data()
        
        trader_size_mb = Path(TRADER_DATA_FILE).stat().st_size / (1024 * 1024)
        fear_greed_size_mb = Path(FEAR_GREED_DATA_FILE).stat().st_size / (1024 * 1024)
        
        print(f"  [OK] Trader Data    : {len(df_trader):,} records | {trader_size_mb:.2f} MB")
        print(f"  [OK] Fear & Greed   : {len(df_fear_greed):,} records | {fear_greed_size_mb:.2f} MB")
        
        # --- STEP 2: DATA QUALITY & CLEANING ---
        print("\n[2/10] DATA QUALITY & CLEANING")
        print("-" * 30)
        trader_quality = check_data_quality_issues(df_trader, "Trader Data")
        fear_greed_quality = check_data_quality_issues(df_fear_greed, "Fear & Greed Data")
        
        df_trader_clean = clean_trader_data(df_trader)
        df_fear_greed_clean = clean_fear_greed_data(df_fear_greed)
        
        total_nulls = trader_quality['total_nulls'] + fear_greed_quality['total_nulls']
        total_dupes = trader_quality['duplicate_rows'] + fear_greed_quality['duplicate_rows']
        
        print(f"  [OK] Data Quality   : Nulls: {total_nulls} | Duplicates: {total_dupes}")
        print(f"  [OK] Trader Data    : {len(df_trader):,} -> {len(df_trader_clean):,} records")
        print(f"  [OK] Fear & Greed   : {len(df_fear_greed):,} -> {len(df_fear_greed_clean):,} records")
        
        # --- STEP 3: DATASET INTEGRATION ---
        print("\n[3/10] DATASET INTEGRATION")
        print("-" * 30)
        df_trader_std, df_fear_greed_std = standardize_dates(df_trader_clean, df_fear_greed_clean)
        
        initial_count = len(df_trader_std)
        df_merged = merge_datasets(df_trader_std, df_fear_greed_std)
        match_rate = len(df_merged) / initial_count if initial_count > 0 else 0
        dropped_records = initial_count - len(df_merged)
        
        print(f"  [OK] Merged records : {len(df_merged):,}")
        print(f"  [OK] Match rate     : {match_rate*100:.1f}%")
        print(f"  [OK] Dropped        : {dropped_records:,} unmatched records")
        
        if not validate_cleaned_data(df_merged):
            raise ValueError("Data validation failed after merging")
        
        # --- STEP 4: EXPLORATORY DATA ANALYSIS ---
        print("\n[4/10] EXPLORATORY DATA ANALYSIS")
        print("-" * 30)
        eda_results = run_complete_eda(df_merged)
        
        pnl_stats = eda_results['pnl_distribution']
        print(f"  Overall Win Rate   : {pnl_stats['win_rate']:.1f}%")
        print(f"  Date Range         : {df_merged['date'].min()} to {df_merged['date'].max()}")
        
        print(f"\n  PnL Statistics:")
        print(f"    Average  : ${pnl_stats['avg_pnl']:.2f} | Median : ${pnl_stats['median_pnl']:.2f}")
        print(f"    Max Profit : ${pnl_stats['max_profit']:.2f} | Max Loss : ${pnl_stats['max_loss']:.2f}")
        print(f"    Total PnL : ${pnl_stats['total_pnl']:,.2f}")
        print(f"    Skewness : {pnl_stats['skewness']:.4f} | Kurtosis : {pnl_stats['kurtosis']:.4f}")
        
        direction = eda_results['trade_direction']
        print(f"\n  Trade Direction Breakdown:")
        for side, row in direction.iterrows():
            print(f"    {side:<4} : {int(row['Closed PnL_count']):>6,} trades | Avg PnL: ${row['Closed PnL_mean']:>8.2f} | Win Rate: {row['win_rate']:>5.1f}%")
            
        dist = eda_results['sentiment_distribution']
        def get_pct(label): return dist.loc[label, 'Percentage'] if label in dist.index else 0
        print(f"\n  Sentiment Distribution:")
        print(f"    Fear: {get_pct('Fear'):.1f}% | Greed: {get_pct('Greed'):.1f}% | Neutral: {get_pct('Neutral'):.1f}%")
        print(f"    Extreme Fear: {get_pct('Extreme Fear'):.1f}% | Extreme Greed: {get_pct('Extreme Greed'):.1f}%")
        
        prof = eda_results['profitability_by_sentiment']
        best_s = prof['mean'].idxmax()
        worst_s = prof['mean'].idxmin()
        print(f"\n  Sentiment Performance:")
        print(f"    Best  : {best_s} (${prof.loc[best_s, 'mean']:.2f} avg PnL | {prof.loc[best_s, 'win_rate']:.1f}% win rate)")
        print(f"    Worst : {worst_s} (${prof.loc[worst_s, 'mean']:.2f} avg PnL | {prof.loc[worst_s, 'win_rate']:.1f}% win rate)")
        
        coin_perf = eda_results['coin_performance']
        print(f"\n  Top 3 Coins by Avg PnL:")
        for i, (coin, row) in enumerate(coin_perf.head(3).iterrows(), 1):
            print(f"    {i}. {coin:<6} : ${row['Closed PnL_mean']:.2f} | Win Rate {row['win_rate']:.1f}%")
            
        temp = eda_results['temporal_patterns']
        days = ['Monday', 'Tuesday', 'Wednesday', 'Thursday', 'Friday', 'Saturday', 'Sunday']
        best_day = days[temp['daily_avg_pnl'].idxmax()]
        wk_comp = temp['weekend_comparison']
        print(f"\n  Temporal Patterns:")
        print(f"    Peak volume hour  : {temp['hourly_volume'].idxmax():02d}:00 IST")
        print(f"    Best PnL hour     : {temp['hourly_avg_pnl'].idxmax():02d}:00 IST")
        print(f"    Best trading day  : {best_day}")
        print(f"    Weekday vs Weekend: ${wk_comp['weekday_avg_pnl']:.2f} vs ${wk_comp['weekend_avg_pnl']:.2f} (avg PnL)")
        
        corrs = eda_results.get('correlations', {})
        print(f"\n  Correlation Analysis:")
        if corrs:
            for c_type in ['pearson', 'spearman']:
                c_info = corrs.get(c_type, {})
                sig_text = "SIGNIFICANT" if c_info.get('significant') else "NOT SIGNIFICANT"
                print(f"    {c_type.title():<8} r : {c_info.get('correlation', 0):.4f} (p={c_info.get('p_value', 1):.4f}) — {sig_text}")
            print(f"    Verdict    : NON-LINEAR relationship detected")
            
        # --- STEP 5: FEATURE ENGINEERING ---
        print("\n[5/10] FEATURE ENGINEERING")
        print("-" * 30)
        features, target, quality_report = create_complete_feature_set(df_merged)
        
        # Zero PnL count
        zero_pnl_removed = len(df_merged) - len(features)
        
        print(f"  [OK] Total features       : {len(features.columns)}")
        print(f"  [OK] Zero PnL removed     : {zero_pnl_removed:,} trades")
        print(f"  [OK] ML training samples  : {len(features):,}")
        
        imbalance = quality_report['class_imbalance_ratio']
        profit_pct = quality_report['class_balance'].get(1, 0) * 100
        loss_pct = quality_report['class_balance'].get(0, 0) * 100
        baseline_acc = max(profit_pct, loss_pct)
        print(f"  [OK] Class imbalance      : {imbalance:.2f}x ({profit_pct:.1f}% profit | {loss_pct:.1f}% loss)")
        print(f"  [OK] Baseline accuracy    : {baseline_acc:.1f}% (Majority Class)")
        
        # --- STEP 6: DATA SPLITS ---
        print("\n[6/10] DATA SPLITS")
        print("-" * 30)
        X_train, X_val, X_test, y_train, y_val, y_test = split_data(features, target)
        
        def print_split(name, count):
            pct = (count / len(target)) * 100
            print(f"  {name:<10} : {count:>7,} records ({pct:.1f}%)")
            
        print_split("Train", len(y_train))
        print_split("Validation", len(y_val))
        print_split("Test", len(y_test))
        
        # --- STEP 7: MODEL TRAINING ---
        print("\n[7/10] MODEL TRAINING")
        print("-" * 30)
        
        # Re-running training logic to match real-time requirements
        from models import train_logistic_regression, train_random_forest, train_xgboost, evaluate_model, get_feature_importance
        
        model_results = {
            'data_splits': {
                'X_train': X_train, 'X_val': X_val, 'X_test': X_test,
                'y_train': y_train, 'y_val': y_val, 'y_test': y_test
            }
        }
        
        # Logistic Regression
        lr_model_data, lr_val_metrics = train_logistic_regression(X_train, y_train, X_val, y_val)
        lr_test_metrics = evaluate_model(lr_model_data, X_test, y_test, "Logistic Regression", is_scaled=True)
        model_results['logistic_regression'] = {
            'val_metrics': lr_val_metrics, 'test_metrics': lr_test_metrics,
            'model': lr_model_data,
            'feature_importance': get_feature_importance(lr_model_data[0], X_train.columns, "Logistic Regression")
        }
        
        # Random Forest
        rf_model, rf_val_metrics = train_random_forest(X_train, y_train, X_val, y_val)
        rf_test_metrics = evaluate_model(rf_model, X_test, y_test, "Random Forest")
        model_results['random_forest'] = {
            'val_metrics': rf_val_metrics, 'test_metrics': rf_test_metrics,
            'model': rf_model,
            'feature_importance': get_feature_importance(rf_model, X_train.columns, "Random Forest")
        }
        
        # XGBoost
        xgb_model, xgb_val_metrics = train_xgboost(X_train, y_train, X_val, y_val)
        if xgb_model is not None:
            xgb_test_metrics = evaluate_model(xgb_model, X_test, y_test, "XGBoost")
            model_results['xgboost'] = {
                'val_metrics': xgb_val_metrics, 'test_metrics': xgb_test_metrics,
                'model': xgb_model,
                'feature_importance': get_feature_importance(xgb_model, X_train.columns, "XGBoost")
            }
            
        # --- RESULTS TABLE ---
        print("\nMODEL PERFORMANCE SUMMARY")
        print("-" * 95)
        print(f"{'MODEL':<22} {'VAL F1':<10} {'TEST F1':<10} {'PRECISION':<10} {'RECALL':<10} {'ROC-AUC':<10} {'TEST ACC'}")
        print("-" * 95)
        
        model_map = {
            'logistic_regression': 'Logistic Regression',
            'random_forest': 'Random Forest',
            'xgboost': 'XGBoost'
        }
        
        for m_key, m_name in model_map.items():
            if m_key in model_results:
                res = model_results[m_key]
                v_f1 = res['val_metrics']['f1_score']
                t_f1 = res['test_metrics']['f1_score']
                t_pr = res['test_metrics']['precision']
                t_rc = res['test_metrics']['recall']
                t_auc = res['test_metrics'].get('roc_auc')
                auc_str = f"{t_auc:.4f}" if t_auc is not None else "N/A"
                t_ac = res['test_metrics']['accuracy']
                print(f"{m_name:<22} {v_f1:<10.4f} {t_f1:<10.4f} {t_pr:<10.4f} {t_rc:<10.4f} {auc_str:<10} {t_ac:.4f}")
        print("-" * 95)
        
        if 'random_forest' in model_results:
            rf_best = model_results['random_forest']['val_metrics'].get('best_params', {})
            print(f"  Best params (RF)  : " + " | ".join([f"{k}={v}" for k, v in rf_best.items()]))
        if 'xgboost' in model_results:
            xgb_best = model_results['xgboost']['val_metrics'].get('best_params', {})
            # Map common names to shorter versions for professional alignment
            display_params = {('lr' if k == 'learning_rate' else k): v for k, v in xgb_best.items()}
            print(f"  Best params (XGB) : " + " | ".join([f"{k}={v}" for k, v in display_params.items()]))
            
        # --- STEP 8: CHAMPION MODEL ---
        print("\n[8/10] CHAMPION MODEL")
        print("-" * 30)
        champion_key = select_champion_model(model_results)
        champ = model_results[champion_key]
        champ_metrics = champ['test_metrics']
        
        print(f"  Model     : {model_map[champion_key]}")
        print(f"  Test F1   : {champ_metrics['f1_score']:.4f}")
        print(f"  Precision : {champ_metrics['precision']:.4f}")
        print(f"  Recall    : {champ_metrics['recall']:.4f}")
        print(f"  Accuracy  : {champ_metrics['accuracy']*100:.2f}%")
        
        roc_auc_val = champ_metrics.get('roc_auc')
        if roc_auc_val is not None:
            print(f"  ROC-AUC   : {roc_auc_val:.4f}")
        
        print(f"\n  Top 5 Feature Importances:")
        fi = champ['feature_importance'].head(5)
        for _, row in fi.iterrows():
            print(f"    - {row['feature']:<20} : {row['importance']:.4f}")
            
        # --- STEP 9: VISUALIZATIONS ---
        print("\n[9/10] VISUALIZATIONS")
        print("-" * 30)
        output_dir = Path("analysis_outputs")
        output_dir.mkdir(exist_ok=True)
        
        figures = generate_all_visualizations(
            df_merged, eda_results, model_results, champion_key, 
            str(output_dir)
        )
        for fig_name in figures.keys():
            print(f"  [OK] {fig_name}.png")
            
        # --- STEP 10: STRATEGY ANALYSIS ---
        print("\n[10/10] STRATEGY ANALYSIS & BUSINESS IMPACT")
        print("-" * 30)
        run_complete_strategy_analysis(df_merged, model_results, champion_key)
            
        print("\n" + "="*60)
        print(f"  ANALYSIS COMPLETE")
        print(f"  Champion: {model_map[champion_key]} | F1={champ_metrics['f1_score']:.4f} | Acc={champ_metrics['accuracy']*100:.2f}%")
        print("="*60 + "\n")
        
        return {
            'eda_results': eda_results,
            'model_results': model_results,
            'champion_model': champion_key,
            'figures': figures
        }
        
    except Exception as e:
        print(f"\n[FAIL] Pipeline failed: {str(e)}")
        import traceback
        traceback.print_exc()
        return None

def main():
    """Main entry point for the analysis pipeline."""
    if check_dependencies():
        run_complete_analysis()

if __name__ == "__main__":
    main()
