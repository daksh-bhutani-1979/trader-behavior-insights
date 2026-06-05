import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
import numpy as np
from matplotlib.colors import LinearSegmentedColormap
from sklearn.metrics import confusion_matrix
import logging
from config import LOGGING_CONFIG, PLOT_STYLE, FIGURE_SIZE, DPI, CHART_TITLES, PLOT_CONFIGS

logging.basicConfig(**LOGGING_CONFIG)
logger = logging.getLogger(__name__)

plt.style.use(PLOT_STYLE)
sns.set_palette("husl")

def plot_sentiment_pnl_analysis(df: pd.DataFrame, eda_results: dict, save_path: str = None):
    """Create comprehensive sentiment vs PnL analysis plots."""
    logger.info("Creating sentiment PnL analysis plots")
    
    fig, axes = plt.subplots(2, 2, figsize=(16, 12))
    fig.suptitle('Market Sentiment vs Trading Performance Analysis', fontsize=16, fontweight='bold')
    
    sentiment_colors = [PLOT_CONFIGS['sentiment_colors'].get(sent, '#808080') 
                       for sent in eda_results['sentiment_distribution'].index]
    
    sentiment_order = ['Extreme Fear', 'Fear', 'Neutral', 'Greed', 'Extreme Greed']
    
    ax1 = axes[0, 0]
    profitability_data = eda_results['profitability_by_sentiment'].reindex(sentiment_order)
    bars1 = ax1.bar(range(len(profitability_data)), profitability_data['mean'], 
                   color=sentiment_colors, alpha=0.8)
    ax1.set_title(CHART_TITLES['avg_pnl_by_sentiment'], fontweight='bold')
    ax1.set_xlabel('Market Sentiment')
    ax1.set_ylabel('Average PnL ($)')
    ax1.set_xticks(range(len(profitability_data)))
    ax1.set_xticklabels(profitability_data.index, rotation=45, ha='right')
    ax1.axhline(y=0, color='black', linestyle='--', alpha=0.5)
    ax1.grid(True, alpha=0.3)
    
    for i, bar in enumerate(bars1):
        height = bar.get_height()
        ax1.text(bar.get_x() + bar.get_width()/2., height + (0.1 if height >= 0 else -0.5),
                f'${height:.2f}', ha='center', va='bottom' if height >= 0 else 'top')
    
    ax2 = axes[0, 1]
    win_rate_data = eda_results['profitability_by_sentiment'].reindex(sentiment_order)
    bars2 = ax2.bar(range(len(win_rate_data)), win_rate_data['win_rate'], 
                   color=sentiment_colors, alpha=0.8)
    ax2.set_title(CHART_TITLES['win_rate_by_sentiment'], fontweight='bold')
    ax2.set_xlabel('Market Sentiment')
    ax2.set_ylabel('Win Rate (%)')
    ax2.set_xticks(range(len(win_rate_data)))
    ax2.set_xticklabels(win_rate_data.index, rotation=45, ha='right')
    ax2.set_ylim(0, 100)
    ax2.grid(True, alpha=0.3)
    
    for i, bar in enumerate(bars2):
        height = bar.get_height()
        ax2.text(bar.get_x() + bar.get_width()/2., height + 1,
                f'{height:.1f}%', ha='center', va='bottom')
    
    ax3 = axes[1, 0]
    sentiment_counts = eda_results['sentiment_distribution'].reindex(sentiment_order)
    bars3 = ax3.bar(range(len(sentiment_counts)), sentiment_counts['Count'], 
                   color=sentiment_colors, alpha=0.8)
    ax3.set_title('Trade Volume by Market Sentiment', fontweight='bold')
    ax3.set_xlabel('Market Sentiment')
    ax3.set_ylabel('Number of Trades')
    ax3.set_xticks(range(len(sentiment_counts)))
    ax3.set_xticklabels(sentiment_counts.index, rotation=45, ha='right')
    ax3.grid(True, alpha=0.3)
    
    for i, bar in enumerate(bars3):
        height = bar.get_height()
        ax3.text(bar.get_x() + bar.get_width()/2., height + height*0.01,
                f'{int(height):,}', ha='center', va='bottom', fontsize=9)
    
    ax4 = axes[1, 1]
    correlations = eda_results.get('correlations', {})
    if correlations:
        corr_data = []
        for corr_type, corr_info in correlations.items():
            corr_data.append({
                'Correlation Type': corr_type.title(),
                'Correlation': corr_info['correlation'],
                'P-value': corr_info['p_value'],
                'Significant': 'Yes' if corr_info['significant'] else 'No'
            })
        
        corr_df = pd.DataFrame(corr_data)
        table = ax4.table(cellText=corr_df.values, colLabels=corr_df.columns,
                         cellLoc='center', loc='center', bbox=[0, 0, 1, 1])
        table.auto_set_font_size(False)
        table.set_fontsize(10)
        table.scale(1, 2)
        ax4.set_title('FNG vs PnL Correlation Analysis', fontweight='bold')
        ax4.axis('off')
    else:
        ax4.text(0.5, 0.5, 'No correlation data available', 
                ha='center', va='center', transform=ax4.transAxes)
        ax4.set_title('Correlation Analysis', fontweight='bold')
        ax4.axis('off')
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=DPI, bbox_inches='tight')
        logger.info(f"Sentiment PnL analysis plots saved to {save_path}")
    
    return fig

def plot_correlation_heatmap(df: pd.DataFrame, features: pd.DataFrame, save_path: str = None):
    """Plot correlation heatmap of all features."""
    logger.info("Creating correlation heatmap")
    
    # Use only the feature matrix for correlation matrix from an ML correctness standpoint
    # This prevents data leakage or inclusion of non-predictive columns from the raw dataframe
    feature_data = features.copy()
    
    # Ensure we only have numeric features and exclude constant ones
    numeric_features = feature_data.select_dtypes(include=[np.number])
    numeric_features = numeric_features.loc[:, numeric_features.nunique() > 1]
    
    if len(numeric_features.columns) < 2:
        logger.warning("Not enough numeric features for correlation heatmap")
        return None
    
    # For large feature sets, only plot the top 20 features by correlation with target if available
    # or just the first 20 to keep the heatmap readable
    # NOTE: Heatmap capped at 20 features for readability. 
    # Interaction features (sentiment_hour, size_sentiment, etc.) beyond index 20 are excluded. 
    # To include all features, increase threshold or use a wider figure size. 
    if len(numeric_features.columns) > 20:
        logger.info("Too many features for heatmap, selecting first 20 for readability")
        numeric_features = numeric_features.iloc[:, :20]
        
    corr_matrix = numeric_features.corr()
    
    plt.figure(figsize=FIGURE_SIZE)
    mask = np.triu(np.ones_like(corr_matrix, dtype=bool))
    
    heatmap = sns.heatmap(corr_matrix, mask=mask, annot=True, cmap='RdBu_r', 
                         center=0, square=True, fmt='.2f', cbar_kws={"shrink": .8})
    plt.title(CHART_TITLES['correlation_heatmap'], fontsize=14, fontweight='bold')
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=DPI, bbox_inches='tight')
        logger.info(f"Correlation heatmap saved to {save_path}")
    
    return plt.gcf()

def plot_confusion_matrix(y_true: np.ndarray, y_pred: np.ndarray, 
                         model_name: str, save_path: str = None):
    """Plot confusion matrix for model evaluation."""
    logger.info(f"Creating confusion matrix for {model_name}")
    
    cm = confusion_matrix(y_true, y_pred)
    
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                xticklabels=['Loss', 'Profit'], yticklabels=['Loss', 'Profit'])
    plt.title(f"{CHART_TITLES['confusion_matrix']} - {model_name}", fontsize=14, fontweight='bold')
    plt.xlabel('Predicted')
    plt.ylabel('Actual')
    
    total = cm.sum()
    accuracy = (cm[0, 0] + cm[1, 1]) / total
    plt.text(0.5, -0.15, f'Accuracy: {accuracy:.3f}', 
             transform=plt.gca().transAxes, ha='center', fontsize=12)
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=DPI, bbox_inches='tight')
        logger.info(f"Confusion matrix saved to {save_path}")
    
    return plt.gcf()

def plot_cumulative_pnl(df: pd.DataFrame, save_path: str = None):
    """Plot cumulative PnL over time."""
    logger.info("Creating cumulative PnL plot")
    
    if 'datetime_utc' not in df.columns:
        logger.warning("No datetime column found for cumulative PnL plot")
        return None
    
    df_sorted = df.sort_values('datetime_utc')
    df_sorted['cumulative_pnl'] = df_sorted['Closed PnL'].cumsum()
    
    plt.figure(figsize=FIGURE_SIZE)
    
    positive_mask = df_sorted['cumulative_pnl'] >= 0
    negative_mask = df_sorted['cumulative_pnl'] < 0
    
    plt.fill_between(df_sorted['datetime_utc'], df_sorted['cumulative_pnl'], 0,
                    where=positive_mask, color=PLOT_CONFIGS['profit_colors']['profit'], 
                    alpha=0.3, label='Profit')
    
    plt.fill_between(df_sorted['datetime_utc'], df_sorted['cumulative_pnl'], 0,
                    where=negative_mask, color=PLOT_CONFIGS['profit_colors']['loss'], 
                    alpha=0.3, label='Loss')
    
    plt.plot(df_sorted['datetime_utc'], df_sorted['cumulative_pnl'], 
             color='black', linewidth=1, alpha=0.7)
    
    plt.axhline(y=0, color='black', linestyle='--', alpha=0.5)
    plt.title(CHART_TITLES['cumulative_pnl'], fontsize=14, fontweight='bold')
    plt.xlabel('Date')
    plt.ylabel('Cumulative PnL ($)')
    plt.grid(True, alpha=0.3)
    plt.legend()
    
    plt.xticks(rotation=45)
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=DPI, bbox_inches='tight')
        logger.info(f"Cumulative PnL plot saved to {save_path}")
    
    return plt.gcf()

def plot_temporal_analysis(df: pd.DataFrame, eda_results: dict, save_path: str = None):
    """Plot temporal analysis (hourly and daily patterns)."""
    logger.info("Creating temporal analysis plots")
    
    fig, axes = plt.subplots(2, 2, figsize=(16, 12))
    fig.suptitle('Temporal Trading Patterns Analysis', fontsize=16, fontweight='bold')
    
    temporal_data = eda_results.get('temporal_patterns', {})
    
    ax1 = axes[0, 0]
    if 'hourly_volume' in temporal_data:
        hourly_vol = temporal_data['hourly_volume']
        ax1.bar(hourly_vol.index, hourly_vol.values, color='skyblue', alpha=0.8)
        ax1.set_title(CHART_TITLES['volume_by_hour'], fontweight='bold')
        ax1.set_xlabel('Hour of Day')
        ax1.set_ylabel('Number of Trades')
        ax1.grid(True, alpha=0.3)
        
        max_hour = hourly_vol.idxmax()
        ax1.axvline(x=max_hour, color='red', linestyle='--', alpha=0.7, 
                   label=f'Peak: {max_hour}:00')
        ax1.legend()
    else:
        ax1.text(0.5, 0.5, 'No hourly data available', 
                ha='center', va='center', transform=ax1.transAxes)
        ax1.set_title('Hourly Trade Volume', fontweight='bold')
    
    ax2 = axes[0, 1]
    if 'daily_avg_pnl' in temporal_data:
        daily_pnl = temporal_data['daily_avg_pnl']
        days = ['Mon', 'Tue', 'Wed', 'Thu', 'Fri', 'Sat', 'Sun']
        colors = ['lightcoral' if x < 0 else 'lightgreen' for x in daily_pnl.values]
        
        bars = ax2.bar(range(len(daily_pnl)), daily_pnl.values, color=colors, alpha=0.8)
        ax2.set_title(CHART_TITLES['win_rate_by_day'], fontweight='bold')
        ax2.set_xlabel('Day of Week')
        ax2.set_ylabel('Average PnL ($)')
        ax2.set_xticks(range(len(days)))
        ax2.set_xticklabels(days)
        ax2.axhline(y=0, color='black', linestyle='--', alpha=0.5)
        ax2.grid(True, alpha=0.3)
        
        for i, bar in enumerate(bars):
            height = bar.get_height()
            ax2.text(bar.get_x() + bar.get_width()/2., height + (0.1 if height >= 0 else -0.5),
                    f'${height:.2f}', ha='center', va='bottom' if height >= 0 else 'top')
    else:
        ax2.text(0.5, 0.5, 'No daily data available', 
                ha='center', va='center', transform=ax2.transAxes)
        ax2.set_title('Daily PnL Performance', fontweight='bold')
    
    ax3 = axes[1, 0]
    if 'hourly_avg_pnl' in temporal_data:
        hourly_pnl = temporal_data['hourly_avg_pnl']
        colors = ['lightcoral' if x < 0 else 'lightgreen' for x in hourly_pnl.values]
        
        bars = ax3.bar(hourly_pnl.index, hourly_pnl.values, color=colors, alpha=0.8)
        ax3.set_title('Average PnL by Hour of Day', fontweight='bold')
        ax3.set_xlabel('Hour of Day')
        ax3.set_ylabel('Average PnL ($)')
        ax3.axhline(y=0, color='black', linestyle='--', alpha=0.5)
        ax3.grid(True, alpha=0.3)
        
        for i, bar in enumerate(bars):
            height = bar.get_height()
            ax3.text(bar.get_x() + bar.get_width()/2., height + (0.1 if height >= 0 else -0.5),
                    f'${height:.2f}', ha='center', va='bottom' if height >= 0 else 'top')
    else:
        ax3.text(0.5, 0.5, 'No hourly PnL data available', 
                ha='center', va='center', transform=ax3.transAxes)
        ax3.set_title('Hourly PnL Performance', fontweight='bold')
    
    ax4 = axes[1, 1]
    if 'weekend_comparison' in temporal_data:
        weekend_data = temporal_data['weekend_comparison']
        categories = ['Weekday', 'Weekend']
        trade_counts = [weekend_data['weekday_trades'], weekend_data['weekend_trades']]
        avg_pnls = [weekend_data['weekday_avg_pnl'], weekend_data['weekend_avg_pnl']]
        
        x = np.arange(len(categories))
        width = 0.35
        
        ax4_twin = ax4.twinx()
        bars1 = ax4.bar(x - width/2, trade_counts, width, label='Trade Count', color='lightblue', alpha=0.8)
        bars2 = ax4_twin.bar(x + width/2, avg_pnls, width, label='Avg PnL', color='orange', alpha=0.8)
        
        ax4.set_xlabel('Day Type')
        ax4.set_ylabel('Number of Trades', color='blue')
        ax4_twin.set_ylabel('Average PnL ($)', color='orange')
        ax4.set_title('Weekday vs Weekend Comparison', fontweight='bold')
        ax4.set_xticks(x)
        ax4.set_xticklabels(categories)
        
        ax4.legend(loc='upper left')
        ax4_twin.legend(loc='upper right')
        
        for i, (bar1, bar2) in enumerate(zip(bars1, bars2)):
            ax4.text(bar1.get_x() + bar1.get_width()/2., bar1.get_height() + bar1.get_height()*0.01,
                    f'{int(bar1.get_height()):,}', ha='center', va='bottom')
            ax4_twin.text(bar2.get_x() + bar2.get_width()/2., bar2.get_height() + (0.1 if bar2.get_height() >= 0 else -0.5),
                         f'${bar2.get_height():.2f}', ha='center', va='bottom' if bar2.get_height() >= 0 else 'top')
    else:
        ax4.text(0.5, 0.5, 'No weekend comparison data available', 
                ha='center', va='center', transform=ax4.transAxes)
        ax4.set_title('Weekend Comparison', fontweight='bold')
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=DPI, bbox_inches='tight')
        logger.info(f"Temporal analysis plots saved to {save_path}")
    
    return fig

def plot_feature_importance(feature_importance: pd.DataFrame, model_name: str, save_path: str = None):
    """Plot feature importance for tree-based models."""
    logger.info(f"Creating feature importance plot for {model_name}")
    
    if feature_importance.empty:
        logger.warning(f"No feature importance data available for {model_name}")
        return None
    
    top_features = feature_importance.head(15)
    
    plt.figure(figsize=(10, 8))
    bars = plt.barh(range(len(top_features)), top_features['importance'], color='steelblue', alpha=0.8)
    plt.yticks(range(len(top_features)), top_features['feature'])
    plt.xlabel('Feature Importance')
    plt.title(f'Feature Importance - {model_name}', fontsize=14, fontweight='bold')
    plt.gca().invert_yaxis()
    plt.grid(True, alpha=0.3, axis='x')
    
    for i, bar in enumerate(bars):
        width = bar.get_width()
        plt.text(width + width*0.01, bar.get_y() + bar.get_height()/2,
                f'{width:.3f}', ha='left', va='center')
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=DPI, bbox_inches='tight')
        logger.info(f"Feature importance plot saved to {save_path}")
    
    return plt.gcf()

def plot_error_curve(train_errors: list, val_errors: list, model_name: str, save_path: str = None):
    """Plot training vs validation error curve for champion model."""
    logger.info(f"Creating error curve for {model_name}")
    
    if not train_errors or not val_errors:
        logger.warning(f"No error data available for {model_name}")
        return None
    
    plt.figure(figsize=FIGURE_SIZE)
    
    iterations = range(1, len(train_errors) + 1)
    plt.plot(iterations, train_errors, label='Training Error', color='blue', linewidth=2)
    plt.plot(iterations, val_errors, label='Validation Error', color='red', linewidth=2)
    
    min_val_error = min(val_errors)
    min_val_idx = val_errors.index(min_val_error)
    
    plt.axvline(x=min_val_idx + 1, color='green', linestyle='--', alpha=0.7,
               label=f'Optimal: Iteration {min_val_idx + 1}')
    plt.scatter([min_val_idx + 1], [min_val_error], color='green', s=100, zorder=5)
    
    plt.xlabel('Training Iterations')
    plt.ylabel('Error Rate')
    plt.title(f"{CHART_TITLES['error_curve']} - {model_name}", fontsize=14, fontweight='bold')
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=DPI, bbox_inches='tight')
        logger.info(f"Error curve saved to {save_path}")
    
    return plt.gcf()

def generate_all_visualizations(df: pd.DataFrame, eda_results: dict, model_results: dict, 
                                champion_model: str, output_dir: str = None):
    """Generate all required visualizations."""
    logger.info("Generating all visualizations")
    
    figures = {}
    
    try:
        fig1 = plot_sentiment_pnl_analysis(df, eda_results, 
                                           f"{output_dir}/sentiment_pnl_analysis.png" if output_dir else None)
        figures['sentiment_pnl_analysis'] = fig1
        
        if model_results:
            test_data = model_results['data_splits']
            y_test = test_data['y_test']
            X_test = test_data['X_test']
            
            # Correlation heatmap using test features
            fig2 = plot_correlation_heatmap(df, X_test, 
                                          f"{output_dir}/correlation_heatmap.png" if output_dir else None)
            figures['correlation_heatmap'] = fig2
            
            # Handle model prediction - Logistic Regression has a scaler tuple
            model_data = model_results[champion_model]['model']
            if champion_model == 'logistic_regression':
                model, scaler = model_data
                X_test_processed = scaler.transform(X_test)
                champion_pred = model.predict(X_test_processed)
            else:
                champion_pred = model_data.predict(X_test)
            
            fig3 = plot_confusion_matrix(y_test, champion_pred, champion_model,
                                        f"{output_dir}/confusion_matrix.png" if output_dir else None)
            figures['confusion_matrix'] = fig3
        
        fig4 = plot_cumulative_pnl(df, f"{output_dir}/cumulative_pnl.png" if output_dir else None)
        figures['cumulative_pnl'] = fig4
        
        fig5 = plot_temporal_analysis(df, eda_results, 
                                     f"{output_dir}/temporal_analysis.png" if output_dir else None)
        figures['temporal_analysis'] = fig5
        
        if model_results:
            for model_name in ['random_forest', 'xgboost']:
                if model_name in model_results:
                    importance = model_results[model_name]['feature_importance']
                    fig_name = f"feature_importance_{model_name}"
                    save_path = f"{output_dir}/{fig_name}.png" if output_dir else None
                    fig = plot_feature_importance(importance, model_name, save_path)
                    figures[fig_name] = fig
            
            # Error curve for XGBoost model (if available)
            if 'xgboost' in model_results and \
               'train_errors' in model_results['xgboost']['val_metrics']:
                train_errors = model_results['xgboost']['val_metrics']['train_errors']
                val_errors = model_results['xgboost']['val_metrics']['val_errors']
                fig_error = plot_error_curve(train_errors, val_errors, 'xgboost',
                                           f"{output_dir}/error_curve.png" if output_dir else None)
                figures['error_curve'] = fig_error
        
        logger.info(f"Generated {len(figures)} visualizations")
        
    except Exception as e:
        logger.error(f"Error generating visualizations: {str(e)}")
        raise
    
    return figures