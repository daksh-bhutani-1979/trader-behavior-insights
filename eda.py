import pandas as pd
import numpy as np
from scipy import stats
import logging
from config import LOGGING_CONFIG, SENTIMENT_MAPPING

logging.basicConfig(**LOGGING_CONFIG)
logger = logging.getLogger(__name__)

def analyze_sentiment_distribution(df: pd.DataFrame) -> pd.DataFrame:
    """Analyze distribution of market sentiment classifications."""
    logger.info("Analyzing sentiment distribution")
    
    sentiment_counts = df['classification'].value_counts()
    sentiment_pct = df['classification'].value_counts(normalize=True) * 100
    
    sentiment_summary = pd.DataFrame({
        'Count': sentiment_counts,
        'Percentage': sentiment_pct
    }).round(2)
    
    logger.info("Sentiment distribution:")
    for sentiment, row in sentiment_summary.iterrows():
        logger.info(f"  {sentiment}: {row['Count']:,} ({row['Percentage']:.1f}%)")
    
    return sentiment_summary

def analyze_profitability_by_sentiment(df: pd.DataFrame) -> pd.DataFrame:
    """Analyze profitability metrics grouped by sentiment."""
    logger.info("Analyzing profitability by sentiment")
    
    profitability = df.groupby('classification')['Closed PnL'].agg([
        'count', 'mean', 'median', 'std', 'min', 'max'
    ]).round(4)
    
    profitability['win_rate'] = df.groupby('classification').apply(
        lambda x: (x['Closed PnL'] > 0).mean() * 100
    ).round(2)
    
    logger.info("Profitability by sentiment:")
    for sentiment, row in profitability.iterrows():
        logger.info(f"  {sentiment}:")
        logger.info(f"    Avg PnL: ${row['mean']:.2f}, Median: ${row['median']:.2f}")
        logger.info(f"    Std Dev: ${row['std']:.2f}, Win Rate: {row['win_rate']:.1f}%")
    
    return profitability

def analyze_trade_direction(df: pd.DataFrame) -> pd.DataFrame:
    """Analyze trade direction patterns and profitability."""
    logger.info("Analyzing trade direction patterns")
    
    if 'Side' not in df.columns:
        logger.warning("Side column not found, skipping trade direction analysis")
        return pd.DataFrame()
    
    direction_analysis = df.groupby('Side').agg({
        'Closed PnL': ['count', 'mean', 'sum', 'std'],
        'Size USD': ['mean', 'sum']
    }).round(4)
    
    direction_analysis.columns = ['_'.join(col).strip() for col in direction_analysis.columns]
    
    win_rates = df.groupby('Side').apply(
        lambda x: (x['Closed PnL'] > 0).mean() * 100
    ).round(2)
    
    direction_analysis['win_rate'] = win_rates
    
    logger.info("Trade direction analysis:")
    for side, row in direction_analysis.iterrows():
        logger.info(f"  {side}:")
        logger.info(f"    Count: {row['Closed PnL_count']:,}, Avg PnL: ${row['Closed PnL_mean']:.2f}")
        logger.info(f"    Total PnL: ${row['Closed PnL_sum']:.2f}, Win Rate: {row['win_rate']:.1f}%")
    
    return direction_analysis

def analyze_pnl_distribution(df: pd.DataFrame) -> dict:
    """Analyze PnL distribution and statistical properties."""
    logger.info("Analyzing PnL distribution")
    
    pnl_stats = {
        'total_trades': len(df),
        'profitable_trades': (df['Closed PnL'] > 0).sum(),
        'loss_trades': (df['Closed PnL'] < 0).sum(),
        'zero_trades': (df['Closed PnL'] == 0).sum(),
        'win_rate': (df['Closed PnL'] > 0).mean() * 100,
        'avg_pnl': df['Closed PnL'].mean(),
        'median_pnl': df['Closed PnL'].median(),
        'std_pnl': df['Closed PnL'].std(),
        'skewness': stats.skew(df['Closed PnL']),
        'kurtosis': stats.kurtosis(df['Closed PnL']),
        'total_pnl': df['Closed PnL'].sum(),
        'max_profit': df['Closed PnL'].max(),
        'max_loss': df['Closed PnL'].min()
    }
    
    logger.info("PnL Distribution Summary:")
    logger.info(f"  Total Trades: {pnl_stats['total_trades']:,}")
    logger.info(f"  Win Rate: {pnl_stats['win_rate']:.1f}%")
    logger.info(f"  Avg PnL: ${pnl_stats['avg_pnl']:.2f}")
    logger.info(f"  Total PnL: ${pnl_stats['total_pnl']:.2f}")
    logger.info(f"  Skewness: {pnl_stats['skewness']:.3f}")
    logger.info(f"  Kurtosis: {pnl_stats['kurtosis']:.3f}")
    
    return pnl_stats

def analyze_temporal_patterns(df: pd.DataFrame) -> dict:
    """Analyze temporal trading patterns."""
    logger.info("Analyzing temporal patterns")
    
    patterns = {}
    
    if 'datetime_utc' in df.columns and df['datetime_utc'].notna().any():
        df_temp = df.copy()
        df_temp['hour'] = df_temp['datetime_utc'].dt.hour
        df_temp['day_of_week'] = df_temp['datetime_utc'].dt.dayofweek
        df_temp['is_weekend'] = df_temp['day_of_week'].isin([5, 6])
        
        patterns['hourly_volume'] = df_temp.groupby('hour').size()
        patterns['hourly_avg_pnl'] = df_temp.groupby('hour')['Closed PnL'].mean()
        
        patterns['daily_volume'] = df_temp.groupby('day_of_week').size()
        patterns['daily_avg_pnl'] = df_temp.groupby('day_of_week')['Closed PnL'].mean()
        
        patterns['weekend_comparison'] = {
            'weekday_trades': (~df_temp['is_weekend']).sum(),
            'weekend_trades': df_temp['is_weekend'].sum(),
            'weekday_avg_pnl': df_temp[~df_temp['is_weekend']]['Closed PnL'].mean(),
            'weekend_avg_pnl': df_temp[df_temp['is_weekend']]['Closed PnL'].mean()
        }
        
        logger.info("Temporal patterns identified:")
        logger.info(f"  Peak trading hour: {patterns['hourly_volume'].idxmax()}:00")
        logger.info(f"  Best hour for PnL: {patterns['hourly_avg_pnl'].idxmax()}:00")
        logger.info(f"  Busiest day: {['Mon', 'Tue', 'Wed', 'Thu', 'Fri', 'Sat', 'Sun'][patterns['daily_volume'].idxmax()]}")
        logger.info(f"  Best day for PnL: {['Mon', 'Tue', 'Wed', 'Thu', 'Fri', 'Sat', 'Sun'][patterns['daily_avg_pnl'].idxmax()]}")
    
    return patterns

def analyze_coin_performance(df: pd.DataFrame, top_n: int = 10) -> pd.DataFrame:
    """Analyze performance by cryptocurrency."""
    logger.info(f"Analyzing top {top_n} performing coins")
    
    if 'Coin' not in df.columns:
        logger.warning("Coin column not found, skipping coin analysis")
        return pd.DataFrame()
    
    coin_stats = df.groupby('Coin').agg({
        'Closed PnL': ['count', 'mean', 'sum', 'std'],
        'Size USD': ['mean', 'sum']
    }).round(4)
    
    coin_stats.columns = ['_'.join(col).strip() for col in coin_stats.columns]
    
    coin_stats['win_rate'] = df.groupby('Coin').apply(
        lambda x: (x['Closed PnL'] > 0).mean() * 100
    ).round(2)
    
    coin_stats = coin_stats.sort_values('Closed PnL_mean', ascending=False)
    
    top_coins = coin_stats.head(top_n)
    
    logger.info(f"Top {top_n} coins by average PnL:")
    for coin, row in top_coins.iterrows():
        logger.info(f"  {coin}: Avg PnL ${row['Closed PnL_mean']:.2f}, Win Rate {row['win_rate']:.1f}%")
    
    return coin_stats

def calculate_correlations(df: pd.DataFrame) -> dict:
    """Calculate key correlations for statistical analysis."""
    logger.info("Calculating correlations")
    
    correlations = {}
    
    if 'value' in df.columns and 'Closed PnL' in df.columns:
        valid_data = df[['value', 'Closed PnL']].dropna()
        
        if len(valid_data) > 10:
            pearson_r, pearson_p = stats.pearsonr(valid_data['value'], valid_data['Closed PnL'])
            spearman_r, spearman_p = stats.spearmanr(valid_data['value'], valid_data['Closed PnL'])
            
            correlations['pearson'] = {
                'correlation': pearson_r,
                'p_value': pearson_p,
                'significant': pearson_p < 0.05
            }
            
            correlations['spearman'] = {
                'correlation': spearman_r,
                'p_value': spearman_p,
                'significant': spearman_p < 0.05
            }
            
            logger.info(f"Correlation analysis:")
            logger.info(f"  Pearson r: {pearson_r:.4f} (p={pearson_p:.4f})")
            logger.info(f"  Spearman r: {spearman_r:.4f} (p={spearman_p:.4f})")
    
    return correlations

def run_complete_eda(df: pd.DataFrame) -> dict:
    """Run complete exploratory data analysis."""
    logger.info("Starting complete EDA")
    
    eda_results = {}
    
    eda_results['sentiment_distribution'] = analyze_sentiment_distribution(df)
    eda_results['profitability_by_sentiment'] = analyze_profitability_by_sentiment(df)
    eda_results['trade_direction'] = analyze_trade_direction(df)
    eda_results['pnl_distribution'] = analyze_pnl_distribution(df)
    eda_results['temporal_patterns'] = analyze_temporal_patterns(df)
    eda_results['coin_performance'] = analyze_coin_performance(df)
    eda_results['correlations'] = calculate_correlations(df)
    
    logger.info("EDA complete")
    return eda_results