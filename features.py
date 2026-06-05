import pandas as pd
import numpy as np
from typing import Tuple
import logging
from config import LOGGING_CONFIG, SENTIMENT_MAPPING, SIDE_MAPPING

logging.basicConfig(**LOGGING_CONFIG)
logger = logging.getLogger(__name__)

def create_target_variable(df: pd.DataFrame) -> pd.Series:
    """Create binary target variable: 1 if profitable, 0 otherwise."""
    logger.info("Creating target variable (is_profit)")
    
    is_profit = (df['Closed PnL'] > 0).astype(int)
    
    profit_count = is_profit.sum()
    loss_count = (is_profit == 0).sum()
    
    logger.info(f"Target variable distribution:")
    logger.info(f"  Profitable trades: {profit_count:,} ({profit_count/len(df)*100:.1f}%)")
    logger.info(f"  Losing trades: {loss_count:,} ({loss_count/len(df)*100:.1f}%)")
    
    return is_profit

def create_sentiment_features(df: pd.DataFrame) -> pd.DataFrame:
    """Create sentiment-related features."""
    logger.info("Creating sentiment features")
    
    features = pd.DataFrame(index=df.index)
    
    features['FNG_Value'] = df['value']
    
    features['sentiment_num'] = df['classification'].map(SENTIMENT_MAPPING).fillna(3).astype(int)
    
    features['is_extreme_fear'] = (df['classification'] == 'Extreme Fear').astype(int)
    features['is_fear'] = (df['classification'] == 'Fear').astype(int)
    features['is_neutral'] = (df['classification'] == 'Neutral').astype(int)
    features['is_greed'] = (df['classification'] == 'Greed').astype(int)
    features['is_extreme_greed'] = (df['classification'] == 'Extreme Greed').astype(int)
    
    features['sentiment_change'] = features['FNG_Value'].diff().fillna(0)
    features['sentiment_ma_7'] = features['FNG_Value'].rolling(window=7, min_periods=1).mean()
    
    logger.info(f"Created {len(features.columns)} sentiment features")
    return features

def create_temporal_features(df: pd.DataFrame) -> pd.DataFrame:
    """Create temporal/time-based features."""
    logger.info("Creating temporal features")
    
    features = pd.DataFrame(index=df.index)
    
    if 'datetime_utc' in df.columns and df['datetime_utc'].notna().any():
        features['hour'] = df['datetime_utc'].dt.hour
        features['day_of_week'] = df['datetime_utc'].dt.dayofweek
        features['month'] = df['datetime_utc'].dt.month
        features['is_weekend'] = df['datetime_utc'].dt.dayofweek.isin([5, 6]).astype(int)
        features['is_monday'] = (df['datetime_utc'].dt.dayofweek == 0).astype(int)
        features['is_friday'] = (df['datetime_utc'].dt.dayofweek == 4).astype(int)
        
        features['hour_sin'] = np.sin(2 * np.pi * features['hour'] / 24)
        features['hour_cos'] = np.cos(2 * np.pi * features['hour'] / 24)
        features['dow_sin'] = np.sin(2 * np.pi * features['day_of_week'] / 7)
        features['dow_cos'] = np.cos(2 * np.pi * features['day_of_week'] / 7)
    else:
        logger.warning("No datetime column found, creating default temporal features")
        features['hour'] = 0
        features['day_of_week'] = 0
        features['month'] = 1
        features['is_weekend'] = 0
        features['is_monday'] = 0
        features['is_friday'] = 0
        features['hour_sin'] = 0
        features['hour_cos'] = 1
        features['dow_sin'] = 0
        features['dow_cos'] = 1
    
    logger.info(f"Created {len(features.columns)} temporal features")
    return features

def create_trade_features(df: pd.DataFrame) -> pd.DataFrame:
    """Create trade-specific features."""
    logger.info("Creating trade features")
    
    features = pd.DataFrame(index=df.index)
    
    if 'Side' in df.columns:
        features['side_num'] = df['Side'].map(SIDE_MAPPING).fillna(0)
        features['is_buy'] = (df['Side'] == 'BUY').astype(int)
        features['is_sell'] = (df['Side'] == 'SELL').astype(int)
    else:
        features['side_num'] = 0
        features['is_buy'] = 0
        features['is_sell'] = 0
    
    if 'Size USD' in df.columns:
        features['log_size_usd'] = np.log1p(df['Size USD'])
        features['size_usd_squared'] = df['Size USD'] ** 2
        features['size_usd_bucket'] = pd.cut(df['Size USD'], 
                                           bins=[0, 100, 1000, 10000, float('inf')],
                                           labels=[0, 1, 2, 3]).fillna(0).astype(int)
    else:
        features['log_size_usd'] = 0
        features['size_usd_squared'] = 0
        features['size_usd_bucket'] = 0
    
    if 'Size Tokens' in df.columns:
        features['log_size_tokens'] = np.log1p(df['Size Tokens'])
    else:
        features['log_size_tokens'] = 0
    
    logger.info(f"Created {len(features.columns)} trade features")
    return features

def create_interaction_features(df: pd.DataFrame, base_features: pd.DataFrame) -> pd.DataFrame:
    """Create interaction features between different feature groups."""
    logger.info("Creating interaction features")
    
    features = pd.DataFrame(index=df.index)
    
    if 'sentiment_num' in base_features.columns and 'hour' in base_features.columns:
        features['sentiment_hour'] = base_features['sentiment_num'] * base_features['hour']
    
    if 'FNG_Value' in base_features.columns and 'side_num' in base_features.columns:
        features['sentiment_side'] = base_features['FNG_Value'] * base_features['side_num']
    
    if 'is_weekend' in base_features.columns and 'sentiment_num' in base_features.columns:
        features['weekend_sentiment'] = base_features['is_weekend'] * base_features['sentiment_num']
    
    if 'log_size_usd' in base_features.columns and 'sentiment_num' in base_features.columns:
        features['size_sentiment'] = base_features['log_size_usd'] * base_features['sentiment_num']
    
    logger.info(f"Created {len(features.columns)} interaction features")
    return features

def filter_ml_data(df: pd.DataFrame, target: pd.Series) -> Tuple[pd.DataFrame, pd.Series]:
    """Filter data for machine learning (exclude zero PnL trades)."""
    logger.info("Filtering data for ML training")
    
    initial_count = len(df)
    
    mask = df['Closed PnL'] != 0
    df_filtered = df[mask].copy()
    target_filtered = target[mask].copy()
    
    filtered_count = len(df_filtered)
    removed_count = initial_count - filtered_count
    
    logger.info(f"ML data filtering:")
    logger.info(f"  Initial records: {initial_count:,}")
    logger.info(f"  Records after filtering: {filtered_count:,}")
    logger.info(f"  Records removed (zero PnL): {removed_count:,}")
    
    return df_filtered, target_filtered

def check_feature_quality(features: pd.DataFrame, target: pd.Series) -> dict:
    """Check feature quality and identify potential issues."""
    logger.info("Checking feature quality")
    
    quality_report = {}
    
    null_counts = features.isnull().sum()
    if null_counts.any():
        quality_report['null_features'] = null_counts[null_counts > 0].to_dict()
        logger.warning(f"Features with null values: {quality_report['null_features']}")
    
    inf_counts = features.isin([np.inf, -np.inf]).sum()
    if inf_counts.any():
        quality_report['infinite_features'] = inf_counts[inf_counts > 0].to_dict()
        logger.warning(f"Features with infinite values: {quality_report['infinite_features']}")
    
    constant_features = []
    for col in features.columns:
        if features[col].nunique() <= 1:
            constant_features.append(col)
    
    if constant_features:
        quality_report['constant_features'] = constant_features
        logger.warning(f"Constant features (no variance): {constant_features}")
    
    class_balance = target.value_counts(normalize=True)
    quality_report['class_balance'] = class_balance.to_dict()
    quality_report['class_imbalance_ratio'] = class_balance.max() / class_balance.min()
    
    logger.info(f"Class distribution: {class_balance.to_dict()}")
    logger.info(f"Class imbalance ratio: {quality_report['class_imbalance_ratio']:.2f}")
    
    return quality_report

def create_complete_feature_set(df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.Series, dict]:
    """Create complete feature set for machine learning."""
    logger.info("Creating complete feature set")
    
    target = create_target_variable(df)
    
    df_ml, target_ml = filter_ml_data(df, target)
    
    sentiment_features = create_sentiment_features(df_ml)
    temporal_features = create_temporal_features(df_ml)
    trade_features = create_trade_features(df_ml)
    
    base_features = pd.concat([
        sentiment_features,
        temporal_features,
        trade_features
    ], axis=1)
    
    interaction_features = create_interaction_features(df_ml, base_features)
    
    final_features = pd.concat([
        base_features,
        interaction_features
    ], axis=1)
    
    quality_report = check_feature_quality(final_features, target_ml)
    
    logger.info(f"Feature engineering complete:")
    logger.info(f"  Total features: {len(final_features.columns)}")
    logger.info(f"  Training samples: {len(final_features):,}")
    logger.info(f"  Target distribution: {target_ml.value_counts().to_dict()}")
    
    return final_features, target_ml, quality_report