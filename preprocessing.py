import pandas as pd
import numpy as np
from datetime import datetime
import pytz
import logging
from typing import Tuple
from config import LOGGING_CONFIG

logging.basicConfig(**LOGGING_CONFIG)
logger = logging.getLogger(__name__)

def clean_trader_data(df: pd.DataFrame) -> pd.DataFrame:
    """Clean and standardize trader data."""
    logger.info("Starting trader data cleaning")
    initial_count = len(df)
    
    df = df.copy()
    
    null_before = df.isnull().sum().sum()
    
    for col in df.select_dtypes(include=['object', 'string']).columns:
        if col in df.columns and df[col].dtype == 'object':
            # Only apply string operations if the column contains strings
            if df[col].apply(lambda x: isinstance(x, str)).all():
                df[col] = df[col].str.strip()
    
    df['Closed PnL'] = pd.to_numeric(df['Closed PnL'], errors='coerce').fillna(0).astype('float64')
    
    # Store original IST date before UTC conversion for merge key accuracy
    df['date_original'] = pd.to_datetime(df['Timestamp IST'], dayfirst=True, errors='coerce').dt.date
    if df['date_original'].isna().all():
        df['date_original'] = pd.to_datetime(df['Timestamp'], dayfirst=True, errors='coerce').dt.date
    
    df['Timestamp IST'] = pd.to_datetime(df['Timestamp IST'], dayfirst=True, errors='coerce')
    df['Timestamp'] = pd.to_datetime(df['Timestamp'], dayfirst=True, errors='coerce')
    
    # Use all columns for duplicate detection to avoid false positives
    duplicates_removed = df.duplicated().sum()
    df = df.drop_duplicates()
    
    null_after = df.isnull().sum().sum()
    
    logger.info(f"Trader data cleaning complete:")
    logger.info(f"  Initial records: {initial_count:,}")
    logger.info(f"  Records after cleaning: {len(df):,}")
    logger.info(f"  Duplicates removed: {duplicates_removed:,}")
    logger.info(f"  Null values before: {null_before:,}")
    logger.info(f"  Null values after: {null_after:,}")
    
    return df

def clean_fear_greed_data(df: pd.DataFrame) -> pd.DataFrame:
    """Clean and standardize Fear & Greed Index data."""
    logger.info("Starting Fear & Greed data cleaning")
    initial_count = len(df)
    
    df = df.copy()
    
    null_before = df.isnull().sum().sum()
    
    for col in df.select_dtypes(include=['object', 'string']).columns:
        if col in df.columns and df[col].dtype == 'object':
            # Only apply string operations if the column contains strings
            if df[col].apply(lambda x: isinstance(x, str)).all():
                df[col] = df[col].str.strip()
    
    df['timestamp'] = pd.to_datetime(df['timestamp'], errors='coerce')
    df['date'] = pd.to_datetime(df['date'], errors='coerce')
    
    duplicates_removed = df.duplicated().sum()
    df = df.drop_duplicates()
    
    null_after = df.isnull().sum().sum()
    
    logger.info(f"Fear & Greed data cleaning complete:")
    logger.info(f"  Initial records: {initial_count:,}")
    logger.info(f"  Records after cleaning: {len(df):,}")
    logger.info(f"  Duplicates removed: {duplicates_removed:,}")
    logger.info(f"  Null values before: {null_before:,}")
    logger.info(f"  Null values after: {null_after:,}")
    
    return df

def standardize_dates(df_trader: pd.DataFrame, df_fear_greed: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Standardize date columns to UTC format for both datasets."""
    logger.info("Standardizing dates across datasets")
    
    df_trader = df_trader.copy()
    df_fear_greed = df_fear_greed.copy()
    
    if 'Timestamp IST' in df_trader.columns and df_trader['Timestamp IST'].notna().any():
        ist_tz = pytz.timezone('Asia/Kolkata')
        timestamps = pd.to_datetime(df_trader['Timestamp IST'])
        if timestamps.dt.tz is None:
            df_trader['datetime_utc'] = timestamps.dt.tz_localize(ist_tz).dt.tz_convert(pytz.UTC)
        else:
            df_trader['datetime_utc'] = timestamps.dt.tz_convert(pytz.UTC)
    elif 'Timestamp' in df_trader.columns and df_trader['Timestamp'].notna().any():
        timestamps = pd.to_datetime(df_trader['Timestamp'])
        if timestamps.dt.tz is None:
            df_trader['datetime_utc'] = timestamps.dt.tz_localize(pytz.UTC)
        else:
            df_trader['datetime_utc'] = timestamps.dt.tz_convert(pytz.UTC)
    else:
        logger.warning("No valid timestamp column found in trader data")
        df_trader['datetime_utc'] = pd.NaT
    
    if 'timestamp' in df_fear_greed.columns and df_fear_greed['timestamp'].notna().any():
        timestamps = pd.to_datetime(df_fear_greed['timestamp'])
        if timestamps.dt.tz is None:
            df_fear_greed['datetime_utc'] = timestamps.dt.tz_localize(pytz.UTC)
        else:
            df_fear_greed['datetime_utc'] = timestamps.dt.tz_convert(pytz.UTC)
    elif 'date' in df_fear_greed.columns and df_fear_greed['date'].notna().any():
        timestamps = pd.to_datetime(df_fear_greed['date'])
        if timestamps.dt.tz is None:
            df_fear_greed['datetime_utc'] = timestamps.dt.tz_localize(pytz.UTC)
        else:
            df_fear_greed['datetime_utc'] = timestamps.dt.tz_convert(pytz.UTC)
    else:
        logger.warning("No valid timestamp column found in Fear & Greed data")
        df_fear_greed['datetime_utc'] = pd.NaT
    
    df_trader['date'] = df_trader['date_original']
    df_fear_greed['date'] = df_fear_greed['datetime_utc'].dt.date
    
    # Clean up temporary column
    if 'date_original' in df_trader.columns:
        df_trader = df_trader.drop(columns=['date_original'])
    
    logger.info("Date standardization complete")
    return df_trader, df_fear_greed

def merge_datasets(df_trader: pd.DataFrame, df_fear_greed: pd.DataFrame) -> pd.DataFrame:
    """Merge trader data with Fear & Greed data on date."""
    logger.info("Merging trader and Fear & Greed datasets")
    
    initial_trader_count = len(df_trader)
    initial_fear_greed_count = len(df_fear_greed)
    
    df_merged = df_trader.merge(
        df_fear_greed[['date', 'value', 'classification']], 
        on='date', 
        how='left',
        suffixes=('', '_fng')
    )
    
    matched_records = df_merged['value'].notna().sum()
    match_rate = matched_records / len(df_merged)
    unmatched_records = len(df_merged) - matched_records
    
    logger.info(f"Merge results:")
    logger.info(f"  Trader records: {initial_trader_count:,}")
    logger.info(f"  Fear & Greed records: {initial_fear_greed_count:,}")
    logger.info(f"  Merged records: {len(df_merged):,}")
    logger.info(f"  Matched records: {matched_records:,}")
    logger.info(f"  Unmatched records: {unmatched_records:,}")
    logger.info(f"  Match rate: {match_rate:.1%}")
    
    if match_rate < 0.9:
        logger.warning(f"Low match rate: {match_rate:.1%} (threshold: 90%)")
    
    df_merged = df_merged.dropna(subset=['value'])
    logger.info(f"Final dataset after removing unmatched records: {len(df_merged):,}")
    
    return df_merged

def handle_missing_values(df: pd.DataFrame, strategy: str = 'drop') -> pd.DataFrame:
    """Handle missing values in the dataset."""
    logger.info(f"Handling missing values with strategy: {strategy}")
    
    null_summary = df.isnull().sum()
    null_cols = null_summary[null_summary > 0]
    
    if len(null_cols) == 0:
        logger.info("No missing values found")
        return df
    
    logger.info(f"Missing values found in {len(null_cols)} columns:")
    for col, count in null_cols.items():
        pct = (count / len(df)) * 100
        logger.info(f"  {col}: {count:,} ({pct:.1f}%)")
    
    if strategy == 'drop':
        df_clean = df.dropna()
        logger.info(f"Dropped {len(df) - len(df_clean):,} rows with missing values")
    elif strategy == 'forward_fill':
        df_clean = df.ffill()
        logger.info("Applied forward fill for missing values")
    else:
        logger.warning(f"Unknown strategy: {strategy}. Returning original data.")
        df_clean = df
    
    return df_clean

def validate_cleaned_data(df: pd.DataFrame) -> bool:
    """Validate the cleaned dataset meets requirements."""
    logger.info("Validating cleaned data")
    
    required_cols = ['Closed PnL', 'value', 'classification', 'date']
    missing_cols = [col for col in required_cols if col not in df.columns]
    
    if missing_cols:
        logger.error(f"Missing required columns: {missing_cols}")
        return False
    
    if df['Closed PnL'].isna().any():
        logger.error("Closed PnL contains null values")
        return False
    
    if df['value'].isna().any():
        logger.error("Fear & Greed value contains null values")
        return False
    
    if not df['Closed PnL'].dtype in ['float64', 'int64']:
        logger.error("Closed PnL is not numeric")
        return False
    
    logger.info("Data validation passed")
    return True