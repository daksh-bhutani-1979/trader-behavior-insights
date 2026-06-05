import pandas as pd
import numpy as np
from pathlib import Path
import logging
from config import TRADER_DATA_FILE, FEAR_GREED_DATA_FILE, LOGGING_CONFIG

logging.basicConfig(**LOGGING_CONFIG)
logger = logging.getLogger(__name__)

def load_trader_data(file_path: Path = None) -> pd.DataFrame:
    """Load trader historical data from CSV file."""
    if file_path is None:
        file_path = TRADER_DATA_FILE
    
    try:
        logger.info(f"Loading trader data from {file_path}")
        
        df = pd.read_csv(file_path, dtype={
            'Account': 'string',
            'Coin': 'string', 
            'Execution Price': 'float64',
            'Size Tokens': 'float64',
            'Size USD': 'float64',
            'Side': 'string',
            'Timestamp IST': 'string',
            'Start Position': 'string',
            'Direction': 'string',
            'Closed PnL': 'string',
            'Transaction Hash': 'string',
            'Order ID': 'string',
            'Crossed': 'string',
            'Fee': 'float64',
            'Trade ID': 'string',
            'Timestamp': 'string'
        })
        
        logger.info(f"Successfully loaded {len(df):,} trader records")
        
        return df
        
    except FileNotFoundError:
        logger.error(f"Trader data file not found: {file_path}")
        raise
    except Exception as e:
        logger.error(f"Error loading trader data: {str(e)}")
        raise

def load_fear_greed_data(file_path: Path = None) -> pd.DataFrame:
    """Load Fear & Greed Index data from CSV file."""
    if file_path is None:
        file_path = FEAR_GREED_DATA_FILE
    
    try:
        logger.info(f"Loading Fear & Greed data from {file_path}")
        
        df = pd.read_csv(file_path, dtype={
            'timestamp': 'string',
            'value': 'int64',
            'classification': 'string',
            'date': 'string'
        })
        
        logger.info(f"Successfully loaded {len(df):,} Fear & Greed records")
        
        return df
        
    except FileNotFoundError:
        logger.error(f"Fear & Greed data file not found: {file_path}")
        raise
    except Exception as e:
        logger.error(f"Error loading Fear & Greed data: {str(e)}")
        raise

def validate_data_schema(df: pd.DataFrame, expected_schema: dict, dataset_name: str) -> bool:
    """Validate dataframe schema against expected columns and dtypes."""
    logger.info(f"Validating {dataset_name} schema")
    
    missing_cols = set(expected_schema.keys()) - set(df.columns)
    
    if missing_cols:
        logger.error(f"Missing columns in {dataset_name}: {missing_cols}")
        return False
    
    logger.info(f"{dataset_name} schema validation complete")
    return True

def check_data_quality_issues(df: pd.DataFrame, dataset_name: str) -> dict:
    """Check for common data quality issues and return findings."""
    logger.info(f"Checking data quality for {dataset_name}")
    
    issues = {
        'total_nulls': int(df.isnull().sum().sum()),
        'duplicate_rows': int(df.duplicated().sum())
    }
    
    logger.info(f"Data quality check complete for {dataset_name}")
    return issues
