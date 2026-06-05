import os
from pathlib import Path

PROJECT_ROOT = Path(__file__).parent
DATA_DIR = PROJECT_ROOT / "data"

TRADER_DATA_FILE = DATA_DIR / "historical_data.csv"
FEAR_GREED_DATA_FILE = DATA_DIR / "fear_greed_index.csv"

PLOT_STYLE = "seaborn-v0_8"
FIGURE_SIZE = (12, 8)
DPI = 300

RANDOM_STATE = 42
TEST_SIZE = 0.15
VALIDATION_SIZE = 0.15
TRAIN_SIZE = 0.7

STRATIFY_SPLIT = True

CORRELATION_THRESHOLD = 0.5
P_VALUE_THRESHOLD = 0.05

MATCH_RATE_THRESHOLD = 0.9

CLASS_IMBALANCE_THRESHOLD = 0.7

SENTIMENT_MAPPING = {
    "Extreme Fear": 1,
    "Fear": 2,
    "Neutral": 3,
    "Greed": 4,
    "Extreme Greed": 5
}

SIDE_MAPPING = {
    "BUY": 1,
    "SELL": 0
}

MODEL_HYPERPARAMETERS = {
    "logistic_regression": {
        "random_state": RANDOM_STATE,
        "max_iter": 1000
    },
    "random_forest": {
        "n_estimators": 100,
        "random_state": RANDOM_STATE,
        "class_weight": "balanced",
        "max_depth_range": [10, 20, None],
        "min_samples_split_range": [20, 50, 100]
    },
    "xgboost": {
        "use_label_encoder": False,
        "eval_metric": "logloss",
        "random_state": RANDOM_STATE,
        "n_estimators_range": [50, 100, 200],
        "max_depth_range": [3, 5, 7],
        "learning_rate_range": [0.01, 0.1, 0.3]
    }
}

PLOT_CONFIGS = {
    "sentiment_colors": {
        "Extreme Fear": "#8B0000",
        "Fear": "#FF4500", 
        "Neutral": "#FFD700",
        "Greed": "#32CD32",
        "Extreme Greed": "#228B22"
    },
    "profit_colors": {
        "profit": "#228B22",
        "loss": "#8B0000",
        "zero": "#808080"
    }
}

LOGGING_CONFIG = {
    "level": "INFO",
    "format": "%(asctime)s - %(name)s - %(levelname)s - %(message)s"
}

CHART_TITLES = {
    "avg_pnl_by_sentiment": "Average PnL by Market Sentiment",
    "win_rate_by_sentiment": "Win Rate (%) by Market Sentiment", 
    "correlation_heatmap": "Feature Correlation Matrix",
    "confusion_matrix": "Confusion Matrix - Champion Model",
    "cumulative_pnl": "Cumulative PnL Over Time",
    "win_rate_by_day": "Win Rate (%) by Day of Week",
    "volume_by_hour": "Trade Volume by Hour of Day",
    "error_curve": "Training vs Validation Error - XGBoost"
}