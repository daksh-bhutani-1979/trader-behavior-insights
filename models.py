import pandas as pd
import numpy as np
import time
import sys
from sklearn.model_selection import train_test_split, GridSearchCV, PredefinedSplit
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix, roc_auc_score
try:
    import xgboost as xgb
    XGBOOST_AVAILABLE = True
except ImportError:
    XGBOOST_AVAILABLE = False
import logging
from typing import Dict, Tuple, Any
from config import LOGGING_CONFIG, MODEL_HYPERPARAMETERS, RANDOM_STATE, TRAIN_SIZE, VALIDATION_SIZE, TEST_SIZE

# Suppress INFO logging for professional console output
logging.basicConfig(**LOGGING_CONFIG)
logger = logging.getLogger(__name__)
logger.setLevel(logging.WARNING)

def format_elapsed_time(seconds: float) -> str:
    """Format elapsed time into a human-readable string (industry standard)."""
    if seconds < 60:
        return f"{seconds:.2f}s"
    minutes = int(seconds // 60)
    remaining_seconds = int(seconds % 60)
    return f"{minutes}m {remaining_seconds}s"

def split_data(X: pd.DataFrame, y: pd.Series, stratify: bool = True) -> Tuple:
    """Split data into train, validation, and test sets."""
    if stratify:
        X_temp, X_test, y_temp, y_test = train_test_split(
            X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE, stratify=y
        )
        
        validation_size_adjusted = VALIDATION_SIZE / (1 - TEST_SIZE)
        X_train, X_val, y_train, y_val = train_test_split(
            X_temp, y_temp, test_size=validation_size_adjusted, 
            random_state=RANDOM_STATE, stratify=y_temp
        )
    else:
        X_temp, X_test, y_temp, y_test = train_test_split(
            X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE
        )
        
        validation_size_adjusted = VALIDATION_SIZE / (1 - TEST_SIZE)
        X_train, X_val, y_train, y_val = train_test_split(
            X_temp, y_temp, test_size=validation_size_adjusted, random_state=RANDOM_STATE
        )
    
    return X_train, X_val, X_test, y_train, y_val, y_test

def train_logistic_regression(X_train: pd.DataFrame, y_train: pd.Series, 
                            X_val: pd.DataFrame, y_val: pd.Series) -> Tuple[Any, Dict[str, float]]:
    """Train and tune Logistic Regression model."""
    start_time = time.time()
    print(f"  - Logistic Regression: Training started...", flush=True)
    
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_val_scaled = scaler.transform(X_val)
    
    lr_params = MODEL_HYPERPARAMETERS['logistic_regression']
    
    lr_model = LogisticRegression(class_weight='balanced', **lr_params)
    lr_model.fit(X_train_scaled, y_train)
    
    val_pred = lr_model.predict(X_val_scaled)
    
    val_metrics = {
        'accuracy': accuracy_score(y_val, val_pred),
        'precision': precision_score(y_val, val_pred),
        'recall': recall_score(y_val, val_pred),
        'f1_score': f1_score(y_val, val_pred)
    }
    
    elapsed = time.time() - start_time
    print(f"  - Logistic Regression: Training COMPLETED ({format_elapsed_time(elapsed)})", flush=True)
    
    return (lr_model, scaler), val_metrics

def train_random_forest(X_train: pd.DataFrame, y_train: pd.Series, 
                       X_val: pd.DataFrame, y_val: pd.Series) -> Tuple[Any, Dict[str, float]]:
    """Train and tune Random Forest model using validation set."""
    start_time = time.time()
    print(f"  - Random Forest: Training started...", flush=True)
    
    # Use PredefinedSplit to tune on the validation set
    X_combined = pd.concat([X_train, X_val])
    y_combined = pd.concat([y_train, y_val])
    test_fold = np.concatenate([
        -1 * np.ones(len(X_train)), # -1 means use for training
        np.zeros(len(X_val))        # 0 means use for validation
    ])
    ps = PredefinedSplit(test_fold)
    
    rf_params = MODEL_HYPERPARAMETERS['random_forest'].copy()
    class_weight = rf_params.pop('class_weight', 'balanced')
    max_depth_range = rf_params.pop('max_depth_range')
    min_samples_split_range = rf_params.pop('min_samples_split_range')
    
    param_grid = {
        'max_depth': max_depth_range,
        'min_samples_split': min_samples_split_range
    }
    
    combinations = len(max_depth_range) * len(min_samples_split_range)
    print(f"    [Search] RF Hyperparameter grid: {combinations} combinations", flush=True)
    
    base_rf = RandomForestClassifier(class_weight=class_weight, **rf_params)
    
    grid_search = GridSearchCV(
        base_rf, param_grid, cv=ps, scoring='f1', 
        n_jobs=1
    )
    
    grid_search.fit(X_combined, y_combined)
    
    best_rf = grid_search.best_estimator_
    
    val_pred = best_rf.predict(X_val)
    
    val_metrics = {
        'accuracy': accuracy_score(y_val, val_pred),
        'precision': precision_score(y_val, val_pred),
        'recall': recall_score(y_val, val_pred),
        'f1_score': f1_score(y_val, val_pred),
        'best_params': grid_search.best_params_
    }
    
    elapsed = time.time() - start_time
    print(f"  - Random Forest: Training COMPLETED ({format_elapsed_time(elapsed)})", flush=True)
    
    return best_rf, val_metrics

def train_xgboost(X_train: pd.DataFrame, y_train: pd.Series, 
                 X_val: pd.DataFrame, y_val: pd.Series) -> Tuple[Any, Dict[str, float]]:
    """Train and tune XGBoost model using validation set for tuning and early stopping."""
    if not XGBOOST_AVAILABLE:
        return None, {'accuracy': 0, 'precision': 0, 'recall': 0, 'f1_score': 0}
    
    start_time = time.time()
    print(f"  - XGBoost: Training started...", flush=True)
    
    # Use PredefinedSplit for tuning
    X_combined = pd.concat([X_train, X_val])
    y_combined = pd.concat([y_train, y_val])
    test_fold = np.concatenate([
        -1 * np.ones(len(X_train)),
        np.zeros(len(X_val))
    ])
    ps = PredefinedSplit(test_fold)
    
    xgb_params = MODEL_HYPERPARAMETERS['xgboost'].copy()
    n_estimators_range = xgb_params.pop('n_estimators_range')
    max_depth_range = xgb_params.pop('max_depth_range')
    learning_rate_range = xgb_params.pop('learning_rate_range')
    
    # Move early stopping to constructor to avoid warnings and potential crashes
    xgb_params['early_stopping_rounds'] = 10
    
    param_grid = {
        'n_estimators': n_estimators_range,
        'max_depth': max_depth_range,
        'learning_rate': learning_rate_range
    }
    
    combinations = len(n_estimators_range) * len(max_depth_range) * len(learning_rate_range)
    print(f"    [Search] XGB Hyperparameter grid: {combinations} combinations", flush=True)
    
    # Calculate scale_pos_weight for class imbalance
    # scale_pos_weight = (count of negative samples) / (count of positive samples)
    num_pos = (y_train == 1).sum()
    num_neg = (y_train == 0).sum()
    scale_pos_weight = num_neg / num_pos if num_pos > 0 else 1.0
    
    base_xgb = xgb.XGBClassifier(scale_pos_weight=scale_pos_weight, **xgb_params)
    
    grid_search = GridSearchCV(
        base_xgb, param_grid, cv=ps, scoring='f1',
        n_jobs=1
    )
    
    # Fit on combined data
    grid_search.fit(X_combined, y_combined, 
                   eval_set=[(X_train, y_train), (X_val, y_val)],
                   verbose=False)
    
    best_xgb = grid_search.best_estimator_
    
    # Capture training history
    try:
        evals_result = best_xgb.evals_result()
        train_errors = evals_result['validation_0']['logloss']
        val_errors = evals_result['validation_1']['logloss']
    except Exception:
        train_errors = []
        val_errors = []
    
    val_pred = best_xgb.predict(X_val)
    
    val_metrics = {
        'accuracy': accuracy_score(y_val, val_pred),
        'precision': precision_score(y_val, val_pred),
        'recall': recall_score(y_val, val_pred),
        'f1_score': f1_score(y_val, val_pred),
        'best_params': grid_search.best_params_,
        'train_errors': train_errors,
        'val_errors': val_errors
    }
    
    elapsed = time.time() - start_time
    print(f"  - XGBoost: Training COMPLETED ({format_elapsed_time(elapsed)})", flush=True)
    
    return best_xgb, val_metrics

def evaluate_model(model_data: Tuple, X_test: pd.DataFrame, y_test: pd.Series, 
                  model_name: str, is_scaled: bool = False) -> Dict[str, float]:
    """Evaluate trained model on test set."""
    if is_scaled and len(model_data) == 2:
        model, scaler = model_data
        X_test_processed = scaler.transform(X_test)
    else:
        model = model_data[0] if isinstance(model_data, tuple) else model_data
        X_test_processed = X_test
    
    test_pred = model.predict(X_test_processed)
    
    if hasattr(model, 'predict_proba'):
        test_proba = model.predict_proba(X_test_processed)[:, 1]
        roc_auc = roc_auc_score(y_test, test_proba)
    else:
        roc_auc = None
    
    test_metrics = {
        'accuracy': accuracy_score(y_test, test_pred),
        'precision': precision_score(y_test, test_pred),
        'recall': recall_score(y_test, test_pred),
        'f1_score': f1_score(y_test, test_pred),
        'roc_auc': roc_auc
    }
    
    return test_metrics

def get_feature_importance(model: Any, feature_names: list, model_name: str) -> pd.DataFrame:
    """Extract feature importance from trained model."""
    importance_data = []
    
    if hasattr(model, 'feature_importances_'):
        importances = model.feature_importances_
        
        for name, importance in zip(feature_names, importances):
            importance_data.append({
                'feature': name,
                'importance': importance
            })
    
    elif hasattr(model, 'coef_'):
        coefficients = np.abs(model.coef_[0])
        
        for name, coef in zip(feature_names, coefficients):
            importance_data.append({
                'feature': name,
                'importance': coef
            })
    
    importance_df = pd.DataFrame(importance_data)
    importance_df = importance_df.sort_values('importance', ascending=False)
    
    return importance_df

def train_all_models(X: pd.DataFrame, y: pd.Series) -> Dict[str, Any]:
    """Train all three models and return results."""
    X_train, X_val, X_test, y_train, y_val, y_test = split_data(X, y)
    
    results = {
        'data_splits': {
            'X_train': X_train, 'X_val': X_val, 'X_test': X_test,
            'y_train': y_train, 'y_val': y_val, 'y_test': y_test
        }
    }
    
    # Logistic Regression
    lr_model_data, lr_val_metrics = train_logistic_regression(X_train, y_train, X_val, y_val)
    lr_test_metrics = evaluate_model(lr_model_data, X_test, y_test, "Logistic Regression", is_scaled=True)
    
    results['logistic_regression'] = {
        'model': lr_model_data,
        'val_metrics': lr_val_metrics,
        'test_metrics': lr_test_metrics,
        'feature_importance': get_feature_importance(lr_model_data[0], X_train.columns, "Logistic Regression")
    }
    
    # Random Forest
    rf_model, rf_val_metrics = train_random_forest(X_train, y_train, X_val, y_val)
    rf_test_metrics = evaluate_model(rf_model, X_test, y_test, "Random Forest")
    
    results['random_forest'] = {
        'model': rf_model,
        'val_metrics': rf_val_metrics,
        'test_metrics': rf_test_metrics,
        'feature_importance': get_feature_importance(rf_model, X_train.columns, "Random Forest")
    }
    
    # XGBoost
    xgb_model, xgb_val_metrics = train_xgboost(X_train, y_train, X_val, y_val)
    if xgb_model is not None:
        xgb_test_metrics = evaluate_model(xgb_model, X_test, y_test, "XGBoost")
        results['xgboost'] = {
            'model': xgb_model,
            'val_metrics': xgb_val_metrics,
            'test_metrics': xgb_test_metrics,
            'feature_importance': get_feature_importance(xgb_model, X_train.columns, "XGBoost")
        }
    
    return results

def select_champion_model(results: Dict[str, Any]) -> str:
    """Select the best performing model based on test F1-score."""
    test_f1_scores = {
        'logistic_regression': results['logistic_regression']['test_metrics']['f1_score'],
        'random_forest': results['random_forest']['test_metrics']['f1_score']
    }
    
    if 'xgboost' in results:
        test_f1_scores['xgboost'] = results['xgboost']['test_metrics']['f1_score']
    
    champion = max(test_f1_scores, key=test_f1_scores.get)
    
    return champion

def generate_model_comparison_table(results: Dict[str, Any]) -> pd.DataFrame:
    """Generate comparison table of all models."""
    comparison_data = []
    
    for model_name in ['logistic_regression', 'random_forest', 'xgboost']:
        if model_name not in results:
            continue
            
        model_results = results[model_name]
        
        for dataset in ['val_metrics', 'test_metrics']:
            for metric in ['accuracy', 'precision', 'recall', 'f1_score']:
                comparison_data.append({
                    'Model': model_name.replace('_', ' ').title(),
                    'Dataset': dataset.replace('_', ' ').title(),
                    'Metric': metric.replace('_', ' ').title(),
                    'Score': model_results[dataset][metric]
                })
    
    comparison_df = pd.DataFrame(comparison_data)
    comparison_pivot = comparison_df.pivot_table(
        index='Model', 
        columns=['Dataset', 'Metric'], 
        values='Score'
    ).round(4)
    
    return comparison_pivot
