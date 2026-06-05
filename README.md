# Crypto Trader Behavior Insights 
 
A production-grade ML pipeline analyzing crypto trader profitability 
vs Bitcoin Fear & Greed Index sentiment. 
 
## Key Features / Pipeline Breakdown 
 
**Data Pipeline** 
- Real Hyperliquid trade data (211,224 trades, May 2023 – May 2025) 
- Temporal feature extraction (hour, day-of-week, session classification) 
- Bitcoin Fear & Greed Index integration (daily sentiment classification) 
 
**Exploratory Data Analysis** 
- Distribution analysis across trader segments and market sessions 
- Correlation analysis between sentiment indicators and profitability 
- Statistical significance testing (Chi-square, effect size measurement) 
 
**Feature Engineering** 
- 30 features including interaction terms (sentiment_hour, size_sentiment, etc.) 
- Categorical encoding and temporal binning 
- Engineered BEFORE data partitioning to ensure consistency 
 
**ML Pipeline** 
- Three models benchmarked: Logistic Regression, Random Forest, XGBoost 
- Hyperparameter tuning on validation set 
- Final evaluation on held-out test set 
 
## Results 
- **Data Analyzed**: 211,224 real Hyperliquid trades (May 2023 - May 2025) 
- **Total PnL Covered**: $10,254,486.95 
- **Champion Model**: Random Forest | F1: 0.9662 | Accuracy: 94.43% 
- **ROC-AUC**: 0.9775 
- **Strategy C (Model-guided)**: 140.4% PnL lift over random baseline 
- **Model Win Rate**: 98.8% on Strategy C simulation 
- **Correlation**: Pearson 0.0081 (p=0.0002) | Spearman 0.0381 (p=0.0000) — Statistically significant but practically weak; non-linear models capture hidden patterns better 
 
 **Research Question:** Do traders perform better or worse depending on market sentiment? 
 
 **Answer:** Yes — Chi-square confirmed a statistically significant link (p < 0.05). Sentiment is a contributing factor, but not the sole determinant. 
 
 ## Quality Assurance / ML Constraints 
  
 - ✅ Feature engineering performed BEFORE data partitioning 
 - ✅ StandardScaler fitted exclusively on training set (no leakage into val/test) 
 - ✅ Validation set used solely for hyperparameter tuning 
 - ✅ Test set touched only once — final evaluation only 
 - ✅ No data leakage by design 
 
## Project Structure 
- `config.py` — Configuration and hyperparameters 
- `data_loader.py` — Data ingestion and validation 
- `preprocessing.py` — Cleaning, formatting, merging 
- `eda.py` — Exploratory data analysis 
- `features.py` — Feature engineering pipeline (30 features) 
- `models.py` — ML model training and evaluation 
- `visualizations.py` — Charts and plots generation 
- `strategy_analysis.py` — Business impact & trading strategy simulation
- `test_pipeline.py` — Pipeline verification scripts 
- `main.py` — Entry point 
 
## Setup 
 1. Clone this repository 
 2. Create a `data/` folder in project root 
 3. Add your data files: 
    - `data/historical_data.csv` (Hyperliquid trader history) 
    - `data/fear_greed_index.csv` (Bitcoin Fear & Greed Index) 
 4. Install dependencies: `pip install -r requirements.txt` 
 5. Run: `python main.py` 
 
 ## Tech Stack 
 Python 3.11 | scikit-learn | XGBoost | pandas | matplotlib | seaborn 
 
 ## Key Visualizations Generated 
 - `sentiment_pnl_analysis.png` 
 - `correlation_heatmap.png` 
 - `strategy_pnl_comparison.png` 
 - `confidence_threshold_analysis.png` 
 - `feature_importance_random_forest.png` 
 - `confusion_matrix.png` 
 - `cumulative_pnl.png` 
 - `trading_lift_chart.png` 
 - `error_curve.png` — XGBoost training vs validation loss 
 
 ## Data 
 Data files not included — proprietary trading data. 
