import pandas as pd
from xgboost import XGBClassifier
from imblearn.over_sampling import SMOTE
from sklearn.model_selection import GridSearchCV

print("Loading data for tuning...")
# Load the full dataset we already created
try:
    full_data = pd.read_csv('full_intraday_data_with_features.csv', index_col='Datetime', parse_dates=True)
except FileNotFoundError:
    print("Error: 'full_intraday_data_with_features.csv' not found.")
    print("Please run model_trainer.py first to generate this file.")
    exit()

# --- Prepare Data ---
features = [
    'Open', 'High', 'Low', 'Close', 'Volume', 'SMA_50', 'RSI_14', 'MACD_12_26_9',
    'MACDh_12_26_9', 'MACDs_12_26_9', 'ATRr_14', 'BBL_20_2.0', 'BBM_20_2.0',
    'BBU_20_2.0', 'BBB_20_2.0', 'BBP_20_2.0', 'OBV', 'STOCHk_14_3_3', 'STOCHd_14_3_3'
]
features = [f for f in features if f in full_data.columns]
X = full_data[features]
y = full_data['Target']

# Apply SMOTE to the entire dataset for tuning purposes
print("Applying SMOTE to the full dataset...")
smote = SMOTE(random_state=42)
X_resampled, y_resampled = smote.fit_resample(X, y)

# Map labels for XGBoost
y_mapped = y_resampled.map({-1: 0, 0: 1, 1: 2})

# --- Hyperparameter Tuning using GridSearchCV ---

# Define the "grid" of hyperparameters to search.
# This is a small grid to start. Real-world grids are much larger.
param_grid = {
    'n_estimators': [100, 200],
    'max_depth': [3, 5],
    'learning_rate': [0.01, 0.1]
}

# Initialize the XGBoost model
xgb = XGBClassifier(
    objective='multi:softmax',
    num_class=3,
    use_label_encoder=False,
    eval_metric='mlogloss',
    random_state=42,
    n_jobs=-1
)

# Initialize GridSearchCV
# cv=3 means it will use 3-fold cross-validation.
# verbose=2 will print progress updates.
grid_search = GridSearchCV(estimator=xgb, param_grid=param_grid, cv=3, scoring='f1_weighted', verbose=2)

print("\nStarting hyperparameter tuning... This will take a long time.")
grid_search.fit(X_resampled, y_mapped)

print("\nTuning complete.")

# --- Show the Best Results ---
print("\n--- Best Hyperparameters Found ---")
print(grid_search.best_params_)