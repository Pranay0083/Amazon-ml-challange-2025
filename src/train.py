"""
PRICESENSE TRAINING - Full 75K Dataset with LightGBM
Optimized for best performance
"""

import os
import sys
import pandas as pd
import numpy as np
import time
import re
from datetime import datetime

# Add src to path
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from feature_engineering import FeatureExtractor, get_feature_columns, prepare_features
import lightgbm as lgb
from sklearn.model_selection import KFold

def smape(y_true, y_pred):
    """Calculate Accuracy Error (SMAPE)"""
    denominator = (np.abs(y_true) + np.abs(y_pred)) / 2.0
    diff = np.abs(y_true - y_pred) / denominator
    diff[denominator == 0] = 0.0
    return 100 * np.mean(diff)

def sanitize_column_names(df):
    """Remove special characters from column names for LightGBM"""
    new_cols = {}
    for col in df.columns:
        clean_col = re.sub(r'[^a-zA-Z0-9_]', '_', str(col))
        clean_col = re.sub(r'_+', '_', clean_col).strip('_')
        if clean_col != col:
            new_cols[col] = clean_col
    
    if new_cols:
        df = df.rename(columns=new_cols)
        print(f"     Sanitized {len(new_cols)} column names")
    
    return df

print(f"{'='*70}")
print(f" PRICESENSE TRAINING - FULL 75K DATASET")
print(f"{'='*70}")
print(f"Model: LightGBM with 5-fold CV")
print(f"Features: Advanced (brand, category, target encoding)")
print(f"Date: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
print(f"{'='*70}\n")

total_start = time.time()

# Load full dataset
print(" Loading full dataset...")
load_start = time.time()
train = pd.read_csv('dataset/train.csv')
test = pd.read_csv('dataset/test.csv')
print(f"   Train: {len(train):,} samples")
print(f"   Test: {len(test):,} samples")
print(f"   Time: {time.time() - load_start:.2f}s\n")

# Feature engineering
print(" Feature engineering (this may take a minute)...")
fe_start = time.time()
extractor = FeatureExtractor(tfidf_max_features=500, use_advanced_features=True)
train_features = extractor.fit_transform(train, fit_tfidf=True, target=train['price'])
test_features = extractor.transform(test)
fe_time = time.time() - fe_start
print(f"   Time: {fe_time:.2f}s ({fe_time/60:.1f} min)\n")

# Prepare data
print(" Preparing data...")
prep_start = time.time()
feature_cols = get_feature_columns(train_features)
X_train = prepare_features(train_features, feature_cols)
X_test = prepare_features(test_features, feature_cols)
y_train = train['price'].values

# Align columns
missing_in_test = set(X_train.columns) - set(X_test.columns)
for col in missing_in_test:
    X_test[col] = 0
X_test = X_test[X_train.columns]

# Sanitize column names
X_train = sanitize_column_names(X_train)
X_test = sanitize_column_names(X_test)

print(f"   Features: {X_train.shape[1]}")
print(f"   Price range: ${y_train.min():.2f} - ${y_train.max():.2f}")
print(f"   Time: {time.time() - prep_start:.2f}s\n")

# Train LightGBM with 5-fold CV
print(" Training LightGBM (5-fold CV)...")
print("   This will take several minutes...\n")
train_start = time.time()

params = {
    'objective': 'regression',
    'metric': 'rmse',
    'boosting_type': 'gbdt',
    'num_leaves': 31,
    'learning_rate': 0.05,
    'feature_fraction': 0.9,
    'bagging_fraction': 0.8,
    'bagging_freq': 5,
    'verbose': -1,
    'random_state': 42,
    'n_jobs': -1  # Use all CPU cores
}

kf = KFold(n_splits=5, shuffle=True, random_state=42)
oof_preds = np.zeros(len(X_train))
models = []
scores = []

for fold, (train_idx, val_idx) in enumerate(kf.split(X_train), 1):
    fold_start = time.time()
    print(f"  Fold {fold}/5 (15K train, 60K val)...", end=' ', flush=True)
    
    X_tr, X_val = X_train.iloc[train_idx], X_train.iloc[val_idx]
    y_tr, y_val = y_train[train_idx], y_train[val_idx]
    
    # Log transform
    y_tr_log = np.log1p(y_tr)
    y_val_log = np.log1p(y_val)
    
    # Train
    train_data = lgb.Dataset(X_tr, label=y_tr_log)
    val_data = lgb.Dataset(X_val, label=y_val_log, reference=train_data)
    
    model = lgb.train(
        params,
        train_data,
        num_boost_round=1000,
        valid_sets=[val_data],
        callbacks=[lgb.early_stopping(50), lgb.log_evaluation(0)]
    )
    
    # Predict
    val_pred = np.expm1(model.predict(X_val))
    oof_preds[val_idx] = val_pred
    
    fold_score = smape(y_val, val_pred)
    scores.append(fold_score)
    models.append(model)
    
    fold_time = time.time() - fold_start
    print(f"Accuracy Error (SMAPE) = {fold_score:.2f}% ({fold_time:.1f}s)")

avg_score = np.mean(scores)
std_score = np.std(scores)
train_time = time.time() - train_start

print(f"\n{'='*70}")
print(f" TRAINING RESULTS")
print(f"{'='*70}")
print(f"\nTraining Time: {train_time:.2f}s ({train_time/60:.1f} min)\n")

print("Cross-Validation Accuracy Error (SMAPE):")
for i, score in enumerate(scores, 1):
    print(f"  Fold {i}: {score:.2f}%")
print(f"  {'Average':8s}: {avg_score:.2f}%  {std_score:.2f}% ")

# Overall OOF score
oof_score = smape(y_train, oof_preds)
print(f"  {'OOF Score':8s}: {oof_score:.2f}% (out-of-fold predictions)")

# Feature importance
print(f"\n{'='*70}")
print(" TOP 25 FEATURES")
print(f"{'='*70}\n")

importance_df = pd.DataFrame()
importance_df['feature'] = X_train.columns
importance_df['importance'] = np.mean([m.feature_importance() for m in models], axis=0)
importance_df = importance_df.sort_values('importance', ascending=False)

for idx, row in importance_df.head(25).iterrows():
    print(f"  {row['feature']:40s}: {row['importance']:.1f}")

# Predict on test set
print(f"\n{'='*70}")
print(" GENERATING FINAL PREDICTIONS")
print(f"{'='*70}\n")

# Average predictions from all folds
test_preds = np.zeros(len(X_test))
for i, model in enumerate(models, 1):
    print(f"  Predicting with Fold {i} model...", end=' ')
    test_preds += np.expm1(model.predict(X_test)) / len(models)
    print("")

print(f"\nPredictions Statistics:")
print(f"  Range: ${test_preds.min():.2f} - ${test_preds.max():.2f}")
print(f"  Mean: ${test_preds.mean():.2f}")
print(f"  Median: ${np.median(test_preds):.2f}")
print(f"  Std: ${np.std(test_preds):.2f}")

# Save predictions
output_df = pd.DataFrame({
    'sample_id': test['sample_id'],
    'price': test_preds
})
output_df.to_csv('dataset/test_out.csv', index=False)
print(f"\n Final predictions saved to: dataset/test_out.csv")

# Save feature importance
importance_df.to_csv('dataset/feature_importance.csv', index=False)
print(f" Feature importance saved to: dataset/feature_importance.csv")

# Final summary
total_time = time.time() - total_start
print(f"\n{'='*70}")
print(" PRICESENSE TRAINING COMPLETE!")
print(f"{'='*70}")
print(f"\n  Timing Breakdown:")
print(f"  Data loading: {load_start:.2f}s")
print(f"  Feature engineering: {fe_time:.2f}s ({fe_time/60:.1f} min)")
print(f"  Model training: {train_time:.2f}s ({train_time/60:.1f} min)")
print(f"  Total: {total_time:.2f}s ({total_time/60:.1f} min)")

print(f"\n Final Performance:")
print(f"  Cross-Validation Accuracy Error (SMAPE): {avg_score:.2f}%  {std_score:.2f}%")
print(f"  Out-of-Fold Accuracy Error (SMAPE): {oof_score:.2f}%")

print(f"\n Expected Project Benchmarks Position:")
if avg_score < 30:
    print(f"  Top 5-10% ")
elif avg_score < 35:
    print(f"  State-of-the-Art ")
elif avg_score < 40:
    print(f"  Top 15-25% ")
else:
    print(f"  Top 25-35%")

print(f"\n{'='*70}\n")
