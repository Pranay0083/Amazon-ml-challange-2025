"""
PRODUCTION INFERENCE SCRIPT
Load saved model and make predictions on new data

Usage:
    python predict.py --input data.csv --output predictions.csv
    python predict.py  # Uses dataset/test.csv by default
"""

import os
import sys
import pandas as pd
import numpy as np
import pickle
import argparse
import re

# Add src to path
sys.path.append('src')

from feature_engineering import get_feature_columns, prepare_features
import lightgbm as lgb

def sanitize_column_names(df):
    """Remove special characters from column names for LightGBM and handle duplicates"""
    # First, check if there are already duplicate column names in the input
    if len(df.columns) != len(set(df.columns)):
        print(f"     WARNING: Found duplicate column names in input!")
        # Make columns unique by adding suffixes
        cols = []
        seen = {}
        for col in df.columns:
            if col in seen:
                seen[col] += 1
                cols.append(f"{col}_dup{seen[col]}")
            else:
                seen[col] = 0
                cols.append(col)
        df.columns = cols
    
    # Now sanitize column names
    new_cols = {}
    final_names = []
    seen_clean = {}
    
    for col in df.columns:
        # Sanitize the column name
        clean_col = re.sub(r'[^a-zA-Z0-9_]', '_', str(col))
        clean_col = re.sub(r'_+', '_', clean_col).strip('_')
        
        # Handle duplicates after sanitization by adding a suffix
        original_clean = clean_col
        counter = 1
        while clean_col in seen_clean.values():
            clean_col = f"{original_clean}_{counter}"
            counter += 1
        
        seen_clean[col] = clean_col
        final_names.append(clean_col)
        
        if clean_col != col:
            new_cols[col] = clean_col
    
    if new_cols:
        df.columns = final_names
    
    return df

def load_production_model():
    """Load saved model and pipeline"""
    print(" Loading production model...")
    
    # Load LightGBM model
    model_path = 'models/lightgbm_model.txt'
    if not os.path.exists(model_path):
        raise FileNotFoundError(f"Model not found: {model_path}\nRun 'python train_and_save_model.py' first!")
    
    model = lgb.Booster(model_file=model_path)
    print(f"    Model loaded: {model_path}")
    
    # Load feature extractor
    extractor_path = 'models/feature_extractor.pkl'
    with open(extractor_path, 'rb') as f:
        extractor = pickle.load(f)
    print(f"    Feature extractor loaded: {extractor_path}")
    
    # Load feature columns
    feature_cols_path = 'models/feature_columns.pkl'
    with open(feature_cols_path, 'rb') as f:
        feature_columns = pickle.load(f)
    print(f"    Feature columns loaded: {len(feature_columns)} features")
    
    # Load metadata
    metadata_path = 'models/model_metadata.pkl'
    with open(metadata_path, 'rb') as f:
        metadata = pickle.load(f)
    print(f"    Metadata loaded")
    print(f"\n   Model Info:")
    print(f"     Trained: {metadata['training_date']}")
    print(f"     Validation Accuracy Error (SMAPE): {metadata['val_smape']:.2f}%")
    print(f"     Features: {metadata['num_features']}")
    print(f"     Best iteration: {metadata['best_iteration']}\n")
    
    return model, extractor, feature_columns, metadata

def predict(input_file, output_file):
    """Make predictions on new data"""
    
    # Load model
    model, extractor, feature_columns, metadata = load_production_model()
    
    # Load data
    print(f" Loading data: {input_file}")
    data = pd.read_csv(input_file)
    print(f"   Samples: {len(data):,}\n")
    
    # Extract features
    print(" Extracting features...")
    features = extractor.transform(data)
    print(f"   Features extracted: {len(features.columns)}\n")
    
    # Prepare data
    print(" Preparing data...")
    feature_cols = get_feature_columns(features)
    X = prepare_features(features, feature_cols)
    
    # Align columns with training data
    for col in feature_columns:
        if col not in X.columns:
            X[col] = 0
    
    X = X[feature_columns]
    X = sanitize_column_names(X)
    
    print(f"   Final shape: {X.shape}\n")
    
    # Predict
    print(" Making predictions...")
    predictions_log = model.predict(X)
    predictions = np.expm1(predictions_log)  # Reverse log transform
    
    print(f"   Predictions:")
    print(f"     Range: ${predictions.min():.2f} - ${predictions.max():.2f}")
    print(f"     Mean: ${predictions.mean():.2f}")
    print(f"     Median: ${np.median(predictions):.2f}\n")
    
    # Save predictions
    print(f" Saving predictions: {output_file}")
    output_df = pd.DataFrame({
        'sample_id': data['sample_id'],
        'price': predictions
    })
    output_df.to_csv(output_file, index=False)
    print(f"    Saved {len(output_df):,} predictions\n")
    
    print(" Done!\n")
    return predictions

def main():
    parser = argparse.ArgumentParser(description='Make predictions using trained model')
    parser.add_argument('--input', type=str, default='dataset/test.csv',
                       help='Input CSV file (default: dataset/test.csv)')
    parser.add_argument('--output', type=str, default='dataset/test_out.csv',
                       help='Output CSV file (default: dataset/test_out.csv)')
    
    args = parser.parse_args()
    
    print(f"{'='*70}")
    print(f" PRODUCTION INFERENCE")
    print(f"{'='*70}")
    print(f"Input: {args.input}")
    print(f"Output: {args.output}")
    print(f"{'='*70}\n")
    
    # Check if model exists
    if not os.path.exists('models/lightgbm_model.txt'):
        print(" Error: Model not found!")
        print("   Please run 'python train_and_save_model.py' first to train and save the model.\n")
        sys.exit(1)
    
    # Make predictions
    predict(args.input, args.output)

if __name__ == '__main__':
    main()
