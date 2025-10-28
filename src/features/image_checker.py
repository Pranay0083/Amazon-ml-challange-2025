"""
Quick diagnostic: Check what's in the image features
"""
import numpy as np
import pandas as pd

print("Loading image features...")
train_img = np.load('image_features_train.npy')

print(f"\nTrain image features shape: {train_img.shape}")
print(f"Mean: {train_img.mean():.4f}")
print(f"Std: {train_img.std():.4f}")
print(f"Min: {train_img.min():.4f}")
print(f"Max: {train_img.max():.4f}")

# Check if features are all zeros (failed downloads)
zero_rows = (train_img == 0).all(axis=1).sum()
print(f"\nRows with all zeros (failed images): {zero_rows:,} / {len(train_img):,} ({100*zero_rows/len(train_img):.1f}%)")

# Check variance
print(f"\nFeature variance across samples:")
print(f"  Mean variance: {train_img.var(axis=0).mean():.6f}")
print(f"  Features with zero variance: {(train_img.var(axis=0) == 0).sum()}")

# Sample a few features
print(f"\nSample of first image's features (first 10):")
print(train_img[0, :10])
