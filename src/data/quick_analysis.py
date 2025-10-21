import pandas as pd
import numpy as np
import re
from collections import Counter

print("Loading dataset (first 50K for quick analysis)...")
train = pd.read_csv('dataset/train.csv', nrows=50000)

print(f"\n{'='*60}")
print("DATASET ANALYSIS - PRICE PREDICTION")
print(f"{'='*60}")

# Basic stats
print(f"\n BASIC STATISTICS:")
print(f"Total samples: {len(train):,}")
print(f"Price range: ${train['price'].min():.2f} - ${train['price'].max():.2f}")
print(f"Mean price: ${train['price'].mean():.2f}")
print(f"Median price: ${train['price'].median():.2f}")
print(f"Std dev: ${train['price'].std():.2f}")

# Extract Value and Unit
def extract_value(text):
    match = re.search(r'Value:\s*([\d.]+)', str(text))
    return float(match.group(1)) if match else None

def extract_unit(text):
    match = re.search(r'Unit:\s*([^\n]+)', str(text))
    return match.group(1).strip() if match else None

def extract_pack_size(text):
    # Look for "Pack of X" or "(Pack of X)"
    match = re.search(r'\(Pack of (\d+)\)', str(text), re.IGNORECASE)
    if not match:
        match = re.search(r'Pack of (\d+)', str(text), re.IGNORECASE)
    return int(match.group(1)) if match else 1

print("\n  EXTRACTING FEATURES...")
train['value'] = train['catalog_content'].apply(extract_value)
train['unit'] = train['catalog_content'].apply(extract_unit)
train['pack_size'] = train['catalog_content'].apply(extract_pack_size)

# Calculate coverage
value_coverage = train['value'].notna().sum() / len(train) * 100
unit_coverage = train['unit'].notna().sum() / len(train) * 100
pack_coverage = (train['pack_size'] > 1).sum() / len(train) * 100

print(f"\n FEATURE COVERAGE:")
print(f"Value field present: {value_coverage:.1f}%")
print(f"Unit field present: {unit_coverage:.1f}%")
print(f"Pack size detected: {pack_coverage:.1f}%")

# Unit types
print(f"\n TOP 15 UNIT TYPES:")
unit_counts = Counter(train['unit'].dropna())
for unit, count in unit_counts.most_common(15):
    print(f"  {unit:20s}: {count:5d} ({count/len(train)*100:.1f}%)")

# Price correlation with Value
train_with_value = train.dropna(subset=['value'])
if len(train_with_value) > 0:
    correlation = train_with_value[['value', 'price']].corr().iloc[0, 1]
    print(f"\n CORRELATION ANALYSIS:")
    print(f"Value vs Price correlation: {correlation:.3f}")
    
    # Show examples
    print(f"\n EXAMPLE: How Value predicts Price")
    print(f"{'Value':<10} {'Unit':<15} {'Pack':<6} {'Price':<10} {'$/unit':<10}")
    print("-" * 60)
    for idx in train_with_value.head(10).index:
        val = train.loc[idx, 'value']
        unit = train.loc[idx, 'unit'] or 'N/A'
        pack = train.loc[idx, 'pack_size']
        price = train.loc[idx, 'price']
        per_unit = price / (val * pack) if val and val > 0 else 0
        print(f"{val:<10.1f} {unit:<15} {pack:<6} ${price:<9.2f} ${per_unit:<9.4f}")

# Pack size analysis
print(f"\n PACK SIZE DISTRIBUTION:")
pack_stats = train['pack_size'].value_counts().head(10)
for pack, count in pack_stats.items():
    avg_price = train[train['pack_size'] == pack]['price'].mean()
    print(f"  Pack of {pack:2d}: {count:5d} samples, avg price: ${avg_price:.2f}")

# Price by common units
print(f"\n AVERAGE PRICE BY UNIT TYPE (Top 10):")
for unit in list(unit_counts.keys())[:10]:
    unit_prices = train[train['unit'] == unit]['price']
    if len(unit_prices) > 10:  # Only if enough samples
        print(f"  {unit:20s}: ${unit_prices.mean():7.2f} (median: ${unit_prices.median():7.2f})")

# Key insights
print(f"\n{'='*60}")
print(" KEY INSIGHTS FOR MODEL:")
print(f"{'='*60}")
print(f"1. Value field is present in {value_coverage:.0f}% of samples - CRITICAL FEATURE!")
print(f"2. Correlation of {correlation:.3f} suggests strong predictive power")
print(f"3. Unit type varies widely - need categorical encoding")
print(f"4. Pack size affects pricing - create 'total_quantity' feature")
print(f"5. Price range is wide (${train['price'].min():.2f} to ${train['price'].max():.2f}) - use log transform")

print(f"\n RECOMMENDATION:")
print(f"   Feature engineering on Value, Unit, Pack size will be")
print(f"   HIGHLY EFFECTIVE for this problem!")
print(f"\n{'='*60}\n")
