import pandas as pd
import numpy as np

# Load first 10000 rows for quick analysis
print("Loading data...")
train = pd.read_csv('dataset/train.csv', nrows=10000)

print('=== DATASET STATS ===')
print(f'Rows loaded: {len(train)}')
print(f'\nColumns: {list(train.columns)}')
print(f'\nPrice statistics:')
print(train['price'].describe())
print(f'\nPrice range: ${train["price"].min():.2f} - ${train["price"].max():.2f}')
print(f'Mean price: ${train["price"].mean():.2f}')
print(f'Median price: ${train["price"].median():.2f}')

print(f'\n=== CATALOG CONTENT ANALYSIS ===')
print(f'Avg catalog length: {train["catalog_content"].str.len().mean():.0f} chars')
print(f'Max catalog length: {train["catalog_content"].str.len().max():.0f} chars')
print(f'Min catalog length: {train["catalog_content"].str.len().min():.0f} chars')

# Check for missing values
print(f'\n=== MISSING VALUES ===')
print(train.isnull().sum())

# Check value/unit presence
print(f'\n=== VALUE/UNIT ANALYSIS ===')
has_value = train['catalog_content'].str.contains('Value:', na=False).sum()
has_unit = train['catalog_content'].str.contains('Unit:', na=False).sum()
print(f'Rows with Value: {has_value} ({has_value/len(train)*100:.1f}%)')
print(f'Rows with Unit: {has_unit} ({has_unit/len(train)*100:.1f}%)')

# Sample a few rows
print(f'\n=== SAMPLE ROWS ===')
for idx in range(3):
    print(f'\n--- Sample {idx+1} ---')
    print(f'Price: ${train.iloc[idx]["price"]:.2f}')
    print(f'Catalog (first 300 chars): {train.iloc[idx]["catalog_content"][:300]}...')
    print(f'Image link: {train.iloc[idx]["image_link"]}')

# Price distribution by ranges
print(f'\n=== PRICE DISTRIBUTION ===')
bins = [0, 5, 10, 20, 50, 100, 500, train['price'].max()]
labels = ['$0-5', '$5-10', '$10-20', '$20-50', '$50-100', '$100-500', '$500+']
train['price_range'] = pd.cut(train['price'], bins=bins, labels=labels)
print(train['price_range'].value_counts().sort_index())
