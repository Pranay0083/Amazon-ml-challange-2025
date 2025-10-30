# PriceSense: Intelligent Product Pricing Engine

PriceSense is a sophisticated machine learning system designed to predict optimal product prices in e-commerce marketplaces. By analyzing a combination of catalog content, branding information, and product specifications, PriceSense provides data-driven pricing intelligence to maximize competitiveness and profitability.

##  Overview

In the dynamic world of e-commerce, setting the right price is a complex challenge. PriceSense leverages advanced gradient boosting (LightGBM) and a massive 560+ feature engineering pipeline to understand the intricate relationship between product attributes and market value.

### Key Performance Metrics
- **Model Accuracy**: Achieving ~32-37% SMAPE on large-scale datasets.
- **Speed**: Optimized processing capable of handling 75,000+ products in minutes.
- **Scalability**: Designed for both local development and high-performance VM deployment.

##  Key Features

###  Advanced Feature Engineering
- **Target Encoding**: Intelligent encoding of brands, categories, and units with leak prevention.
- **Natural Language Processing**: TF-IDF extraction from product titles and descriptions (500+ features).
- **Brand Intelligence**: Automated extraction and normalization of 20+ major brands and generic fallbacks.
- **Unit Normalization**: Cross-conversion of all measurement units (ounces, grams, liters, etc.) for standardized comparison.

###  Robust Modeling Pipeline
- **LightGBM Core**: High-efficiency gradient boosting as the primary predictive engine.
- **Cross-Validation**: 5-fold CV strategy to ensure model generalization and reliability.
- **Feature Importance**: Native tracking of which product attributes drive pricing most significantly.
- **Log-Transformation**: Specialized target handling to manage pricing outliers and variance.

##  Quick Start

### 1. Installation
```bash
pip install -r requirements.txt
```

### 2. Training the Model
To train the model on the full dataset:
```bash
python src/train.py
```

### 3. Generating Predictions
To generate price predictions for a test dataset:
```bash
python src/predict.py --input dataset/test.csv --output dataset/predictions.csv
```

##  Project Structure

```text
├── src/
│   ├── train.py                # Main training pipeline
│   ├── predict.py              # Inference script
│   ├── feature_engineering.py  # 560-feature extraction logic
│   ├── models/                 # Model definitions and ensembles
│   ├── data/                   # Data analysis and cleaning utilities
│   └── features/               # Specialized feature extraction (Images, OCR)
├── docs/                       # Technical methodology and guides
├── dataset/                    # Training and test data (CSV)
└── requirements.txt            # Project dependencies
```

##  Methodology

PriceSense follows a systematic approach to pricing intelligence:
1. **Data Ingestion**: Robust handling of multi-line CSVs and catalog content.
2. **Feature Extraction**: Structural extraction of units, values, and brands.
3. **Text Vectorization**: Transforming unstructured item names into numeric signals.
4. **Gradient Boosting**: Training an ensemble of trees to minimize Symmetric Mean Absolute Percentage Error (SMAPE).

---
**PriceSense** | Developed by pranay vishwakarma
