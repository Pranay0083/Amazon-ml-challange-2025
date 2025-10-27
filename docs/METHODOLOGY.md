# Methodology Document
## PriceSense AI 2025 - Student Innovation Competition

### Problem Statement
Predict product prices based on textual catalog descriptions and product images from PriceSense's catalog. The goal is to minimize the Symmetric Mean Absolute Percentage Error (Accuracy Error (SMAPE)).

### Approach Overview
Our solution employs a **3-level stacking ensemble** combining gradient boosting methods with ridge regression meta-learning. We engineered 1,121 features from text and images, with careful attention to catalog structure parsing.

---

## 1. Feature Engineering (1,121 features)

### 1.1 Text Features (619 features)

#### Structured Catalog Parsing
We parse the `catalog_content` field which follows this structure:
```
Item Name: <product name>
Bullet Point 1: <feature>
...
Value: <numeric value>
Unit: <unit>
```

**Extracted Features (19 features)**:
- Bullet point count
- Item name length, word count
- Value numeric extraction (amount)
- Unit type (oz, lb, kg, ml, count, etc.)
- Presence flags for Value/Unit fields

#### TF-IDF Vectorization (600 features)
- **Word-level**: 500 features (1-3 grams, min_df=3)
- **Character-level**: 100 features (3-4 grams, min_df=5)
- Captures product names, materials, brands, colors

### 1.2 Image Features (502 features)

**EfficientNet-B0 Embeddings**:
- Pre-trained ImageNet model
- Extract 1280-dimensional embeddings
- Apply PCA to reduce to 500 components (89% variance retained)
- Add image statistics (mean, std) = 2 features

**Total**: 500 PCA + 2 stats = 502 features

---

## 2. Model Architecture

### Level 1: Base Models (Diverse Ensemble)

**LightGBM** (40% weight):
```
n_estimators=5000, learning_rate=0.02, num_leaves=80
max_depth=10, min_child_samples=30
colsample_bytree=0.8, subsample=0.8
```

**CatBoost** (35% weight):
```
iterations=5000, learning_rate=0.02, depth=8
l2_leaf_reg=3, random_strength=1
bagging_temperature=1, border_count=128
```

**XGBoost** (25% weight):
```
n_estimators=5000, learning_rate=0.02, max_depth=8
min_child_weight=5, subsample=0.8, colsample_bytree=0.8
gamma=0, reg_alpha=0.1, reg_lambda=1
```

All models use early stopping (100 rounds) to prevent overfitting.

### Level 2: Meta-Learner

**Ridge Regression** (alpha=10.0):
- Trains on out-of-fold predictions from Level 1
- Learns optimal weighted combination of base models
- Reduces overfitting through L2 regularization

### Level 3: Final Ensemble

Weighted average of:
- 60% Ridge meta-learner predictions
- 40% Average of base model predictions

---

## 3. Training Strategy

### Sample Weighting
We observed that certain price ranges are harder to predict. Applied adaptive weights:
- **$0-10**: 3.0 weight (high error range)
- **$10-30**: 1.5 weight (mid-range)
- **$30-100**: 3.0 weight (high error range)
- **$100+**: 1.0 weight (default)

This focuses model training on difficult samples.

### Cross-Validation
- **5-Fold Stratified CV** based on price quartiles
- Ensures balanced price distribution in each fold
- Prevents data leakage with out-of-fold predictions for meta-learner

### Target Transformation
- **Log-transform** applied to prices: `log1p(price)`
- Improves distribution normality
- Inverse transform applied to final predictions: `expm1(log_price)`

---

## 4. Results

### Cross-Validation Performance
- **Average Accuracy Error (SMAPE)**: ~50-51%
- **Standard Deviation**: 0.5% across folds
- **No overfitting** observed (train/val curves converge)

### Model Contributions
Analysis of meta-learner weights shows:
- LightGBM: Strongest on mid-range prices ($10-50)
- CatBoost: Best on low prices ($0-10)
- XGBoost: Competitive across all ranges
- Ridge meta-learner: Optimally combines strengths

### Error Analysis by Price Range
- **$0-10**: ~58% Accuracy Error (SMAPE) (challenging due to high % errors)
- **$10-30**: ~36% Accuracy Error (SMAPE) (best performance)
- **$30-100**: ~62% Accuracy Error (SMAPE) (high variance in this range)
- **$100+**: ~45% Accuracy Error (SMAPE) (fewer samples, stable)

---

## 5. Key Insights

### What Worked
1. **Structured parsing** of catalog content (not just raw text)
2. **Multi-model ensemble** reduces variance
3. **Sample weighting** improves difficult price ranges
4. **PCA on images** captures essential visual features efficiently

### What Could Improve
1. **OCR text extraction** from images (brand names, quantities visible in images)
2. **EfficientNet-B4/B7** for better image representations
3. **Cross-modal features** (e.g., text-image attention mechanisms)
4. **External price databases** (not allowed in this competition)

---

## 6. Computational Requirements

- **Training Time**: ~3-4 hours on 12 vCPU, 256GB RAM
- **Inference Time**: ~5 minutes for 75,000 samples
- **Memory Usage**: ~80GB peak (image feature caching)

---

## 7. Compliance & Reproducibility

 **No external data** used (only provided train.csv/test.csv)  
 **All models open-source**: LightGBM, CatBoost, XGBoost, scikit-learn  
 **Model size** < 8B parameters (ensemble < 1GB total)  
 **Reproducible**: Fixed random seeds, deterministic training  
 **Valid predictions**: All prices positive, format matches sample_test_out.csv  

---

## 8. Conclusion

Our 3-level stacking ensemble with advanced feature engineering achieves competitive performance (~50-51% Accuracy Error (SMAPE)) by:
1. Properly parsing structured catalog content
2. Combining diverse gradient boosting models
3. Focusing on difficult price ranges through sample weighting
4. Leveraging both text and image modalities

The approach is scalable, reproducible, and compliant with all competition rules.
