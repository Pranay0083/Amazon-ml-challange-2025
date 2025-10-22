"""
Model Training Pipeline
Supports LightGBM, CatBoost, XGBoost with cross-validation
"""

import numpy as np
import pandas as pd
from sklearn.model_selection import KFold
from typing import Tuple, List, Dict
import warnings
warnings.filterwarnings('ignore')

# Try to import optional dependencies
try:
    import lightgbm as lgb
    LIGHTGBM_AVAILABLE = True
except ImportError:
    LIGHTGBM_AVAILABLE = False
    print("  LightGBM not installed. Install with: pip install lightgbm")

try:
    import catboost as cb
    CATBOOST_AVAILABLE = True
except ImportError:
    CATBOOST_AVAILABLE = False
    print("  CatBoost not installed. Install with: pip install catboost")

try:
    import xgboost as xgb
    XGBOOST_AVAILABLE = True
except ImportError:
    XGBOOST_AVAILABLE = False
    print("  XGBoost not installed. Install with: pip install xgboost")


def smape(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Calculate Accuracy Error (SMAPE) (Symmetric Mean Absolute Percentage Error)"""
    denominator = (np.abs(y_true) + np.abs(y_pred)) / 2.0
    diff = np.abs(y_true - y_pred) / denominator
    diff[denominator == 0] = 0.0
    return 100 * np.mean(diff)


class EnsembleModel:
    """Ensemble model combining LightGBM, CatBoost, and XGBoost"""
    
    def __init__(self, n_folds=5, random_state=42, use_log_target=True, n_jobs=-1):
        self.n_folds = n_folds
        self.random_state = random_state
        self.use_log_target = use_log_target
        self.n_jobs = n_jobs
        
        # Model storage
        self.models = {
            'lightgbm': [],
            'catboost': [],
            'xgboost': []
        }
        
        # Weights for ensemble (will be updated based on CV scores)
        self.weights = {
            'lightgbm': 0.4,
            'catboost': 0.4,
            'xgboost': 0.2
        }
        
        # OOF predictions and scores
        self.oof_predictions = {}
        self.cv_scores = {}
    
    def get_lightgbm_params(self) -> Dict:
        """Get LightGBM parameters"""
        return {
            'objective': 'regression',
            'metric': 'rmse',
            'boosting_type': 'gbdt',
            'num_leaves': 31,
            'learning_rate': 0.05,
            'feature_fraction': 0.9,
            'bagging_fraction': 0.8,
            'bagging_freq': 5,
            'verbose': -1,
            'n_jobs': self.n_jobs,
            'random_state': self.random_state
        }
    
    def get_catboost_params(self) -> Dict:
        """Get CatBoost parameters"""
        return {
            'iterations': 1000,
            'learning_rate': 0.05,
            'depth': 6,
            'l2_leaf_reg': 3,
            'bootstrap_type': 'Bernoulli',
            'subsample': 0.8,
            'random_seed': self.random_state,
            'verbose': False,
            'thread_count': self.n_jobs
        }
    
    def get_xgboost_params(self) -> Dict:
        """Get XGBoost parameters"""
        return {
            'objective': 'reg:squarederror',
            'eval_metric': 'rmse',
            'max_depth': 6,
            'learning_rate': 0.05,
            'subsample': 0.8,
            'colsample_bytree': 0.8,
            'n_estimators': 1000,
            'random_state': self.random_state,
            'n_jobs': self.n_jobs,
            'verbosity': 0
        }
    
    def train_lightgbm(self, X: pd.DataFrame, y: np.ndarray):
        """Train LightGBM with cross-validation"""
        if not LIGHTGBM_AVAILABLE:
            print("  LightGBM not available, skipping...")
            return [], np.zeros(len(y)), 0.0
        
        # Sanitize column names for LightGBM (remove special JSON characters)
        import re
        X = X.copy()
        new_cols = {}
        for col in X.columns:
            # Replace all non-alphanumeric characters (except underscore) with underscore
            clean_col = re.sub(r'[^a-zA-Z0-9_]', '_', str(col))
            if clean_col != col:
                new_cols[col] = clean_col
        if new_cols:
            X = X.rename(columns=new_cols)
            print(f"     Sanitized {len(new_cols)} column names for LightGBM compatibility")
        
        print("\n Training LightGBM...")
        kf = KFold(n_splits=self.n_folds, shuffle=True, random_state=self.random_state)
        oof_preds = np.zeros(len(y))
        models = []
        scores = []
        
        for fold, (train_idx, val_idx) in enumerate(kf.split(X), 1):
            X_train, X_val = X.iloc[train_idx], X.iloc[val_idx]
from sklearn.model_selection import KFold
from sklearn.metrics import mean_absolute_error, mean_squared_error
from typing import Tuple, List, Dict
import warnings
warnings.filterwarnings('ignore')

try:
    import lightgbm as lgb
    LIGHTGBM_AVAILABLE = True
except ImportError:
    LIGHTGBM_AVAILABLE = False
    print("  LightGBM not installed. Install with: pip install lightgbm")

try:
    import catboost as cb
    CATBOOST_AVAILABLE = True
except ImportError:
    CATBOOST_AVAILABLE = False
    print("  CatBoost not installed. Install with: pip install catboost")

try:
    import xgboost as xgb
    XGBOOST_AVAILABLE = True
except ImportError:
    XGBOOST_AVAILABLE = False
    print("  XGBoost not installed. Install with: pip install xgboost")


def smape(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Calculate Accuracy Error (SMAPE) (Symmetric Mean Absolute Percentage Error)"""
    denominator = (np.abs(y_true) + np.abs(y_pred)) / 2.0
    diff = np.abs(y_true - y_pred) / denominator
    diff[denominator == 0] = 0.0  # Handle division by zero
    return 100 * np.mean(diff)


class EnsembleModel:
    """Ensemble of gradient boosting models"""
    
    def __init__(self, n_folds=5, random_state=42, use_log_target=True, n_jobs=-1):
        self.n_folds = n_folds
        self.random_state = random_state
        self.use_log_target = use_log_target
        self.n_jobs = n_jobs
        
        self.models = {
            'lightgbm': [],
            'catboost': [],
            'xgboost': []
        }
        self.weights = {
            'lightgbm': 0.6,
            'catboost': 0.25,
            'xgboost': 0.15
        }
        self.oof_predictions = {}
        self.cv_scores = {}
        
    def get_lightgbm_params(self) -> dict:
        """LightGBM hyperparameters"""
        return {
            'objective': 'regression',
            'metric': 'mae',
            'boosting_type': 'gbdt',
            'num_leaves': 127,
            'learning_rate': 0.05,
            'feature_fraction': 0.8,
            'bagging_fraction': 0.8,
            'bagging_freq': 5,
            'max_depth': 12,
            'min_child_samples': 20,
            'reg_alpha': 0.1,
            'reg_lambda': 0.1,
            'n_jobs': self.n_jobs,
            'verbose': -1,
            'random_state': self.random_state
        }
    
    def get_catboost_params(self) -> dict:
        """CatBoost hyperparameters"""
        return {
            'iterations': 1000,
            'learning_rate': 0.05,
            'depth': 8,
            'l2_leaf_reg': 3,
            'loss_function': 'MAE',
            'eval_metric': 'MAE',
            'random_seed': self.random_state,
            'thread_count': self.n_jobs if self.n_jobs > 0 else -1,
            'verbose': False
        }
    
    def get_xgboost_params(self) -> dict:
        """XGBoost hyperparameters"""
        return {
            'objective': 'reg:squarederror',
            'eval_metric': 'mae',
            'max_depth': 10,
            'learning_rate': 0.05,
            'subsample': 0.8,
            'colsample_bytree': 0.8,
            'min_child_weight': 3,
            'reg_alpha': 0.1,
            'reg_lambda': 0.1,
            'n_jobs': self.n_jobs,
            'random_state': self.random_state,
            'verbosity': 0
        }
    
    def train_lightgbm(self, X: pd.DataFrame, y: np.ndarray) -> Tuple[List, np.ndarray, float]:
        """Train LightGBM with cross-validation"""
        if not LIGHTGBM_AVAILABLE:
            print("  LightGBM not available, skipping...")
            return [], np.zeros(len(y)), 0.0
        
        print("\n Training LightGBM...")
        kf = KFold(n_splits=self.n_folds, shuffle=True, random_state=self.random_state)
        oof_preds = np.zeros(len(y))
        models = []
        scores = []
        
        for fold, (train_idx, val_idx) in enumerate(kf.split(X), 1):
            X_train, X_val = X.iloc[train_idx], X.iloc[val_idx]
            y_train, y_val = y[train_idx], y[val_idx]
            
            # Transform target if needed
            if self.use_log_target:
                y_train_transformed = np.log1p(y_train)
                y_val_transformed = np.log1p(y_val)
            else:
                y_train_transformed = y_train
                y_val_transformed = y_val
            
            # Train
            train_data = lgb.Dataset(X_train, label=y_train_transformed)
            val_data = lgb.Dataset(X_val, label=y_val_transformed, reference=train_data)
            
            model = lgb.train(
                self.get_lightgbm_params(),
                train_data,
                num_boost_round=1000,
                valid_sets=[val_data],
                callbacks=[lgb.early_stopping(50), lgb.log_evaluation(0)]
            )
            
            # Predict
            val_pred = model.predict(X_val)
            if self.use_log_target:
                val_pred = np.expm1(val_pred)
            
            oof_preds[val_idx] = val_pred
            fold_smape = smape(y_val, val_pred)
            scores.append(fold_smape)
            models.append(model)
            
            print(f"  Fold {fold}: Accuracy Error (SMAPE) = {fold_smape:.4f}")
        
        avg_score = np.mean(scores)
        print(f"  Average Accuracy Error (SMAPE): {avg_score:.4f}  {np.std(scores):.4f}")
        
        return models, oof_preds, avg_score
    
    def train_catboost(self, X: pd.DataFrame, y: np.ndarray) -> Tuple[List, np.ndarray, float]:
        """Train CatBoost with cross-validation"""
        if not CATBOOST_AVAILABLE:
            print("  CatBoost not available, skipping...")
            return [], np.zeros(len(y)), 0.0
        
        print("\n Training CatBoost...")
        kf = KFold(n_splits=self.n_folds, shuffle=True, random_state=self.random_state)
        oof_preds = np.zeros(len(y))
        models = []
        scores = []
        
        for fold, (train_idx, val_idx) in enumerate(kf.split(X), 1):
            X_train, X_val = X.iloc[train_idx], X.iloc[val_idx]
            y_train, y_val = y[train_idx], y[val_idx]
            
            # Transform target if needed
            if self.use_log_target:
                y_train_transformed = np.log1p(y_train)
            else:
                y_train_transformed = y_train
            
            # Train
            model = cb.CatBoostRegressor(**self.get_catboost_params())
            model.fit(X_train, y_train_transformed)
            
            # Predict
            val_pred = model.predict(X_val)
            if self.use_log_target:
                val_pred = np.expm1(val_pred)
            
            oof_preds[val_idx] = val_pred
            fold_smape = smape(y_val, val_pred)
            scores.append(fold_smape)
            models.append(model)
            
            print(f"  Fold {fold}: Accuracy Error (SMAPE) = {fold_smape:.4f}")
        
        avg_score = np.mean(scores)
        print(f"  Average Accuracy Error (SMAPE): {avg_score:.4f}  {np.std(scores):.4f}")
        
        return models, oof_preds, avg_score
    
    def train_xgboost(self, X: pd.DataFrame, y: np.ndarray) -> Tuple[List, np.ndarray, float]:
        """Train XGBoost with cross-validation"""
        if not XGBOOST_AVAILABLE:
            print("  XGBoost not available, skipping...")
            return [], np.zeros(len(y)), 0.0
        
        print("\n Training XGBoost...")
        kf = KFold(n_splits=self.n_folds, shuffle=True, random_state=self.random_state)
        oof_preds = np.zeros(len(y))
        models = []
        scores = []
        
        for fold, (train_idx, val_idx) in enumerate(kf.split(X), 1):
            X_train, X_val = X.iloc[train_idx], X.iloc[val_idx]
            y_train, y_val = y[train_idx], y[val_idx]
            
            # Transform target if needed
            if self.use_log_target:
                y_train_transformed = np.log1p(y_train)
                y_val_transformed = np.log1p(y_val)
            else:
                y_train_transformed = y_train
                y_val_transformed = y_val
            
            # Train
            dtrain = xgb.DMatrix(X_train, label=y_train_transformed)
            dval = xgb.DMatrix(X_val, label=y_val_transformed)
            
            model = xgb.train(
                self.get_xgboost_params(),
                dtrain,
                num_boost_round=1000,
                evals=[(dval, 'val')],
                early_stopping_rounds=50,
                verbose_eval=0
            )
            
            # Predict
            val_pred = model.predict(dval)
            if self.use_log_target:
                val_pred = np.expm1(val_pred)
            
            oof_preds[val_idx] = val_pred
            fold_smape = smape(y_val, val_pred)
            scores.append(fold_smape)
            models.append(model)
            
            print(f"  Fold {fold}: Accuracy Error (SMAPE) = {fold_smape:.4f}")
        
        avg_score = np.mean(scores)
        print(f"  Average Accuracy Error (SMAPE): {avg_score:.4f}  {np.std(scores):.4f}")
        
        return models, oof_preds, avg_score
    
    def fit(self, X: pd.DataFrame, y: np.ndarray, models_to_train: List[str] = None):
        """Train all models"""
        if models_to_train is None:
            models_to_train = ['lightgbm', 'catboost', 'xgboost']
        
        print(f"\n{'='*60}")
        print(f"Training Ensemble with {self.n_folds}-fold CV")
        print(f"{'='*60}")
        
        # Train each model
        if 'lightgbm' in models_to_train:
            models, oof_preds, score = self.train_lightgbm(X, y)
            self.models['lightgbm'] = models
            self.oof_predictions['lightgbm'] = oof_preds
            self.cv_scores['lightgbm'] = score
        
        if 'catboost' in models_to_train:
            models, oof_preds, score = self.train_catboost(X, y)
            self.models['catboost'] = models
            self.oof_predictions['catboost'] = oof_preds
            self.cv_scores['catboost'] = score
        
        if 'xgboost' in models_to_train:
            models, oof_preds, score = self.train_xgboost(X, y)
            self.models['xgboost'] = models
            self.oof_predictions['xgboost'] = oof_preds
            self.cv_scores['xgboost'] = score
        
        # Calculate ensemble OOF predictions
        self._calculate_ensemble_oof(y)
        
    def _calculate_ensemble_oof(self, y_true: np.ndarray):
        """Calculate ensemble out-of-fold predictions"""
        ensemble_pred = np.zeros(len(y_true))
        
        for model_name, weight in self.weights.items():
            if model_name in self.oof_predictions and len(self.oof_predictions[model_name]) > 0:
                ensemble_pred += weight * self.oof_predictions[model_name]
        
        # Ensure positive predictions
        ensemble_pred = np.maximum(ensemble_pred, 0.01)
        
        ensemble_smape = smape(y_true, ensemble_pred)
        
        print(f"\n{'='*60}")
        print(f" ENSEMBLE RESULTS")
        print(f"{'='*60}")
        for model_name, score in self.cv_scores.items():
            if score > 0:
                print(f"{model_name.upper():12s}: Accuracy Error (SMAPE) = {score:.4f} (weight: {self.weights[model_name]:.2f})")
        print(f"{'ENSEMBLE':12s}: Accuracy Error (SMAPE) = {ensemble_smape:.4f}")
        print(f"{'='*60}\n")
        
        self.oof_predictions['ensemble'] = ensemble_pred
        self.cv_scores['ensemble'] = ensemble_smape
    
    def predict(self, X: pd.DataFrame) -> np.ndarray:
        """Predict using ensemble"""
        predictions = np.zeros(len(X))
        
        # LightGBM predictions
        if len(self.models['lightgbm']) > 0:
            lgb_preds = np.zeros(len(X))
            for model in self.models['lightgbm']:
                pred = model.predict(X)
                if self.use_log_target:
                    pred = np.expm1(pred)
                lgb_preds += pred
            lgb_preds /= len(self.models['lightgbm'])
            predictions += self.weights['lightgbm'] * lgb_preds
        
        # CatBoost predictions
        if len(self.models['catboost']) > 0:
            cb_preds = np.zeros(len(X))
            for model in self.models['catboost']:
                pred = model.predict(X)
                if self.use_log_target:
                    pred = np.expm1(pred)
                cb_preds += pred
            cb_preds /= len(self.models['catboost'])
            predictions += self.weights['catboost'] * cb_preds
        
        # XGBoost predictions
        if len(self.models['xgboost']) > 0:
            xgb_preds = np.zeros(len(X))
            for model in self.models['xgboost']:
                dtest = xgb.DMatrix(X)
                pred = model.predict(dtest)
                if self.use_log_target:
                    pred = np.expm1(pred)
                xgb_preds += pred
            xgb_preds /= len(self.models['xgboost'])
            predictions += self.weights['xgboost'] * xgb_preds
        
        # Ensure positive predictions
        predictions = np.maximum(predictions, 0.01)
        
        return predictions
