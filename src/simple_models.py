"""
Simple Baseline Model using Scikit-learn (Mac Compatible)
Works on any system without additional dependencies
"""

import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.model_selection import KFold
from typing import Tuple, List
import warnings
warnings.filterwarnings('ignore')


def smape(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Calculate Accuracy Error (SMAPE) (Symmetric Mean Absolute Percentage Error)"""
    denominator = (np.abs(y_true) + np.abs(y_pred)) / 2.0
    diff = np.abs(y_true - y_pred) / denominator
    diff[denominator == 0] = 0.0
    return 100 * np.mean(diff)


class SimpleEnsemble:
    """Simple ensemble using scikit-learn models"""
    
    def __init__(self, n_folds=5, random_state=42, use_log_target=True, n_jobs=-1):
        self.n_folds = n_folds
        self.random_state = random_state
        self.use_log_target = use_log_target
        self.n_jobs = n_jobs
        
        self.models = {
            'gbm': [],
            'rf': [],
            'ridge': []
        }
        self.weights = {
            'gbm': 0.5,
            'rf': 0.3,
            'ridge': 0.2
        }
        self.oof_predictions = {}
        self.cv_scores = {}
    
    def train_gradient_boosting(self, X: pd.DataFrame, y: np.ndarray) -> Tuple[List, np.ndarray, float]:
        """Train Gradient Boosting"""
        print("\n Training Gradient Boosting...")
        kf = KFold(n_splits=self.n_folds, shuffle=True, random_state=self.random_state)
        oof_preds = np.zeros(len(y))
        models = []
        scores = []
        
        for fold, (train_idx, val_idx) in enumerate(kf.split(X), 1):
            X_train, X_val = X.iloc[train_idx], X.iloc[val_idx]
            y_train, y_val = y[train_idx], y[val_idx]
            
            # Transform target
            if self.use_log_target:
                y_train_transformed = np.log1p(y_train)
            else:
                y_train_transformed = y_train
            
            # Train
            model = GradientBoostingRegressor(
                n_estimators=200,
                learning_rate=0.1,
                max_depth=6,
                min_samples_split=10,
                min_samples_leaf=5,
                subsample=0.8,
                random_state=self.random_state,
                verbose=0
            )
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
    
    def train_random_forest(self, X: pd.DataFrame, y: np.ndarray) -> Tuple[List, np.ndarray, float]:
        """Train Random Forest"""
        print("\n Training Random Forest...")
        kf = KFold(n_splits=self.n_folds, shuffle=True, random_state=self.random_state)
        oof_preds = np.zeros(len(y))
        models = []
        scores = []
        
        for fold, (train_idx, val_idx) in enumerate(kf.split(X), 1):
            X_train, X_val = X.iloc[train_idx], X.iloc[val_idx]
            y_train, y_val = y[train_idx], y[val_idx]
            
            # Transform target
            if self.use_log_target:
                y_train_transformed = np.log1p(y_train)
            else:
                y_train_transformed = y_train
            
            # Train
            model = RandomForestRegressor(
                n_estimators=100,
                max_depth=15,
                min_samples_split=10,
                min_samples_leaf=5,
                max_features='sqrt',
                n_jobs=self.n_jobs,
                random_state=self.random_state,
                verbose=0
            )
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
    
    def train_ridge(self, X: pd.DataFrame, y: np.ndarray) -> Tuple[List, np.ndarray, float]:
        """Train Ridge Regression"""
        print("\n Training Ridge Regression...")
        kf = KFold(n_splits=self.n_folds, shuffle=True, random_state=self.random_state)
        oof_preds = np.zeros(len(y))
        models = []
        scores = []
        
        for fold, (train_idx, val_idx) in enumerate(kf.split(X), 1):
            X_train, X_val = X.iloc[train_idx], X.iloc[val_idx]
            y_train, y_val = y[train_idx], y[val_idx]
            
            # Transform target
            if self.use_log_target:
                y_train_transformed = np.log1p(y_train)
            else:
                y_train_transformed = y_train
            
            # Train
            model = Ridge(alpha=10.0, random_state=self.random_state)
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
    
    def fit(self, X: pd.DataFrame, y: np.ndarray):
        """Train all models"""
        print(f"\n{'='*60}")
        print(f"Training Ensemble with {self.n_folds}-fold CV")
        print(f"{'='*60}")
        
        # Train Gradient Boosting
        models, oof_preds, score = self.train_gradient_boosting(X, y)
        self.models['gbm'] = models
        self.oof_predictions['gbm'] = oof_preds
        self.cv_scores['gbm'] = score
        
        # Train Random Forest
        models, oof_preds, score = self.train_random_forest(X, y)
        self.models['rf'] = models
        self.oof_predictions['rf'] = oof_preds
        self.cv_scores['rf'] = score
        
        # Train Ridge
        models, oof_preds, score = self.train_ridge(X, y)
        self.models['ridge'] = models
        self.oof_predictions['ridge'] = oof_preds
        self.cv_scores['ridge'] = score
        
        # Calculate ensemble
        self._calculate_ensemble_oof(y)
    
    def _calculate_ensemble_oof(self, y_true: np.ndarray):
        """Calculate ensemble predictions"""
        ensemble_pred = np.zeros(len(y_true))
        
        for model_name, weight in self.weights.items():
            ensemble_pred += weight * self.oof_predictions[model_name]
        
        ensemble_pred = np.maximum(ensemble_pred, 0.01)
        ensemble_smape = smape(y_true, ensemble_pred)
        
        print(f"\n{'='*60}")
        print(f" ENSEMBLE RESULTS")
        print(f"{'='*60}")
        for model_name, score in self.cv_scores.items():
            print(f"{model_name.upper():12s}: Accuracy Error (SMAPE) = {score:.4f} (weight: {self.weights[model_name]:.2f})")
        print(f"{'ENSEMBLE':12s}: Accuracy Error (SMAPE) = {ensemble_smape:.4f}")
        print(f"{'='*60}\n")
        
        self.oof_predictions['ensemble'] = ensemble_pred
        self.cv_scores['ensemble'] = ensemble_smape
    
    def predict(self, X: pd.DataFrame) -> np.ndarray:
        """Predict using ensemble"""
        predictions = np.zeros(len(X))
        
        # GBM predictions
        if len(self.models['gbm']) > 0:
            gbm_preds = np.zeros(len(X))
            for model in self.models['gbm']:
                pred = model.predict(X)
                if self.use_log_target:
                    pred = np.expm1(pred)
                gbm_preds += pred
            gbm_preds /= len(self.models['gbm'])
            predictions += self.weights['gbm'] * gbm_preds
        
        # RF predictions
        if len(self.models['rf']) > 0:
            rf_preds = np.zeros(len(X))
            for model in self.models['rf']:
                pred = model.predict(X)
                if self.use_log_target:
                    pred = np.expm1(pred)
                rf_preds += pred
            rf_preds /= len(self.models['rf'])
            predictions += self.weights['rf'] * rf_preds
        
        # Ridge predictions
        if len(self.models['ridge']) > 0:
            ridge_preds = np.zeros(len(X))
            for model in self.models['ridge']:
                pred = model.predict(X)
                if self.use_log_target:
                    pred = np.expm1(pred)
                ridge_preds += pred
            ridge_preds /= len(self.models['ridge'])
            predictions += self.weights['ridge'] * ridge_preds
        
        predictions = np.maximum(predictions, 0.01)
        
        return predictions
    
    def get_feature_importance(self) -> pd.DataFrame:
        """Get feature importance from Gradient Boosting"""
        if len(self.models['gbm']) > 0:
            model = self.models['gbm'][0]
            return model.feature_importances_
        return None
