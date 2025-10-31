"""
ADVANCED FEATURE ENGINEERING - Extract Maximum Information
Designed to extract every possible signal from catalog_content
"""

import re
import pandas as pd
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer, CountVectorizer
from sklearn.preprocessing import LabelEncoder
import warnings
warnings.filterwarnings('ignore')


class AdvancedFeatureExtractor:
    """Extract comprehensive features from product catalog"""
    
    def __init__(self, tfidf_max_features=200):
        self.tfidf_max_features = tfidf_max_features
        self.tfidf_vectorizer = None
        self.char_vectorizer = None
        self.label_encoders = {}
        
    def extract_pack_quantity(self, text: str) -> int:
        """Extract pack size: 'Pack of 12' -> 12"""
        patterns = [
            r'Pack of (\d+)',
            r'(\d+)-Pack',
            r'(\d+) Pack',
            r'\((\d+) Count\)',
        ]
        for pattern in patterns:
            match = re.search(pattern, str(text), re.IGNORECASE)
            if match:
                return int(match.group(1))
        return 1
    
    def extract_dimensions(self, text: str) -> dict:
        """Extract product dimensions"""
        result = {
            'has_dimension': 0,
            'dimension_value': 0.0,
            'dimension_unit': 'none'
        }
        
        # Patterns for dimensions
        patterns = [
            r'(\d+\.?\d*)\s*(inch|inches|in|")',
            r'(\d+\.?\d*)\s*(cm|centimeter|centimeters)',
            r'(\d+\.?\d*)\s*(mm|millimeter|millimeters)',
            r'(\d+\.?\d*)\s*(ft|feet|foot)',
            r'(\d+\.?\d*)\s*x\s*(\d+\.?\d*)',  # 5x7
        ]
        
        text_str = str(text).lower()
        for pattern in patterns:
            match = re.search(pattern, text_str)
            if match:
                result['has_dimension'] = 1
                result['dimension_value'] = float(match.group(1))
                if len(match.groups()) > 1:
                    result['dimension_unit'] = match.group(2)[:10]
                break
        
        return result
    
    def extract_volume(self, text: str) -> dict:
        """Extract volume information"""
        result = {
            'has_volume': 0,
            'volume_value': 0.0,
            'volume_unit': 'none'
        }
        
        patterns = [
            r'(\d+\.?\d*)\s*(fl oz|fluid ounce|fl. oz.)',
            r'(\d+\.?\d*)\s*(ml|milliliter|milliliters)',
            r'(\d+\.?\d*)\s*(liter|liters|l)',
            r'(\d+\.?\d*)\s*(gallon|gallons|gal)',
            r'(\d+\.?\d*)\s*(quart|quarts|qt)',
        ]
        
        text_str = str(text).lower()
        for pattern in patterns:
            match = re.search(pattern, text_str)
            if match:
                result['has_volume'] = 1
                result['volume_value'] = float(match.group(1))
                result['volume_unit'] = match.group(2)[:10]
                break
        
        return result
    
    def extract_weight(self, text: str) -> dict:
        """Extract weight information"""
        result = {
            'has_weight': 0,
            'weight_value': 0.0,
            'weight_unit': 'none'
        }
        
        patterns = [
            r'(\d+\.?\d*)\s*(oz|ounce|ounces)',
            r'(\d+\.?\d*)\s*(lb|lbs|pound|pounds)',
            r'(\d+\.?\d*)\s*(g|gram|grams)',
            r'(\d+\.?\d*)\s*(kg|kilogram|kilograms)',
        ]
        
        text_str = str(text).lower()
        for pattern in patterns:
            match = re.search(pattern, text_str)
            if match:
                result['has_weight'] = 1
                result['weight_value'] = float(match.group(1))
                result['weight_unit'] = match.group(2)[:10]
                break
        
        return result
    
    def extract_materials(self, text: str) -> dict:
        """Detect premium materials"""
        text_str = str(text).lower()
        
        materials = {
            'material_stainless_steel': int('stainless steel' in text_str or 'stainless' in text_str),
            'material_plastic': int('plastic' in text_str),
            'material_glass': int('glass' in text_str),
            'material_wood': int('wood' in text_str or 'wooden' in text_str),
            'material_metal': int('metal' in text_str or 'aluminum' in text_str),
            'material_cotton': int('cotton' in text_str),
            'material_leather': int('leather' in text_str),
            'material_ceramic': int('ceramic' in text_str),
        }
        
        return materials
    
    def extract_quality_indicators(self, text: str) -> dict:
        """Detect quality/premium indicators"""
        text_str = str(text).lower()
        
        indicators = {
            'is_premium': int(any(word in text_str for word in ['premium', 'deluxe', 'luxury', 'professional'])),
            'is_organic': int('organic' in text_str),
            'is_natural': int('natural' in text_str),
            'is_eco': int(any(word in text_str for word in ['eco-friendly', 'sustainable', 'green'])),
            'is_handmade': int('handmade' in text_str or 'hand-made' in text_str),
            'is_imported': int('imported' in text_str),
            'is_vintage': int('vintage' in text_str or 'antique' in text_str),
            'is_new': int('new' in text_str),
        }
        
        return indicators
    
    def extract_brand_tier(self, text: str) -> str:
        """Classify brand tier (budget/mid/premium)"""
        text_str = str(text).lower()
        
        # Premium brands/indicators
        if any(word in text_str for word in ['premium', 'deluxe', 'luxury', 'professional', 'gourmet']):
            return 'premium'
        
        # Budget indicators
        if any(word in text_str for word in ['value', 'budget', 'basic', 'economy']):
            return 'budget'
        
        return 'mid'
    
    def extract_text_stats(self, text: str) -> dict:
        """Statistical features from text"""
        text_str = str(text)
        words = text_str.split()
        
        return {
            'text_length': len(text_str),
            'word_count': len(words),
            'avg_word_length': np.mean([len(w) for w in words]) if words else 0,
            'num_uppercase': sum(1 for c in text_str if c.isupper()),
            'num_digits': sum(1 for c in text_str if c.isdigit()),
            'num_special_chars': sum(1 for c in text_str if not c.isalnum() and not c.isspace()),
            'has_comma': int(',' in text_str),
            'has_colon': int(':' in text_str),
            'num_sentences': text_str.count('.') + text_str.count('!') + text_str.count('?'),
        }
    
    def extract_category_keywords(self, text: str) -> dict:
        """Detect product categories"""
        text_str = str(text).lower()
        
        categories = {
            'cat_food': int(any(word in text_str for word in ['food', 'snack', 'meal', 'grocery'])),
            'cat_beverage': int(any(word in text_str for word in ['drink', 'beverage', 'juice', 'water', 'soda'])),
            'cat_health': int(any(word in text_str for word in ['vitamin', 'supplement', 'health', 'wellness'])),
            'cat_beauty': int(any(word in text_str for word in ['beauty', 'cosmetic', 'makeup', 'skincare'])),
            'cat_household': int(any(word in text_str for word in ['cleaner', 'detergent', 'household', 'cleaning'])),
            'cat_electronics': int(any(word in text_str for word in ['electronic', 'battery', 'charger', 'cable'])),
            'cat_apparel': int(any(word in text_str for word in ['clothing', 'shirt', 'pants', 'apparel', 'wear'])),
            'cat_kitchen': int(any(word in text_str for word in ['kitchen', 'cookware', 'utensil', 'pan'])),
        }
        
        return categories
    
    def fit_transform(self, df: pd.DataFrame, target=None) -> pd.DataFrame:
        """Extract all features from training data - VECTORIZED for speed"""
        print(" Extracting advanced features (vectorized)...")
        
        # Vectorized extraction using apply (much faster than iterrows)
        texts = df['catalog_content'].astype(str)
        
        feature_df = pd.DataFrame()
        
        # Pack quantity
        print("   Pack quantities...")
        feature_df['pack_quantity'] = texts.apply(self.extract_pack_quantity)
        
        # Dimensions (vectorized)
        print("   Dimensions...")
        dim_features = texts.apply(self.extract_dimensions)
        feature_df = pd.concat([feature_df, pd.DataFrame(dim_features.tolist())], axis=1)
        
        # Volume
        print("   Volume...")
        vol_features = texts.apply(self.extract_volume)
        feature_df = pd.concat([feature_df, pd.DataFrame(vol_features.tolist())], axis=1)
        
        # Weight
        print("   Weight...")
        weight_features = texts.apply(self.extract_weight)
        feature_df = pd.concat([feature_df, pd.DataFrame(weight_features.tolist())], axis=1)
        
        # Materials
        print("   Materials...")
        mat_features = texts.apply(self.extract_materials)
        feature_df = pd.concat([feature_df, pd.DataFrame(mat_features.tolist())], axis=1)
        
        # Quality indicators
        print("   Quality indicators...")
        qual_features = texts.apply(self.extract_quality_indicators)
        feature_df = pd.concat([feature_df, pd.DataFrame(qual_features.tolist())], axis=1)
        
        # Brand tier
        print("   Brand tier...")
        feature_df['brand_tier'] = texts.apply(self.extract_brand_tier)
        
        # Text statistics
        print("   Text statistics...")
        stat_features = texts.apply(self.extract_text_stats)
        feature_df = pd.concat([feature_df, pd.DataFrame(stat_features.tolist())], axis=1)
        
        # Category keywords
        print("   Categories...")
        cat_features = texts.apply(self.extract_category_keywords)
        feature_df = pd.concat([feature_df, pd.DataFrame(cat_features.tolist())], axis=1)
        
        # Encode categorical variables
        print("   Encoding categorical...")
        if 'brand_tier' in feature_df.columns:
            if 'brand_tier' not in self.label_encoders:
                self.label_encoders['brand_tier'] = LabelEncoder()
                feature_df['brand_tier_encoded'] = self.label_encoders['brand_tier'].fit_transform(feature_df['brand_tier'])
            else:
                feature_df['brand_tier_encoded'] = self.label_encoders['brand_tier'].transform(feature_df['brand_tier'])
            feature_df = feature_df.drop('brand_tier', axis=1)
        
        # Encode dimension_unit and volume_unit
        for col in ['dimension_unit', 'volume_unit', 'weight_unit']:
            if col in feature_df.columns:
                if col not in self.label_encoders:
                    self.label_encoders[col] = LabelEncoder()
                    feature_df[f'{col}_encoded'] = self.label_encoders[col].fit_transform(feature_df[col])
                else:
                    # Handle unseen labels
                    feature_df[f'{col}_encoded'] = feature_df[col].apply(
                        lambda x: self.label_encoders[col].transform([x])[0] 
                        if x in self.label_encoders[col].classes_ else -1
                    )
                feature_df = feature_df.drop(col, axis=1)
        
        # TF-IDF on catalog_content
        print("   TF-IDF features...")
        if self.tfidf_vectorizer is None:
            self.tfidf_vectorizer = TfidfVectorizer(
                max_features=self.tfidf_max_features,
                stop_words='english',
                ngram_range=(1, 2),
                min_df=2
            )
            tfidf_features = self.tfidf_vectorizer.fit_transform(df['catalog_content'])
        else:
            tfidf_features = self.tfidf_vectorizer.transform(df['catalog_content'])
        
        tfidf_df = pd.DataFrame(
            tfidf_features.toarray(),
            columns=[f'tfidf_{i}' for i in range(tfidf_features.shape[1])]
        )
        
        # Character-level n-grams (captures patterns like 'oz', 'lb', etc.)
        print("   Character n-grams...")
        if self.char_vectorizer is None:
            self.char_vectorizer = CountVectorizer(
                analyzer='char_wb',
                ngram_range=(2, 4),
                max_features=100,
                min_df=5
            )
            char_features = self.char_vectorizer.fit_transform(df['catalog_content'])
        else:
            char_features = self.char_vectorizer.transform(df['catalog_content'])
        
        char_df = pd.DataFrame(
            char_features.toarray(),
            columns=[f'char_{i}' for i in range(char_features.shape[1])]
        )
        
        # Combine all features
        print("   Combining features...")
        result = pd.concat([feature_df.reset_index(drop=True), 
                           tfidf_df.reset_index(drop=True),
                           char_df.reset_index(drop=True)], axis=1)
        
        print(f" Extracted {len(result.columns)} features")
        
        return result
    
    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        """Extract features from test data (uses fitted transformers)"""
        return self.fit_transform(df, target=None)
