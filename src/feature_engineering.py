"""
Feature Engineering Pipeline for Product Price Prediction
Optimized for both small (Mac 8GB) and large (VM 256GB) datasets

ADVANCED VERSION with:
- Unit price calculations
- Brand extraction
- Category detection
- Enhanced text features
- Target encoding
"""

import re
import pandas as pd
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from typing import Dict, List, Tuple
import warnings
warnings.filterwarnings('ignore')


class FeatureExtractor:
    """Extract features from catalog content"""
    
    def __init__(self, tfidf_max_features=500, use_advanced_features=True):
        self.tfidf_max_features = tfidf_max_features
        self.use_advanced_features = use_advanced_features
        self.tfidf_vectorizer = None
        self.tfidf_vectorizer_desc = None  # Separate TF-IDF for descriptions
        self.unit_mapping = None
        self.brand_encoder = None
        self.category_encoder = None
        self.target_encoders = {}  # For mean encoding
        
    def extract_value(self, text: str) -> float:
        """Extract Value field (quantity)"""
        match = re.search(r'Value:\s*([\d.]+)', str(text))
        return float(match.group(1)) if match else np.nan
    
    def extract_unit(self, text: str) -> str:
        """Extract Unit field"""
        match = re.search(r'Unit:\s*([^\n]+)', str(text))
        if match:
            unit = match.group(1).strip()
            return unit
        return 'Unknown'
    
    def extract_pack_size(self, text: str) -> int:
        """Extract pack size from text (e.g., 'Pack of 6' -> 6)"""
        # Try parentheses first
        match = re.search(r'\(Pack of (\d+)\)', str(text), re.IGNORECASE)
        if not match:
            match = re.search(r'Pack of (\d+)', str(text), re.IGNORECASE)
        return int(match.group(1)) if match else 1
    
    def extract_item_name(self, text: str) -> str:
        """Extract item name from catalog content"""
        match = re.search(r'Item Name:\s*([^\n]+)', str(text))
        return match.group(1).strip() if match else ''
    
    def normalize_unit(self, unit: str) -> str:
        """Normalize unit names to standard forms"""
        unit = str(unit).lower().strip()
        
        # Mapping variations to standard forms
        unit_map = {
            'ounce': 'ounce', 'oz': 'ounce', 'ounces': 'ounce',
            'fl oz': 'fluid_ounce', 'fluid ounce': 'fluid_ounce', 'fluid ounces': 'fluid_ounce',
            'count': 'count', 'ct': 'count', 'counts': 'count',
            'pound': 'pound', 'lb': 'pound', 'lbs': 'pound', 'pounds': 'pound',
            'gram': 'gram', 'g': 'gram', 'grams': 'gram',
            'kilogram': 'kilogram', 'kg': 'kilogram',
            'liter': 'liter', 'l': 'liter', 'litre': 'liter',
            'milliliter': 'milliliter', 'ml': 'milliliter',
            'gallon': 'gallon', 'gal': 'gallon',
            'quart': 'quart', 'qt': 'quart',
        }
        
        return unit_map.get(unit, unit)
    
    def extract_brand(self, text: str) -> str:
        """Extract brand name from text"""
        text_str = str(text)
        
        # Common brand patterns - extract from Item Name
        item_name = self.extract_item_name(text_str)
        if not item_name:
            return 'unknown'
        
        # Brand is often the first word or first few words
        words = item_name.split()
        if len(words) == 0:
            return 'unknown'
        
        # Common brand patterns
        brand_patterns = [
            # Known brands (add more as you discover them)
            r'\b(kraft|nestle|pepsi|coca-cola|unilever|procter|gamble|kellogg|general mills)\b',
            r'\b(amazon|kirkland|member\'?s mark|great value|365|trader joe)\b',
            r'\b(nature\'?s path|organic valley|horizon|annie\'?s|bob\'?s red mill)\b',
            # Generic patterns - first capitalized word often brand
        ]
        
        for pattern in brand_patterns:
            match = re.search(pattern, item_name, re.IGNORECASE)
            if match:
                return match.group(1).lower()
        
        # Fallback: first word if capitalized or if it's in quotes
        first_word = words[0].strip('",\'')
        if first_word and (first_word[0].isupper() or len(first_word) > 2):
            return first_word.lower()[:20]  # Limit length
        
        return 'unknown'
    
    def extract_category(self, text: str) -> str:
        """Extract product category from text"""
        text_lower = str(text).lower()
        
        # Category keywords (hierarchical - check specific first)
        categories = {
            'baby': ['baby', 'infant', 'diaper', 'wipes', 'formula', 'pacifier'],
            'beauty': ['beauty', 'cosmetic', 'makeup', 'skincare', 'lotion', 'shampoo', 'conditioner'],
            'beverage': ['coffee', 'tea', 'juice', 'soda', 'water', 'drink', 'beverage'],
            'snack': ['chips', 'popcorn', 'crackers', 'cookies', 'candy', 'chocolate', 'gummies'],
            'cereal': ['cereal', 'oatmeal', 'granola', 'muesli'],
            'sauce': ['sauce', 'ketchup', 'mustard', 'mayo', 'dressing', 'marinade'],
            'spice': ['spice', 'seasoning', 'pepper', 'salt', 'herbs', 'cumin', 'paprika'],
            'baking': ['flour', 'sugar', 'baking', 'yeast', 'vanilla extract'],
            'pasta': ['pasta', 'noodles', 'spaghetti', 'macaroni'],
            'canned': ['canned', 'soup', 'beans', 'vegetables'],
            'dairy': ['milk', 'cheese', 'yogurt', 'butter', 'cream'],
            'meat': ['meat', 'beef', 'chicken', 'pork', 'turkey', 'bacon', 'sausage'],
            'health': ['vitamin', 'supplement', 'protein', 'nutrition'],
            'household': ['cleaner', 'detergent', 'soap', 'paper towel', 'tissue'],
            'pet': ['dog', 'cat', 'pet food', 'pet treat'],
        }
        
        for category, keywords in categories.items():
            for keyword in keywords:
                if keyword in text_lower:
                    return category
        
        return 'other'
    
    def convert_to_ounces(self, value: float, unit: str) -> float:
        """Convert different units to ounces for normalization"""
        if pd.isna(value) or value == 0:
            return 0
        
        unit = str(unit).lower()
        
        # Conversion factors to ounces
        conversions = {
            'ounce': 1.0,
            'fluid_ounce': 1.0,
            'pound': 16.0,
            'gram': 0.035274,
            'kilogram': 35.274,
            'liter': 33.814,
            'milliliter': 0.033814,
            'gallon': 128.0,
            'quart': 32.0,
            'count': 1.0,  # Treat count as 1:1
        }
        
        factor = conversions.get(unit, 1.0)
        return value * factor
    
    def extract_keywords(self, text: str) -> Dict[str, int]:
        """Extract keyword features"""
        text_lower = str(text).lower()
        
        keywords = {
            'is_organic': int('organic' in text_lower),
            'is_natural': int('natural' in text_lower),
            'is_premium': int('premium' in text_lower),
            'is_gourmet': int('gourmet' in text_lower),
            'is_bulk': int('bulk' in text_lower),
            'is_free_shipping': int('free shipping' in text_lower),
            'is_gluten_free': int('gluten free' in text_lower or 'gluten-free' in text_lower),
            'is_non_gmo': int('non-gmo' in text_lower or 'non gmo' in text_lower),
            'is_vegan': int('vegan' in text_lower),
            'is_kosher': int('kosher' in text_lower),
            'is_sugar_free': int('sugar free' in text_lower or 'sugar-free' in text_lower or 'no sugar' in text_lower),
            'is_low_fat': int('low fat' in text_lower or 'fat free' in text_lower),
            'is_whole_grain': int('whole grain' in text_lower or 'whole wheat' in text_lower),
            'is_artisan': int('artisan' in text_lower or 'handmade' in text_lower or 'craft' in text_lower),
        }
        
        return keywords
    
    def extract_text_stats(self, text: str) -> Dict[str, float]:
        """Extract enhanced text statistics"""
        text_str = str(text)
        
        # Count bullet points
        num_bullets = len(re.findall(r'Bullet Point \d+:', text_str))
        
        # Has description
        has_description = int('Product Description:' in text_str)
        
        # Extract description if present
        desc_match = re.search(r'Product Description:\s*([^\n]+)', text_str)
        description = desc_match.group(1) if desc_match else ''
        desc_length = len(description)
        desc_words = len(description.split()) if description else 0
        
        # Text lengths
        item_name = self.extract_item_name(text_str)
        item_name_length = len(item_name)
        item_name_words = len(item_name.split())
        
        # Count capital letters (often indicates brand names)
        capital_count = sum(1 for c in item_name if c.isupper())
        capital_ratio = capital_count / len(item_name) if len(item_name) > 0 else 0
        
        # Count numbers in text (often size/quantity indicators)
        number_count = len(re.findall(r'\d+', text_str))
        
        # Total lengths
        total_length = len(text_str)
        
        return {
            'num_bullet_points': num_bullets,
            'has_description': has_description,
            'item_name_length': item_name_length,
            'item_name_words': item_name_words,
            'desc_length': desc_length,
            'desc_words': desc_words,
            'capital_ratio': capital_ratio,
            'number_count': number_count,
            'total_text_length': total_length,
            'avg_word_length': item_name_length / max(item_name_words, 1),
        }
    
    def fit_transform(self, df: pd.DataFrame, fit_tfidf=True, target=None) -> pd.DataFrame:
        """Extract all features from dataframe"""
        print(" Extracting features...")
        
        # CRITICAL: Reset index to ensure alignment with target
        df = df.reset_index(drop=True)
        if target is not None:
            target = target.reset_index(drop=True)
        
        # Extract basic features
        print("   Extracting Value, Unit, Pack size...")
        df['value'] = df['catalog_content'].apply(self.extract_value)
        df['unit_raw'] = df['catalog_content'].apply(self.extract_unit)
        df['unit'] = df['unit_raw'].apply(self.normalize_unit)
        df['pack_size'] = df['catalog_content'].apply(self.extract_pack_size)
        df['item_name'] = df['catalog_content'].apply(self.extract_item_name)
        
        # Advanced features
        if self.use_advanced_features:
            print("   Extracting Brand and Category...")
            df['brand'] = df['catalog_content'].apply(self.extract_brand)
            df['category'] = df['catalog_content'].apply(self.extract_category)
        
        # Derived features
        print("   Creating derived features...")
        df['total_quantity'] = df['value'] * df['pack_size']
        df['log_value'] = np.log1p(df['value'].fillna(0))
        df['log_pack_size'] = np.log1p(df['pack_size'])
        df['value_per_pack'] = df['value'] / df['pack_size']
        
        # CRITICAL: Unit price features
        if self.use_advanced_features:
            print("   Calculating unit prices...")
            df['quantity_in_ounces'] = df.apply(
                lambda row: self.convert_to_ounces(row['value'], row['unit']), axis=1
            )
            df['total_ounces'] = df['quantity_in_ounces'] * df['pack_size']
            df['log_total_ounces'] = np.log1p(df['total_ounces'])
            
            # These will be filled after we have price info (for training)
            # For test set, we'll use mean values
            df['unit_price_proxy'] = 0  # Will be calculated if target is provided
        
        # Keyword features
        print("   Extracting keywords...")
        keyword_features = df['catalog_content'].apply(self.extract_keywords)
        keyword_df = pd.DataFrame(list(keyword_features))
        df = pd.concat([df, keyword_df], axis=1)
        
        # Text statistics
        print("   Extracting text statistics...")
        text_stats = df['catalog_content'].apply(self.extract_text_stats)
        text_stats_df = pd.DataFrame(list(text_stats))
        df = pd.concat([df, text_stats_df], axis=1)
        
        # TF-IDF features from item name
        print(f"   Extracting TF-IDF features (max {self.tfidf_max_features})...")
        if fit_tfidf:
            self.tfidf_vectorizer = TfidfVectorizer(
                max_features=self.tfidf_max_features,
                ngram_range=(1, 2),
                min_df=2,
                max_df=0.95,
                stop_words='english'
            )
            tfidf_matrix = self.tfidf_vectorizer.fit_transform(df['item_name'].fillna(''))
        else:
            if self.tfidf_vectorizer is None:
                raise ValueError("TF-IDF vectorizer not fitted. Call fit_transform with fit_tfidf=True first.")
            tfidf_matrix = self.tfidf_vectorizer.transform(df['item_name'].fillna(''))
        
        # Clean feature names for LightGBM (no special JSON characters: " \ : , [ ] { })
        feature_names = self.tfidf_vectorizer.get_feature_names_out()
        clean_names = []
        for i, name in enumerate(feature_names):
            # Replace all special characters with underscore
            clean_name = re.sub(r'[^a-zA-Z0-9_]', '_', name)
            clean_names.append(f'tfidf_{i}_{clean_name}')
        
        tfidf_df = pd.DataFrame(
            tfidf_matrix.toarray(),
            columns=clean_names[:tfidf_matrix.shape[1]],
            index=df.index
        )
        df = pd.concat([df, tfidf_df], axis=1)
        
        # Target encoding (if training data with target provided)
        if self.use_advanced_features and target is not None and fit_tfidf:
            print("   Creating target encoding features...")
            df['temp_target'] = target.values  # Add target for encoding
            df = self._add_target_encoding(df, target)
        elif self.use_advanced_features and target is None and not fit_tfidf:
            # Apply saved target encodings for test set
            print("   Applying target encoding...")
            df = self._apply_target_encoding(df)
        
        print(f" Feature extraction complete! Total features: {len(df.columns)}")
        
        return df
    
    def _add_target_encoding(self, df: pd.DataFrame, target: pd.Series) -> pd.DataFrame:
        """Add mean encoding features based on target"""
        df = df.copy()
        target = target.copy()
        
        # Mean price by unit
        unit_mean = df.groupby('unit')['temp_target'].transform('mean')
        df['unit_mean_price'] = unit_mean
        self.target_encoders['unit'] = df.groupby('unit')['temp_target'].mean().to_dict()
        
        # Mean price by pack_size
        pack_mean = df.groupby('pack_size')['temp_target'].transform('mean')
        df['pack_mean_price'] = pack_mean
        self.target_encoders['pack_size'] = df.groupby('pack_size')['temp_target'].mean().to_dict()
        
        # Mean price by brand
        brand_mean = df.groupby('brand')['temp_target'].transform('mean')
        df['brand_mean_price'] = brand_mean
        self.target_encoders['brand'] = df.groupby('brand')['temp_target'].mean().to_dict()
        
        # Mean price by category
        category_mean = df.groupby('category')['temp_target'].transform('mean')
        df['category_mean_price'] = category_mean
        self.target_encoders['category'] = df.groupby('category')['temp_target'].mean().to_dict()
        
        # Overall mean for unseen values
        self.target_encoders['overall_mean'] = target.mean()
        
        # Remove temporary target
        df = df.drop('temp_target', axis=1)
        
        return df
    
    def _apply_target_encoding(self, df: pd.DataFrame) -> pd.DataFrame:
        """Apply saved target encodings to test set"""
        df = df.copy()
        overall_mean = self.target_encoders.get('overall_mean', 0)
        
        # Apply saved encodings
        df['unit_mean_price'] = df['unit'].map(self.target_encoders.get('unit', {})).fillna(overall_mean)
        df['pack_mean_price'] = df['pack_size'].map(self.target_encoders.get('pack_size', {})).fillna(overall_mean)
        df['brand_mean_price'] = df['brand'].map(self.target_encoders.get('brand', {})).fillna(overall_mean)
        df['category_mean_price'] = df['category'].map(self.target_encoders.get('category', {})).fillna(overall_mean)
        
        return df
    
    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        """Transform without fitting (for test set)"""
        return self.fit_transform(df, fit_tfidf=False, target=None)


def get_feature_columns(df: pd.DataFrame, exclude_cols: List[str] = None) -> List[str]:
    """Get list of feature columns for modeling"""
    if exclude_cols is None:
        exclude_cols = ['sample_id', 'catalog_content', 'image_link', 'price', 
                       'unit_raw', 'item_name', 'log_price', 'temp_target', 'brand', 'category']
    
    feature_cols = [col for col in df.columns if col not in exclude_cols]
    return feature_cols


def prepare_features(df: pd.DataFrame, feature_cols: List[str]) -> pd.DataFrame:
    """Prepare features for modeling (handle missing values, encoding)"""
    # Only select features that exist in the dataframe
    available_cols = [col for col in feature_cols if col in df.columns]
    df_features = df[available_cols].copy()
    
    # Handle missing values in numeric features
    numeric_cols = df_features.select_dtypes(include=[np.number]).columns
    df_features[numeric_cols] = df_features[numeric_cols].fillna(0)
    
    # Encode categorical features (unit)
    if 'unit' in df_features.columns:
        df_features = pd.get_dummies(df_features, columns=['unit'], prefix='unit', drop_first=False)
    
    return df_features


if __name__ == "__main__":
    # Test the feature extractor
    print("Testing Advanced Feature Extractor on sample data...\n")
    
    # Load small sample
    train = pd.read_csv('../dataset/train.csv', nrows=100)
    
    # Extract features with target encoding
    extractor = FeatureExtractor(tfidf_max_features=50, use_advanced_features=True)
    
    # Add temp target for encoding
    train_copy = train.copy()
    train_copy['temp_target'] = train_copy['price']
    
    train_features = extractor.fit_transform(train_copy, fit_tfidf=True, target=train_copy['price'])
    
    print(f"\nShape: {train_features.shape}")
    print(f"\nSample of new features:")
    new_cols = ['brand', 'category', 'quantity_in_ounces', 'total_ounces', 
                'unit_mean_price', 'brand_mean_price', 'category_mean_price']
    for col in new_cols:
        if col in train_features.columns:
            print(f"  {col}: {train_features[col].head(3).tolist()}")
    
    print(f"\nAll feature columns ({len(train_features.columns)}):")
    print([col for col in train_features.columns if col not in ['sample_id', 'catalog_content', 'image_link', 'price']][:30], "...")
    
    print("\n Advanced feature extractor working correctly!")
