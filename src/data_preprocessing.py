# src/data_preprocessing.py (Updated for enhanced dataset)

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from imblearn.over_sampling import SMOTE
import joblib
import os


class SleepDataPreprocessor:
    """Updated preprocessor for enhanced dataset."""
    
    def __init__(self):
        self.df = None
        self.label_encoders = {}
        self.scaler = StandardScaler()
        self.feature_names = None
        self.target_encoder = None
        
    def load_data(self, filepath):
        """Load dataset from CSV file."""
        self.df = pd.read_csv(filepath)
        print(f"✅ Dataset loaded: {self.df.shape[0]} rows, {self.df.shape[1]} columns")
        return self.df
    
    def get_data_info(self):
        """Get comprehensive data information."""
        return {
            'shape': self.df.shape,
            'columns': self.df.columns.tolist(),
            'target_distribution': self.df['Sleep Disorder'].value_counts().to_dict()
        }
    
    def preprocess(self):
        """Execute preprocessing pipeline."""
        self.df = self.df.copy()
        
        # Handle Sleep Disorder column
        self.df['Sleep Disorder'] = self.df['Sleep Disorder'].fillna('No Disorder')
        
        # Parse Blood Pressure
        if 'Blood Pressure' in self.df.columns:
            bp_split = self.df['Blood Pressure'].str.split('/', expand=True)
            self.df['BP_Systolic'] = pd.to_numeric(bp_split[0], errors='coerce')
            self.df['BP_Diastolic'] = pd.to_numeric(bp_split[1], errors='coerce')
            self.df.drop('Blood Pressure', axis=1, inplace=True)
        
        # Feature Engineering
        if 'Sleep Duration' in self.df.columns and 'Quality of Sleep' in self.df.columns:
            self.df['Sleep_Efficiency'] = self.df['Sleep Duration'] * self.df['Quality of Sleep'] / 10
        
        if 'Stress Level' in self.df.columns and 'Physical Activity Level' in self.df.columns:
            self.df['Stress_Activity_Ratio'] = self.df['Stress Level'] / (self.df['Physical Activity Level'] + 1)
        
        # BMI Risk Score (if new features exist)
        if 'BMI Category' in self.df.columns:
            bmi_risk = {'Normal': 0, 'Normal Weight': 0, 'Overweight': 1, 'Obese': 2}
            self.df['BMI_Risk'] = self.df['BMI Category'].map(bmi_risk).fillna(0)
        
        # Encode categorical variables
        categorical_cols = self.df.select_dtypes(include=['object']).columns.tolist()
        
        if 'Sleep Disorder' in categorical_cols:
            categorical_cols.remove('Sleep Disorder')
        
        for col in categorical_cols:
            le = LabelEncoder()
            self.df[col] = le.fit_transform(self.df[col].astype(str))
            self.label_encoders[col] = le
        
        # Encode target
        self.target_encoder = LabelEncoder()
        self.df['Sleep Disorder'] = self.target_encoder.fit_transform(self.df['Sleep Disorder'])
        
        # Drop ID column
        if 'Person ID' in self.df.columns:
            self.df.drop('Person ID', axis=1, inplace=True)
        
        # Handle missing values
        self.df = self.df.fillna(self.df.median(numeric_only=True))
        
        print("✅ Preprocessing complete!")
        return self.df
    
    def prepare_features(self, test_size=0.2, random_state=42, apply_smote=True):
        """Prepare train/test split."""
        X = self.df.drop('Sleep Disorder', axis=1)
        y = self.df['Sleep Disorder']
        
        self.feature_names = X.columns.tolist()
        
        # Scale
        X_scaled = self.scaler.fit_transform(X)
        
        # Split
        X_train, X_test, y_train, y_test = train_test_split(
            X_scaled, y, test_size=test_size, random_state=random_state, stratify=y
        )
        
        # SMOTE
        if apply_smote:
            smote = SMOTE(random_state=random_state)
            X_train, y_train = smote.fit_resample(X_train, y_train)
            print(f"✅ SMOTE applied: {len(y_train)} training samples")
        
        return X_train, X_test, np.array(y_train), np.array(y_test)
    
    def save_preprocessor(self, path='models/'):
        """Save preprocessing objects."""
        os.makedirs(path, exist_ok=True)
        joblib.dump(self.scaler, f'{path}/scaler.pkl')
        joblib.dump(self.label_encoders, f'{path}/label_encoders.pkl')
        joblib.dump(self.target_encoder, f'{path}/target_encoder.pkl')
        joblib.dump(self.feature_names, f'{path}/feature_names.pkl')
        print(f"✅ Preprocessor saved to {path}")
    
    def load_preprocessor(self, path='models/'):
        """Load preprocessing objects."""
        self.scaler = joblib.load(f'{path}/scaler.pkl')
        self.label_encoders = joblib.load(f'{path}/label_encoders.pkl')
        self.target_encoder = joblib.load(f'{path}/target_encoder.pkl')
        self.feature_names = joblib.load(f'{path}/feature_names.pkl')