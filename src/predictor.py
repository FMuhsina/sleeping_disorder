# src/predictor.py (FIXED VERSION)
"""
Fixed Sleep Disorder Prediction Engine
Ensures consistent features between training and prediction
"""

import numpy as np
import pandas as pd
import joblib
import os
import json
from datetime import datetime
from typing import Dict, List, Tuple, Any
import warnings
warnings.filterwarnings('ignore')

try:
    import tensorflow as tf
    TF_AVAILABLE = True
except:
    TF_AVAILABLE = False


class SleepDisorderPredictor:
    """Fixed predictor with consistent feature handling."""
    
    CLASS_NAMES = ['Insomnia', 'No Disorder', 'Sleep Apnea']
    
    CLASS_INFO = {
        0: {
            'name': 'Insomnia',
            'severity': 'Moderate',
            'color': '#FF6B6B',
            'icon': '😫',
            'description': 'Difficulty falling asleep or staying asleep.',
            'symptoms': [
                'Difficulty falling asleep at night',
                'Waking up during the night',
                'Waking up too early',
                'Daytime tiredness or sleepiness'
            ],
            'recommendations': [
                'Establish a consistent sleep schedule',
                'Create a relaxing bedtime routine',
                'Limit screen time before bed',
                'Avoid caffeine and alcohol close to bedtime',
                'Exercise regularly but not before bed',
                'Consider cognitive behavioral therapy (CBT-I)'
            ],
            'lifestyle_tips': [
                'Keep bedroom cool, dark, and quiet',
                'Limit daytime naps to 20-30 minutes',
                'Practice relaxation techniques'
            ],
            'when_to_see_doctor': 'If insomnia persists for more than a few weeks'
        },
        1: {
            'name': 'No Disorder',
            'severity': 'None',
            'color': '#51CF66',
            'icon': '😊',
            'description': 'Healthy sleep patterns with no identified issues.',
            'symptoms': [],
            'recommendations': [
                'Continue your healthy sleep habits',
                'Maintain consistent sleep schedule',
                'Stay physically active',
                'Manage stress effectively'
            ],
            'lifestyle_tips': [
                'Keep up your current routine',
                'Stay hydrated',
                'Regular health check-ups'
            ],
            'when_to_see_doctor': 'For routine check-ups'
        },
        2: {
            'name': 'Sleep Apnea',
            'severity': 'High',
            'color': '#FF4757',
            'icon': '😰',
            'description': 'Breathing repeatedly stops during sleep.',
            'symptoms': [
                'Loud snoring',
                'Gasping for air during sleep',
                'Morning headache',
                'Excessive daytime sleepiness'
            ],
            'recommendations': [
                'Consult a sleep specialist immediately',
                'Schedule a sleep study',
                'Consider CPAP therapy if diagnosed',
                'Lose weight if overweight',
                'Avoid alcohol before bed'
            ],
            'lifestyle_tips': [
                'Sleep on your side',
                'Elevate head of bed',
                'Quit smoking'
            ],
            'when_to_see_doctor': 'IMMEDIATELY - Sleep apnea requires medical evaluation'
        }
    }
    
    def __init__(self, models_path: str = 'models/'):
        self.models_path = models_path
        self.models = {}
        self.preprocessor = {}
        self.is_loaded = False
        self.load_error = None
        self.feature_count = None
        
    def load_models(self) -> bool:
        """Load all trained models and preprocessing objects."""
        try:
            # Load preprocessing objects
            self.preprocessor['scaler'] = joblib.load(
                os.path.join(self.models_path, 'scaler.pkl')
            )
            self.preprocessor['label_encoders'] = joblib.load(
                os.path.join(self.models_path, 'label_encoders.pkl')
            )
            self.preprocessor['target_encoder'] = joblib.load(
                os.path.join(self.models_path, 'target_encoder.pkl')
            )
            self.preprocessor['feature_names'] = joblib.load(
                os.path.join(self.models_path, 'feature_names.pkl')
            )
            
            self.feature_count = len(self.preprocessor['feature_names'])
            print(f"✅ Preprocessor loaded (features: {self.feature_count})")
            
            # Load ML models
            model_files = {
                'KNN': 'knn.pkl',
                'SVM': 'svm.pkl',
                'Decision Tree': 'decision_tree.pkl',
                'Random Forest': 'random_forest.pkl',
                'Gradient Boosting': 'gradient_boosting.pkl',
                'Logistic Regression': 'logistic_regression.pkl',
                'Naive Bayes': 'naive_bayes.pkl'
            }
            
            for name, filename in model_files.items():
                filepath = os.path.join(self.models_path, filename)
                if os.path.exists(filepath):
                    self.models[name] = joblib.load(filepath)
                    print(f"   ✅ Loaded: {name}")
            
            # Load ANN
            if TF_AVAILABLE:
                ann_path = os.path.join(self.models_path, 'ann_model.h5')
                if os.path.exists(ann_path):
                    self.models['Neural Network'] = tf.keras.models.load_model(ann_path)
                    print(f"   ✅ Loaded: Neural Network")
            
            self.is_loaded = True
            print(f"\n✅ Total models loaded: {len(self.models)}")
            return True
            
        except Exception as e:
            self.load_error = str(e)
            self.is_loaded = False
            print(f"❌ Error loading models: {e}")
            return False
    
    def preprocess_input(self, user_data: Dict[str, Any]) -> np.ndarray:
        """
        Preprocess user input - MUST match training preprocessing exactly!
        """
        # Create dataframe
        df = pd.DataFrame([user_data])
        
        # Parse Blood Pressure
        if 'Blood Pressure' in df.columns:
            bp_parts = str(df['Blood Pressure'].iloc[0]).split('/')
            df['BP_Systolic'] = float(bp_parts[0])
            df['BP_Diastolic'] = float(bp_parts[1])
            df = df.drop('Blood Pressure', axis=1)
        
        # Feature Engineering (MUST match training)
        if 'Sleep Duration' in df.columns and 'Quality of Sleep' in df.columns:
            df['Sleep_Efficiency'] = df['Sleep Duration'] * df['Quality of Sleep'] / 10
        
        if 'Stress Level' in df.columns and 'Physical Activity Level' in df.columns:
            df['Stress_Activity_Ratio'] = df['Stress Level'] / (df['Physical Activity Level'] + 1)
        
        # Encode categorical columns
        for col, le in self.preprocessor['label_encoders'].items():
            if col in df.columns:
                try:
                    df[col] = le.transform(df[col].astype(str))
                except ValueError:
                    # Unseen label - use 0
                    df[col] = 0
        
        # Get expected feature order
        expected_features = self.preprocessor['feature_names']
        
        # Reorder columns to match training
        df_final = pd.DataFrame()
        for feat in expected_features:
            if feat in df.columns:
                df_final[feat] = df[feat]
            else:
                df_final[feat] = 0  # Missing feature
                print(f"⚠️ Missing feature: {feat}, using 0")
        
        # Verify feature count
        if len(df_final.columns) != self.feature_count:
            print(f"⚠️ Feature mismatch: expected {self.feature_count}, got {len(df_final.columns)}")
        
        # Scale
        X_scaled = self.preprocessor['scaler'].transform(df_final)
        
        return X_scaled
    
    def predict_single_model(self, X: np.ndarray, model_name: str) -> Tuple[int, np.ndarray]:
        """Make prediction using a single model."""
        if model_name not in self.models:
            raise ValueError(f"Model '{model_name}' not found!")
        
        model = self.models[model_name]
        
        if model_name == 'Neural Network':
            probabilities = model.predict(X, verbose=0)[0]
            prediction = int(np.argmax(probabilities))
        else:
            prediction = int(model.predict(X)[0])
            if hasattr(model, 'predict_proba'):
                probabilities = model.predict_proba(X)[0]
            else:
                probabilities = np.zeros(3)
                probabilities[prediction] = 1.0
        
        return prediction, probabilities
    
    def predict_ensemble(self, X: np.ndarray) -> Tuple[int, np.ndarray, Dict]:
        """Make ensemble prediction."""
        all_predictions = []
        all_probabilities = []
        individual_results = {}
        
        for name, model in self.models.items():
            try:
                pred, prob = self.predict_single_model(X, name)
                all_predictions.append(pred)
                all_probabilities.append(prob)
                individual_results[name] = {
                    'prediction': self.CLASS_NAMES[pred],
                    'confidence': float(np.max(prob)),
                    'probabilities': prob.tolist()
                }
            except Exception as e:
                print(f"⚠️ Error with {name}: {e}")
        
        # Majority voting
        from scipy import stats
        final_prediction = int(stats.mode(all_predictions, keepdims=True)[0][0])
        avg_probabilities = np.mean(all_probabilities, axis=0)
        
        return final_prediction, avg_probabilities, individual_results
    
    def calculate_risk_factors(self, user_data: Dict) -> Tuple[List[Dict], int, str]:
        """Calculate risk factors."""
        risk_factors = []
        risk_score = 0
        
        # Age
        age = user_data.get('Age', 30)
        if age >= 50:
            risk_factors.append({
                'factor': 'Age 50 or above',
                'level': 'Moderate',
                'advice': 'Age-related sleep changes are common'
            })
            risk_score += 1
        
        # Sleep Duration
        sleep = user_data.get('Sleep Duration', 7)
        if sleep < 6:
            risk_factors.append({
                'factor': 'Low sleep duration (<6 hours)',
                'level': 'High',
                'advice': 'Aim for 7-9 hours of sleep'
            })
            risk_score += 2
        
        # Sleep Quality
        quality = user_data.get('Quality of Sleep', 7)
        if quality <= 5:
            risk_factors.append({
                'factor': 'Poor sleep quality',
                'level': 'High',
                'advice': 'Consider sleep hygiene improvements'
            })
            risk_score += 2
        
        # Stress
        stress = user_data.get('Stress Level', 5)
        if stress >= 7:
            risk_factors.append({
                'factor': 'High stress level',
                'level': 'High',
                'advice': 'Practice stress management techniques'
            })
            risk_score += 2
        
        # BMI
        bmi = user_data.get('BMI Category', 'Normal')
        if bmi == 'Obese':
            risk_factors.append({
                'factor': 'Obesity',
                'level': 'High',
                'advice': 'Weight management may improve sleep'
            })
            risk_score += 2
        elif bmi == 'Overweight':
            risk_factors.append({
                'factor': 'Overweight',
                'level': 'Moderate',
                'advice': 'Maintain healthy weight'
            })
            risk_score += 1
        
        # Physical Activity
        activity = user_data.get('Physical Activity Level', 60)
        if activity < 30:
            risk_factors.append({
                'factor': 'Low physical activity',
                'level': 'Moderate',
                'advice': 'Regular exercise improves sleep'
            })
            risk_score += 1
        
        # Risk level
        if risk_score >= 6:
            risk_level = 'High'
        elif risk_score >= 3:
            risk_level = 'Moderate'
        elif risk_score >= 1:
            risk_level = 'Low'
        else:
            risk_level = 'Very Low'
        
        return risk_factors, risk_score, risk_level
    
    def generate_prediction_result(self, user_data: Dict, model_name: str = None,
                                   use_ensemble: bool = False) -> Dict:
        """Generate complete prediction result."""
        # Preprocess
        X = self.preprocess_input(user_data)
        
        # Predict
        if use_ensemble:
            prediction_idx, probabilities, individual_results = self.predict_ensemble(X)
            model_used = "Ensemble (All Models)"
        else:
            model_name = model_name or 'Random Forest'
            prediction_idx, probabilities = self.predict_single_model(X, model_name)
            individual_results = None
            model_used = model_name
        
        # Get class info
        class_info = self.CLASS_INFO[prediction_idx]
        
        # Calculate risk
        risk_factors, risk_score, risk_level = self.calculate_risk_factors(user_data)
        
        return {
            'timestamp': datetime.now().isoformat(),
            'prediction': {
                'class_index': prediction_idx,
                'class_name': class_info['name'],
                'confidence': float(np.max(probabilities)),
                'probabilities': {
                    name: float(prob)
                    for name, prob in zip(self.CLASS_NAMES, probabilities)
                }
            },
            'class_info': class_info,
            'model_used': model_used,
            'individual_model_results': individual_results,
            'risk_assessment': {
                'factors': risk_factors,
                'total_score': risk_score,
                'level': risk_level
            },
            'user_data': user_data
        }
    
    def save_prediction(self, result: Dict, save_dir: str = 'results/user_predictions/'):
        """Save prediction to file."""
        os.makedirs(save_dir, exist_ok=True)
        
        filename = f"prediction_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
        filepath = os.path.join(save_dir, filename)
        
        with open(filepath, 'w') as f:
            json.dump(result, f, indent=2, default=str)
        
        return filepath
    
    def get_available_models(self) -> List[str]:
        """Get list of available models."""
        return list(self.models.keys())
    
    def get_model_count(self) -> int:
        """Get number of loaded models."""
        return len(self.models)