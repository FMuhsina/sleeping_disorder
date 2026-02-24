# src/models.py

import numpy as np
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import GaussianNB
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Dropout, BatchNormalization
from tensorflow.keras.callbacks import EarlyStopping
from tensorflow.keras.optimizers import Adam
import joblib
import os
import warnings
warnings.filterwarnings('ignore')


class SleepDisorderClassifiers:
    """Collection of ML classifiers for sleep disorder classification."""
    
    def __init__(self):
        self.models = {}
        self.trained_models = {}
        
    def initialize_models(self, optimized_params=None):
        """Initialize all models with optional optimized parameters."""
        
        if optimized_params is None:
            optimized_params = {}
        
        # KNN
        knn_params = optimized_params.get('KNN', {'n_neighbors': 5, 'weights': 'distance'})
        self.models['KNN'] = KNeighborsClassifier(**knn_params, n_jobs=-1)
        
        # SVM
        svm_params = optimized_params.get('SVM', {'C': 1.0, 'kernel': 'rbf', 'gamma': 'scale'})
        self.models['SVM'] = SVC(**svm_params, probability=True, random_state=42)
        
        # Decision Tree
        dt_params = optimized_params.get('Decision Tree', {'max_depth': 10, 'min_samples_split': 5})
        self.models['Decision Tree'] = DecisionTreeClassifier(**dt_params, random_state=42)
        
        # Random Forest
        rf_params = optimized_params.get('Random Forest', {'n_estimators': 100, 'max_depth': 15})
        self.models['Random Forest'] = RandomForestClassifier(**rf_params, random_state=42, n_jobs=-1)
        
        # Gradient Boosting
        gb_params = optimized_params.get('Gradient Boosting', {'n_estimators': 100, 'learning_rate': 0.1})
        self.models['Gradient Boosting'] = GradientBoostingClassifier(**gb_params, random_state=42)
        
        # Logistic Regression
        self.models['Logistic Regression'] = LogisticRegression(max_iter=1000, random_state=42)
        
        # Naive Bayes
        self.models['Naive Bayes'] = GaussianNB()
        
        return self.models
    
    def train_all(self, X_train, y_train, verbose=True):
        """Train all models."""
        for name, model in self.models.items():
            if verbose:
                print(f"🔄 Training {name}...")
            model.fit(X_train, y_train)
            self.trained_models[name] = model
            if verbose:
                print(f"   ✅ {name} trained!")
        
        return self.trained_models
    
    def predict(self, model_name, X):
        """Make predictions using specific model."""
        if model_name not in self.trained_models:
            raise ValueError(f"Model '{model_name}' not trained!")
        return self.trained_models[model_name].predict(X)
    
    def predict_proba(self, model_name, X):
        """Get prediction probabilities."""
        if model_name not in self.trained_models:
            raise ValueError(f"Model '{model_name}' not trained!")
        return self.trained_models[model_name].predict_proba(X)
    
    def save_models(self, path='models/'):
        """Save all trained models."""
        os.makedirs(path, exist_ok=True)
        for name, model in self.trained_models.items():
            safe_name = name.replace(' ', '_').lower()
            joblib.dump(model, f'{path}/{safe_name}.pkl')
        print(f"✅ All models saved to {path}")
    
    def load_models(self, path='models/'):
        """Load all trained models."""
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
            filepath = f'{path}/{filename}'
            if os.path.exists(filepath):
                self.trained_models[name] = joblib.load(filepath)
        
        print(f"✅ Loaded {len(self.trained_models)} models from {path}")
        return self.trained_models


class NeuralNetworkClassifier:
    """Artificial Neural Network for sleep disorder classification."""
    
    def __init__(self, input_dim, num_classes=3):
        self.input_dim = input_dim
        self.num_classes = num_classes
        self.model = None
        self.history = None
    
    def build(self, architecture='default'):
        """Build neural network architecture."""
        self.model = Sequential([
            Dense(128, activation='relu', input_dim=self.input_dim),
            BatchNormalization(),
            Dropout(0.3),
            
            Dense(64, activation='relu'),
            BatchNormalization(),
            Dropout(0.3),
            
            Dense(32, activation='relu'),
            BatchNormalization(),
            Dropout(0.2),
            
            Dense(16, activation='relu'),
            Dropout(0.1),
            
            Dense(self.num_classes, activation='softmax')
        ])
        
        self.model.compile(
            optimizer=Adam(learning_rate=0.001),
            loss='sparse_categorical_crossentropy',
            metrics=['accuracy']
        )
        
        return self.model
    
    def train(self, X_train, y_train, X_val=None, y_val=None, epochs=100, batch_size=32):
        """Train the neural network."""
        callbacks = [
            EarlyStopping(monitor='val_loss', patience=15, restore_best_weights=True)
        ]
        
        validation_data = (X_val, y_val) if X_val is not None else (X_train, y_train)
        
        self.history = self.model.fit(
            X_train, y_train,
            validation_data=validation_data,
            epochs=epochs,
            batch_size=batch_size,
            callbacks=callbacks,
            verbose=1
        )
        
        return self.history
    
    def predict(self, X):
        """Make predictions."""
        return np.argmax(self.model.predict(X, verbose=0), axis=1)
    
    def predict_proba(self, X):
        """Get prediction probabilities."""
        return self.model.predict(X, verbose=0)
    
    def save(self, path='models/ann_model.h5'):
        """Save the model."""
        self.model.save(path)
        print(f"✅ ANN model saved to {path}")
    
    def load(self, path='models/ann_model.h5'):
        """Load the model."""
        self.model = tf.keras.models.load_model(path)
        print(f"✅ ANN model loaded from {path}")