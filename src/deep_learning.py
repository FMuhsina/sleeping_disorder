-# src/deep_learning.py
"""
Deep Learning Models for Sleep Disorder Classification
Includes: DNN, CNN, Hybrid Models, and Ensemble Methods
"""

import numpy as np
import pandas as pd
import os
import warnings
warnings.filterwarnings('ignore')

# TensorFlow/Keras imports
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras.models import Sequential, Model
from tensorflow.keras.layers import (
    Dense, Dropout, BatchNormalization, Input,
    Conv1D, MaxPooling1D, Flatten, GlobalAveragePooling1D,
    Concatenate, Add, Multiply, LayerNormalization,
    GaussianNoise, LeakyReLU, PReLU, ELU,
    Reshape, Permute, Attention, MultiHeadAttention
)
from tensorflow.keras.callbacks import (
    EarlyStopping, ReduceLROnPlateau, ModelCheckpoint,
    TensorBoard, LearningRateScheduler
)
from tensorflow.keras.optimizers import Adam, SGD, RMSprop, AdamW
from tensorflow.keras.regularizers import l1, l2, l1_l2
from tensorflow.keras.utils import to_categorical
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import accuracy_score, f1_score, classification_report
import matplotlib.pyplot as plt

# Set random seeds for reproducibility
np.random.seed(42)
tf.random.set_seed(42)


class DeepNeuralNetwork:
    """
    Deep Neural Network (Multi-Layer Perceptron) for Sleep Disorder Classification.
    
    Architecture:
    - Multiple hidden layers with batch normalization
    - Dropout for regularization
    - Various activation functions
    - L2 regularization
    """
    
    def __init__(self, input_dim, num_classes=3, architecture='standard'):
        """
        Initialize the DNN.
        
        Parameters:
        -----------
        input_dim : int
            Number of input features
        num_classes : int
            Number of output classes
        architecture : str
            Model architecture type ('standard', 'deep', 'wide', 'residual')
        """
        self.input_dim = input_dim
        self.num_classes = num_classes
        self.architecture = architecture
        self.model = None
        self.history = None
        
    def build_standard(self):
        """Build standard DNN architecture."""
        model = Sequential([
            # Input layer
            Dense(256, input_dim=self.input_dim, kernel_regularizer=l2(0.001)),
            BatchNormalization(),
            LeakyReLU(alpha=0.1),
            Dropout(0.4),
            
            # Hidden layer 1
            Dense(128, kernel_regularizer=l2(0.001)),
            BatchNormalization(),
            LeakyReLU(alpha=0.1),
            Dropout(0.3),
            
            # Hidden layer 2
            Dense(64, kernel_regularizer=l2(0.001)),
            BatchNormalization(),
            LeakyReLU(alpha=0.1),
            Dropout(0.3),
            
            # Hidden layer 3
            Dense(32, kernel_regularizer=l2(0.001)),
            BatchNormalization(),
            LeakyReLU(alpha=0.1),
            Dropout(0.2),
            
            # Output layer
            Dense(self.num_classes, activation='softmax')
        ])
        
        return model
    
    def build_deep(self):
        """Build deeper DNN architecture with more layers."""
        model = Sequential([
            # Input
            Dense(512, input_dim=self.input_dim, kernel_regularizer=l2(0.001)),
            BatchNormalization(),
            PReLU(),
            Dropout(0.5),
            
            # Layer 1
            Dense(256, kernel_regularizer=l2(0.001)),
            BatchNormalization(),
            PReLU(),
            Dropout(0.4),
            
            # Layer 2
            Dense(256, kernel_regularizer=l2(0.001)),
            BatchNormalization(),
            PReLU(),
            Dropout(0.4),
            
            # Layer 3
            Dense(128, kernel_regularizer=l2(0.001)),
            BatchNormalization(),
            PReLU(),
            Dropout(0.3),
            
            # Layer 4
            Dense(64, kernel_regularizer=l2(0.001)),
            BatchNormalization(),
            PReLU(),
            Dropout(0.3),
            
            # Layer 5
            Dense(32, kernel_regularizer=l2(0.001)),
            BatchNormalization(),
            PReLU(),
            Dropout(0.2),
            
            # Output
            Dense(self.num_classes, activation='softmax')
        ])
        
        return model
    
    def build_wide(self):
        """Build wide DNN architecture with more neurons per layer."""
        model = Sequential([
            Dense(1024, input_dim=self.input_dim, kernel_regularizer=l2(0.001)),
            BatchNormalization(),
            ELU(),
            Dropout(0.5),
            
            Dense(512, kernel_regularizer=l2(0.001)),
            BatchNormalization(),
            ELU(),
            Dropout(0.4),
            
            Dense(128, kernel_regularizer=l2(0.001)),
            BatchNormalization(),
            ELU(),
            Dropout(0.3),
            
            Dense(self.num_classes, activation='softmax')
        ])
        
        return model
    
    def build_residual(self):
        """Build DNN with residual connections (skip connections)."""
        inputs = Input(shape=(self.input_dim,))
        
        # First block
        x = Dense(128, kernel_regularizer=l2(0.001))(inputs)
        x = BatchNormalization()(x)
        x = LeakyReLU(alpha=0.1)(x)
        x = Dropout(0.3)(x)
        
        # Second block with residual
        y = Dense(128, kernel_regularizer=l2(0.001))(x)
        y = BatchNormalization()(y)
        y = LeakyReLU(alpha=0.1)(y)
        y = Dropout(0.3)(y)
        x = Add()([x, y])  # Residual connection
        
        # Third block with residual
        y = Dense(128, kernel_regularizer=l2(0.001))(x)
        y = BatchNormalization()(y)
        y = LeakyReLU(alpha=0.1)(y)
        y = Dropout(0.3)(y)
        x = Add()([x, y])  # Residual connection
        
        # Final layers
        x = Dense(64, kernel_regularizer=l2(0.001))(x)
        x = BatchNormalization()(x)
        x = LeakyReLU(alpha=0.1)(x)
        x = Dropout(0.2)(x)
        
        outputs = Dense(self.num_classes, activation='softmax')(x)
        
        model = Model(inputs=inputs, outputs=outputs)
        return model
    
    def build(self):
        """Build the model based on specified architecture."""
        if self.architecture == 'standard':
            self.model = self.build_standard()
        elif self.architecture == 'deep':
            self.model = self.build_deep()
        elif self.architecture == 'wide':
            self.model = self.build_wide()
        elif self.architecture == 'residual':
            self.model = self.build_residual()
        else:
            self.model = self.build_standard()
        
        # Compile model
        self.model.compile(
            optimizer=Adam(learning_rate=0.001),
            loss='sparse_categorical_crossentropy',
            metrics=['accuracy']
        )
        
        print(f"✅ DNN Model ({self.architecture}) built successfully!")
        self.model.summary()
        
        return self.model
    
    def get_callbacks(self, patience=20):
        """Get training callbacks."""
        callbacks = [
            EarlyStopping(
                monitor='val_loss',
                patience=patience,
                restore_best_weights=True,
                verbose=1
            ),
            ReduceLROnPlateau(
                monitor='val_loss',
                factor=0.5,
                patience=patience // 2,
                min_lr=1e-7,
                verbose=1
            )
        ]
        return callbacks
    
    def train(self, X_train, y_train, X_val=None, y_val=None, 
              epochs=200, batch_size=32, patience=20):
        """Train the model."""
        if X_val is None:
            X_val, y_val = X_train, y_train
        
        callbacks = self.get_callbacks(patience)
        
        self.history = self.model.fit(
            X_train, y_train,
            validation_data=(X_val, y_val),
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
    
    def evaluate(self, X_test, y_test):
        """Evaluate the model."""
        y_pred = self.predict(X_test)
        accuracy = accuracy_score(y_test, y_pred)
        f1 = f1_score(y_test, y_pred, average='macro')
        return {'accuracy': accuracy, 'f1_score': f1}
    
    def save(self, path='models/dnn_model.h5'):
        """Save the model."""
        self.model.save(path)
        print(f"✅ DNN model saved to {path}")
    
    def load(self, path='models/dnn_model.h5'):
        """Load the model."""
        self.model = keras.models.load_model(path)
        print(f"✅ DNN model loaded from {path}")


class ConvolutionalNeuralNetwork1D:
    """
    1D Convolutional Neural Network for tabular data.
    
    Treats features as a 1D sequence and applies convolution operations
    to learn feature interactions and patterns.
    """
    
    def __init__(self, input_dim, num_classes=3):
        """
        Initialize 1D CNN.
        
        Parameters:
        -----------
        input_dim : int
            Number of input features
        num_classes : int
            Number of output classes
        """
        self.input_dim = input_dim
        self.num_classes = num_classes
        self.model = None
        self.history = None
    
    def build(self):
        """Build the 1D CNN architecture."""
        inputs = Input(shape=(self.input_dim,))
        
        # Reshape for Conv1D: (batch, steps, features)
        x = Reshape((self.input_dim, 1))(inputs)
        
        # First Conv block
        x = Conv1D(64, kernel_size=3, padding='same', kernel_regularizer=l2(0.001))(x)
        x = BatchNormalization()(x)
        x = LeakyReLU(alpha=0.1)(x)
        x = Dropout(0.3)(x)
        
        # Second Conv block
        x = Conv1D(128, kernel_size=3, padding='same', kernel_regularizer=l2(0.001))(x)
        x = BatchNormalization()(x)
        x = LeakyReLU(alpha=0.1)(x)
        x = Dropout(0.3)(x)
        
        # Third Conv block
        x = Conv1D(64, kernel_size=3, padding='same', kernel_regularizer=l2(0.001))(x)
        x = BatchNormalization()(x)
        x = LeakyReLU(alpha=0.1)(x)
        x = Dropout(0.3)(x)
        
        # Global pooling
        x = GlobalAveragePooling1D()(x)
        
        # Dense layers
        x = Dense(64, kernel_regularizer=l2(0.001))(x)
        x = BatchNormalization()(x)
        x = LeakyReLU(alpha=0.1)(x)
        x = Dropout(0.3)(x)
        
        x = Dense(32, kernel_regularizer=l2(0.001))(x)
        x = BatchNormalization()(x)
        x = LeakyReLU(alpha=0.1)(x)
        x = Dropout(0.2)(x)
        
        # Output
        outputs = Dense(self.num_classes, activation='softmax')(x)
        
        self.model = Model(inputs=inputs, outputs=outputs)
        
        self.model.compile(
            optimizer=Adam(learning_rate=0.001),
            loss='sparse_categorical_crossentropy',
            metrics=['accuracy']
        )
        
        print("✅ 1D CNN Model built successfully!")
        self.model.summary()
        
        return self.model
    
    def get_callbacks(self, patience=20):
        """Get training callbacks."""
        return [
            EarlyStopping(
                monitor='val_loss',
                patience=patience,
                restore_best_weights=True,
                verbose=1
            ),
            ReduceLROnPlateau(
                monitor='val_loss',
                factor=0.5,
                patience=patience // 2,
                min_lr=1e-7,
                verbose=1
            )
        ]
    
    def train(self, X_train, y_train, X_val=None, y_val=None,
              epochs=200, batch_size=32, patience=20):
        """Train the model."""
        if X_val is None:
            X_val, y_val = X_train, y_train
        
        callbacks = self.get_callbacks(patience)
        
        self.history = self.model.fit(
            X_train, y_train,
            validation_data=(X_val, y_val),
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
    
    def evaluate(self, X_test, y_test):
        """Evaluate the model."""
        y_pred = self.predict(X_test)
        accuracy = accuracy_score(y_test, y_pred)
        f1 = f1_score(y_test, y_pred, average='macro')
        return {'accuracy': accuracy, 'f1_score': f1}
    
    def save(self, path='models/cnn_model.h5'):
        """Save the model."""
        self.model.save(path)
        print(f"✅ CNN model saved to {path}")
    
    def load(self, path='models/cnn_model.h5'):
        """Load the model."""
        self.model = keras.models.load_model(path)
        print(f"✅ CNN model loaded from {path}")


class HybridDNNCNN:
    """
    Hybrid model combining DNN and CNN branches.
    
    This architecture processes features through both paths
    and combines their outputs for final prediction.
    """
    
    def __init__(self, input_dim, num_classes=3):
        self.input_dim = input_dim
        self.num_classes = num_classes
        self.model = None
        self.history = None
    
    def build(self):
        """Build the hybrid architecture."""
        inputs = Input(shape=(self.input_dim,))
        
        # ============ DNN Branch ============
        dnn = Dense(128, kernel_regularizer=l2(0.001))(inputs)
        dnn = BatchNormalization()(dnn)
        dnn = LeakyReLU(alpha=0.1)(dnn)
        dnn = Dropout(0.3)(dnn)
        
        dnn = Dense(64, kernel_regularizer=l2(0.001))(dnn)
        dnn = BatchNormalization()(dnn)
        dnn = LeakyReLU(alpha=0.1)(dnn)
        dnn = Dropout(0.3)(dnn)
        
        dnn = Dense(32, kernel_regularizer=l2(0.001))(dnn)
        dnn = BatchNormalization()(dnn)
        dnn = LeakyReLU(alpha=0.1)(dnn)
        
        # ============ CNN Branch ============
        cnn = Reshape((self.input_dim, 1))(inputs)
        
        cnn = Conv1D(64, kernel_size=3, padding='same', kernel_regularizer=l2(0.001))(cnn)
        cnn = BatchNormalization()(cnn)
        cnn = LeakyReLU(alpha=0.1)(cnn)
        cnn = Dropout(0.3)(cnn)
        
        cnn = Conv1D(32, kernel_size=3, padding='same', kernel_regularizer=l2(0.001))(cnn)
        cnn = BatchNormalization()(cnn)
        cnn = LeakyReLU(alpha=0.1)(cnn)
        
        cnn = GlobalAveragePooling1D()(cnn)
        
        # ============ Merge Branches ============
        merged = Concatenate()([dnn, cnn])
        
        merged = Dense(64, kernel_regularizer=l2(0.001))(merged)
        merged = BatchNormalization()(merged)
        merged = LeakyReLU(alpha=0.1)(merged)
        merged = Dropout(0.3)(merged)
        
        merged = Dense(32, kernel_regularizer=l2(0.001))(merged)
        merged = BatchNormalization()(merged)
        merged = LeakyReLU(alpha=0.1)(merged)
        merged = Dropout(0.2)(merged)
        
        outputs = Dense(self.num_classes, activation='softmax')(merged)
        
        self.model = Model(inputs=inputs, outputs=outputs)
        
        self.model.compile(
            optimizer=Adam(learning_rate=0.001),
            loss='sparse_categorical_crossentropy',
            metrics=['accuracy']
        )
        
        print("✅ Hybrid DNN-CNN Model built successfully!")
        self.model.summary()
        
        return self.model
    
    def train(self, X_train, y_train, X_val=None, y_val=None,
              epochs=200, batch_size=32, patience=20):
        """Train the model."""
        if X_val is None:
            X_val, y_val = X_train, y_train
        
        callbacks = [
            EarlyStopping(monitor='val_loss', patience=patience, 
                         restore_best_weights=True, verbose=1),
            ReduceLROnPlateau(monitor='val_loss', factor=0.5, 
                             patience=patience//2, min_lr=1e-7, verbose=1)
        ]
        
        self.history = self.model.fit(
            X_train, y_train,
            validation_data=(X_val, y_val),
            epochs=epochs,
            batch_size=batch_size,
            callbacks=callbacks,
            verbose=1
        )
        
        return self.history
    
    def predict(self, X):
        return np.argmax(self.model.predict(X, verbose=0), axis=1)
    
    def predict_proba(self, X):
        return self.model.predict(X, verbose=0)
    
    def evaluate(self, X_test, y_test):
        y_pred = self.predict(X_test)
        return {
            'accuracy': accuracy_score(y_test, y_pred),
            'f1_score': f1_score(y_test, y_pred, average='macro')
        }
    
    def save(self, path='models/hybrid_model.h5'):
        self.model.save(path)
        print(f"✅ Hybrid model saved to {path}")
    
    def load(self, path='models/hybrid_model.h5'):
        self.model = keras.models.load_model(path)
        print(f"✅ Hybrid model loaded from {path}")


class AttentionNetwork:
    """
    Neural Network with Self-Attention mechanism.
    
    Uses attention to learn which features are most important
    for the classification task.
    """
    
    def __init__(self, input_dim, num_classes=3):
        self.input_dim = input_dim
        self.num_classes = num_classes
        self.model = None
        self.history = None
    
    def build(self):
        """Build attention-based network."""
        inputs = Input(shape=(self.input_dim,))
        
        # Reshape for attention: (batch, seq_len, features)
        x = Reshape((self.input_dim, 1))(inputs)
        
        # Self-attention layer
        attention = Dense(self.input_dim, activation='tanh')(x)
        attention = Dense(1, activation='softmax')(attention)
        attention = Permute((2, 1))(attention)
        
        # Apply attention
        x = Multiply()([x, Permute((2, 1))(attention)])
        x = Flatten()(x)
        
        # Dense layers
        x = Dense(128, kernel_regularizer=l2(0.001))(x)
        x = BatchNormalization()(x)
        x = LeakyReLU(alpha=0.1)(x)
        x = Dropout(0.4)(x)
        
        x = Dense(64, kernel_regularizer=l2(0.001))(x)
        x = BatchNormalization()(x)
        x = LeakyReLU(alpha=0.1)(x)
        x = Dropout(0.3)(x)
        
        x = Dense(32, kernel_regularizer=l2(0.001))(x)
        x = BatchNormalization()(x)
        x = LeakyReLU(alpha=0.1)(x)
        x = Dropout(0.2)(x)
        
        outputs = Dense(self.num_classes, activation='softmax')(x)
        
        self.model = Model(inputs=inputs, outputs=outputs)
        
        self.model.compile(
            optimizer=Adam(learning_rate=0.001),
            loss='sparse_categorical_crossentropy',
            metrics=['accuracy']
        )
        
        print("✅ Attention Network built successfully!")
        self.model.summary()
        
        return self.model
    
    def train(self, X_train, y_train, X_val=None, y_val=None,
              epochs=200, batch_size=32, patience=20):
        if X_val is None:
            X_val, y_val = X_train, y_train
        
        callbacks = [
            EarlyStopping(monitor='val_loss', patience=patience, 
                         restore_best_weights=True, verbose=1),
            ReduceLROnPlateau(monitor='val_loss', factor=0.5, 
                             patience=patience//2, min_lr=1e-7, verbose=1)
        ]
        
        self.history = self.model.fit(
            X_train, y_train,
            validation_data=(X_val, y_val),
            epochs=epochs,
            batch_size=batch_size,
            callbacks=callbacks,
            verbose=1
        )
        
        return self.history
    
    def predict(self, X):
        return np.argmax(self.model.predict(X, verbose=0), axis=1)
    
    def predict_proba(self, X):
        return self.model.predict(X, verbose=0)
    
    def evaluate(self, X_test, y_test):
        y_pred = self.predict(X_test)
        return {
            'accuracy': accuracy_score(y_test, y_pred),
            'f1_score': f1_score(y_test, y_pred, average='macro')
        }
    
    def save(self, path='models/attention_model.h5'):
        self.model.save(path)
        print(f"✅ Attention model saved to {path}")


class DeepLearningEnsemble:
    """
    Ensemble of multiple deep learning models.
    
    Combines predictions from multiple DL architectures
    for more robust predictions.
    """
    
    def __init__(self, input_dim, num_classes=3):
        self.input_dim = input_dim
        self.num_classes = num_classes
        self.models = {}
        self.trained = False
    
    def build_all_models(self):
        """Build all models in the ensemble."""
        print("\n" + "="*60)
        print("Building Deep Learning Ensemble")
        print("="*60)
        
        # DNN Standard
        print("\n📦 Building DNN (Standard)...")
        dnn_std = DeepNeuralNetwork(self.input_dim, self.num_classes, 'standard')
        dnn_std.build()
        self.models['DNN_Standard'] = dnn_std
        
        # DNN Deep
        print("\n📦 Building DNN (Deep)...")
        dnn_deep = DeepNeuralNetwork(self.input_dim, self.num_classes, 'deep')
        dnn_deep.build()
        self.models['DNN_Deep'] = dnn_deep
        
        # DNN Residual
        print("\n📦 Building DNN (Residual)...")
        dnn_res = DeepNeuralNetwork(self.input_dim, self.num_classes, 'residual')
        dnn_res.build()
        self.models['DNN_Residual'] = dnn_res
        
        # 1D CNN
        print("\n📦 Building 1D CNN...")
        cnn = ConvolutionalNeuralNetwork1D(self.input_dim, self.num_classes)
        cnn.build()
        self.models['CNN_1D'] = cnn
        
        # Hybrid
        print("\n📦 Building Hybrid DNN-CNN...")
        hybrid = HybridDNNCNN(self.input_dim, self.num_classes)
        hybrid.build()
        self.models['Hybrid'] = hybrid
        
        # Attention
        print("\n📦 Building Attention Network...")
        attention = AttentionNetwork(self.input_dim, self.num_classes)
        attention.build()
        self.models['Attention'] = attention
        
        print("\n✅ All models built successfully!")
        return self.models
    
    def train_all(self, X_train, y_train, X_val=None, y_val=None,
                  epochs=150, batch_size=32, patience=15):
        """Train all models in the ensemble."""
        print("\n" + "="*60)
        print("Training Deep Learning Ensemble")
        print("="*60)
        
        results = {}
        
        for name, model in self.models.items():
            print(f"\n🔄 Training {name}...")
            model.train(X_train, y_train, X_val, y_val, epochs, batch_size, patience)
            
            if X_val is not None:
                eval_result = model.evaluate(X_val, y_val)
                results[name] = eval_result
                print(f"   ✅ {name}: Accuracy = {eval_result['accuracy']:.4f}, F1 = {eval_result['f1_score']:.4f}")
        
        self.trained = True
        return results
    
    def predict(self, X, method='soft_voting'):
        """
        Make ensemble predictions.
        
        Parameters:
        -----------
        X : array
            Input features
        method : str
            Voting method ('soft_voting' or 'hard_voting')
        """
        if not self.trained:
            raise ValueError("Models not trained yet!")
        
        if method == 'soft_voting':
            # Average probabilities
            all_probs = []
            for model in self.models.values():
                probs = model.predict_proba(X)
                all_probs.append(probs)
            
            avg_probs = np.mean(all_probs, axis=0)
            return np.argmax(avg_probs, axis=1)
        
        else:  # hard_voting
            all_preds = []
            for model in self.models.values():
                preds = model.predict(X)
                all_preds.append(preds)
            
            # Majority voting
            all_preds = np.array(all_preds)
            from scipy import stats
            final_preds, _ = stats.mode(all_preds, axis=0, keepdims=False)
            return final_preds.flatten()
    
    def predict_proba(self, X):
        """Get averaged prediction probabilities."""
        all_probs = []
        for model in self.models.values():
            probs = model.predict_proba(X)
            all_probs.append(probs)
        
        return np.mean(all_probs, axis=0)
    
    def evaluate(self, X_test, y_test):
        """Evaluate ensemble."""
        y_pred = self.predict(X_test)
        return {
            'accuracy': accuracy_score(y_test, y_pred),
            'f1_score': f1_score(y_test, y_pred, average='macro')
        }
    
    def get_individual_results(self, X_test, y_test):
        """Get results for each model in ensemble."""
        results = {}
        for name, model in self.models.items():
            results[name] = model.evaluate(X_test, y_test)
        return results
    
    def save_all(self, path='models/'):
        """Save all models."""
        os.makedirs(path, exist_ok=True)
        for name, model in self.models.items():
            model.save(os.path.join(path, f'{name.lower()}_model.h5'))
        print(f"✅ All models saved to {path}")


class DeepLearningTrainer:
    """
    Complete training pipeline for deep learning models.
    Includes cross-validation, hyperparameter tuning, and comparison.
    """
    
    def __init__(self, input_dim, num_classes=3):
        self.input_dim = input_dim
        self.num_classes = num_classes
        self.results = {}
    
    def cross_validate(self, model_class, X, y, n_splits=5, epochs=100, **kwargs):
        """
        Perform k-fold cross-validation for a model.
        """
        skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42)
        
        fold_results = []
        
        for fold, (train_idx, val_idx) in enumerate(skf.split(X, y)):
            print(f"\n--- Fold {fold + 1}/{n_splits} ---")
            
            X_train, X_val = X[train_idx], X[val_idx]
            y_train, y_val = y[train_idx], y[val_idx]
            
            # Build new model for each fold
            model = model_class(self.input_dim, self.num_classes, **kwargs)
            model.build()
            
            # Train
            model.train(X_train, y_train, X_val, y_val, epochs=epochs, patience=15)
            
            # Evaluate
            result = model.evaluate(X_val, y_val)
            fold_results.append(result)
            
            print(f"Fold {fold + 1} - Accuracy: {result['accuracy']:.4f}, F1: {result['f1_score']:.4f}")
        
        # Calculate mean and std
        accuracies = [r['accuracy'] for r in fold_results]
        f1_scores = [r['f1_score'] for r in fold_results]
        
        return {
            'accuracy_mean': np.mean(accuracies),
            'accuracy_std': np.std(accuracies),
            'f1_mean': np.mean(f1_scores),
            'f1_std': np.std(f1_scores),
            'fold_results': fold_results
        }
    
    def compare_architectures(self, X_train, y_train, X_test, y_test, epochs=100):
        """Compare different DL architectures."""
        print("\n" + "="*60)
        print("Comparing Deep Learning Architectures")
        print("="*60)
        
        architectures = {
            'DNN_Standard': (DeepNeuralNetwork, {'architecture': 'standard'}),
            'DNN_Deep': (DeepNeuralNetwork, {'architecture': 'deep'}),
            'DNN_Wide': (DeepNeuralNetwork, {'architecture': 'wide'}),
            'DNN_Residual': (DeepNeuralNetwork, {'architecture': 'residual'}),
            'CNN_1D': (ConvolutionalNeuralNetwork1D, {}),
            'Hybrid': (HybridDNNCNN, {}),
            'Attention': (AttentionNetwork, {})
        }
        
        results = []
        best_accuracy = 0
        best_model = None
        best_model_name = None
        
        for name, (model_class, kwargs) in architectures.items():
            print(f"\n🔄 Training {name}...")
            
            model = model_class(self.input_dim, self.num_classes, **kwargs) if kwargs else model_class(self.input_dim, self.num_classes)
            model.build()
            model.train(X_train, y_train, X_test, y_test, epochs=epochs, patience=20)
            
            eval_result = model.evaluate(X_test, y_test)
            
            results.append({
                'Architecture': name,
                'Accuracy': eval_result['accuracy'],
                'F1-Score': eval_result['f1_score']
            })
            
            print(f"   ✅ {name}: Accuracy = {eval_result['accuracy']:.4f}")
            
            if eval_result['accuracy'] > best_accuracy:
                best_accuracy = eval_result['accuracy']
                best_model = model
                best_model_name = name
        
        results_df = pd.DataFrame(results)
        results_df = results_df.sort_values('Accuracy', ascending=False).reset_index(drop=True)
        
        print("\n" + "="*60)
        print("Architecture Comparison Results")
        print("="*60)
        print(results_df.to_string(index=False))
        
        print(f"\n🏆 Best Architecture: {best_model_name} (Accuracy: {best_accuracy:.4f})")
        
        self.results = results_df
        self.best_model = best_model
        self.best_model_name = best_model_name
        
        return results_df, best_model


def plot_training_history(history, title='Model Training History'):
    """Plot training history."""
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    
    # Accuracy
    axes[0].plot(history.history['accuracy'], label='Training')
    axes[0].plot(history.history['val_accuracy'], label='Validation')
    axes[0].set_title('Model Accuracy')
    axes[0].set_xlabel('Epoch')
    axes[0].set_ylabel('Accuracy')
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)
    
    # Loss
    axes[1].plot(history.history['loss'], label='Training')
    axes[1].plot(history.history['val_loss'], label='Validation')
    axes[1].set_title('Model Loss')
    axes[1].set_xlabel('Epoch')
    axes[1].set_ylabel('Loss')
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)
    
    plt.suptitle(title)
    plt.tight_layout()
    plt.savefig('results/figures/dl_training_history.png', dpi=300, bbox_inches='tight')
    plt.show()
    
    return fig