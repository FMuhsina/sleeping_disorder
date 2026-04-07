# train_models_fixed.py
"""
Complete Fixed Training Script
Ensures consistent features between training and prediction
"""

import os
import numpy as np
import pandas as pd
import joblib
import warnings
warnings.filterwarnings('ignore')

os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'

# Create directories
os.makedirs('models', exist_ok=True)
os.makedirs('results', exist_ok=True)


# =============================================================================
# DATA PREPROCESSING (FIXED)
# =============================================================================
class SleepDataPreprocessor:
    """Fixed preprocessor with consistent feature handling."""
    
    def __init__(self):
        self.df = None
        self.label_encoders = {}
        self.scaler = None
        self.feature_names = None
        self.target_encoder = None
        
    def load_data(self, filepath):
        """Load dataset."""
        self.df = pd.read_csv(filepath)
        print(f"✅ Dataset loaded: {self.df.shape[0]} rows, {self.df.shape[1]} columns")
        print(f"   Columns: {self.df.columns.tolist()}")
        return self.df
    
    def preprocess(self):
        """Preprocess the data."""
        from sklearn.preprocessing import LabelEncoder
        
        df = self.df.copy()
        
        # Handle Sleep Disorder column
        df['Sleep Disorder'] = df['Sleep Disorder'].fillna('None')
        df['Sleep Disorder'] = df['Sleep Disorder'].replace('None', 'No Disorder')
        
        # Parse Blood Pressure
        if 'Blood Pressure' in df.columns:
            try:
                bp_split = df['Blood Pressure'].str.split('/', expand=True)
                df['BP_Systolic'] = pd.to_numeric(bp_split[0], errors='coerce')
                df['BP_Diastolic'] = pd.to_numeric(bp_split[1], errors='coerce')
                df = df.drop('Blood Pressure', axis=1)
            except Exception as e:
                print(f"⚠️ Error parsing Blood Pressure: {e}")
        
        # Feature Engineering
        if 'Sleep Duration' in df.columns and 'Quality of Sleep' in df.columns:
            df['Sleep_Efficiency'] = df['Sleep Duration'] * df['Quality of Sleep'] / 10
        
        if 'Stress Level' in df.columns and 'Physical Activity Level' in df.columns:
            df['Stress_Activity_Ratio'] = df['Stress Level'] / (df['Physical Activity Level'] + 1)
        
        # Drop Person ID if exists
        if 'Person ID' in df.columns:
            df = df.drop('Person ID', axis=1)
        
        # Identify categorical columns (excluding target)
        categorical_cols = df.select_dtypes(include=['object']).columns.tolist()
        if 'Sleep Disorder' in categorical_cols:
            categorical_cols.remove('Sleep Disorder')
        
        # Encode categorical columns
        for col in categorical_cols:
            le = LabelEncoder()
            df[col] = le.fit_transform(df[col].astype(str))
            self.label_encoders[col] = le
            print(f"   Encoded: {col}")
        
        # Encode target
        self.target_encoder = LabelEncoder()
        df['Sleep Disorder'] = self.target_encoder.fit_transform(df['Sleep Disorder'])
        print(f"   Target classes: {self.target_encoder.classes_}")
        
        # Handle missing values
        df = df.fillna(df.median(numeric_only=True))
        
        self.df = df
        print("✅ Preprocessing complete!")
        print(f"   Final columns: {df.columns.tolist()}")
        
        return df
    
    def prepare_features(self, test_size=0.2, random_state=42, apply_smote=True):
        """Prepare train/test split."""
        from sklearn.model_selection import train_test_split
        from sklearn.preprocessing import StandardScaler
        from imblearn.over_sampling import SMOTE
        
        X = self.df.drop('Sleep Disorder', axis=1)
        y = self.df['Sleep Disorder']
        
        self.feature_names = X.columns.tolist()
        print(f"\n📊 Features ({len(self.feature_names)}): {self.feature_names}")
        
        # Scale
        self.scaler = StandardScaler()
        X_scaled = self.scaler.fit_transform(X)
        
        # Split
        X_train, X_test, y_train, y_test = train_test_split(
            X_scaled, y, test_size=test_size, random_state=random_state, stratify=y
        )
        
        print(f"   Before SMOTE - Train: {len(y_train)}, Test: {len(y_test)}")
        
        # SMOTE
        if apply_smote:
            smote = SMOTE(random_state=random_state)
            X_train, y_train = smote.fit_resample(X_train, y_train)
            print(f"   After SMOTE - Train: {len(y_train)}")
        
        return X_train, X_test, np.array(y_train), np.array(y_test)
    
    def save_preprocessor(self, path='models/'):
        """Save preprocessing objects."""
        os.makedirs(path, exist_ok=True)
        joblib.dump(self.scaler, f'{path}/scaler.pkl')
        joblib.dump(self.label_encoders, f'{path}/label_encoders.pkl')
        joblib.dump(self.target_encoder, f'{path}/target_encoder.pkl')
        joblib.dump(self.feature_names, f'{path}/feature_names.pkl')
        print(f"✅ Preprocessor saved to {path}")
        print(f"   Feature count: {len(self.feature_names)}")


# =============================================================================
# MAIN TRAINING
# =============================================================================
def main():
    print("="*70)
    print("SLEEP DISORDER CLASSIFICATION - TRAINING PIPELINE (FIXED)")
    print("="*70)
    
    # Check dataset
    dataset_path = 'data/Sleep_health_and_lifestyle_dataset.csv'
    if not os.path.exists(dataset_path):
        print(f"❌ Dataset not found at: {dataset_path}")
        print("Please place the dataset in the data/ folder")
        return
    
    # ==========================================================================
    # STEP 1: PREPROCESSING
    # ==========================================================================
    print("\n" + "="*60)
    print("📊 STEP 1: DATA PREPROCESSING")
    print("="*60)
    
    preprocessor = SleepDataPreprocessor()
    preprocessor.load_data(dataset_path)
    preprocessor.preprocess()
    X_train, X_test, y_train, y_test = preprocessor.prepare_features(
        test_size=0.2, random_state=42, apply_smote=True
    )
    preprocessor.save_preprocessor('models/')
    
    input_dim = X_train.shape[1]
    num_classes = len(np.unique(y_train))
    
    print(f"\n📊 Final Data Shape:")
    print(f"   X_train: {X_train.shape}")
    print(f"   X_test: {X_test.shape}")
    print(f"   Input dim: {input_dim}")
    print(f"   Num classes: {num_classes}")
    
    # ==========================================================================
    # STEP 2: TRAIN TRADITIONAL ML MODELS
    # ==========================================================================
    print("\n" + "="*60)
    print("🤖 STEP 2: TRAINING TRADITIONAL ML MODELS")
    print("="*60)
    
    from sklearn.neighbors import KNeighborsClassifier
    from sklearn.svm import SVC
    from sklearn.tree import DecisionTreeClassifier
    from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
    from sklearn.linear_model import LogisticRegression
    from sklearn.naive_bayes import GaussianNB
    from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
    
    models = {
        'KNN': KNeighborsClassifier(n_neighbors=5, weights='distance'),
        'SVM': SVC(C=1.0, kernel='rbf', probability=True, random_state=42),
        'Decision Tree': DecisionTreeClassifier(max_depth=10, random_state=42),
        'Random Forest': RandomForestClassifier(n_estimators=100, max_depth=15, random_state=42),
        'Gradient Boosting': GradientBoostingClassifier(n_estimators=100, random_state=42),
        'Logistic Regression': LogisticRegression(max_iter=1000, random_state=42),
        'Naive Bayes': GaussianNB()
    }
    
    results = []
    trained_models = {}
    
    for name, model in models.items():
        print(f"\n🔄 Training {name}...")
        
        model.fit(X_train, y_train)
        trained_models[name] = model
        
        y_pred = model.predict(X_test)
        
        acc = accuracy_score(y_test, y_pred)
        prec = precision_score(y_test, y_pred, average='macro', zero_division=0)
        rec = recall_score(y_test, y_pred, average='macro', zero_division=0)
        f1 = f1_score(y_test, y_pred, average='macro', zero_division=0)
        
        results.append({
            'Model': name,
            'Accuracy': acc,
            'Precision': prec,
            'Recall': rec,
            'F1-Score': f1
        })
        
        print(f"   ✅ {name}: Accuracy = {acc:.4f}, F1 = {f1:.4f}")
        
        # Save model
        safe_name = name.replace(' ', '_').lower()
        joblib.dump(model, f'models/{safe_name}.pkl')
    
    # ==========================================================================
    # STEP 3: TRAIN NEURAL NETWORK
    # ==========================================================================
    print("\n" + "="*60)
    print("🧠 STEP 3: TRAINING NEURAL NETWORK")
    print("="*60)
    
    try:
        import tensorflow as tf
        from tensorflow.keras.models import Sequential
        from tensorflow.keras.layers import Dense, Dropout, BatchNormalization
        from tensorflow.keras.callbacks import EarlyStopping
        from tensorflow.keras.optimizers import Adam
        
        print(f"\n📦 Building ANN with input_dim = {input_dim}...")
        
        ann_model = Sequential([
            Dense(128, activation='relu', input_dim=input_dim),
            BatchNormalization(),
            Dropout(0.3),
            
            Dense(64, activation='relu'),
            BatchNormalization(),
            Dropout(0.3),
            
            Dense(32, activation='relu'),
            BatchNormalization(),
            Dropout(0.2),
            
            Dense(num_classes, activation='softmax')
        ])
        
        ann_model.compile(
            optimizer=Adam(learning_rate=0.001),
            loss='sparse_categorical_crossentropy',
            metrics=['accuracy']
        )
        
        print("\n📊 Model Summary:")
        ann_model.summary()
        
        # Train
        callbacks = [
            EarlyStopping(monitor='val_loss', patience=15, restore_best_weights=True)
        ]
        
        history = ann_model.fit(
            X_train, y_train,
            validation_data=(X_test, y_test),
            epochs=100,
            batch_size=32,
            callbacks=callbacks,
            verbose=1
        )
        
        # Evaluate
        y_pred_ann = np.argmax(ann_model.predict(X_test, verbose=0), axis=1)
        
        acc = accuracy_score(y_test, y_pred_ann)
        prec = precision_score(y_test, y_pred_ann, average='macro', zero_division=0)
        rec = recall_score(y_test, y_pred_ann, average='macro', zero_division=0)
        f1 = f1_score(y_test, y_pred_ann, average='macro', zero_division=0)
        
        results.append({
            'Model': 'Neural Network',
            'Accuracy': acc,
            'Precision': prec,
            'Recall': rec,
            'F1-Score': f1
        })
        
        print(f"\n   ✅ Neural Network: Accuracy = {acc:.4f}, F1 = {f1:.4f}")
        
        # Save ANN
        ann_model.save('models/ann_model.h5')
        print("   ✅ ANN model saved to models/ann_model.h5")
        
    except Exception as e:
        print(f"⚠️ Error training Neural Network: {e}")
        print("   Continuing without ANN...")
    
    # ==========================================================================
    # STEP 4: RESULTS
    # ==========================================================================
    print("\n" + "="*60)
    print("📈 STEP 4: RESULTS SUMMARY")
    print("="*60)
    
    results_df = pd.DataFrame(results)
    results_df = results_df.sort_values('Accuracy', ascending=False).reset_index(drop=True)
    
    print("\n📊 Model Comparison:")
    print(results_df.to_string(index=False))
    
    # Save results
    results_df.to_csv('results/model_comparison.csv', index=False)
    
    # Best model
    best = results_df.iloc[0]
    print(f"\n🏆 Best Model: {best['Model']}")
    print(f"   Accuracy: {best['Accuracy']:.4f}")
    print(f"   F1-Score: {best['F1-Score']:.4f}")
    
    # ==========================================================================
    # VERIFY SAVED MODELS
    # ==========================================================================
    print("\n" + "="*60)
    print("✅ VERIFICATION")
    print("="*60)
    
    # Verify feature count
    saved_features = joblib.load('models/feature_names.pkl')
    print(f"\n📊 Saved feature count: {len(saved_features)}")
    print(f"   Features: {saved_features}")
    
    # List saved models
    print("\n📁 Saved models:")
    for f in os.listdir('models/'):
        filepath = os.path.join('models/', f)
        size = os.path.getsize(filepath)
        print(f"   {f}: {size/1024:.1f} KB")
    
    print("\n" + "="*60)
    print("✅ TRAINING COMPLETE!")
    print("="*60)
    print("\nYou can now run: streamlit run app.py")
    
    return results_df


if __name__ == "__main__":
    results = main()