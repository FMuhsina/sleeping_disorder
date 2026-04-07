# src/evaluation.py

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, classification_report
)
from sklearn.model_selection import cross_val_score
import matplotlib.pyplot as plt
import seaborn as sns


class ModelEvaluator:
    """Comprehensive model evaluation utilities."""
    
    def __init__(self, class_names=None):
        self.class_names = class_names or ['No Disorder', 'Insomnia', 'Sleep Apnea']
        self.results = {}
    
    def evaluate(self, model, model_name, X_test, y_test, X_train=None, y_train=None):
        """Evaluate a single model."""
        y_pred = model.predict(X_test)
        
        metrics = {
            'Accuracy': accuracy_score(y_test, y_pred),
            'Precision': precision_score(y_test, y_pred, average='macro', zero_division=0),
            'Recall': recall_score(y_test, y_pred, average='macro', zero_division=0),
            'F1-Score': f1_score(y_test, y_pred, average='macro', zero_division=0)
        }
        
        # Cross-validation
        if X_train is not None and y_train is not None:
            cv_scores = cross_val_score(model, X_train, y_train, cv=5, scoring='accuracy')
            metrics['CV Mean'] = cv_scores.mean()
            metrics['CV Std'] = cv_scores.std()
        
        # Confusion matrix
        cm = confusion_matrix(y_test, y_pred)
        
        self.results[model_name] = {
            'metrics': metrics,
            'confusion_matrix': cm,
            'y_pred': y_pred
        }
        
        return metrics, cm
    
    def evaluate_all(self, models, X_test, y_test, X_train=None, y_train=None):
        """Evaluate all models."""
        for name, model in models.items():
            print(f"📊 Evaluating {name}...")
            self.evaluate(model, name, X_test, y_test, X_train, y_train)
        
        return self.get_comparison_df()
    
    def get_comparison_df(self):
        """Get comparison DataFrame."""
        data = []
        for name, result in self.results.items():
            row = {'Model': name}
            row.update(result['metrics'])
            data.append(row)
        
        df = pd.DataFrame(data)
        df = df.sort_values('Accuracy', ascending=False).reset_index(drop=True)
        return df
    
    def plot_confusion_matrices(self, save_path=None):
        """Plot confusion matrices for all models."""
        n_models = len(self.results)
        n_cols = min(3, n_models)
        n_rows = (n_models + n_cols - 1) // n_cols
        
        fig, axes = plt.subplots(n_rows, n_cols, figsize=(5*n_cols, 5*n_rows))
        if n_models == 1:
            axes = np.array([axes])
        axes = axes.flatten()
        
        for idx, (name, result) in enumerate(self.results.items()):
            cm = result['confusion_matrix']
            sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                       xticklabels=self.class_names[:cm.shape[1]],
                       yticklabels=self.class_names[:cm.shape[0]],
                       ax=axes[idx])
            axes[idx].set_title(f'{name}')
            axes[idx].set_ylabel('Actual')
            axes[idx].set_xlabel('Predicted')
        
        for idx in range(n_models, len(axes)):
            axes[idx].set_visible(False)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        
        return fig
    
    def plot_comparison_bar(self, save_path=None):
        """Plot bar chart comparing models."""
        df = self.get_comparison_df()
        
        fig, ax = plt.subplots(figsize=(12, 6))
        
        x = np.arange(len(df))
        width = 0.2
        
        metrics = ['Accuracy', 'Precision', 'Recall', 'F1-Score']
        colors = ['#2ecc71', '#3498db', '#e74c3c', '#f39c12']
        
        for i, (metric, color) in enumerate(zip(metrics, colors)):
            ax.bar(x + i*width, df[metric], width, label=metric, color=color)
        
        ax.set_xlabel('Models')
        ax.set_ylabel('Score')
        ax.set_title('Model Performance Comparison')
        ax.set_xticks(x + width * 1.5)
        ax.set_xticklabels(df['Model'], rotation=45, ha='right')
        ax.legend()
        ax.set_ylim([0, 1.1])
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        
        return fig