#!/usr/bin/env python3
"""
Model training script for CareerCompass-Pro.

This script trains a K-Nearest Neighbors classifier with proper
scikit-learn Pipeline (StandardScaler + KNN) and saves the model.

Usage:
    python train.py

The trained model is saved to models/careers_model.joblib
"""

import os
import csv
import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsClassifier
from sklearn.model_selection import GridSearchCV, train_test_split, cross_val_score, StratifiedKFold
from sklearn.metrics import (
    confusion_matrix, ConfusionMatrixDisplay,
    classification_report, precision_recall_fscore_support,
    accuracy_score
)
from sklearn.inspection import permutation_importance
import joblib
import matplotlib.pyplot as plt
import warnings

warnings.filterwarnings('ignore')

# Configuration
BASE_DIR = Path(__file__).parent
DATA_PATH = BASE_DIR / 'career_dataset.csv'
MODEL_PATH = BASE_DIR / 'models' / 'careers_model.joblib'
RESULTS_DIR = BASE_DIR / 'training_results'

# Ensure directories exist
RESULTS_DIR.mkdir(exist_ok=True)
MODEL_PATH.parent.mkdir(exist_ok=True)

# Load data
print("Loading data...")
df = pd.read_csv(DATA_PATH)

# Separate features and target
X = df.drop('Career', axis=1)
y = df['Career']
feature_names = X.columns.tolist()
classes = sorted(y.unique())

print(f"Dataset: {len(df)} samples, {len(feature_names)} features, {len(classes)} classes")
print(f"Class distribution:\n{y.value_counts().sort_index()}")

# Check for data quality issues
print("\n--- Data Quality Check ---")
print(f"Missing values:\n{X.isnull().sum().sum()}")
print(f"Near-zero variance features: {sum(X.std() < 0.01)}")

# Split data (80% train, 20% test)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# Define parameter grid for GridSearchCV
# Testing various K values including odd and even numbers
K_VALUES = [3, 5, 7, 9, 11, 15, 21, 25]

print(f"\n--- Grid Search for optimal K ---")
print(f"Testing K values: {K_VALUES}")

# Create pipeline with StandardScaler and KNN
pipeline = Pipeline([
    ('scaler', StandardScaler()),
    ('knn', KNeighborsClassifier(weights='distance'))
])

# GridSearchCV with StratifiedKFold
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
param_grid = {'knn__n_neighbors': K_VALUES}

grid_search = GridSearchCV(
    pipeline,
    param_grid,
    cv=cv,
    scoring='f1_macro',
    n_jobs=-1,
    verbose=1,
    return_train_score=True
)

# Fit the grid search
print("\nFitting GridSearchCV...")
grid_search.fit(X_train, y_train)

# Best model and parameters
best_k = grid_search.best_params_['knn__n_neighbors']
best_cv_score = grid_search.best_score_

print(f"\nBest K: {best_k}")
print(f"Best CV macro-F1 score: {best_cv_score:.4f}")

# Save CV scores
cv_scores = pd.DataFrame(grid_search.cv_results_)
cv_scores.to_csv(RESULTS_DIR / 'cv_scores.csv', index=False)
print(f"Saved CV scores to {RESULTS_DIR / 'cv_scores.csv'}")

# Train final model with best K on full training data
final_model = Pipeline([
    ('scaler', StandardScaler()),
    ('knn', KNeighborsClassifier(n_neighbors=best_k, weights='distance'))
])
final_model.fit(X_train, y_train)

# Save the model
joblib.dump(final_model, MODEL_PATH)
print(f"Saved model to {MODEL_PATH}")

# --- Evaluation on test set ---
print("\n--- Test Set Evaluation ---")
y_pred = final_model.predict(X_test)
test_accuracy = accuracy_score(y_test, y_pred)
test_precision, test_recall, test_f1, _ = precision_recall_fscore_support(
    y_test, y_pred, average='macro', zero_division=0
)

print(f"Test Accuracy: {test_accuracy:.4f}")
print(f"Test Macro Precision: {test_precision:.4f}")
print(f"Test Macro Recall: {test_recall:.4f}")
print(f"Test Macro F1: {test_f1:.4f}")

# Confusion Matrix
cm = confusion_matrix(y_test, y_pred, labels=classes)

# Save confusion matrix as text
np.savetxt(RESULTS_DIR / 'confusion_matrix.txt', cm, fmt='%d')
with open(RESULTS_DIR / 'confusion_matrix_labels.txt', 'w') as f:
    f.write('\n'.join(classes))

# Create and save confusion matrix plot
fig, ax = plt.subplots(figsize=(12, 10))
disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=classes)
disp.plot(ax=ax, cmap='Blues', values_format='d')
plt.title('Confusion Matrix - Career Prediction (Test Set)')
plt.tight_layout()
plt.savefig(RESULTS_DIR / 'confusion_matrix.png', dpi=150, bbox_inches='tight')
plt.close()
print(f"Saved confusion matrix plot to {RESULTS_DIR / 'confusion_matrix.png'}")

# Classification report
report = classification_report(y_test, y_pred, target_names=classes, zero_division=0)
with open(RESULTS_DIR / 'classification_report.txt', 'w') as f:
    f.write(report)
print(f"Saved classification report to {RESULTS_DIR / 'classification_report.txt'}")

# --- Learning Curve ---
from sklearn.model_selection import learning_curve

print("\n--- Computing Learning Curve ---")
train_sizes, train_scores, val_scores = learning_curve(
    final_model, X, y, cv=StratifiedKFold(n_splits=5, shuffle=True, random_state=42),
    train_sizes=np.linspace(0.1, 1.0, 10), scoring='f1_macro'
)

# Create learning curve plot
train_mean = np.mean(train_scores, axis=1)
train_std = np.std(train_scores, axis=1)
val_mean = np.mean(val_scores, axis=1)
val_std = np.std(val_scores, axis=1)

fig, ax = plt.subplots(figsize=(10, 6))
ax.fill_between(train_sizes, train_mean - train_std, train_mean + train_std, alpha=0.1, color='blue')
ax.fill_between(train_sizes, val_mean - val_std, val_mean + val_std, alpha=0.1, color='red')
ax.plot(train_sizes, train_mean, 'o-', color='blue', label='Training F1')
ax.plot(train_sizes, val_mean, 's-', color='red', label='Validation F1')
ax.set_xlabel('Training Set Size')
ax.set_ylabel('Macro F1 Score')
ax.set_title('Learning Curve - KNN Career Classifier')
ax.legend()
ax.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig(RESULTS_DIR / 'learning_curve.png', dpi=150, bbox_inches='tight')
plt.close()
print(f"Saved learning curve to {RESULTS_DIR / 'learning_curve.png'}")

# --- Permutation Feature Importance ---
print("\n--- Computing Feature Importance ---")
result = permutation_importance(
    final_model, X_test, y_test,
    n_repeats=30,
    random_state=42,
    n_jobs=-1
)

importance_df = pd.DataFrame({
    'feature': feature_names,
    'importance_mean': result.importances_mean,
    'importance_std': result.importances_std
}).sort_values('importance_mean', ascending=True)

# Save feature importance
importance_df.to_csv(RESULTS_DIR / 'feature_importance.csv', index=False)
print(f"Saved feature importance to {RESULTS_DIR / 'feature_importance.csv'}")

# Create feature importance plot
fig, ax = plt.subplots(figsize=(10, 12))
colors = ['#2563eb' if x > 0 else '#ef4444' for x in importance_df['importance_mean']]
bars = ax.barh(importance_df['feature'], importance_df['importance_mean'],
               xerr=importance_df['importance_std'], color=colors, alpha=0.7)
ax.set_xlabel('Permutation Importance (Mean Decrease in Accuracy)')
ax.set_title('Feature Importance - KNN Career Classifier\n(higher = more important for prediction)')
ax.axvline(x=0, color='black', linestyle='-', linewidth=0.5)
ax.grid(True, axis='x', alpha=0.3)
plt.tight_layout()
plt.savefig(RESULTS_DIR / 'feature_importance.png', dpi=150, bbox_inches='tight')
plt.close()
print(f"Saved feature importance plot to {RESULTS_DIR / 'feature_importance.png'}")

# --- Save training metadata ---
metadata = {
    'best_k': int(best_k),
    'best_cv_score': float(best_cv_score),
    'test_accuracy': float(test_accuracy),
    'test_f1': float(test_f1),
    'n_train': len(X_train),
    'n_test': len(X_test),
    'n_features': len(feature_names),
    'n_classes': len(classes),
    'feature_names': feature_names,
    'classes': classes
}

with open(RESULTS_DIR / 'metadata.json', 'w') as f:
    import json
    json.dump(metadata, f, indent=2)
print(f"Saved metadata to {RESULTS_DIR / 'metadata.json'}")

print("\n" + "="*60)
print("TRAINING COMPLETE")
print("="*60)
print(f"Model saved to: {MODEL_PATH}")
print(f"Results saved to: {RESULTS_DIR}")
print(f"Best K: {best_k} (CV macro-F1: {best_cv_score:.4f})")
print(f"Test accuracy: {test_accuracy:.4f}")