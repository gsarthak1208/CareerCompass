#!/usr/bin/env python3
"""
Quick feature engineering test - runs training with derived features.
"""
import sys
sys.path.insert(0, '.')

import pandas as pd
import numpy as np
from pathlib import Path
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsClassifier
from sklearn.model_selection import GridSearchCV, train_test StratifiedKFold
from sklearn.metrics import accuracy_score, precision_recall_fscore_support
import joblib

# Configuration
BASE_DIR = Path('.')
DATA_PATH = BASE_DIR / 'career_dataset.csv'
MODEL_DIR = BASE_DIR / 'models'
MODEL_PATH = MODEL_DIR / 'careers_model.joblib'
RESULTS_DIR = BASE_DIR / 'training_results'

# Updated SKILLS and FEATURES (from ml_model.py changes)
SKILLS_BASE = ['Python', 'Mathematics', 'Logic', 'Communication', 'Creativity', 'Data analysis', 'Web development', 'Networking', 'SQL', 'Cloud', 'Scientific reasoning', 'Biology', 'Mechanical design', 'Spatial thinking', 'Writing', 'Teaching', 'Organization', 'Empathy', 'Finance', 'Research', 'Visual arts', 'Practical problem solving']
DERIVED_FEATURES = ['skill_gap_programming', 'analytical_ratio', 'creativity_communication', 'has_programming', 'tech_skill_sum']
FEATURES = SKILLS_BASE + DERIVED_FEATURES  # 27 features total

print(f"Using {len(FEATURES)} features: {FEATURES}")

# Load dataset
print("Loading data...")
df = pd.read_csv(DATA_PATH)
print(f"Raw dataset: {len(df)} samples, columns: {list(df.columns)}")

# Select only the 22 base skill columns
skills_df = df[SKILLS_BASE].apply(pd.to_numeric, errors='coerce')
skills_df = skills_df.fillna(skills_df.median())

# Compute derived features
derived = pd.DataFrame({
    'skill_gap_programming': 9 - skills_df['Python'],
    'analytical_ratio': skills_df['Mathematics'] / (skills_df['Logic'] + 0.001),
    'creativity_communication': skills_df['Creativity'] * skills_df['Communication'] / 10,
    'has_programming': (skills_df['Python'] >= 7).astype(int),
    'tech_skill_sum': skills_df['Python'] + skills_df['Mathematics'] + skills_df['Logic'],
})

# Combine base skills + derived features
X = pd.concat([skills_df, derived], axis=1)
X = X[FEATURES]  # Ensure column order matches FEATURES list
y = df['Career'].astype(str)

print(f"Features after engineering: {len(FEATURES)}")
print(f"Sample row: {X.iloc[0].to_dict()}")
print(f"Unique careers: {y.nunique()}")

# Split data
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

print(f"Train: {len(X_train)}, Test: {len(X_test)}")

# Train pipeline
pipeline = Pipeline([
    ('scaler', StandardScaler()),
    ('knn', KNeighborsClassifier(weights='distance'))
])

K_VALUES = [3, 5, 7, 9, 11, 15, 21, 25]
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

print(f"\nGridSearch over K values: {K_VALUES}")
grid_search = GridSearchCV(
    pipeline,
    {'knn__n_neighbors': K_VALUES},
    cv=cv,
    scoring='f1_macro',
    n_jobs=-1,
    verbose=1,
    return_train_score=True
)

grid_search.fit(X_train, y_train)

best_k = grid_search.best_params_['knn__n_neighbors']
best_cv_score = grid_search.best_score_

print(f"\nBest K: {best_k}")
print(f"Best CV macro-F1: {best_cv_score:.4f}")

# Evaluate on test set
y_pred = grid_search.predict(X_test)
test_accuracy = accuracy_score(y_test, y_pred)
test_precision, test_recall, test_f1, _ = precision_recall_fscore_support(
    y_test, y_pred, average='macro', zero_division=0
)

print(f"\nTest Accuracy: {test_accuracy:.4f}")
print(f"Test Macro Precision: {test_precision:.4f}")
print(f"Test Macro Recall: {test_recall:.4f}")
print(f"Test Macro F1: {test_f1:.4f}")

# Save model
MODEL_DIR.mkdir(exist_ok=True)
joblib.dump(grid_search.best_estimator_, MODEL_PATH)
print(f"\nModel saved to {MODEL_PATH}")

# Save metadata
metadata = {
    'best_k': int(best_k),
    'best_cv_score': float(best_cv_score),
    'test_accuracy': float(test_accuracy),
    'test_f1': float(test_f1),
    'n_train': len(X_train),
    'n_test': len(X_test),
    'n_features': len(FEATURES),
    'feature_names': list(FEATURES),
    'classes': list(y.unique()),
    'derived_features': DERIVED_FEATURES,
}
RESULTS_DIR = BASE_DIR / 'training_results'
RESULTS_DIR.mkdir(exist_ok=True)
import json
with open(RESULTS_DIR / 'metadata.json', 'w') as f:
    json.dump(metadata, f, indent=2)
print(f"Metadata saved to {RESULTS_DIR / 'metadata.json'}")

print("\n" + "="*60)
print("TRAINING COMPLETE")
print("="*60)