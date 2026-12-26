"""
Core machine learning module for CareerCompass-Pro.

This module encapsulates all scikit-learn functionality:
- Data loading and validation
- Model training with proper Pipeline (StandardScaler + KNN)
- GridSearchCV for hyperparameter selection
- Model persistence with joblib
- Prediction and probability outputs
- Model evaluation utilities

The module is designed so the Streamlit app (app.py) can use it
without needing to know the details of the ML implementation.
"""

import csv
import json
import os
from pathlib import Path
from collections import defaultdict

import numpy as np
import pandas as pd
import joblib
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsClassifier
from sklearn.model_selection import (
    train_test_split,
    GridSearchCV,
    StratifiedKFold,
    cross_val_score,
    learning_curve,
)
from sklearn.metrics import (
    accuracy_score,
    precision_recall_fscore_support,
    classification_report,
    confusion_matrix,
)
from sklearn.inspection import permutation_importance
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.linear_model import LogisticRegression
import warnings

warnings.filterwarnings('ignore')

# Import careers module for skill definitions
from careers import SKILLS, PROFILES

# Configuration
BASE_DIR = Path(__file__).parent
DATA_PATH = BASE_DIR / 'career_dataset.csv'
MODEL_DIR = BASE_DIR / 'models'
MODEL_PATH = MODEL_DIR / 'careers_model.joblib'
RESULTS_DIR = BASE_DIR / 'training_results'

# K values to test during GridSearchCV
K_VALUES = [3, 5, 7, 9, 11, 15, 21, 25]

# Feature names (22 original skills + 5 derived features)
SKILLS_BASE = ['Python', 'Mathematics', 'Logic', 'Communication', 'Creativity', 'Data analysis', 'Web development', 'Networking', 'SQL', 'Cloud', 'Scientific reasoning', 'Biology', 'Mechanical design', 'Spatial thinking', 'Writing', 'Teaching', 'Organization', 'Empathy', 'Finance', 'Research', 'Visual arts', 'Practical problem solving']

# Derived feature names (added for better KNN performance)
DERIVED_FEATURES = ['skill_gap_programming', 'analytical_ratio', 'creativity_communication', 'has_programming', 'tech_skill_sum']

# Combined feature list
FEATURES = SKILLS_BASE + DERIVED_FEATURES  # 27 features total
LABELS = sorted(PROFILES)

# Confidence threshold for "uncertain" predictions
UNCERTAIN_THRESHOLD = 0.4


class CareerModel:
    """
    Encapsulates the trained career prediction model.

    This class provides a clean interface for loading, training, and using
    the KNN-based career classification model.
    """

    def __init__(self, model=None, metadata=None):
        """
        Initialize with an optional trained model and metadata.

        Parameters
        ----------
        model : sklearn Pipeline or None
            A trained pipeline. If None, load from disk or train.
        metadata : dict or None
            Training metadata (best_k, cv scores, etc.)
        """
        self.model = model
        self.metadata = metadata or {}
        self.classes_ = list(LABELS)

    # ------------------------------------------------------------------
    # Data loading
    # ------------------------------------------------------------------
    @staticmethod
    def load_dataset():
        """
        Load the career dataset as pandas DataFrame.

        Returns
        -------
        tuple
            (X: DataFrame of features, y: Series of labels)

        Raises
        ------
        ValueError
            If the CSV is malformed or missing required columns.
        """
        if not DATA_PATH.exists():
            raise FileNotFoundError(f"Dataset not found: {DATA_PATH}")

        try:
            df = pd.read_csv(DATA_PATH, encoding='utf-8-sig')
        except Exception as e:
            raise ValueError(f"Failed to read dataset: {e}")

        # Validate required columns
        required = FEATURES + ['Career']
        missing = [col for col in required if col not in df.columns]
        if missing:
            raise ValueError(f"Dataset missing required columns: {missing}")

        # Drop rows with any missing values
        before = len(df)
        df = df.dropna()
        if len(df) < before:
            print(f"Warning: Dropped {before - len(df)} rows with missing values.")

        # Validate no empty dataframe
        if len(df) == 0:
            raise ValueError("Dataset is empty after cleaning.")

        # Select only the 22 base skill columns (ignore any extra columns)
        skills_df = df[SKILLS_BASE].apply(pd.to_numeric, errors='coerce')

        # Fill NaN in base skills with median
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

        # Check for any remaining NaN
        if X.isnull().any().any():
            X = X.fillna(X.median())
            print("Warning: Filled NaN in derived features with column medians.")

        return X, y

    @staticmethod
    def check_data_quality(X, y):
        """
        Check dataset for common quality issues.

        Returns
        -------
        dict
            Dictionary with data quality metrics and flags.
        """
        issues = []
        n_missing = int(X.isnull().sum().sum())
        n_rows, n_cols = X.shape
        n_classes = y.nunique()

        # Near-zero variance features
        variances = X.var()
        low_variance = variances[variances < 0.01].index.tolist()

        # Class balance
        class_counts = y.value_counts()
        max_class = class_counts.max()
        min_class = class_counts.min()
        imbalanced = max_class / min_class > 2.0 if min_class > 0 else False

        if n_missing > 0:
            issues.append(f"{n_missing} missing values found.")
        if low_variance:
            issues.append(f"Near-zero variance features: {low_variance}")
        if imbalanced:
            issues.append("Class imbalance detected (>2x between smallest and largest class).")

        return {
            'n_rows': n_rows,
            'n_cols': n_cols,
            'n_classes': n_classes,
            'n_missing': n_missing,
            'low_variance_features': low_variance,
            'class_counts': class_counts.to_dict(),
            'class_balance_ratio': round(max_class / min_class, 2) if min_class > 0 else None,
            'imbalanced': imbalanced,
            'issues': issues,
        }

    # ------------------------------------------------------------------
    # Training
    # ------------------------------------------------------------------
    @classmethod
    def train(cls, X=None, y=None, verbose=True):
        """
        Train the model with GridSearchCV and save it.

        Parameters
        ----------
        X : DataFrame or None
            Feature matrix. If None, load from dataset.
        y : Series or None
            Labels. If None, load from dataset.
        verbose : bool
            Print progress messages.

        Returns
        -------
        CareerModel
            Trained model instance.
        """
        if X is None or y is None:
            X, y = cls.load_dataset()

        # Split into train/test
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42, stratify=y
        )

        # Create pipeline
        pipeline = Pipeline([
            ('scaler', StandardScaler()),
            ('knn', KNeighborsClassifier(weights='distance')),
        ])

        # GridSearchCV
        cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
        grid_search = GridSearchCV(
            pipeline,
            {'knn__n_neighbors': K_VALUES},
            cv=cv,
            scoring='f1_macro',
            n_jobs=-1,
            return_train_score=True,
        )

        if verbose:
            print(f"Training with GridSearchCV over K values: {K_VALUES}")

        grid_search.fit(X_train, y_train)

        best_k = grid_search.best_params_['knn__n_neighbors']
        best_cv_score = grid_search.best_score_

        if verbose:
            print(f"Best K: {best_k}, CV macro-F1: {best_cv_score:.4f}")

        # Train final model on full training data with best K
        final_model = Pipeline([
            ('scaler', StandardScaler()),
            ('knn', KNeighborsClassifier(n_neighbors=best_k, weights='distance')),
        ])
        final_model.fit(X_train, y_train)

        # Evaluate on test set
        y_pred = final_model.predict(X_test)
        test_acc = accuracy_score(y_test, y_pred)
        p, r, f, _ = precision_recall_fscore_support(
            y_test, y_pred, average='macro', zero_division=0
        )

        # Build metadata
        metadata = {
            'best_k': int(best_k),
            'best_cv_score': float(best_cv_score),
            'test_accuracy': float(test_acc),
            'test_f1': float(f),
            'test_precision': float(p),
            'test_recall': float(r),
            'n_train': int(len(X_train)),
            'n_test': int(len(X_test)),
            'n_features': int(X.shape[1]),
            'n_classes': int(y.nunique()),
            'feature_names': list(FEATURES),
            'classes': list(LABELS),
            'cv_results': {
                'k_values': K_VALUES,
                'mean_test_scores': grid_search.cv_results_.get('mean_test_score', []).tolist(),
                'mean_train_scores': grid_search.cv_results_.get('mean_train_score', []).tolist(),
            },
            'trained': True,
        }

        # Save model and metadata
        cls.save(final_model, metadata)

        return cls(model=final_model, metadata=metadata)

    # ------------------------------------------------------------------
    # Persistence
    # ------------------------------------------------------------------
    @classmethod
    def save(cls, model, metadata=None):
        """
        Save trained model to disk.
        """
        MODEL_DIR.mkdir(exist_ok=True)
        joblib.dump(model, MODEL_PATH)
        if metadata:
            with open(RESULTS_DIR / 'metadata.json', 'w') as f:
                json.dump(metadata, f, indent=2)
        return MODEL_PATH

    @classmethod
    def load(cls):
        """
        Load trained model from disk if present.

        Returns
        -------
        CareerModel or None
            Loaded model, or None if not found.
        """
        if MODEL_PATH.exists():
            try:
                model = joblib.load(MODEL_PATH)
                metadata = {}
                meta_path = RESULTS_DIR / 'metadata.json'
                if meta_path.exists():
                    with open(meta_path) as f:
                        metadata = json.load(f)
                return cls(model=model, metadata=metadata)
            except Exception as e:
                print(f"Warning: Failed to load model: {e}")
        return None

    @classmethod
    def get(cls):
        """
        Get the model, loading from disk or training if needed.

        Returns
        -------
        CareerModel
            Ready-to-use model instance.
        """
        model = cls.load()
        if model is None or model.model is None:
            model = cls.train()
        return model

    # ------------------------------------------------------------------
    # Prediction
    # ------------------------------------------------------------------
    def predict_proba(self, x):
        """
        Get probability distribution over all careers for a skill vector.

        Parameters
        ----------
        x : list or array-like
            22 skill ratings (0-10).

        Returns
        -------
        list of tuple
            (career, probability) sorted by probability descending.
        """
        if self.model is None:
            raise ValueError("Model is not trained. Call train() or get() first.")

        # Convert to 2D array for sklearn
        X_input = np.array([x], dtype=float)

        # Get probabilities from model
        proba = self.model.predict_proba(X_input)[0]

        # Map to class names
        result = list(zip(self.model.classes_, proba))

        # Sort by probability descending, then alphabetically for ties
        result.sort(key=lambda t: (-t[1], t[0]))
        return result

    def predict(self, x):
        """
        Get the top career prediction.

        Returns
        -------
        tuple
            (career, probability)
        """
        return self.predict_proba(x)[0]

    def predict_top_n(self, x, n=3):
        """
        Get the top N career predictions.

        Returns
        -------
        list of tuple
            Top N (career, probability) pairs.
        """
        return self.predict_proba(x)[:n]

    def is_uncertain(self, x, threshold=UNCERTAIN_THRESHOLD):
        """
        Check if a prediction is uncertain (low confidence).

        Returns
        -------
        bool
            True if top probability is below threshold.
        """
        top = self.predict(x)
        return top[1] < threshold

    # ------------------------------------------------------------------
    # Evaluation
    # ------------------------------------------------------------------
    def evaluate(self, X=None, y=None):
        """
        Evaluate the model on test data.

        Returns
        -------
        dict
            Evaluation metrics: accuracy, per-class metrics, confusion matrix.
        """
        if X is None or y is None:
            X, y = self.load_dataset()

        # Use held-out test split
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42, stratify=y
        )

        y_pred = self.model.predict(X_test)
        classes = sorted(y.unique())

        # Overall metrics
        accuracy = accuracy_score(y_test, y_pred)
        p_macro, r_macro, f_macro, _ = precision_recall_fscore_support(
            y_test, y_pred, average='macro', zero_division=0
        )
        p_w, r_w, f_w, _ = precision_recall_fscore_support(
            y_test, y_pred, average='weighted', zero_division=0
        )

        # Per-class metrics
        p, r, f, support = precision_recall_fscore_support(
            y_test, y_pred, labels=classes, zero_division=0
        )
        per_class = []
        for i, cls in enumerate(classes):
            per_class.append({
                'Career': cls,
                'Precision': round(float(p[i]), 3),
                'Recall': round(float(r[i]), 3),
                'F1': round(float(f[i]), 3),
                'Support': int(support[i]),
            })

        # Confusion matrix
        cm = confusion_matrix(y_test, y_pred, labels=classes)

        return {
            'accuracy': float(accuracy),
            'macro_precision': float(p_macro),
            'macro_recall': float(r_macro),
            'macro_f1': float(f_macro),
            'weighted_precision': float(p_w),
            'weighted_recall': float(r_w),
            'weighted_f1': float(f_w),
            'per_class': per_class,
            'confusion_matrix': cm,
            'classes': classes,
        }

    def get_confusion_matrix(self, X=None, y=None):
        """
        Get confusion matrix data.
        """
        result = self.evaluate(X, y)
        return result['confusion_matrix'], result['classes']

    def get_classification_report(self, X=None, y=None):
        """
        Get scikit-learn classification report as string.
        """
        if X is None or y is None:
            X, y = self.load_dataset()
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42, stratify=y
        )
        y_pred = self.model.predict(X_test)
        return classification_report(y_test, y_pred, zero_division=0)

    def get_learning_curve_data(self, X=None, y=None, cv=5):
        """
        Compute learning curve data for visualizing under/over-fitting.

        Returns
        -------
        dict
            train_sizes, train_scores_mean/std, val_scores_mean/std
        """
        if X is None or y is None:
            X, y = self.load_dataset()

        train_sizes, train_scores, val_scores = learning_curve(
            self.model, X, y,
            cv=StratifiedKFold(n_splits=cv, shuffle=True, random_state=42),
            train_sizes=np.linspace(0.1, 1.0, 10),
            scoring='f1_macro',
            n_jobs=-1,
        )

        return {
            'train_sizes': train_sizes,
            'train_mean': np.mean(train_scores, axis=1),
            'train_std': np.std(train_scores, axis=1),
            'val_mean': np.mean(val_scores, axis=1),
            'val_std': np.std(val_scores, axis=1),
        }

    def get_feature_importance(self, X=None, y=None, n_repeats=30):
        """
        Compute permutation feature importance.

        Returns
        -------
        pandas.DataFrame
            Features ranked by permutation importance.
        """
        if X is None or y is None:
            X, y = self.load_dataset()

        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42, stratify=y
        )

        result = permutation_importance(
            self.model, X_test, y_test,
            n_repeats=n_repeats,
            random_state=42,
            n_jobs=-1,
        )

        importance_df = pd.DataFrame({
            'feature': FEATURES,
            'importance_mean': result.importances_mean,
            'importance_std': result.importances_std,
        }).sort_values('importance_mean', ascending=False)

        return importance_df

    def get_cv_scores(self, X=None, y=None, cv=5):
        """
        Get cross-validation scores for the current model.
        """
        if X is None or y is None:
            X, y = self.load_dataset()

        scores = cross_val_score(
            self.model, X, y,
            cv=StratifiedKFold(n_splits=cv, shuffle=True, random_state=42),
            scoring='f1_macro',
            n_jobs=-1,
        )
        return scores


def get_comparison_data(X_train, y_train, X_test, y_test, best_k=25):
    """
    Compare multiple models including a baseline DummyClassifier.

    Returns
    -------
    list of dict
        Each row has Model, Accuracy, Precision, Recall, F1, IsBaseline.
    """
    # Configure LogisticRegression for compatibility with sklearn version
    # sklearn >= 0.22 uses 'auto' for multinomial by default with 'lbfgs' solver
    # sklearn 1.10+ removed n_jobs and multi_class from __init__ (uses separate param)
    logistic = LogisticRegression(max_iter=2000, random_state=42, solver='lbfgs')
    models = {
        'Dummy baseline (most frequent)': DummyClassifier(strategy='most_frequent'),
        'KNN (scaled, k={})'.format(best_k): Pipeline([
            ('scaler', StandardScaler()),
            ('knn', KNeighborsClassifier(n_neighbors=best_k, weights='distance')),
        ]),
        'Random forest': RandomForestClassifier(n_estimators=200, random_state=42, n_jobs=-1),
        'Decision tree': DecisionTreeClassifier(random_state=42, max_depth=10),
        'Logistic regression': logistic,
    }

    rows = []
    for name, model in models.items():
        model.fit(X_train, y_train)
        pred = model.predict(X_test)
        acc = accuracy_score(y_test, pred)
        p, r, f, _ = precision_recall_fscore_support(
            y_test, pred, average='macro', zero_division=0
        )
        rows.append({
            'Model': name,
            'Accuracy': round(float(acc), 3),
            'Precision': round(float(p), 3),
            'Recall': round(float(r), 3),
            'F1': round(float(f), 3),
            'IsBaseline': 'baseline' in name.lower(),
        })

    rows.sort(key=lambda x: (x['IsBaseline'], -x['F1']))
    return rows


# Backwards-compatible simple functions used by tests / simple scripts

def load_data_simple():
    """
    Load dataset as (train, test) lists for backwards compatibility.

    Returns
    -------
    tuple
        (train_list, test_list) where each item is (feature_list, label)
    """
    groups = defaultdict(list)
    with open(DATA_PATH, encoding='utf-8-sig', newline='') as f:
        for r in csv.DictReader(f):
            groups[r['Career']].append(([int(r[s]) for s in SKILLS], r['Career']))

    rng = np.random.RandomState(42)
    train, test = [], []
    for rows in groups.values():
        idx = rng.permutation(len(rows))
        n = len(rows) // 5
        test += [rows[i] for i in idx[:n]]
        train += [rows[i] for i in idx[n:]]
    return train, test