"""
ML Model comparison and utilities for CareerCompass-Pro.

This module provides model comparison functionality using scikit-learn,
including a baseline DummyClassifier and properly scaled KNN.
"""

from careers import SKILLS, PROFILES, FIELDS
from career_details import DETAILS
from sklearn.dummy import DummyClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, precision_recall_fscore_support
import pandas as pd
import numpy as np

# Configure LogisticRegression for compatibility with different sklearn versions
# sklearn >= 1.10 removed multi_class and n_jobs from __init__; use solver='lbfgs' instead
_LOGISTIC_REGRESSION = None
try:
    _LOGISTIC_REGRESSION = LogisticRegression(max_iter=2000, multi_class='multinomial', solver='lbfgs', random_state=42)
except TypeError:
    _LOGISTIC_REGRESSION = LogisticRegression(max_iter=2000, random_state=42)

EXAMPLES = [
    'write a function', 'solve an equation', 'solve a reasoning puzzle',
    'explain an idea clearly', 'generate alternative ideas', 'interpret a dataset',
    'build a web page', 'explain a network diagram', 'query a database',
    'explain cloud storage', 'evaluate a hypothesis', 'explain cell functions',
    'sketch a mechanism', 'interpret a floor plan', 'write a structured article',
    'explain a lesson', 'organize a schedule', 'understand another perspective',
    'interpret a budget', 'compare reliable sources', 'create a visual composition',
    'solve a practical problem'
]

RESOURCES = {
    'Technology': ('freeCodeCamp', 'https://www.freecodecamp.org/learn/'),
    'Engineering': ('MIT OpenCourseWare', 'https://ocw.mit.edu/'),
    'Science': ('OpenStax', 'https://openstax.org/subjects/science'),
    'Health': ('OpenStax', 'https://openstax.org/subjects/science'),
    'Business': ('Khan Academy', 'https://www.khanacademy.org/'),
    'Creative': ('OpenLearn', 'https://www.open.edu/openlearn/'),
    'Education': ('OpenLearn', 'https://www.open.edu/openlearn/'),
    'Media': ('OpenLearn', 'https://www.open.edu/openlearn/'),
    'Public service': ('OpenLearn', 'https://www.open.edu/openlearn/')
}

QUESTIONS = [
    ('Python', 'Which structure stores key-value pairs?', ['List', 'Dictionary', 'Tuple'], 1),
    ('Mathematics', 'What is the mean of 2, 4 and 6?', ['3', '4', '6'], 1),
    ('Research', 'Which is best evidence for a claim?', ['An anonymous rumor', 'A relevant documented study', 'A guess'], 1),
    ('Communication', 'What helps clarify a misunderstanding?', ['Ask a clarifying question', 'Ignore it', 'Repeat louder'], 0),
    ('SQL', 'Which command retrieves rows?', ['DELETE', 'SELECT', 'DROP'], 1),
    ('Scientific reasoning', 'What should a fair comparison control?', ['Relevant variables', 'The conclusion', 'The desired result'], 0)
]

def blended(votes, interests):
    """Combine model votes with user interests (heuristic method)."""
    scores = dict(votes)
    return sorted(
        [
            (c, 0.8 * scores.get(c, 0) + 0.2 * float(FIELDS[c] in interests) if interests else scores.get(c, 0))
            for c in PROFILES
        ],
        key=lambda t: (-t[1], t[0])
    )


def compare_models(X_train, y_train, X_test, y_test, best_k=25):
    """
    Compare multiple classification models including a baseline DummyClassifier.

    This function trains several models and returns their evaluation metrics
    for comparison. The DummyClassifier (most_frequent) provides a baseline
    to understand how much better our models perform than random guessing.

    Parameters
    ----------
    X_train : array-like
        Training features
    y_train : array-like
        Training labels
    X_test : array-like
        Test features
    y_test : array-like
        Test labels
    best_k : int
        Number of neighbors for KNN (default 25)

    Returns
    -------
    list of dict
        Each dict contains Model name, Accuracy, Precision, Recall, F1

    Notes
    -----
    - DummyClassifier with 'most_frequent' always predicts the most common class.
      This shows the minimum performance a model needs to beat.
    - All KNN models use StandardScaler for proper distance calculation.
    """
    models = {
        # Baseline: always predict the most frequent class
        'Dummy (most_frequent)': DummyClassifier(strategy='most_frequent'),
        # KNN with proper scaling (same architecture as our trained model)
        'KNN (scaled, k={})'.format(best_k): Pipeline([
            ('scaler', StandardScaler()),
            ('knn', KNeighborsClassifier(n_neighbors=best_k, weights='distance'))
        ]),
        # Random forest with more trees for robustness
        'Random forest': RandomForestClassifier(n_estimators=200, random_state=42, n_jobs=-1),
        # Decision tree for interpretability
        'Decision tree': DecisionTreeClassifier(random_state=42, max_depth=10),
        # Logistic regression for linear baselines
        'Logistic regression': _LOGISTIC_REGRESSION,
    }

    rows = []
    for name, model in models.items():
        # Handle pipeline fitting differently
        if isinstance(model, Pipeline):
            model.fit(X_train, y_train)
            pred = model.predict(X_test)
        else:
            model.fit(X_train, y_train)
            pred = model.predict(X_test)

        acc = accuracy_score(y_test, pred)
        p, r, f, _ = precision_recall_fscore_support(y_test, pred, average='macro', zero_division=0)

        rows.append({
            'Model': name,
            'Accuracy': round(acc, 3),
            'Precision': round(p, 3),
            'Recall': round(r, 3),
            'F1': round(f, 3),
            'IsBaseline': 'Baseline' in name
        })

    # Sort by F1 score descending, put baseline at bottom
    rows.sort(key=lambda x: (x['IsBaseline'], -x['F1']))
    return rows


def get_model_comparison_data(X_train, y_train, X_test, y_test, best_k=25):
    """
    Get comparison data for visualization.

    Returns metrics for creating bar charts and comparison tables.
    """
    results = compare_models(X_train, y_train, X_test, y_test, best_k)

    # Extract for plotting
    model_names = [r['Model'] for r in results]
    f1_scores = [r['F1'] for r in results]

    return {
        'models': model_names,
        'f1_scores': f1_scores,
        'accuracy': [r['Accuracy'] for r in results],
        'precision': [r['Precision'] for r in results],
        'recall': [r['Recall'] for r in results],
        'raw_results': results
    }


def permutation_importance_features(model, X_train, y_train, X_test, y_test, feature_names, n_repeats=30):
    """
    Calculate permutation feature importance for a trained model.

    Permutation importance measures how much the model's score decreases
    when a feature's values are randomly shuffled. A large decrease means
    the model relies heavily on that feature.

    Parameters
    ----------
    model : trained sklearn model or pipeline
        The trained model to evaluate
    X_train, y_train : training data
        Original training data
    X_test, y_test : test data
        Test data for importance calculation
    feature_names : list
        Names of features
    n_repeats : int
        Number of times to shuffle each feature

    Returns
    -------
    pandas.DataFrame
        Features ranked by importance
    """
    from sklearn.inspection import permutation_importance

    result = permutation_importance(
        model, X_test, y_test,
        n_repeats=n_repeats,
        random_state=42,
        n_jobs=-1
    )

    importance_df = pd.DataFrame({
        'feature': feature_names,
        'importance_mean': result.importances_mean,
        'importance_std': result.importances_std
    }).sort_values('importance_mean', ascending=True)

    return importance_df