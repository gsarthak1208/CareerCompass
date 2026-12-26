# CareerCompass-Pro

A career guidance web app with genuine machine learning built on scikit-learn.
Built as a first-year ML project. **No AI API keys or external AI services** —
everything runs locally with scikit-learn, pandas, numpy, and matplotlib.

---

## Quick Start

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Train the ML model (optional — the app will auto-train on first run)
python train.py

# 3. Run the Streamlit app
streamlit run app.py
```

## Running the tests

```bash
pytest tests/ -v
```

---

## The Machine Learning Approach (step by step)

This section explains the ML pipeline in plain language, so you can understand
what the code actually does and defend it in a project review.

### 1. The Data

- **File:** `career_dataset.csv`
- **Samples:** thousands of synthetic student profiles
- **Features (22):** self-rated skills from 0–10, e.g. `Python`, `Mathematics`,
  `Logic`, `Communication`, `Data analysis`, `Web development`, ...
- **Target:** one of 24 career labels, e.g. `Software Developer`,
  `Data Scientist`, `AI/ML Engineer`, ...

The data is **synthetic** — it was generated to model the kind of skill
signatures that different careers tend to attract. This is a limitation, not a
secret: the model's accuracy is measured on synthetic examples, so it does
**not** measure how well it predicts your real career success.

### 2. The Features

Each student is a vector of 22 numbers (0–10). These are the raw inputs.
The model does **not** use any external data, web scraping, or an LLM — it only
uses these 22 skill ratings.

### 3. The Model: Scaled K-Nearest Neighbors (KNN)

We use a scikit-learn **Pipeline**:

```
StandardScaler → KNeighborsClassifier
```

1. **StandardScaler** — rescales every skill to mean 0 and standard deviation 1.
   This is important for distance-based models like KNN. Without scaling, a
   skill that happens to have a larger range (e.g. 0–10) would dominate the
   distance calculation and unfairly bias the prediction.
2. **KNeighborsClassifier** — predicts the career of a new student by looking
   at the K most similar students in the training set and "voting" based on
   their career labels. We use **distance-weighted voting**: closer neighbors
   get more influence.

### 4. Choosing K with GridSearchCV

K (the number of neighbors) is a hyperparameter. We don't guess it — we search
for it:

- **`train.py`** runs `GridSearchCV` over `K ∈ [3, 5, 7, 9, 11, 15, 21, 25]`.
- The scoring metric is **macro F1**, which is fair when there are many
  classes and treats each class equally (not biased by class size).
- We use **5-fold StratifiedKFold**: the data is split into 5 groups, each
  group keeps the same proportion of careers, and each group is used as a
  validation set once.
- The best K and its cross-validation score are saved to
  `training_results/metadata.json`.

The pipeline that wins is retrained on the full training set and saved with
**joblib** to `models/careers_model.joblib`.

### 5. Model Persistence

- **`models/careers_model.joblib`** — the trained scikit-learn Pipeline.
- The app loads this file at startup. If it doesn't exist (first run), the app
  automatically trains a fresh model and saves it.

### 6. Training and Evaluation (`train.py`)

Running `python train.py`:

1. Loads and validates the CSV.
2. Splits 80% train / 20% test (stratified by career).
3. Runs GridSearchCV to pick K.
4. Trains the best pipeline on the full training set.
5. Saves the model to `models/careers_model.joblib`.
6. Evaluates on the held-out 20% test set and saves:
   - Confusion matrix (image + text) → `training_results/`
   - Classification report (precision / recall / F1 per career)
   - Learning curve → `training_results/learning_curve.png`
   - Permutation feature importance → `training_results/feature_importance.png`
   - CV scores → `training_results/cv_scores.csv`

### 7. Model Comparison

The app's **ML Laboratory** page compares several classifiers on the same
held-out split:

| Model | What it does | Why it matters |
|-------|--------------|----------------|
| Dummy (most frequent) | Always predicts the most common career | **Baseline.** This is the score you get with zero learning. |
| KNN (scaled) | Our main model, properly scaled | Should beat the baseline meaningfully. |
| Random forest | Ensemble of decision trees | A stronger, non-linear alternative. |
| Decision tree | Single interpretable tree | Shows how a tree-based model compares. |
| Logistic regression | Linear probability model | A simple linear baseline. |

If KNN beats the dummy baseline but underperforms the random forest, that's a
useful observation — it means the data has some non-linear structure.

### 8. Permutation Feature Importance

We use `sklearn.inspection.permutation_importance` to rank the 22 skills by
how much they affect prediction. For each skill, we randomly shuffle its values
in the test set and measure how much the model's score drops. A big drop means
the model relies heavily on that skill.

**Caveat to know:** permutation importance measures *model reliance*, not
*causal importance*. A skill can rank high simply because it is correlated with
other skills in the synthetic data. We display this caveat in the UI.

### 9. Learning Curve

The learning curve plots training score vs. validation score as the amount of
training data grows. It helps you spot:

- **Overfitting** — training score stays high while validation score stays low.
  (The gap between the two lines is large.)
- **Underfitting** — both scores are low and flat.
- **Good fit** — both scores are high and close together.

### 10. Confidence and Uncertainty

For each prediction we get a full probability distribution over all 24 careers.
If the top probability is below **0.4**, the app shows a warning that the
suggestion is uncertain and shows the top 3 options side-by-side, instead of
presenting one confident answer.

### 11. Data Quality and Exploration

The **Data Explorer** page shows:

- Dataset size and class balance per career (bar chart).
- Summary statistics per skill (pandas `describe()`).
- Flags for missing values and near-zero-variance features.

### 12. What the Model Cannot Do

We are honest about this. The app includes a panel that explicitly says:

- The data is **synthetic**, not real student records.
- Accuracy is measured on synthetic data, so it does not predict real outcomes.
- The model does **not** measure aptitude, intelligence, or career fit.
- Results must **not** be used as professional career advice.
- There are no API calls, no LLM, and no personal data leaves your machine.

---

## Project Structure

```
CareerCompass-Pro/
├── app.py                  # Streamlit UI (all pages)
├── careers.py              # Skill definitions, career profiles, fields
├── career_details.py       # Editorial career descriptions
├── career_dataset.csv      # Synthetic training data
├── ml_model.py             # Core ML module (Pipeline, GridSearchCV, evaluation)
├── train.py                # Training + evaluation script
├── upgrade.py              # Model comparison, examples, resources
├── skill_guidance.py       # Skill guidance and priority labels
├── flexible_roadmap.py     # Learning roadmap builder + PDF
├── report_pdf.py           # PDF report generation
├── requirements.txt        # Python dependencies
├── models/                 # Trained model (careers_model.joblib)
├── training_results/       # Evaluation artifacts (CM, learning curve, etc.)
└── tests/                  # pytest tests
    └── test_ml_model.py
```

## Dependencies

- `streamlit` — web UI
- `scikit-learn` — the ML model (Pipeline, KNN, GridSearchCV, etc.)
- `pandas`, `numpy` — data handling
- `matplotlib` — evaluation plots
- `joblib` — model persistence
- `reportlab` — PDF reports
- `altair` — interactive charts in the UI
- `pytest` — tests

## Limitations (read this)

1. The dataset is synthetic and generated to look like real skill profiles.
2. All evaluation metrics (accuracy, F1, confusion matrix) are computed on
   synthetic held-out data.
3. This is an **academic prototype**, not a validated career aptitude test.
4. The app makes no claims about your actual career prospects.
5. Results should be treated as exploratory guidance, not professional advice.

---

## License

Academic / educational use. No warranty. No AI API keys were used anywhere in
this project — everything runs locally.
