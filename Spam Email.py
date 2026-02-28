# EMAIL SPAM DETECTION 

import os
import re
import sys
import subprocess
import warnings
import numpy as np
import pandas as pd
import nltk

warnings.filterwarnings('ignore')

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer
from sklearn.naive_bayes import MultinomialNB
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    classification_report, confusion_matrix, accuracy_score,
    roc_curve, roc_auc_score
)

nltk.download('stopwords', quiet=True)
nltk.download('wordnet', quiet=True)
from nltk.corpus import stopwords
from nltk.stem import PorterStemmer

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))


# 1. DATASET


def load_dataset():
    """Load SMS spam dataset from URL or use sample data if unavailable."""
    print("Loading dataset...")
    url = "https://raw.githubusercontent.com/odolezal/sms-spam-collection-dataset/master/spam.csv"
    try:
        df = pd.read_csv(url, encoding='latin-1')
        df = df[['v1', 'v2']]
        df.columns = ['label', 'text']
    except Exception:
        print("Using sample dataset...")
        samples = [
            "Hey are we meeting today",
            "Free entry win prize now",
            "Can you send the report",
            "Congratulations you have won 1000 dollars",
            "See you at 5pm",
            "Special offer click here"
        ]
        n = 5000
        df = pd.DataFrame({
            'label': ['ham', 'spam'] * (n // 2),
            'text': (samples * (n // len(samples) + 1))[:n]
        })
    df['label'] = df['label'].map({'ham': 0, 'spam': 1})
    df = df.dropna(subset=['label', 'text'])
    df['text'] = df['text'].astype(str)
    print(f"Loaded: {len(df)} rows")
    print("Class distribution:\n", df['label'].value_counts())
    return df


# ==========================================
# 2. VISUALIZATION
# ==========================================

def plot_distributions(df):
    """Save class distribution and text length distribution plots."""
    # Class distribution
    counts = df['label'].value_counts().sort_index()
    plt.figure(figsize=(6, 4))
    plt.bar(['Ham', 'Spam'], [counts.get(0, 0), counts.get(1, 0)], color=['#2ecc71', '#e74c3c'])
    plt.title('Class Distribution')
    plt.ylabel('Count')
    plt.tight_layout()
    plt.savefig(os.path.join(SCRIPT_DIR, 'class_distribution.png'), dpi=100)
    plt.close()

    # Text length by class
    df = df.copy()
    df['text_length'] = df['text'].str.len()
    plt.figure(figsize=(7, 4))
    for label_val, name in [(0, 'Ham'), (1, 'Spam')]:
        plt.hist(df[df['label'] == label_val]['text_length'], bins=40, alpha=0.6, label=name)
    plt.xlabel('Message length (characters)')
    plt.ylabel('Frequency')
    plt.title('Text Length Distribution by Class')
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(SCRIPT_DIR, 'text_length_distribution.png'), dpi=100)
    plt.close()
    print("Saved class_distribution.png, text_length_distribution.png")


# ==========================================
# 3. PREPROCESSING
# ==========================================

class TextPreprocessor:
    """Clean and stem text for the classifier."""

    def __init__(self):
        self.stop_words = set(stopwords.words('english'))
        self.stemmer = PorterStemmer()

    def preprocess(self, text):
        text = str(text).lower()
        text = re.sub(r'[^a-zA-Z\s]', '', text)
        text = re.sub(r'\s+', ' ', text).strip()
        tokens = [self.stemmer.stem(w) for w in text.split() if w not in self.stop_words]
        return ' '.join(tokens)


def preprocess_batch(X):
    """Apply preprocessing to each item (for sklearn pipeline)."""
    p = TextPreprocessor()
    return np.array([p.preprocess(x) for x in X])


# ==========================================
# 4. MODEL
# ==========================================

def build_pipeline(model_type):
    """Build pipeline: preprocess -> TF-IDF -> classifier (nb, rf, or lr)."""
    steps = [
        ('preprocess', FunctionTransformer(preprocess_batch)),
        ('tfidf', TfidfVectorizer(max_features=5000, ngram_range=(1, 2))),
    ]
    if model_type == 'nb':
        steps.append(('clf', MultinomialNB()))
    elif model_type == 'rf':
        steps.append(('clf', RandomForestClassifier(n_estimators=100, random_state=42)))
    elif model_type == 'lr':
        steps.append(('clf', LogisticRegression(random_state=42, max_iter=1000)))
    else:
        raise ValueError("model_type must be 'nb', 'rf', or 'lr'")
    return Pipeline(steps)


def get_param_grid(model_type):
    """Hyperparameter grid for grid search per model type."""
    common = {'tfidf__max_features': [3000, 5000], 'tfidf__ngram_range': [(1, 1), (1, 2)]}
    if model_type == 'nb':
        return {**common, 'clf__alpha': [0.1, 0.5, 1.0]}
    if model_type == 'rf':
        return {**common, 'clf__n_estimators': [50, 100], 'clf__max_depth': [10, 20, None]}
    if model_type == 'lr':
        return {**common, 'clf__C': [0.1, 1, 10], 'clf__penalty': ['l2'], 'clf__solver': ['lbfgs']}
    return common


def train_and_evaluate(df, model_type):
    """Train one model with grid search, evaluate, save confusion matrix + ROC."""
    X_train, X_test, y_train, y_test = train_test_split(
        df['text'], df['label'],
        test_size=0.2, random_state=42, stratify=df['label']
    )
    print(f"  Train: {len(X_train)}, Test: {len(X_test)}")

    pipeline = build_pipeline(model_type)
    grid_search = GridSearchCV(
        pipeline, get_param_grid(model_type),
        cv=5, scoring='accuracy', n_jobs=1, verbose=1
    )
    grid_search.fit(X_train, y_train)
    model = grid_search.best_estimator_
    print("  Best params:", grid_search.best_params_)

    y_pred = model.predict(X_test)
    y_proba = model.predict_proba(X_test)[:, 1]
    accuracy = accuracy_score(y_test, y_pred)
    print(f"  Test accuracy: {accuracy:.4f}\n", classification_report(y_test, y_pred, target_names=['Ham', 'Spam']))

    # Confusion matrix
    cm = confusion_matrix(y_test, y_pred)
    plt.figure(figsize=(6, 5))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=['Ham', 'Spam'], yticklabels=['Ham', 'Spam'])
    plt.title(f'Confusion Matrix - {model_type.upper()}')
    plt.ylabel('Actual'); plt.xlabel('Predicted')
    plt.tight_layout()
    plt.savefig(os.path.join(SCRIPT_DIR, f'confusion_matrix_{model_type}.png'), dpi=100)
    plt.close()

    # ROC curve
    fpr, tpr, _ = roc_curve(y_test, y_proba)
    auc = roc_auc_score(y_test, y_proba)
    plt.figure(figsize=(6, 5))
    plt.plot(fpr, tpr, lw=2, label=f'AUC = {auc:.3f}')
    plt.plot([0, 1], [0, 1], 'k--')
    plt.xlim([0, 1]); plt.ylim([0, 1.05])
    plt.xlabel('False Positive Rate'); plt.ylabel('True Positive Rate')
    plt.title(f'ROC Curve - {model_type.upper()}'); plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(SCRIPT_DIR, f'roc_curve_{model_type}.png'), dpi=100)
    plt.close()
    print(f"  Saved confusion_matrix_{model_type}.png, roc_curve_{model_type}.png (AUC={auc:.3f})")
    return model, accuracy


def predict_spam(model, messages):
    """Return list of {message, prediction, confidence} for each message."""
    predictions = model.predict(messages)
    probas = model.predict_proba(messages)
    results = []
    for msg, pred, prob in zip(messages, predictions, probas):
        label = "SPAM" if pred == 1 else "HAM"
        confidence = prob.max() * 100
        results.append({'message': msg, 'prediction': label, 'confidence': f"{confidence:.2f}%"})
    return results


def open_plots():
    """Open all plots in default image viewer."""
    names = ['class_distribution.png', 'text_length_distribution.png']
    for m in ['nb', 'rf', 'lr']:
        names.extend([f'confusion_matrix_{m}.png', f'roc_curve_{m}.png'])
    for name in names:
        path = os.path.join(SCRIPT_DIR, name)
        if os.path.isfile(path):
            try:
                if sys.platform == 'win32':
                    os.startfile(path)
                elif sys.platform == 'darwin':
                    subprocess.run(['open', path], check=False)
                else:
                    subprocess.run(['xdg-open', path], check=False)
            except Exception:
                pass
    print("All plots opened.")


# ==========================================
# 5. MAIN
# ==========================================

if __name__ == "__main__":
    df = load_dataset()
    plot_distributions(df)

    models = {}
    accuracies = {}
    for model_type in ['nb', 'rf', 'lr']:
        print("\n" + "=" * 50)
        print(f"TRAINING {model_type.upper()}")
        print("=" * 50)
        model, acc = train_and_evaluate(df, model_type)
        models[model_type] = model
        accuracies[model_type] = acc

    best_type = max(accuracies, key=accuracies.get)
    best_model = models[best_type]
    print("\n" + "=" * 50)
    print(f"BEST MODEL: {best_type.upper()} (accuracy: {accuracies[best_type]:.4f})")
    print("=" * 50)

    import joblib
    joblib.dump(best_model, os.path.join(SCRIPT_DIR, 'spam_detector_model.pkl'))
    print("Best model saved as spam_detector_model.pkl")

    test_messages = [
        "Hey, are we still meeting tomorrow at 5pm?",
        "Congratulations! You've won $1000. Click here to claim now!",
        "Can you send me the quarterly report?",
    ]
    print("\nPrediction examples (best model):")
    for r in predict_spam(best_model, test_messages):
        print(f"  {r['message'][:50]}... -> {r['prediction']} ({r['confidence']})")

    open_plots()
