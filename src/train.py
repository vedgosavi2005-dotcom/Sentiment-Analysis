import os
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import MultinomialNB
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix
import time

from src.utils import logger, save_model, ensure_dir
from src.preprocess import preprocess_pipeline

def load_data(filepath='data/sentiment140.csv'):
    """Load dataset."""
    logger.info(f"Loading data from {filepath}")
    if not os.path.exists(filepath):
        logger.error(f"File {filepath} not found. Please run generate_sample_data.py first.")
        raise FileNotFoundError(f"{filepath} not found.")
    
    df = pd.read_csv(filepath, encoding='latin-1')
    return df

def train_and_evaluate():
    """Main function to train and evaluate models."""
    df = load_data()
    
    # Check if necessary columns exist
    if 'target' not in df.columns or 'text' not in df.columns:
        # Some versions of sentiment140 have no headers, assuming standard format
        logger.warning("Columns 'target' and 'text' not found. Assuming standard sentiment140 format.")
        df.columns = ['target', 'id', 'date', 'flag', 'user', 'text']
        
    df = df[['target', 'text']]
    
    logger.info("Preprocessing text data...")
    # Apply preprocessing
    df['processed_text'] = df['text'].apply(preprocess_pipeline)
    
    # Map target labels
    # 0 -> Negative, 4 -> Positive
    df['target'] = df['target'].map({0: 0, 4: 1}) # Map to 0 and 1 for easier binary classification metrics
    
    # Drop any NaNs
    df = df.dropna()
    
    X = df['processed_text']
    y = df['target']
    
    logger.info("Splitting dataset...")
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)k
    logger.info("Vectorizing text using TF-IDF...")
    # Configurable max_features
    vectorizer = TfidfVectorizer(max_features=5000)
    X_train_tfidf = vectorizer.fit_transform(X_train)
    X_test_tfidf = vectorizer.transform(X_test)
    
    # Save vectorizer
    save_model(vectorizer, 'tfidf_vectorizer.pkl')
    
    models = {
        "Logistic Regression": LogisticRegression(max_iter=1000),
        "Multinomial Naive Bayes": MultinomialNB(),
        "Random Forest": RandomForestClassifier(n_estimators=100, max_depth=None, n_jobs=-1, random_state=42)
    }
    
    results = {}
    best_f1 = 0
    best_model_name = ""
    best_model = None
    
    logger.info("Training models...")
    for name, model in models.items():
        logger.info(f"Training {name}...")
        start_time = time.time()
        model.fit(X_train_tfidf, y_train)
        y_pred = model.predict(X_test_tfidf)
        end_time = time.time()
        
        acc = accuracy_score(y_test, y_pred)
        prec = precision_score(y_test, y_pred, zero_division=0)
        rec = recall_score(y_test, y_pred, zero_division=0)
        f1 = f1_score(y_test, y_pred, zero_division=0)
        cm = confusion_matrix(y_test, y_pred).tolist()
        
        results[name] = {
            "Accuracy": acc,
            "Precision": prec,
            "Recall": rec,
            "F1 Score": f1,
            "Training Time (s)": round(end_time - start_time, 2),
            "Confusion Matrix": cm
        }
        
        logger.info(f"{name} Results - Acc: {acc:.4f}, Prec: {prec:.4f}, Rec: {rec:.4f}, F1: {f1:.4f}")
        
        if f1 > best_f1:
            best_f1 = f1
            best_model_name = name
            best_model = model
            
    logger.info(f"Best model: {best_model_name} with F1: {best_f1:.4f}")
    
    # Save the best model
    save_model(best_model, 'sentiment_model.pkl')
    
    # Save results to a json file or return them
    ensure_dir('models')
    import json
    with open('models/training_results.json', 'w') as f:
        json.dump(results, f, indent=4)
        
    logger.info("Training process completed.")

if __name__ == "__main__":
    train_and_evaluate()
