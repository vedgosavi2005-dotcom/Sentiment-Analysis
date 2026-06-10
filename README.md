# Social Media Sentiment Analysis Using Machine Learning

## Overview
This project implements a complete Machine Learning pipeline for Sentiment Analysis on social media text. It analyzes textual data (tweets, reviews, comments) and classifies it as either **Positive** or **Negative** sentiment. The project utilizes Natural Language Processing (NLP) techniques for text preprocessing and compares multiple Machine Learning models to achieve optimal performance.

A modern, responsive Streamlit web application is provided for easy interaction with the trained model, offering single predictions, batch processing, and analytics dashboards.

## Features
- **Data Preprocessing Pipeline:** Advanced text cleaning including URL, emoji, mention, and punctuation removal. Implements NLTK-based tokenization, stopword removal, and lemmatization.
- **Machine Learning Models:** Trains and evaluates Logistic Regression, Multinomial Naive Bayes, and Random Forest classifiers.
- **Streamlit Dashboard:** 
  - **Sentiment Prediction:** Real-time sentiment analysis with confidence scores.
  - **Analytics Dashboard:** Visualizing dataset distribution and top word frequencies using Plotly.
  - **Model Performance:** Comparative metrics and confusion matrix visualizer.
  - **Batch Processing:** Bulk prediction via CSV upload and download.

## Project Structure
```text
Social-Media-Sentiment-Analysis/
│
├── data/
│   └── sentiment140.csv          # Dataset directory (use script to generate sample)
│
├── models/                       # Saved models and vectorizers
│   ├── sentiment_model.pkl
│   ├── tfidf_vectorizer.pkl
│   └── training_results.json
│
├── src/
│   ├── preprocess.py             # NLP text cleaning and preparation
│   ├── train.py                  # Model training and evaluation
│   ├── predict.py                # Inference script
│   └── utils.py                  # Helper functions
│
├── app.py                        # Streamlit web application
├── generate_sample_data.py       # Script to create a sample dataset for quick testing
├── requirements.txt              # Project dependencies
└── README.md
```

## Setup & Installation

1. **Clone the repository** or download the folder.
2. **Create a virtual environment** (recommended):
   ```bash
   python -m venv venv
   # On Windows
   venv\Scripts\activate
   # On macOS/Linux
   source venv/bin/activate
   ```
3. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

## Usage Guide

### 1. Generate Sample Data
Since the original Sentiment140 dataset is large, you can generate a small sample dataset to test the pipeline immediately:
```bash
python generate_sample_data.py
```
*(This will create `data/sentiment140.csv` with synthetic positive and negative reviews).*

### 2. Train the Model
Run the training script to preprocess data, train models, and save the best-performing model to the `models/` directory:
```bash
python -m src.train
```

### 3. Run the Streamlit App
Launch the web interface to interact with the model:
```bash
streamlit run app.py
```

## Deployment Guide (Streamlit Community Cloud)
1. Push this entire project to a public or private GitHub repository.
2. Log in to [Streamlit Community Cloud](https://share.streamlit.io/).
3. Click "New app".
4. Select your repository, branch, and specify `app.py` as the Main file path.
5. Click "Deploy". Streamlit will automatically install the packages listed in `requirements.txt` and launch your application.

## Future Enhancements
- Integration of Deep Learning models (LSTM, BERT) for improved accuracy.
- Support for "Neutral" sentiment classification.
- Real-time Twitter API integration for live sentiment tracking.
