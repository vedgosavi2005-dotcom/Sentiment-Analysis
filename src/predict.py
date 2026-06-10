import os
import json
import nltk
from src.utils import logger, load_model
from src.preprocess import preprocess_pipeline

class SentimentPredictor:
    def __init__(self):
        self.model = None
        self.vectorizer = None
        self.load_models()
        
    def load_models(self):
        """Loads the saved model and vectorizer."""
        try:
            self.model = load_model('sentiment_model.pkl')
            self.vectorizer = load_model('tfidf_vectorizer.pkl')
            if self.model is None or self.vectorizer is None:
                logger.warning("Models not found. Please run train.py first.")
        except Exception as e:
            logger.error(f"Error loading models: {e}")
            
    def predict_sentiment(self, text: str) -> dict:
        """
        Predicts sentiment for a given text.
        Returns a dictionary with sentiment label and confidence score.
        """
        if not text or not isinstance(text, str):
            return {
                "sentiment": "Unknown",
                "confidence": 0.0,
                "error": "Invalid input text"
            }
            
        if self.model is None or self.vectorizer is None:
            return {
                "sentiment": "Unknown",
                "confidence": 0.0,
                "error": "Model not loaded"
            }
            
        try:
            # 1. Check for multiple sentences for mixed sentiment handling
            if '\n' in text:
                # If user separates comments by newlines, treat each line as a comment
                sentences = [line.strip() for line in text.split('\n') if line.strip()]
            else:
                sentences = nltk.sent_tokenize(text)
            
            if len(sentences) > 1:
                pos_count = 0
                neg_count = 0
                total_conf = 0.0
                
                for sent in sentences:
                    p_text = preprocess_pipeline(sent)
                    if not p_text:
                        continue
                    feat = self.vectorizer.transform([p_text])
                    if hasattr(self.model, "predict_proba"):
                        prob = float(self.model.predict_proba(feat)[0][1])
                        if prob > 0.5:
                            pos_count += 1
                            total_conf += prob
                        else:
                            neg_count += 1
                            total_conf += (1 - prob)
                    else:
                        pred = self.model.predict(feat)[0]
                        if pred == 1:
                            pos_count += 1
                        else:
                            neg_count += 1
                        total_conf += 1.0
                
                total_valid_sents = pos_count + neg_count
                if total_valid_sents > 0:
                    avg_conf = total_conf / total_valid_sents
                    if pos_count == neg_count:
                        return {"sentiment": "Neutral", "confidence": 0.50}
                    elif pos_count > neg_count:
                        return {"sentiment": "Positive", "confidence": round(avg_conf, 4)}
                    else:
                        return {"sentiment": "Negative", "confidence": round(avg_conf, 4)}

            # 2. Standard single-block prediction
            processed_text = preprocess_pipeline(text)
            
            # Handle case where preprocessing removes all words
            if not processed_text:
                return {
                    "sentiment": "Neutral",
                    "confidence": 0.5,
                    "warning": "Input text contains only stopwords/punctuation"
                }
            
            # 3. Vectorize
            features = self.vectorizer.transform([processed_text])
            
            # 4. Predict & Get Confidence
            if hasattr(self.model, "predict_proba"):
                probabilities = self.model.predict_proba(features)[0]
                neg_prob = float(probabilities[0])
                pos_prob = float(probabilities[1])
                
                # If it's a mixed signal (e.g., 2 positive and 2 negative comments)
                if 0.40 <= pos_prob <= 0.60:
                    sentiment_label = "Neutral"
                    confidence = 0.50
                elif pos_prob > 0.60:
                    sentiment_label = "Positive"
                    confidence = pos_prob
                else:
                    sentiment_label = "Negative"
                    confidence = neg_prob
            else:
                # Fallback if model doesn't support probability
                prediction = self.model.predict(features)[0]
                confidence = 1.0 
                sentiment_label = "Positive" if prediction == 1 else "Negative"
                
            return {
                "sentiment": sentiment_label,
                "confidence": round(confidence, 4)
            }
            
        except Exception as e:
            logger.error(f"Error during prediction: {e}")
            return {
                "sentiment": "Unknown",
                "confidence": 0.0,
                "error": str(e)
            }

# Global instance for easier import
predictor = SentimentPredictor()

def predict_sentiment(text: str) -> dict:
    """Wrapper function for ease of use."""
    return predictor.predict_sentiment(text)
