import re
import nltk
import emoji
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize
from nltk.stem import WordNetLemmatizer

# Ensure required NLTK resources are downloaded
try:
    nltk.download('punkt_tab', quiet=True)
    nltk.download('punkt', quiet=True)
    nltk.download('stopwords', quiet=True)
    nltk.download('wordnet', quiet=True)
except Exception:
    pass

# Initialize NLTK components
stop_words = set(stopwords.words('english'))
# Remove 'not' and 'no' from stopwords as they are important for sentiment
stop_words.discard('not')
stop_words.discard('no')

lemmatizer = WordNetLemmatizer()

def clean_text(text: str) -> str:
    """
    Cleans the input text for sentiment analysis.
    - Lowercases text
    - Removes URLs
    - Removes mentions (@username)
    - Removes hashtags (#)
    - Removes numbers
    - Removes punctuation
    - Converts emojis to words (or removes them depending on config)
    - Removes extra whitespaces
    """
    if not isinstance(text, str):
        return ""
        
    # Lowercase
    text = text.lower()
    
    # Remove URLs
    text = re.sub(r'http\S+|www\S+|https\S+', '', text, flags=re.MULTILINE)
    
    # Remove mentions
    text = re.sub(r'@\w+', '', text)
    
    # Clean hashtags (just remove the hash symbol, keep the word)
    text = re.sub(r'#', '', text)
    
    # Replace emojis with their textual meaning or just remove them
    text = emoji.replace_emoji(text, replace='')
    
    # Remove punctuation
    text = re.sub(r'[^\w\s]', '', text)
    
    # Remove numbers
    text = re.sub(r'\d+', '', text)
    
    # Remove extra whitespaces
    text = re.sub(r'\s+', ' ', text).strip()
    
    return text

def tokenize_and_lemmatize(text: str) -> str:
    """
    Tokenizes the text, removes stop words, and lemmatizes the tokens.
    """
    # Tokenization
    tokens = word_tokenize(text)
    
    # Remove stopwords and lemmatize
    processed_tokens = [
        lemmatizer.lemmatize(word) 
        for word in tokens 
        if word not in stop_words
    ]
    
    return " ".join(processed_tokens)

def preprocess_pipeline(text: str) -> str:
    """
    Full preprocessing pipeline.
    """
    cleaned_text = clean_text(text)
    processed_text = tokenize_and_lemmatize(cleaned_text)
    return processed_text
