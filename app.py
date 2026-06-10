import streamlit as st
import pandas as pd
import os
import json
import plotly.express as px
import plotly.graph_objects as go
import time
from collections import Counter
from src.predict import predict_sentiment
from src.preprocess import clean_text
from src.utils import ensure_dir, logger

# --- PAGE CONFIGURATION ---
st.set_page_config(
    page_title="Social Media Sentiment Analysis",
    page_icon="🤖",
    layout="wide",
    initial_sidebar_state="expanded"
)

# --- CUSTOM CSS ---
st.markdown("""
    <style>
    .main {
        background-color: #0E1117;
    }
    .stApp {
        font-family: 'Inter', sans-serif;
    }
    .metric-card {
        background-color: #1E2127;
        border-radius: 10px;
        padding: 20px;
        box-shadow: 0 4px 6px rgba(0,0,0,0.3);
        text-align: center;
        border: 1px solid #333;
    }
    .metric-value {
        font-size: 2rem;
        font-weight: 700;
        color: #4CAF50;
    }
    .metric-title {
        color: #A0AEC0;
        font-size: 1rem;
        text-transform: uppercase;
        letter-spacing: 1px;
    }
    .sentiment-card {
        background: linear-gradient(135deg, #2D3748 0%, #1A202C 100%);
        border-radius: 15px;
        padding: 30px;
        margin-top: 20px;
        text-align: center;
        box-shadow: 0 10px 15px -3px rgba(0, 0, 0, 0.5);
    }
    .emoji-large {
        font-size: 4rem;
    }
    .stProgress .st-bo {
        background-color: #4CAF50;
    }
    </style>
""", unsafe_allow_html=True)

# --- SIDEBAR NAVIGATION ---
st.sidebar.title("Navigation 🧭")
page = st.sidebar.radio("Go to", 
    ["Home", "Sentiment Prediction", "Analytics Dashboard", "Model Performance", "Batch Prediction"]
)

st.sidebar.markdown("---")
st.sidebar.info(
    "**Project Goal:**\n\n"
    "Analyze social media text and classify sentiment as Positive or Negative using Machine Learning."
)

# --- HELPER FUNCTIONS ---
def load_training_results():
    filepath = 'models/training_results.json'
    if os.path.exists(filepath):
        with open(filepath, 'r') as f:
            return json.load(f)
    return None

def save_history(text, sentiment, confidence):
    history_file = 'data/prediction_history.csv'
    ensure_dir('data')
    new_data = pd.DataFrame([{
        "text": text, 
        "Sentiment": sentiment, 
        "Confidence": confidence, 
        "Timestamp": pd.Timestamp.now().strftime("%Y-%m-%d %H:%M:%S")
    }])
    try:
        if os.path.exists(history_file):
            new_data.to_csv(history_file, mode='a', header=False, index=False, encoding='utf-8')
        else:
            new_data.to_csv(history_file, mode='w', header=True, index=False, encoding='utf-8')
    except Exception as e:
        logger.error(f"Failed to write prediction history: {e}")
        try:
            st.error("Failed to save prediction history. Check logs for details.")
        except Exception:
            pass

def save_batch_history(texts, sentiments, confidences):
    history_file = 'data/prediction_history.csv'
    ensure_dir('data')
    history_df = pd.DataFrame({
        "text": texts,
        "Sentiment": sentiments,
        "Confidence": confidences,
        "Timestamp": [pd.Timestamp.now().strftime("%Y-%m-%d %H:%M:%S")] * len(texts)
    })
    try:
        if os.path.exists(history_file):
            history_df.to_csv(history_file, mode='a', header=False, index=False, encoding='utf-8')
        else:
            history_df.to_csv(history_file, mode='w', header=True, index=False, encoding='utf-8')
    except Exception as e:
        logger.error(f"Failed to write batch prediction history: {e}")
        try:
            st.error("Failed to save batch prediction history. Check logs for details.")
        except Exception:
            pass

def save_feedback(text, is_correct):
    feedback_file = 'data/feedback.csv'
    ensure_dir('data')
    new_data = pd.DataFrame([{
        "text": text,
        "Is_Correct": is_correct,
        "Timestamp": pd.Timestamp.now().strftime("%Y-%m-%d %H:%M:%S")
    }])
    try:
        if os.path.exists(feedback_file):
            new_data.to_csv(feedback_file, mode='a', header=False, index=False, encoding='utf-8')
        else:
            new_data.to_csv(feedback_file, mode='w', header=True, index=False, encoding='utf-8')
    except Exception as e:
        logger.error(f"Failed to write feedback: {e}")
        try:
            st.error("Failed to save feedback. Check logs for details.")
        except Exception:
            pass

# --- PAGE: HOME ---
if page == "Home":
    st.title("🤖 Social Media Sentiment Analysis")
    st.markdown("### Powered by Machine Learning & NLP")
    
    st.write("""
    Welcome to the Social Media Sentiment Analysis platform. This tool utilizes advanced Natural Language Processing (NLP) 
    techniques and Machine Learning algorithms to analyze text from social media and classify it into **Positive** or **Negative** sentiment.
    """)
    
    st.markdown("#### 📂 Dataset Information")
    st.write("Trained on the **Sentiment140** dataset, containing structured tweets with labels.")
    
    st.markdown("#### ⚙️ Workflow")
    # Workflow diagram using mermaid
    st.markdown("""
    ```mermaid
    graph LR
        A[Raw Text] --> B[Preprocessing]
        B -->|Clean Text| C[TF-IDF Vectorization]
        C --> D[ML Model]
        D -->|Prediction| E[Sentiment Output]
    ```
    """)
    
    col1, col2, col3 = st.columns(3)
    with col1:
        st.markdown("""
        <div class="metric-card">
            <div class="metric-value">3</div>
            <div class="metric-title">ML Models</div>
        </div>
        """, unsafe_allow_html=True)
    with col2:
        st.markdown("""
        <div class="metric-card">
            <div class="metric-value">1.6M+</div>
            <div class="metric-title">Training Capacity</div>
        </div>
        """, unsafe_allow_html=True)
    with col3:
        st.markdown("""
        <div class="metric-card">
            <div class="metric-value">Real-time</div>
            <div class="metric-title">Predictions</div>
        </div>
        """, unsafe_allow_html=True)

# --- PAGE: SENTIMENT PREDICTION ---
elif page == "Sentiment Prediction":
    st.title("✨ Sentiment Prediction")
    st.write("Enter text below to analyze its sentiment.")
    
    user_input = st.text_area("Social Media Post (Tweet, Comment, Review):", height=150, placeholder="e.g., I absolutely love the new design!")
    
    if st.button("Predict Sentiment", use_container_width=True):
        if not user_input.strip():
            st.warning("Please enter some text to analyze.")
        else:
            with st.spinner("Analyzing sentiment..."):
                time.sleep(0.5) # UX effect
                result = predict_sentiment(user_input)
                
                if "error" in result:
                    st.error(f"Error: {result['error']}")
                else:
                    sentiment = result["sentiment"]
                    confidence = result["confidence"]
                    
                    if sentiment == "Positive":
                        color = "#4CAF50"
                        emoji_char = "🤩"
                    elif sentiment == "Negative":
                        color = "#F44336"
                        emoji_char = "😞"
                    else:
                        color = "#FFC107"
                        emoji_char = "😐"
                        
                    save_history(user_input, sentiment, confidence)
                        
                    st.markdown(f"""
                    <div class="sentiment-card" style="border-top: 5px solid {color};">
                        <div class="emoji-large">{emoji_char}</div>
                        <h2 style="color: {color}; margin: 10px 0;">{sentiment}</h2>
                        <p style="color: #A0AEC0;">Confidence Score</p>
                        <h3 style="margin: 0;">{confidence * 100:.2f}%</h3>
                    </div>
                    """, unsafe_allow_html=True)
                    
                    st.progress(confidence)
                    
                    st.session_state['last_prediction'] = user_input
                    
    if 'last_prediction' in st.session_state:
        st.write("---")
        st.write("**Was this prediction correct?** (Help us track real-time performance!)")
        c1, c2 = st.columns(2)
        with c1:
            if st.button("👍 Yes, it was correct", use_container_width=True):
                save_feedback(st.session_state['last_prediction'], True)
                st.success("Feedback recorded! Check the Model Performance page.")
                del st.session_state['last_prediction']
        with c2:
            if st.button("👎 No, it was incorrect", use_container_width=True):
                save_feedback(st.session_state['last_prediction'], False)
                st.success("Feedback recorded! Check the Model Performance page.")
                del st.session_state['last_prediction']

# --- PAGE: ANALYTICS DASHBOARD ---
elif page == "Analytics Dashboard":
    st.title("📊 Real-Time Analytics Dashboard")
    
    history_file = 'data/prediction_history.csv'
    if os.path.exists(history_file):
        display_df = pd.read_csv(history_file)
        
        st.write(f"Visualizing statistics for **{len(display_df)}** real-time predictions made by users.")
        
        col1, col2 = st.columns(2)
        
        with col1:
            st.subheader("Live Sentiment Distribution")
            fig_pie = px.pie(display_df, names='Sentiment', hole=0.4, 
                            color='Sentiment', 
                            color_discrete_map={'Positive':'#4CAF50', 'Negative':'#F44336'})
            fig_pie.update_layout(plot_bgcolor='rgba(0,0,0,0)', paper_bgcolor='rgba(0,0,0,0)')
            st.plotly_chart(fig_pie, use_container_width=True, key="pie_chart")
            
        with col2:
            st.subheader("Sentiment Count")
            fig_bar = px.bar(display_df['Sentiment'].value_counts().reset_index(), 
                            x='Sentiment', y='count',
                            color='Sentiment',
                            color_discrete_map={'Positive':'#4CAF50', 'Negative':'#F44336'})
            fig_bar.update_layout(plot_bgcolor='rgba(0,0,0,0)', paper_bgcolor='rgba(0,0,0,0)')
            st.plotly_chart(fig_bar, use_container_width=True, key="bar_chart")
            
        st.subheader("Most Common Words in User Queries")
        with st.spinner("Extracting words..."):
            all_text = " ".join(display_df['text'].dropna().astype(str).tolist())
            cleaned = clean_text(all_text)
            words = cleaned.split()
            # filter tiny words
            words = [w for w in words if len(w) > 3]
            word_counts = Counter(words).most_common(15)
            
            df_words = pd.DataFrame(word_counts, columns=['Word', 'Frequency'])
            fig_words = px.bar(df_words, x='Word', y='Frequency', 
                             title="Top 15 Most Frequent Words",
                             color='Frequency', color_continuous_scale='Viridis')
            fig_words.update_layout(plot_bgcolor='rgba(0,0,0,0)', paper_bgcolor='rgba(0,0,0,0)')
            st.plotly_chart(fig_words, use_container_width=True, key="words_chart")
    else:
        st.info("No predictions have been made yet. Go to the 'Sentiment Prediction' page to analyze some text and populate this dashboard!")

# --- PAGE: MODEL PERFORMANCE ---
elif page == "Model Performance":
    st.title("📈 Model Performance")
    
    st.markdown("## 🔴 Real-Time User Feedback Performance")
    st.write("Because real-time queries don't have true labels, we track live accuracy based on user feedback (thumbs up/down).")
    
    feedback_file = 'data/feedback.csv'
    if os.path.exists(feedback_file):
        fdf = pd.read_csv(feedback_file)
        correct_count = fdf['Is_Correct'].sum()
        total_count = len(fdf)
        rt_accuracy = correct_count / total_count if total_count > 0 else 0
        
        col1, col2 = st.columns(2)
        with col1:
            st.markdown(f"""
            <div class="metric-card">
                <div class="metric-value">{rt_accuracy * 100:.1f}%</div>
                <div class="metric-title">Live Accuracy (from {total_count} votes)</div>
            </div>
            """, unsafe_allow_html=True)
            
        with col2:
            fdf['Result'] = fdf['Is_Correct'].map({True: 'Correct', False: 'Incorrect'})
            fig_fb = px.pie(fdf, names='Result', title='User Feedback Ratio',
                            color='Result', color_discrete_map={'Correct':'#4CAF50', 'Incorrect':'#F44336'})
            fig_fb.update_layout(plot_bgcolor='rgba(0,0,0,0)', paper_bgcolor='rgba(0,0,0,0)')
            st.plotly_chart(fig_fb, use_container_width=True, key="feedback_chart")
    else:
        st.info("No real-time feedback collected yet. Make predictions on the Prediction page and vote to see live accuracy!")
        


# --- PAGE: BATCH PREDICTION ---
elif page == "Batch Prediction":
    st.title("📁 Batch Prediction")
    st.write("Upload a CSV file containing a column named `text` to predict sentiments for all rows.")
    
    uploaded_file = st.file_uploader("Choose a CSV file", type="csv")
    
    if uploaded_file is not None:
        try:
            try:
                df = pd.read_csv(uploaded_file, encoding='utf-8')
            except UnicodeDecodeError:
                uploaded_file.seek(0)
                df = pd.read_csv(uploaded_file, encoding='latin-1')
            # Check if it's the raw sentiment140 format without headers (6 columns)
            if 'text' not in df.columns and len(df.columns) == 6:
                df.columns = ['target', 'id', 'date', 'flag', 'user', 'text']
                
            if 'text' not in df.columns:
                st.error("The uploaded CSV must contain a column named `text`. If your file has no headers, please add a `text` header row.")
            else:
                st.write(f"Loaded {len(df)} rows. Preview:")
                st.dataframe(df.head())
                
                if st.button("Run Batch Prediction"):
                    progress_bar = st.progress(0)
                    status_text = st.empty()
                    
                    sentiments = []
                    confidences = []
                    
                    total = len(df)
                    for i, row in df.iterrows():
                        res = predict_sentiment(str(row['text']))
                        sentiments.append(res.get('sentiment', 'Error'))
                        confidences.append(res.get('confidence', 0.0))
                        
                        # Update progress
                        if i % max(1, total//100) == 0:
                            progress = min(100, int((i / total) * 100))
                            progress_bar.progress(progress)
                            status_text.text(f"Processed {i}/{total} rows...")
                            
                    progress_bar.progress(100)
                    status_text.text("Prediction Complete!")
                    
                    df['Predicted_Sentiment'] = sentiments
                    df['Confidence'] = confidences
                    
                    save_batch_history(df['text'].tolist(), sentiments, confidences)
                    
                    st.success("Batch processing successful! Results have been added to the Live Analytics Dashboard.")
                    st.dataframe(df)
                    
                    # CSV Download
                    csv = df.to_csv(index=False).encode('utf-8')
                    st.download_button(
                        label="Download Results as CSV",
                        data=csv,
                        file_name='sentiment_predictions.csv',
                        mime='text/csv',
                    )
        except Exception as e:
            st.error(f"Error reading file: {e}")
