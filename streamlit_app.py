import streamlit as st
import pandas as pd
import pickle
import os
from predict import predict_spam

# Page config
st.set_page_config(
    page_title="Intelligent Spam Detection System",
    page_icon="📧",
    layout="centered"
)

# Custom CSS for a clean, professional look
st.markdown("""
<style>
    .main {
        background-color: #f8f9fa;
    }
    .stButton>button {
        width: 100%;
        border-radius: 8px;
        height: 3.5em;
        background-color: #2c3e50;
        color: white;
        font-weight: bold;
        transition: 0.3s;
    }
    .stButton>button:hover {
        background-color: #34495e;
        border: 1px solid #2c3e50;
    }
    .stTextArea>div>div>textarea {
        border-radius: 12px;
        border: 1px solid #dee2e6;
    }
    .prediction-container {
        padding: 25px;
        border-radius: 15px;
        background-color: white;
        box-shadow: 0 10px 25px rgba(0,0,0,0.05);
        margin-top: 30px;
        border-left: 5px solid #2c3e50;
    }
    .spam-text {
        color: #e74c3c;
        font-weight: 800;
        font-size: 28px;
    }
    .ham-text {
        color: #27ae60;
        font-weight: 800;
        font-size: 28px;
    }
    .header-style {
        text-align: center;
        color: #2c3e50;
        padding-bottom: 20px;
    }
</style>
""", unsafe_allow_html=True)

# Main Dashboard
st.markdown("<h1 class='header-style'>📧 Intelligent Spam Detector</h1>", unsafe_allow_html=True)
st.write("Enter the email or SMS content below to verify if it's safe or potentially spam.")

# Input Area
input_text = st.text_area("", placeholder="Paste email content here...", height=250)

if st.button("Verify Message"):
    if input_text.strip() == "":
        st.warning("Please enter some text to analyze.")
    else:
        with st.spinner("Analyzing with AI models..."):
            label, confidence, keywords, reasons = predict_spam(input_text)
            
            # Prediction Results Card
            st.markdown('<div class="prediction-container">', unsafe_allow_html=True)
            
            col1, col2 = st.columns([1.2, 1])
            
            with col1:
                if label == "Spam":
                    st.markdown(f"### Result: <span class='spam-text'>{label}</span>", unsafe_allow_html=True)
                else:
                    st.markdown(f"### Result: <span class='ham-text'>{label}</span>", unsafe_allow_html=True)
                
                st.write(f"**AI Confidence:** `{confidence}%`")
                st.write("**Key Indicators:** " + (", ".join(keywords) if keywords else "None detected"))
            
            with col2:
                st.write("**Why this classification?**")
                for r in reasons:
                    st.write(f"✅ {r}")
            
            st.markdown('</div>', unsafe_allow_html=True)

