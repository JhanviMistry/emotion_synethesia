import streamlit as st
from transformers import pipeline

@st.cache_resource(show_spinner=True)
def get_classifier():
    """Load Hugging Face emotion classification pipeline (cached)."""
    model_id = "j-hartmann/emotion-english-distilroberta-base"
    return pipeline(
        "text-classification",
        model=model_id,
        return_all_scores=True,
        truncation=True,
        top_k=None,
    )
