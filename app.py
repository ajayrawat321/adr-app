import streamlit as st
import torch
from transformers import DistilBertTokenizer, DistilBertForSequenceClassification

st.set_page_config(page_title="ADR Detection", layout="wide")

@st.cache_resource
def load_model():
    model = DistilBertForSequenceClassification.from_pretrained(
        "ajayrawat321/adr-distilbert",
        use_safetensors=True
    )
    tokenizer = DistilBertTokenizer.from_pretrained(
        "ajayrawat321/adr-distilbert"
    )
    return model, tokenizer

model, tokenizer = load_model()

st.title("🏥 ADR Detection System")

text = st.text_area("Enter Clinical Notes")

def predict(text):
    inputs = tokenizer(text, return_tensors="pt", truncation=True, padding=True)
    outputs = model(**inputs)
    probs = torch.nn.functional.softmax(outputs.logits, dim=1)
    conf = torch.max(probs).item()
    pred = torch.argmax(probs).item()
    return pred, conf

if st.button("Analyze"):
    if text.strip() == "":
        st.warning("Enter text")
    else:
        pred, conf = predict(text)

        if pred == 1:
            st.error("⚠️ ADR Detected")
        else:
            st.success("✅ No ADR")

        st.metric("Confidence", f"{conf*100:.2f}%")
        st.progress(conf)