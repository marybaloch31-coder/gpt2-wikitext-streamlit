import streamlit as st
import torch
from transformers import pipeline

MODEL_ID = "Maryam033/gpt2-wikitext-finetuned"

st.set_page_config(page_title="GPT-2 WikiText Demo", page_icon="📝")


@st.cache_resource(show_spinner="Loading model from Hugging Face...")
def load_generator():
    return pipeline("text-generation", model=MODEL_ID, device=-1)


st.title("📝 GPT-2 fine-tuned on WikiText-2")
st.write("Type a starting sentence and the model will continue it.")

prompt = st.text_area("Prompt", value="Artificial intelligence is", height=100)

with st.sidebar:
    st.header("Generation settings")
    max_new_tokens = st.slider("Max new tokens", 10, 150, 50, 5)
    temperature = st.slider("Temperature", 0.1, 1.5, 0.8, 0.05)
    top_k = st.slider("Top-k", 1, 100, 50)
    top_p = st.slider("Top-p", 0.1, 1.0, 0.95, 0.05)

if st.button("Generate", type="primary"):
    if not prompt.strip():
        st.warning("Please enter a prompt.")
    else:
        generator = load_generator()
        with st.spinner("Generating..."):
            out = generator(
                prompt,
                max_new_tokens=max_new_tokens,
                do_sample=True,
                temperature=temperature,
                top_k=top_k,
                top_p=top_p,
                pad_token_id=generator.tokenizer.eos_token_id,
            )
        st.subheader("Generated text")
        st.write(out[0]["generated_text"])

st.caption("Model: Maryam033/gpt2-wikitext-finetuned")
