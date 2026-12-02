import time

import streamlit as st
from transformers import pipeline

MODEL_ID = "Maryam033/gpt2-wikitext-finetuned"

st.set_page_config(page_title="GPT-2 Text Generator", page_icon="✨", layout="wide")

# ---------- Styling ----------
st.markdown(
    """
    <style>
    #MainMenu, footer {visibility: hidden;}
    .block-container {padding-top: 2rem; max-width: 1100px;}

    .hero {
        background: linear-gradient(135deg, #6366f1 0%, #8b5cf6 50%, #ec4899 100%);
        padding: 2.2rem 2rem; border-radius: 20px; color: white;
        box-shadow: 0 10px 30px rgba(99,102,241,.35); margin-bottom: 1.5rem;
    }
    .hero h1 {margin: 0; font-size: 2.3rem; color: white;}
    .hero p {margin: .5rem 0 0 0; font-size: 1.05rem; opacity: .92; color: white;}
    .badge {
        display: inline-block; background: rgba(255,255,255,.2);
        padding: .2rem .7rem; border-radius: 999px; font-size: .8rem;
        margin: .8rem .4rem 0 0; color: white;
    }

    .result-card {
        background: rgba(139,92,246,.08); border: 1px solid rgba(139,92,246,.35);
        border-left: 6px solid #8b5cf6; border-radius: 14px;
        padding: 1.3rem 1.5rem; line-height: 1.75; font-size: 1.05rem;
        white-space: pre-wrap; margin-top: .5rem;
    }
    .result-card .prompt {color: #8b5cf6; font-weight: 700;}

    .stat {
        text-align: center; padding: .8rem; border-radius: 12px;
        background: rgba(99,102,241,.08); border: 1px solid rgba(99,102,241,.25);
    }
    .stat b {font-size: 1.4rem; display: block;}
    .stat span {font-size: .8rem; opacity: .75;}

    div.stButton > button[kind="primary"] {
        background: linear-gradient(135deg, #6366f1, #ec4899);
        border: none; color: white; font-weight: 600; border-radius: 12px;
        padding: .6rem 1.4rem; transition: transform .15s, box-shadow .15s;
    }
    div.stButton > button[kind="primary"]:hover {
        transform: translateY(-2px); box-shadow: 0 8px 20px rgba(236,72,153,.35);
    }
    div.stButton > button[kind="secondary"] {border-radius: 999px;}
    textarea {border-radius: 12px !important;}
    </style>
    """,
    unsafe_allow_html=True,
)

# ---------- Model ----------
@st.cache_resource(show_spinner="Loading model from Hugging Face...")
def load_generator():
    return pipeline("text-generation", model=MODEL_ID, device=-1)


# ---------- Header ----------
st.markdown(
    """
    <div class="hero">
        <h1>✨ GPT-2 Text Generator</h1>
        <p>Write a starting sentence and let the model continue the story.</p>
        <span class="badge">🧠 GPT-2</span>
        <span class="badge">📚 Fine-tuned on WikiText-2</span>
        <span class="badge">🤗 Hugging Face</span>
    </div>
    """,
    unsafe_allow_html=True,
)

# ---------- Sidebar ----------
with st.sidebar:
    st.header("⚙️ Settings")
    max_new_tokens = st.slider("Length (new tokens)", 10, 150, 60, 5,
                               help="How many tokens to generate.")
    temperature = st.slider("Creativity (temperature)", 0.1, 1.5, 0.8, 0.05,
                            help="Higher = more creative, lower = more focused.")
    with st.expander("Advanced"):
        top_k = st.slider("Top-k", 1, 100, 50)
        top_p = st.slider("Top-p", 0.1, 1.0, 0.95, 0.05)
    st.divider()
    st.caption("Model")
    st.markdown(f"[{MODEL_ID}](https://huggingface.co/{MODEL_ID})")

# ---------- Prompt ----------
EXAMPLES = [
    "Artificial intelligence is",
    "The history of the Roman Empire",
    "In the early nineteenth century,",
    "The city of Paris is known for",
]

if "prompt" not in st.session_state:
    st.session_state.prompt = EXAMPLES[0]


def set_prompt(text):
    st.session_state.prompt = text


st.markdown("##### 💡 Try an example")
cols = st.columns(len(EXAMPLES))
for col, ex in zip(cols, EXAMPLES):
    col.button(ex, on_click=set_prompt, args=(ex,), use_container_width=True)

st.markdown("##### ✍️ Your prompt")
prompt = st.text_area("Prompt", key="prompt", height=110,
                      label_visibility="collapsed",
                      placeholder="Type something like: Artificial intelligence is")

generate = st.button("🚀 Generate text", type="primary")

# ---------- Generation ----------
if generate:
    if not prompt.strip():
        st.warning("Please type a prompt first.")
    else:
        generator = load_generator()
        start = time.time()
        with st.spinner("Writing..."):
            out = generator(
                prompt,
                max_new_tokens=max_new_tokens,
                do_sample=True,
                temperature=temperature,
                top_k=top_k,
                top_p=top_p,
                pad_token_id=generator.tokenizer.eos_token_id,
            )
        elapsed = time.time() - start
        full_text = out[0]["generated_text"]
        continuation = full_text[len(prompt):]

        st.markdown("##### 📝 Result")
        safe_prompt = prompt.replace("<", "&lt;").replace(">", "&gt;")
        safe_cont = continuation.replace("<", "&lt;").replace(">", "&gt;")
        st.markdown(
            f'<div class="result-card"><span class="prompt">{safe_prompt}</span>{safe_cont}</div>',
            unsafe_allow_html=True,
        )

        c1, c2, c3 = st.columns(3)
        c1.markdown(f'<div class="stat"><b>{len(full_text.split())}</b><span>words</span></div>',
                    unsafe_allow_html=True)
        c2.markdown(f'<div class="stat"><b>{max_new_tokens}</b><span>tokens requested</span></div>',
                    unsafe_allow_html=True)
        c3.markdown(f'<div class="stat"><b>{elapsed:.1f}s</b><span>generation time</span></div>',
                    unsafe_allow_html=True)

        with st.expander("📋 Copy text"):
            st.code(full_text, language=None)

st.markdown("---")
st.caption("Built with Streamlit · Model hosted on Hugging Face · Lab Exam project")
