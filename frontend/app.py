import streamlit as st
import requests

st.set_page_config(
    page_title="AI Code Review Assistant",
    page_icon="🔍",
    layout="wide"
)

st.title("🔍 AI Code Review Assistant")
st.markdown("Powered by TinyLlama 1.1B fine-tuned on 10K Python functions")
st.divider()

with st.sidebar:
    st.header("About")
    st.markdown("""
    This tool uses a fine-tuned TinyLlama 1.1B model to review Python functions.
    
    **Model details:**
    - Base: TinyLlama 1.1B
    - Fine-tuned on: CodeSearchNet Python
    - Training examples: 10,000
    - LoRA rank: 16
    
    **Evaluation results:**
    - ROUGE-L: 0.5573 (+261% vs base)
    - BERTScore F1: 0.9265 (+12.6% vs base)
    """)
    st.divider()
    max_length = st.slider(
        "Response length",
        min_value=100,
        max_value=500,
        value=300,
        step=50
    )

# Initialise session state for code input
if 'code_input' not in st.session_state:
    st.session_state.code_input = ""

col1, col2 = st.columns(2)

with col1:
    st.subheader("Input Code")
    
    # Example buttons
    st.markdown("**Try an example:**")
    ex_col1, ex_col2 = st.columns(2)
    
    with ex_col1:
        if st.button("Division function", use_container_width=True):
            st.session_state.code_input = "def divide(a, b):\n    return a / b"
    
    with ex_col2:
        if st.button("List search", use_container_width=True):
            st.session_state.code_input = "def find_item(lst, target):\n    for i in range(len(lst)):\n        if lst[i] == target:\n            return i\n    return -1"

    code_input = st.text_area(
        "Paste your Python function here:",
        value=st.session_state.code_input,
        height=300,
        label_visibility="collapsed"
    )

    review_button = st.button(
        "Generate Review",
        type="primary",
        use_container_width=True,
        disabled=not code_input.strip()
    )

with col2:
    st.subheader("AI Review")
    
    if review_button and code_input.strip():
        with st.spinner("Generating review..."):
            try:
                response = requests.post(
                    "http://127.0.0.1:8000/review",
                    json={
                        "code": code_input,
                        "max_length": max_length
                    },
                    timeout=120
                )
                
                if response.status_code == 200:
                    data = response.json()
                    st.markdown(data['review'])
                    st.divider()
                    meta_col1, meta_col2 = st.columns(2)
                    with meta_col1:
                        st.metric("Inference Time", f"{data['inference_time_seconds']}s")
                    with meta_col2:
                        st.metric("Model", "TinyLlama 1.1B")
                else:
                    st.error(f"API error: {response.status_code}")
                    
            except requests.exceptions.ConnectionError:
                st.error("Cannot connect to API. Make sure FastAPI is running on port 8000.")
            except requests.exceptions.Timeout:
                st.error("Request timed out.")
            except Exception as e:
                st.error(f"Unexpected error: {str(e)}")
    
    elif not code_input.strip():
        st.info("Paste a Python function on the left and click Generate Review.")
    else:
        st.info("Click Generate Review to analyse your code.")