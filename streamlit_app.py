import streamlit as st
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel

BASE_MODEL = "TinyLlama/TinyLlama-1.1B-Chat-v1.0"
FINETUNED_MODEL = "Swarnimm22HF/ai-code-review-tinyllama"

st.set_page_config(
    page_title="AI Code Review Assistant",
    page_icon="🔍",
    layout="wide"
)

@st.cache_resource
def load_model():
    tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL)
    tokenizer.pad_token = tokenizer.eos_token

    base_model = AutoModelForCausalLM.from_pretrained(
        BASE_MODEL,
        torch_dtype=torch.float32,
        low_cpu_mem_usage=True
    )

    model = PeftModel.from_pretrained(
        base_model,
        FINETUNED_MODEL,
        device_map=None
    )
    model.eval()
    return model, tokenizer


def generate_review(model, tokenizer, code, max_new_tokens=300):
    prompt = f"""### Instruction:
You are an expert Python code reviewer. Analyze the following function and provide specific, actionable feedback covering:
1. What the function does
2. Bugs or edge cases (e.g. division by zero, null inputs, type errors)
3. Code quality issues (naming, readability, structure)
4. Specific improvements with examples

### Code:
```python
{code}
```

### Response:
**What this function does:**"""

    inputs = tokenizer(
        prompt,
        return_tensors="pt",
        truncation=True,
        max_length=512
    )

    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            temperature=0.7,
            do_sample=True,
            pad_token_id=tokenizer.eos_token_id,
            repetition_penalty=1.1
        )

    generated_tokens = outputs[0][inputs['input_ids'].shape[1]:]
    return tokenizer.decode(generated_tokens, skip_special_tokens=True).strip()


# Header
st.title("🔍 AI Code Review Assistant")
st.markdown("Powered by TinyLlama 1.1B fine-tuned on 10K Python functions")
st.divider()

# Sidebar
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
    max_length = st.slider("Response length", 100, 500, 300, 50)

# Load model
with st.spinner("Loading model... (first load takes 1-2 minutes)"):
    model, tokenizer = load_model()
st.success("Model loaded and ready.")

# Initialise session state
if 'code_input' not in st.session_state:
    st.session_state.code_input = ""

col1, col2 = st.columns(2)

with col1:
    st.subheader("Input Code")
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
            review = generate_review(model, tokenizer, code_input, max_length)
            st.markdown(review)
            st.divider()
            st.metric("Model", "TinyLlama 1.1B + LoRA")

    elif not code_input.strip():
        st.info("Paste a Python function on the left and click Generate Review.")
    else:
        st.info("Click Generate Review to analyse your code.")