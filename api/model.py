import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel

BASE_MODEL = "TinyLlama/TinyLlama-1.1B-Chat-v1.0"
FINETUNED_MODEL = "Swarnimm22HF/ai-code-review-tinyllama"

model = None
tokenizer = None

def load_model():
    global model, tokenizer

    print("Loading tokenizer...")
    tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL)
    tokenizer.pad_token = tokenizer.eos_token

    print("Loading base model...")
    base_model = AutoModelForCausalLM.from_pretrained(
        BASE_MODEL,
        torch_dtype=torch.float32,   # float32 for CPU on Mac
        low_cpu_mem_usage=True
    )

    print("Loading fine-tuned LoRA adapters...")
    model = PeftModel.from_pretrained(
        base_model,
        FINETUNED_MODEL,
        device_map=None              # disable accelerate device mapping entirely
    )
    model.eval()

    print("Model ready for inference.")
    return model, tokenizer


def generate_review(code: str, max_new_tokens: int = 300) -> str:
    global model, tokenizer

    if model is None or tokenizer is None:
        raise RuntimeError("Model not loaded. Call load_model() first.")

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
    review = tokenizer.decode(generated_tokens, skip_special_tokens=True)

    return review.strip()