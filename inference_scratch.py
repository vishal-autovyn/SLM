# inference_scratch.py
"""
Clean, minimal inference script for the scratch-trained SLM.

- Enforces tokenizer/model max_length consistency.
- Tries deterministic generation first; falls back to sampling if output is empty.
- Prints only the model suggestion (no verbose debug logs).
"""

import os
import torch
from transformers import GPT2TokenizerFast, GPT2LMHeadModel

MODEL_DIR = "models/scratch-python-slm"
DEFAULT_MAX_LENGTH = 256  # must match training MAX_LENGTH

def load_tokenizer_and_model(model_dir: str, max_length: int = DEFAULT_MAX_LENGTH):
    if not os.path.isdir(model_dir):
        raise SystemExit(f"Model directory not found: {model_dir}. Run training first.")

    tokenizer = GPT2TokenizerFast.from_pretrained(
        model_dir,
        unk_token="<unk>",
        pad_token="<pad>",
        bos_token="<s>",
        eos_token="</s>",
    )
    tokenizer.model_max_length = max_length

    model = GPT2LMHeadModel.from_pretrained(model_dir)

    # Ensure model config matches tokenizer max length
    if getattr(model.config, "n_positions", None) is None:
        model.config.n_positions = max_length
    if getattr(model.config, "n_ctx", None) is None:
        model.config.n_ctx = max_length

    # Ensure special token ids are set
    if model.config.pad_token_id is None and tokenizer.pad_token_id is not None:
        model.config.pad_token_id = tokenizer.pad_token_id
    if model.config.bos_token_id is None and tokenizer.bos_token_id is not None:
        model.config.bos_token_id = tokenizer.bos_token_id
    if model.config.eos_token_id is None and tokenizer.eos_token_id is not None:
        model.config.eos_token_id = tokenizer.eos_token_id

    return tokenizer, model

def trim_prompt_from_decoded(full_decoded: str, prompt: str) -> str:
    idx = full_decoded.find(prompt)
    if idx != -1:
        return full_decoded[idx + len(prompt):]
    return full_decoded[len(prompt):] if full_decoded.startswith(prompt[: min(30, len(prompt))]) else full_decoded

def generate_suggestion(tokenizer, model, prompt: str, device: str = "cpu"):
    model.to(device)
    model.eval()

    encoded = tokenizer(prompt, return_tensors="pt", truncation=True, max_length=tokenizer.model_max_length)
    input_ids = encoded["input_ids"].to(device)
    attention_mask = encoded.get("attention_mask", None)
    if attention_mask is not None:
        attention_mask = attention_mask.to(device)

    # Deterministic generation
    with torch.no_grad():
        outputs = model.generate(input_ids=input_ids, attention_mask=attention_mask, max_new_tokens=128, do_sample=False, num_return_sequences=1)
    full_decoded = tokenizer.decode(outputs[0], skip_special_tokens=False)
    continuation = trim_prompt_from_decoded(full_decoded, prompt)

    # If empty/whitespace, fallback to sampling
    if not continuation or continuation.strip() == "":
        with torch.no_grad():
            outputs = model.generate(input_ids=input_ids, attention_mask=attention_mask, max_new_tokens=128, do_sample=True, temperature=0.7, top_p=0.9, num_return_sequences=1)
        full_decoded = tokenizer.decode(outputs[0], skip_special_tokens=False)
        continuation = trim_prompt_from_decoded(full_decoded, prompt)

        if (not continuation or continuation.strip() == ""):
            with torch.no_grad():
                outputs = model.generate(input_ids=input_ids, attention_mask=attention_mask, max_new_tokens=256, do_sample=True, temperature=0.95, top_p=0.95, num_return_sequences=1)
            full_decoded = tokenizer.decode(outputs[0], skip_special_tokens=False)
            continuation = trim_prompt_from_decoded(full_decoded, prompt)

    return continuation

def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    tokenizer, model = load_tokenizer_and_model(MODEL_DIR, max_length=DEFAULT_MAX_LENGTH)

    prompt = """### Instruction:
Fix insecure dynamic SQL using f-strings; return only corrected code.

### Input:
def get_user(conn, name):
    query = f"SELECT * FROM users WHERE name = '{name}'"
    cur = conn.cursor()
    cur.execute(query)
    return cur.fetchall()

### Response:
"""

    print(prompt)
    print("Generating suggestion...\n")
    suggestion = generate_suggestion(tokenizer, model, prompt, device=device)

    print("=== SUGGESTION ===\n")
    if suggestion and suggestion.strip():
        print(suggestion)
    else:
        print("(model returned empty or whitespace continuation — consider more training data or tuning)")

    # Interactive quick tests (optional)
    try:
        while True:
            user_instr = input("\nEnter a brief instruction (or press Enter to exit): ").strip()
            if not user_instr:
                break
            new_prompt = f"### Instruction:\n{user_instr}\n\n### Input:\n\n### Response:\n"
            suggestion = generate_suggestion(tokenizer, model, new_prompt, device=device)
            print("\n--- MODEL OUTPUT ---\n")
            print(suggestion if suggestion and suggestion.strip() else "(empty)")
    except KeyboardInterrupt:
        pass

if __name__ == "__main__":
    main()
