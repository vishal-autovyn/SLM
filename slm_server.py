# slm_server.py
#
# Minimal FastAPI server for your local SLM.
# - Tries to load a locally-saved model at models/scratch-python-slm
# - If model not found, uses a small deterministic fallback fixer
# - Exposes POST /suggest with request JSON: { code_context, intent, max_tokens, ... }
#
# Run: python slm_server.py
# Or: uvicorn slm_server:app --reload --host 0.0.0.0 --port 8000

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from typing import Optional, List, Dict
import os
import traceback

app = FastAPI(title="Local SLM Server (dev)")

MODEL_DIR = "models/scratch-python-slm"

# Request/response models
class SuggestRequest(BaseModel):
    code_context: str
    cursor_line: Optional[int] = None
    cursor_col: Optional[int] = None
    intent: Optional[str] = "complete"  # 'complete' | 'fix'
    max_tokens: Optional[int] = 200

class SuggestResponse(BaseModel):
    suggestion: str
    sources: List[str] = []
    warnings: List[str] = []

# Try to load model if present
MODEL_AVAILABLE = False
_model = None
_tokenizer = None
_device = "cpu"

try:
    if os.path.isdir(MODEL_DIR):
        from transformers import GPT2TokenizerFast, GPT2LMHeadModel
        import torch

        _tokenizer = GPT2TokenizerFast.from_pretrained(MODEL_DIR, use_fast=True)
        _device = "cuda" if torch.cuda.is_available() else "cpu"
        _model = GPT2LMHeadModel.from_pretrained(MODEL_DIR).to(_device)
        _model.eval()
        MODEL_AVAILABLE = True
        print(f"[SLM] Loaded model from {MODEL_DIR} on {_device}")
    else:
        print(f"[SLM] No model directory found at {MODEL_DIR}; server will use fallback logic.")
except Exception as e:
    print("[SLM] Exception while loading model; falling back to deterministic fixer.")
    traceback.print_exc()
    MODEL_AVAILABLE = False
    _model = None
    _tokenizer = None

# Simple deterministic fixer (fallback) — small, safe replacements for demo/testing.
def fallback_fix(code: str, intent: str) -> str:
    # Quick heuristics for common insecure patterns (very small and conservative)
    if "subprocess.run" in code and "shell=True" in code:
        # replace with shlex.split usage
        return code.replace("subprocess.run(cmd, shell=True)", "import shlex\nargs = shlex.split(cmd)\nsubprocess.run(args)")
    if "f\"SELECT" in code or "f'SELECT" in code:
        # naive SQL f-string replacement - only for demonstration; may need manual edit
        import re
        new = re.sub(r"f[\"']SELECT(.*)=[\"']\\{([^}]+)\\}[\"']",
                     r"\"SELECT\\1 = %s\"", code)
        # if substitution didn't change, provide the canonical fix for our typical example
        if new == code:
            return code.replace("query = f\"SELECT * FROM users WHERE name = '{name}'\"", 
                                "query = \"SELECT * FROM users WHERE name = %s\"\n    cur = conn.cursor()\n    cur.execute(query, (name,))")
        return new
    # default hint
    return "# (mock) No automated fix found. Consider using parameterized queries or a secure alternative.\n" + code

# If model available, helper to generate via model
def model_generate(prompt: str, max_new_tokens: int = 200) -> str:
    global _model, _tokenizer, _device
    try:
        inputs = _tokenizer(prompt, return_tensors="pt", truncation=True, max_length=_tokenizer.model_max_length)
        input_ids = inputs["input_ids"].to(_device)
        attention_mask = inputs.get("attention_mask", None)
        if attention_mask is not None:
            attention_mask = attention_mask.to(_device)
        with torch.no_grad():
            out = _model.generate(
                input_ids=input_ids,
                attention_mask=attention_mask,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                pad_token_id=_model.config.pad_token_id if hasattr(_model.config, "pad_token_id") else None,
            )
        full = _tokenizer.decode(out[0], skip_special_tokens=True)
        # remove the prompt prefix if present
        if full.startswith(prompt):
            continuation = full[len(prompt):].lstrip("\n")
        else:
            continuation = full
        return continuation
    except Exception as e:
        print("[SLM] model_generate failed:", e)
        traceback.print_exc()
        raise

@app.post("/suggest", response_model=SuggestResponse)
async def suggest(req: SuggestRequest):
    try:
        code = req.code_context or ""
        intent = req.intent or "complete"
        max_tokens = req.max_tokens or 200

        # If we have a model: build prompt and generate
        if MODEL_AVAILABLE and _model is not None and _tokenizer is not None:
            # use the same prompt format as training
            prompt = f"### Instruction:\n"
            if intent == "fix":
                prompt += "Fix the following insecure Python code; return only corrected code.\n\n"
            else:
                prompt += "Provide a secure Python suggestion for the following context.\n\n"
            prompt += f"### Input:\n{code}\n\n### Response:\n"
            try:
                suggestion = model_generate(prompt, max_new_tokens=max_tokens)
            except Exception:
                # fallback to deterministic fixer if generation fails
                suggestion = fallback_fix(code, intent)
            return SuggestResponse(suggestion=suggestion, sources=[], warnings=[])

        # Model not available -> deterministic fallback
        suggestion = fallback_fix(code, intent)
        return SuggestResponse(suggestion=suggestion, sources=[], warnings=["fallback"])

    except Exception as e:
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=str(e))


if __name__ == "__main__":
    import uvicorn
    print("Starting SLM server on http://0.0.0.0:8000 ...")
    uvicorn.run("slm_server:app", host="0.0.0.0", port=8000, reload=False)
