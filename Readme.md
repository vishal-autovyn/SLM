# Tiny Python SLM (trained from scratch on CPU)

This repo shows a **minimal Small Language Model (SLM)** for Python security,
trained **from scratch** (no base model) on CPU using Hugging Face Transformers.

It is NOT a production model, but a proof-of-concept to:
- train your own tokenizer,
- build a tiny GPT-style model,
- train it on a `bad -> good` Python security dataset,
- run inference to get secure code fixes.

## Setup

```bash
python -m venv venv
# On Windows:
#   venv\Scripts\activate
# On macOS/Linux:
#   source venv/bin/activate

pip install --upgrade pip
pip install -r requirements.txt
