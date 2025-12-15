# train_from_scratch.py
import os
from datasets import load_dataset
from transformers import (
    Trainer,
    TrainingArguments,
    GPT2Config,
    GPT2LMHeadModel,
    GPT2TokenizerFast,
    DataCollatorForLanguageModeling,
)

# ---------- Config ----------
TOKENIZER_DIR = "tokenizer"              # created by train_tokenizer.py
DATA_PATH = "data/instructions.jsonl"
OUTPUT_DIR = "models/scratch-python-slm"

MAX_LENGTH = 256
BATCH_SIZE = 4           # reduce to 1 or 2 if memory is low
EPOCHS = 6
LEARNING_RATE = 5e-4

# Tiny model hyperparameters (safe for CPU; you can tweak later)
N_LAYER = 4
N_HEAD = 4
N_EMBD = 256
# ----------------------------

os.makedirs(OUTPUT_DIR, exist_ok=True)

def main():
    # 1) Load tokenizer
    tokenizer = GPT2TokenizerFast.from_pretrained(
        TOKENIZER_DIR,
        unk_token="<unk>",
        pad_token="<pad>",
        bos_token="<s>",
        eos_token="</s>",
    )

    # IMPORTANT: enforce max_length so truncation works
    tokenizer.model_max_length = MAX_LENGTH

    # 2) Load dataset and turn into text samples
    raw = load_dataset("json", data_files=DATA_PATH, split="train")

    def to_text(ex):
        instr = ex.get("instruction", "")
        inp = ex.get("input", "")
        out = ex.get("output", "")
        text = (
            f"### Instruction:\n{instr}\n\n"
            f"### Input:\n{inp}\n\n"
            f"### Response:\n{out}\n"
        )
        return {"text": text}

    ds = raw.map(to_text, remove_columns=raw.column_names)

    def tokenize_fn(batch):
        return tokenizer(
            batch["text"],
            truncation=True,
            max_length=MAX_LENGTH,
            padding="max_length",
        )

    tokenized = ds.map(tokenize_fn, batched=True, remove_columns=ds.column_names)
    tokenized.set_format(type="torch", columns=["input_ids", "attention_mask"])

    # 3) Build GPT2 config from scratch
    vocab_size = len(tokenizer)
    config = GPT2Config(
        vocab_size=vocab_size,
        n_positions=MAX_LENGTH,
        n_ctx=MAX_LENGTH,
        n_embd=N_EMBD,
        n_layer=N_LAYER,
        n_head=N_HEAD,
        bos_token_id=tokenizer.bos_token_id,
        eos_token_id=tokenizer.eos_token_id,
        pad_token_id=tokenizer.pad_token_id,
    )

    print("Model config:", config)

    model = GPT2LMHeadModel(config)

    # 4) Data collator: standard causal LM (labels = input_ids)
    data_collator = DataCollatorForLanguageModeling(
        tokenizer=tokenizer,
        mlm=False,
    )

    # 5) Training args
    training_args = TrainingArguments(
        output_dir=OUTPUT_DIR,
        overwrite_output_dir=True,
        num_train_epochs=EPOCHS,
        per_device_train_batch_size=BATCH_SIZE,
        gradient_accumulation_steps=1,
        learning_rate=LEARNING_RATE,
        fp16=False,  # CPU
        logging_steps=10,
        save_steps=200,
        save_total_limit=2,
        remove_unused_columns=False,
        report_to=[],  # no wandb
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=tokenized,
        data_collator=data_collator,
    )

    print("Starting training...")
    trainer.train()

    print("Saving model and tokenizer to", OUTPUT_DIR)
    trainer.save_model(OUTPUT_DIR)
    tokenizer.save_pretrained(OUTPUT_DIR)

if __name__ == "__main__":
    main()
