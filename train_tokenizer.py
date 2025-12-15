# train_tokenizer.py
from tokenizers import ByteLevelBPETokenizer
import glob
import os

def train_tokenizer(
    data_glob: str = "data/**/*.jsonl",
    vocab_size: int = 8000,
    out_dir: str = "tokenizer",
):
    os.makedirs(out_dir, exist_ok=True)
    files = glob.glob(data_glob, recursive=True)
    if not files:
        raise RuntimeError(f"No data files found for pattern: {data_glob}")

    tokenizer = ByteLevelBPETokenizer()
    tokenizer.train(
        files=files,
        vocab_size=vocab_size,
        min_frequency=1,
        special_tokens=["<s>", "</s>", "<pad>", "<unk>", "<mask>"],
    )

    tokenizer.save_model(out_dir)
    print(f"Tokenizer trained and saved to: {out_dir}")

if __name__ == "__main__":
    train_tokenizer()
