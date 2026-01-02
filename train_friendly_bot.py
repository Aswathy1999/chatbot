# train_friendly_bot.py
import json
from pathlib import Path
from dataclasses import dataclass
from typing import Dict, List

import torch
from torch.utils.data import Dataset
from transformers import (
    AutoTokenizer,
    AutoModelForCausalLM,
    Trainer,
    TrainingArguments,
    DataCollatorWithPadding,
)

DATA_PATH = Path("data/friendly_dialogs.jsonl")
MODEL_NAME = "microsoft/DialoGPT-small"
OUTPUT_DIR = Path("models/friendly-bot")

SPECIAL_BOS = "<s>"
SPECIAL_EOS = "</s>"

class FriendlyDialogDataset(Dataset):
    def __init__(self, tokenizer, path: Path, max_len=256):
        self.examples = []
        self.tok = tokenizer
        self.max_len = max_len

        with path.open("r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                obj = json.loads(line)
                user = obj["input"].strip()
                bot = obj["response"].strip()

                # Build a single sequence: BOS User ... EOS FriendlyBot ... EOS
                user_prefix = "User: "
                bot_prefix  = "FriendlyBot: "

                text_user = f"{SPECIAL_BOS}{user_prefix}{user}{SPECIAL_EOS}"
                text_bot  = f"{bot_prefix}{bot}{SPECIAL_EOS}"
                full_text = text_user + text_bot

                enc = self.tok(
                    full_text,
                    truncation=True, max_length=max_len,
                    return_tensors="pt"
                )

                input_ids = enc["input_ids"][0]
                attention_mask = enc["attention_mask"][0]

                # Create labels where user part is masked to -100 so loss only on bot
                # Find split index where bot starts
                user_ids = self.tok(text_user, return_tensors="pt", truncation=True, max_length=max_len)["input_ids"][0]
                split_idx = user_ids.size(0)  # bot starts here

                labels = input_ids.clone()
                labels[:split_idx] = -100  # ignore user segment in loss

                self.examples.append({
                    "input_ids": input_ids,
                    "attention_mask": attention_mask,
                    "labels": labels
                })

    def __len__(self):
        return len(self.examples)

    def __getitem__(self, idx):
        return self.examples[idx]

@dataclass
class PadCollator:
    tokenizer: AutoTokenizer
    def __call__(self, features: List[Dict[str, torch.Tensor]]) -> Dict[str, torch.Tensor]:
        # pad input_ids and attention_mask
        batch = {}
        for key in ["input_ids", "attention_mask", "labels"]:
            tensors = [f[key] for f in features]
            if key == "labels":
                # pad labels with -100
                max_len = max(t.size(0) for t in tensors)
                padded = []
                for t in tensors:
                    pad_len = max_len - t.size(0)
                    if pad_len > 0:
                        t = torch.cat([t, torch.full((pad_len,), -100, dtype=torch.long)], dim=0)
                    padded.append(t)
                batch[key] = torch.stack(padded, dim=0)
            else:
                batch[key] = torch.nn.utils.rnn.pad_sequence(
                    tensors, batch_first=True, padding_value=self.tokenizer.pad_token_id
                )
        return batch

def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    # Ensure special tokens present
    added = tokenizer.add_special_tokens({"additional_special_tokens": [SPECIAL_BOS, SPECIAL_EOS]})
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    dataset = FriendlyDialogDataset(tokenizer, DATA_PATH)

    model = AutoModelForCausalLM.from_pretrained(MODEL_NAME)
    if added > 0:
        model.resize_token_embeddings(len(tokenizer))

    args = TrainingArguments(
        output_dir=str(OUTPUT_DIR),
        num_train_epochs=3,
        per_device_train_batch_size=4,
        gradient_accumulation_steps=2,
        learning_rate=5e-5,
        logging_steps=50,
        save_steps=500,
        save_total_limit=2,
        bf16=torch.cuda.is_available(),  # if supported
        fp16=not torch.cuda.is_available(),  # safe default on CPU often False
        evaluation_strategy="no",
        report_to=[],
    )

    trainer = Trainer(
        model=model,
        args=args,
        train_dataset=dataset,
        tokenizer=tokenizer,
        data_collator=PadCollator(tokenizer),
    )

    trainer.train()

    # Save final model & tokenizer
    model.save_pretrained(OUTPUT_DIR)
    tokenizer.save_pretrained(OUTPUT_DIR)
    print(f"Saved fine-tuned model to: {OUTPUT_DIR.resolve()}")

if __name__ == "__main__":
    main()
