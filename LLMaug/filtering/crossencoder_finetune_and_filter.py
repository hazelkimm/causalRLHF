# crossencoder_finetune_and_filter.py

import os
import json
import torch
from tqdm import tqdm
import pandas as pd
from datasets import Dataset
from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
    TrainingArguments,
    Trainer,
    DataCollatorWithPadding
)
from torch import nn

# ---------------------- #
# Configuration
# ---------------------- #
CONTENT_FIXED_DATA = "../model/augmentation/augmented_data_target_bin_full_content_fixed.jsonl"
LENGTH_FIXED_DATA = "../model/augmentation/augmented_data_target_bin_length_fixed.jsonl"

MODEL_NAME = "sentence-transformers/all-mpnet-base-v2"
SAVE_DIR = "crossencoder_finetuned"
OUTPUT_DIR = "crossencoder_filtered"
NUM_EPOCHS = 3
BATCH_SIZE = 32
LR = 2e-5
MAX_LENGTH = 512
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

os.makedirs(SAVE_DIR, exist_ok=True)
os.makedirs(OUTPUT_DIR, exist_ok=True)

# ---------------------- #
# Data loading
# ---------------------- #
def load_jsonl(file_path):
    with open(file_path, "r", encoding="utf-8") as f:
        return [json.loads(line) for line in f]

def prepare_datasets():
    print("[+] Loading Content-fixed examples...")
    content_fixed = load_jsonl(CONTENT_FIXED_DATA)

    print("[+] Loading Length-fixed examples...")
    length_fixed = load_jsonl(LENGTH_FIXED_DATA)

    # Content-fixed → label = 1.0
    content_pairs = [{"text1": str(x["original_response"]), "text2": str(x["augmented_response"]), "label": 1.0}
                     for x in content_fixed]
    # Length-fixed → label = 0.0
    length_pairs = [{"text1": str(x["original_response"]), "text2": str(x["augmented_response"]), "label": 0.0}
                    for x in length_fixed]

    train_pairs = content_pairs + length_pairs
    
    print(f"[✓] Total training examples: {len(train_pairs)}")
    
    train_pairs = [
        {
            "text1": str(pair["text1"]),
            "text2": str(pair["text2"]),
            "label": pair["label"],
        }
        for pair in train_pairs
    ]

    dataset = Dataset.from_list(train_pairs)
    dataset = dataset.train_test_split(test_size=0.05, seed=42)
    
    return dataset["train"], dataset["test"], content_fixed, length_fixed

# ---------------------- #
# Trainer with BCE loss
# ---------------------- #
class CustomTrainer(Trainer):
    def compute_loss(self, model, inputs, return_outputs=False, **kwargs):
        labels = inputs.pop("labels")
        outputs = model(**inputs)
        logits = outputs.logits.squeeze()
        loss = nn.BCEWithLogitsLoss()(logits, labels.float())
        return (loss, outputs) if return_outputs else loss

# ---------------------- #
# Fine-tuning Function
# ---------------------- #
def train_model():
    train_dataset, eval_dataset, _, _ = prepare_datasets()
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

    def preprocess(batch):
        return tokenizer(batch["text1"], batch["text2"],
                         padding="max_length", truncation="longest_first", max_length=MAX_LENGTH)

    train_dataset = train_dataset.map(preprocess, batched=True)
    eval_dataset = eval_dataset.map(preprocess, batched=True)

    train_dataset = train_dataset.rename_column("label", "labels")
    eval_dataset = eval_dataset.rename_column("label", "labels")
    train_dataset.set_format("torch", columns=["input_ids", "attention_mask", "labels"])
    eval_dataset.set_format("torch", columns=["input_ids", "attention_mask", "labels"])

    model = AutoModelForSequenceClassification.from_pretrained(MODEL_NAME, num_labels=1).to(DEVICE)
    training_args = TrainingArguments(
        output_dir=SAVE_DIR,
        evaluation_strategy="epoch",
        save_strategy="epoch",
        learning_rate=LR,
        per_device_train_batch_size=BATCH_SIZE,
        per_device_eval_batch_size=BATCH_SIZE,
        num_train_epochs=NUM_EPOCHS,
        weight_decay=0.01,
        load_best_model_at_end=True,
        metric_for_best_model="eval_loss",
        greater_is_better=False,
        fp16=True,
        save_total_limit=1,
        report_to="none",
    )

    trainer = CustomTrainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        tokenizer=tokenizer,
        data_collator=DataCollatorWithPadding(tokenizer),
    )

    trainer.train()
    model.save_pretrained(SAVE_DIR)
    tokenizer.save_pretrained(SAVE_DIR)
    print(f"[✓] Fine-tuned CrossEncoder saved at {SAVE_DIR}")

# ---------------------- #
# Inference / Filtering
# ---------------------- #
def predict_and_filter(input_data, save_path, mode):
    tokenizer = AutoTokenizer.from_pretrained(SAVE_DIR)
    model = AutoModelForSequenceClassification.from_pretrained(SAVE_DIR).to(DEVICE)
    model.eval()

    batch_size = 256
    scores = []
    questions = [str(x.get("original_response", "")).strip() for x in input_data]
    responses = [str(x.get("augmented_response", "")).strip() for x in input_data]

    for i in tqdm(range(0, len(questions), batch_size), desc=f"Predicting {mode}"):
        batch_questions = questions[i:i+batch_size]
        batch_responses = responses[i:i+batch_size]

        valid = [(q, r) for q, r in zip(batch_questions, batch_responses) if q and r]
        if not valid:
            continue

        qs, rs = zip(*valid)
        inputs = tokenizer(list(qs), list(rs), return_tensors="pt", padding=True,
                           truncation=True, max_length=MAX_LENGTH).to(DEVICE)

        with torch.no_grad():
            logits = model(**inputs).logits.squeeze()
            probs = torch.sigmoid(logits).cpu().numpy()
            scores.extend(probs.tolist())

    # Filtering
    filtered = []
    for idx, score in enumerate(scores):
        if mode == "content" and score >= 0.5:
            filtered.append(input_data[idx])
        elif mode == "length" and score < 0.5:
            filtered.append(input_data[idx])

    print(f"[✓] {mode}-fixed: {len(filtered)} examples after filtering")

    with open(save_path, "w", encoding="utf-8") as f:
        for item in filtered:
            f.write(json.dumps(item, ensure_ascii=False) + "\n")

# ---------------------- #
# Main Entry Point
# ---------------------- #
if __name__ == "__main__":
    # Step 1: Skip training if already done
    train_model()

    # Step 2: Load data and filter
    _, _, content_fixed, length_fixed = prepare_datasets()

    predict_and_filter(content_fixed, os.path.join(OUTPUT_DIR, "filtered_content_fixed.jsonl"), mode="content")
    predict_and_filter(length_fixed, os.path.join(OUTPUT_DIR, "filtered_length_fixed.jsonl"), mode="length")

    print("[🚀] Inference complete.")


