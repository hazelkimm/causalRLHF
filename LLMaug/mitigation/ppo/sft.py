import os
import json
from datasets import Dataset
from transformers import (
    AutoTokenizer,
    AutoModelForCausalLM,
    TrainingArguments,
    Trainer,
    DataCollatorForLanguageModeling,
    TrainerCallback
)
import torch
# from bitsandbytes.optim import Adam8bit

# Prevent CUDA memory fragmentation
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"

# === Config ===
MODEL_NAME = "openlm-research/open_llama_3b"
DATA_PATH = "sharegpt.json"  # prompt-response json
OUTPUT_DIR = "./sft"

# === Load data ===
with open(DATA_PATH, "r", encoding="utf-8") as f:
    raw_data = json.load(f)
dataset = Dataset.from_list(raw_data)

# === Tokenizer ===
tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME, trust_remote_code=True)
tokenizer.pad_token = tokenizer.eos_token

# === Format: Combine prompt and response
def format_example(example):
    prompt = example["prompt"].strip()
    response = example["response"].strip()
    example["text"] = f"{prompt}\n\n{response}{tokenizer.eos_token}"
    return example
dataset = dataset.map(format_example)

# === Tokenize
def tokenize(example):
    return tokenizer(
        example["text"],
        truncation=True,
        padding="max_length",
        max_length=512,
        return_token_type_ids=False 
    )
tokenized_dataset = dataset.map(tokenize, remove_columns=["prompt", "response", "text"])

# === Train/validation split
split_dataset = tokenized_dataset.train_test_split(test_size=0.05, seed=42)
train_dataset = split_dataset["train"]
eval_dataset = split_dataset["test"]

# === Load model
model = AutoModelForCausalLM.from_pretrained(
    MODEL_NAME,
    device_map="auto",                 
    torch_dtype="auto",
    trust_remote_code=True
)
# model.gradient_checkpointing_enable()

# === Callback to detect NaN during training
class CheckNaNCallback(TrainerCallback):
    def on_step_end(self, args, state, control, **kwargs):
        for name, param in kwargs["model"].named_parameters():
            if torch.isnan(param).any():
                raise RuntimeError(f"NaN detected in parameter: {name}")

# === Optimizer
# optimizer = Adam8bit(model.parameters(), lr=5e-6)

# === TrainingArguments
training_args = TrainingArguments(
    output_dir=OUTPUT_DIR,
    per_device_train_batch_size=4,
    per_device_eval_batch_size=4,
    evaluation_strategy="steps",
    eval_steps=5000,
    # logging_steps=5000,
    save_steps=5000,
    save_total_limit=2,
    num_train_epochs=2,
    learning_rate=5e-6,
    weight_decay=0.01,
    warmup_ratio=0.1,
    fp16=False,
    bf16=True,  # bfloat16 사용
    dataloader_num_workers=4,
    max_grad_norm=1.0,
    gradient_accumulation_steps = 4,
    optim="adamw_torch_fused",
    logging_dir=os.path.join(OUTPUT_DIR, "logs"),
    logging_strategy="steps",
    logging_steps=10,  
    report_to="tensorboard",
    save_safetensors=True
)

# === Data collator
data_collator = DataCollatorForLanguageModeling(tokenizer=tokenizer, mlm=False)

# === Initialize Trainer
trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=train_dataset,
    eval_dataset=eval_dataset,
    tokenizer=tokenizer,
    data_collator=data_collator,
    callbacks=[CheckNaNCallback],
)

# === Start training
trainer.train()

# === Save model
trainer.save_model(OUTPUT_DIR)
tokenizer.save_pretrained(OUTPUT_DIR)
