import os
import json
from datasets import Dataset
from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
    TrainingArguments,
    Trainer,
    AutoConfig
)
from torch.nn import MarginRankingLoss
import torch
from torch import nn
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import DataLoader
from tqdm import tqdm
import torch
# print("Visible GPUs:", torch.cuda.device_count())
# print("Current device:", torch.cuda.current_device())

# --- Directory & Environment Setup ---
os.makedirs(".cache", exist_ok=True)
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "max_split_size_mb:32"
os.environ["TOKENIZERS_PARALLELISM"] = "false"

# --- Hyperparameters ---
DATA_PATH = "../model/identifying/output/final_openllama_content.jsonl"
MODEL_NAME = "weqweasdas/hh_rlhf_rm_open_llama_3b"
SAVE_PATH = "new/weq_openllama3b_finetuned_content"
BATCH_SIZE = 1
NUM_EPOCHS = 3
LEARNING_RATE = 1e-5

# --- Load Dataset ---
def load_data(path):
    with open(path, "r", encoding="utf-8") as f:
        data = [json.loads(line) for line in f]
    return Dataset.from_list(data)

dataset = load_data(DATA_PATH).train_test_split(test_size=0.05, seed=42)
train_dataset, eval_dataset = dataset["train"], dataset["test"]

# --- Tokenizer ---
tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
if tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.eos_token

# --- Preprocessing ---
def preprocess(example):
    chosen = tokenizer(example["prompt"], example["chosen"], padding="max_length", truncation=True, max_length=512)
    rejected = tokenizer(example["prompt"], example["rejected"], padding="max_length", truncation=True, max_length=512)
    return {
        "input_ids_chosen": chosen["input_ids"],
        "attention_mask_chosen": chosen["attention_mask"],
        "input_ids_rejected": rejected["input_ids"],
        "attention_mask_rejected": rejected["attention_mask"],
    }

train_dataset = train_dataset.map(
    preprocess,
    load_from_cache_file=True,
    cache_file_name="./.cache/preprocessed_train.arrow"
)
eval_dataset = eval_dataset.map(
    preprocess,
    load_from_cache_file=True,
    cache_file_name="./.cache/preprocessed_eval.arrow"
)

train_dataset = train_dataset.remove_columns(["prompt", "chosen", "rejected"])
eval_dataset = eval_dataset.remove_columns(["prompt", "chosen", "rejected"])
train_dataset.set_format(type="torch")
eval_dataset.set_format(type="torch")

# --- Collator ---
def pairwise_data_collator(batch):
    return {
        "input_ids_chosen": pad_sequence([x["input_ids_chosen"] for x in batch], batch_first=True, padding_value=tokenizer.pad_token_id),
        "attention_mask_chosen": pad_sequence([x["attention_mask_chosen"] for x in batch], batch_first=True, padding_value=0),
        "input_ids_rejected": pad_sequence([x["input_ids_rejected"] for x in batch], batch_first=True, padding_value=tokenizer.pad_token_id),
        "attention_mask_rejected": pad_sequence([x["attention_mask_rejected"] for x in batch], batch_first=True, padding_value=0),
    }

# --- Model ---
class PairwiseRM(nn.Module):
    def __init__(self, model_name):
        super().__init__()
        self.model = AutoModelForSequenceClassification.from_pretrained(
            model_name,
            num_labels=1,
            torch_dtype=torch.bfloat16
        )
        self.model.resize_token_embeddings(len(tokenizer))

    def forward(self, input_ids_chosen, attention_mask_chosen, input_ids_rejected, attention_mask_rejected):
        # print(f"[DEBUG] device = {next(self.model.parameters()).device}")
        # print(f"[DEBUG] input_ids_chosen device = {input_ids_chosen.device}")

        device = next(self.model.parameters()).device 
        input_ids_chosen = input_ids_chosen.to(device)
        attention_mask_chosen = attention_mask_chosen.to(device)
        input_ids_rejected = input_ids_rejected.to(device)
        attention_mask_rejected = attention_mask_rejected.to(device)

        chosen_scores = self.model(input_ids=input_ids_chosen, attention_mask=attention_mask_chosen).logits.squeeze(-1)
        rejected_scores = self.model(input_ids=input_ids_rejected, attention_mask=attention_mask_rejected).logits.squeeze(-1)
        return chosen_scores, rejected_scores


rm_model = PairwiseRM(MODEL_NAME)

# --- Trainer ---
from transformers import Trainer
from torch.nn import MarginRankingLoss
import torch

# --- Custom Trainer for Pairwise Loss ---
class PairwiseTrainer(Trainer):
    def compute_loss(self, model, inputs, return_outputs=False, **kwargs):
        # Move all tensors to the same device as the model
        device = next(model.parameters()).device
        for k, v in inputs.items():
            if isinstance(v, torch.Tensor):
                inputs[k] = v.to(device)
                
        # rank = int(os.environ.get("LOCAL_RANK", 0))
        # print(f"[RANK {rank}] model.device = {device}, input.device = {inputs['input_ids_chosen'].device}")


        # Forward pass
        score_chosen, score_rejected = model(
            inputs["input_ids_chosen"],
            inputs["attention_mask_chosen"],
            inputs["input_ids_rejected"],
            inputs["attention_mask_rejected"],
        )

        # Pairwise margin ranking loss
        target = torch.ones_like(score_chosen)
        loss_fn = MarginRankingLoss(margin=0.5)
        loss = loss_fn(score_chosen, score_rejected, target)

        if return_outputs:
            preds = torch.stack([score_chosen, score_rejected], dim=1).detach()
            return loss, preds

        return loss


    def prediction_step(self, model, inputs, prediction_loss_only, ignore_keys=None):
        # Same device alignment for evaluation
        device = next(model.parameters()).device
        for k, v in inputs.items():
            if isinstance(v, torch.Tensor):
                inputs[k] = v.to(device)

        loss, preds = self.compute_loss(model, inputs, return_outputs=True)
        return (loss.detach(), preds, None)


# --- Metrics ---
def compute_metrics(eval_preds):
    preds = torch.tensor(eval_preds.predictions).detach().cpu() if isinstance(eval_preds.predictions, torch.Tensor) else torch.tensor(eval_preds.predictions)
    score_chosen, score_rejected = preds[:, 0], preds[:, 1]
    acc = (score_chosen > score_rejected).float().mean().item()
    return {"eval_pairwise_accuracy": acc}

# --- Manual Evaluation ---
def evaluate_rm_manual(model, dataset, batch_size=2):
    model.eval()
    chosen_scores, rejected_scores = [] , []
    loader = DataLoader(dataset, batch_size=batch_size, collate_fn=pairwise_data_collator)
    for batch in tqdm(loader, desc="Evaluating..."):
        with torch.no_grad():
            input_ids_chosen = batch["input_ids_chosen"].cuda()
            input_ids_rejected = batch["input_ids_rejected"].cuda()
            attention_mask_chosen = batch["attention_mask_chosen"].cuda()
            attention_mask_rejected = batch["attention_mask_rejected"].cuda()

            c = model.model(input_ids=input_ids_chosen, attention_mask=attention_mask_chosen).logits.squeeze(-1)
            r = model.model(input_ids=input_ids_rejected, attention_mask=attention_mask_rejected).logits.squeeze(-1)

            chosen_scores.extend(c.cpu().tolist())
            rejected_scores.extend(r.cpu().tolist())

    acc = (torch.tensor(chosen_scores) > torch.tensor(rejected_scores)).float().mean().item()
    print(f"\nManual Evaluation Accuracy: {acc:.4f}")
    return acc

# --- Training Args ---
training_args = TrainingArguments(
    output_dir=SAVE_PATH,
    per_device_train_batch_size=BATCH_SIZE,
    per_device_eval_batch_size=1,
    num_train_epochs=NUM_EPOCHS,
    learning_rate=LEARNING_RATE,
    bf16=True,
    ddp_find_unused_parameters=False,  
    evaluation_strategy="steps",
    eval_steps=10000,
    logging_steps=10000,
    save_strategy="steps",
    save_steps=10000,
    save_total_limit=2,
    gradient_accumulation_steps=2,
    eval_accumulation_steps=2,
    warmup_ratio=0.05,
    lr_scheduler_type="cosine",
    logging_dir=os.path.join(SAVE_PATH, "logs"),
    report_to="none",
    load_best_model_at_end=True,
    metric_for_best_model="eval_loss",      
    greater_is_better=False,
    disable_tqdm=False
)

# --- Trainer Init ---
trainer = PairwiseTrainer(
    model=rm_model,
    args=training_args,
    train_dataset=train_dataset,
    eval_dataset=eval_dataset,
    data_collator=pairwise_data_collator,
    tokenizer=tokenizer,
    compute_metrics=compute_metrics
)

# --- Manual Evaluation (before training) ---
# /evaluate_rm_manual(rm_model, eval_dataset, batch_size=2)

# --- Train ---
print("\nStarting training...")
trainer.train()
# trainer.train(resume_from_checkpoint="openllama_rm_finetuned_/checkpoint-106000")


# --- Evaluate Again
evaluate_rm_manual(rm_model, eval_dataset, batch_size=2)

# --- Save ---
trainer.save_model(SAVE_PATH)
tokenizer.save_pretrained(SAVE_PATH)
AutoConfig.from_pretrained(MODEL_NAME).save_pretrained(SAVE_PATH)
print(f"\nRM fine-tuned and saved to {SAVE_PATH}")
