import os
import random
import json
import numpy as np
import torch
import pandas as pd
import scipy.stats
from datasets import load_dataset, Dataset
from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
    TrainingArguments,
    Trainer,
    AutoConfig,
    TrainerCallback,
)
from peft import get_peft_model, LoraConfig, TaskType
from torch.nn import MarginRankingLoss
from tqdm import tqdm
from torch.utils.data import default_collate


def pairwise_collator(features):
    return default_collate(features)


class StepPrinterCallback(TrainerCallback):
    def on_step_end(self, args, state, control, **kwargs):
        print(f"[Trainer] step {state.global_step}")


# Function to check trainable parameters
def check_trainable_params(model):
    total_params = 0
    trainable_params = 0
    print("Trainable parameters:")
    for name, param in model.named_parameters():
        total_params += param.numel()
        if param.requires_grad:
            trainable_params += param.numel()
            print(f"  {name} | shape: {param.shape}")
    print(f"Total params: {total_params:,}")
    print(f"Trainable params: {trainable_params:,} ({100 * trainable_params / total_params:.2f}%)\n")


# ------------------- Settings (Argument Parsing part omitted) -------------------
# These can be replaced with args values
BASE_MODEL   = "weqweasdas/hh_rlhf_rm_open_llama_3b"
OUTPUT_DIR   = "lora/single_rm_all"
EPOCHS       = 3
BATCH_SIZE   = 2
LEARNING_RATE= 1e-5
SEED         = 42
MAX_LENGTH   = 512
DEVICE       = "cuda" if torch.cuda.is_available() else "cpu"


# Function to load data (same as before)
def load_jsonl(path):
    records = []
    with open(path, 'r', encoding='utf-8') as f:
        for line in f:
            try:
                records.append(json.loads(line))
            except:
                continue
    return Dataset.from_list(records)


print("Loading training data...")
dataset = load_jsonl("/your/path/to/final_openllama_all.jsonl")  
split = dataset.train_test_split(test_size=0.05, seed=SEED)
train_ds = split['train']
eval_ds  = split['test']

tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL)
if tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.eos_token


def preprocess(ex):
    c = tokenizer(ex['prompt'], ex['chosen'],
                  truncation=True, padding='max_length', max_length=MAX_LENGTH)
    r = tokenizer(ex['prompt'], ex['rejected'],
                  truncation=True, padding='max_length', max_length=MAX_LENGTH)
    return {
        'input_ids_chosen': c['input_ids'],
        'attention_mask_chosen': c['attention_mask'],
        'input_ids_rejected': r['input_ids'],
        'attention_mask_rejected': r['attention_mask'],
    }


print("Tokenizing and preprocessing...")
train_ds = train_ds.map(preprocess, remove_columns=['prompt', 'chosen', 'rejected'])
eval_ds  = eval_ds.map(preprocess,  remove_columns=['prompt', 'chosen', 'rejected'])
train_ds.set_format(type='torch')
eval_ds.set_format(type='torch')


class PairwiseRM(torch.nn.Module):
    def __init__(self, base_model):
        super().__init__()
        self.model = AutoModelForSequenceClassification.from_pretrained(
            base_model, num_labels=1, torch_dtype=torch.bfloat16
        )
        lora_cfg = LoraConfig(
            r=16,
            lora_alpha=32,
            target_modules=['q_proj', 'v_proj', 'k_proj'],
            lora_dropout=0.01,
            bias='none',
            task_type=TaskType.SEQ_CLS,
        )
        self.model = get_peft_model(self.model, lora_cfg)
        self.lora_config = lora_cfg  # Save config


    def forward(self, input_ids_chosen, attention_mask_chosen,
                    input_ids_rejected, attention_mask_rejected):
        input_ids_chosen = input_ids_chosen.to(DEVICE)
        attention_mask_chosen = attention_mask_chosen.to(DEVICE)
        input_ids_rejected = input_ids_rejected.to(DEVICE)
        attention_mask_rejected = attention_mask_rejected.to(DEVICE)

        sc = self.model(
            input_ids=input_ids_chosen,
            attention_mask=attention_mask_chosen
        ).logits.squeeze(-1)
        sr = self.model(
            input_ids=input_ids_rejected,
            attention_mask=attention_mask_rejected
        ).logits.squeeze(-1)
        return sc, sr


class PairwiseTrainer(Trainer):
    def compute_loss(self, model, inputs, return_outputs=False):
        sc, sr = model(
            inputs['input_ids_chosen'], inputs['attention_mask_chosen'],
            inputs['input_ids_rejected'], inputs['attention_mask_rejected']
        )
        target = torch.ones_like(sc)
        loss = MarginRankingLoss()(sc, sr, target)
        if return_outputs:
            return loss, torch.stack([sc, sr], dim=1)
        return loss

    def prediction_step(self, model, inputs, prediction_loss_only=False, ignore_keys=None):
        loss, preds = self.compute_loss(model, inputs, return_outputs=True)
        return (loss.detach(), preds.detach(), None)


def compute_metrics(p):
    preds = torch.tensor(p.predictions)
    sc, sr = preds[:,0], preds[:,1]
    acc = (sc > sr).float().mean().item()
    return {'accuracy': acc}


def save_model_and_config(model, tokenizer, output_dir):
    # Save LoRA config (if necessary)
    model_to_save = model.model
    if hasattr(model, "lora_config"):
        print(f"Saving LoRA config: {model.lora_config}")
        lora_cfg_dict = model.lora_config.to_dict()
        os.makedirs(output_dir, exist_ok=True)
        with open(os.path.join(output_dir, "lora_config.json"), "w", encoding="utf-8") as f:
            json.dump(lora_cfg_dict, f, indent=2, ensure_ascii=False)

    print(f"Saving model to {output_dir} ...")
    model_to_save.save_pretrained(output_dir)
    tokenizer.save_pretrained(output_dir)


def main():
    print("Initializing model and trainer...")
    rm = PairwiseRM(BASE_MODEL).to(DEVICE)

    check_trainable_params(rm)

    training_args = TrainingArguments(
        output_dir=OUTPUT_DIR,
        num_train_epochs=EPOCHS,
        per_device_train_batch_size=BATCH_SIZE,
        per_device_eval_batch_size=BATCH_SIZE,
        learning_rate=LEARNING_RATE,
        bf16=True,
        evaluation_strategy='steps',
        eval_steps=10000,
        save_steps=10000,
        save_total_limit=2,
        logging_steps=50,
        logging_first_step=True,
        load_best_model_at_end=True,
        metric_for_best_model='eval_loss',
        greater_is_better=False,
        disable_tqdm=False,
        gradient_accumulation_steps=4,
    )

    trainer = PairwiseTrainer(
        model=rm,
        args=training_args,
        train_dataset=train_ds,
        eval_dataset=eval_ds,
        tokenizer=tokenizer,
        data_collator=pairwise_collator,
        compute_metrics=compute_metrics,
        callbacks=[StepPrinterCallback],
    )

    print("Starting training...")
    trainer.train()
    save_model_and_config(rm, tokenizer, OUTPUT_DIR)
    print(f"Model and config saved to {OUTPUT_DIR}")

if __name__ == "__main__":
    main()
