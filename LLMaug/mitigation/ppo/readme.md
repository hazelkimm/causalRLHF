# 🧠 Supervised Fine-Tuning (SFT) Pipeline

This directory provides preprocessing and training scripts for **Supervised Fine-Tuning (SFT)**.  
It enables fine-tuning OpenLLaMA or similar LLMs on ShareGPT-style data with a complete workflow.

---

## 📁 File Overview

### 1. `sharegpt.py`

**Purpose:**  
Converts the original ShareGPT dataset (`ShareGPT_V3_unfiltered_cleaned_split.json`) into a format suitable for SFT training (prompt-response pairs).

**How it works:**

- `"from": "human"` → used as the **prompt**
- `"from": "gpt"` → used as the **response**
- Each prompt-response message pair is formatted into one training sample
- Output: `sharegpt.json` (used for SFT input)

---

### 2. `sft.py` – Supervised Fine-Tuning Training Script

This script fine-tunes the OpenLLaMA model using HuggingFace Transformers on ShareGPT-formatted prompt-response data.

---

## ⚙️ Key Components

### 1. CUDA Optimization

Avoid CUDA memory fragmentation by setting the environment variable:

```bash
PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True"
```

---

### 2. Data Loading & Preprocessing

- Loads `sharegpt.json` and converts it into a `datasets.Dataset`
- Each example is formatted using a `format_example()` function:

```
Prompt: <prompt text>
Response: <response text>
```

- Uses tokenizer to tokenize text with padding and truncation (up to 512 tokens)

---

### 3. Dataset Split

- Splits the full dataset into 95% for training and 5% for evaluation using:

```python
dataset.train_test_split(test_size=0.05)
```

---

### 4. Model & Tokenizer

- Loads `openlm-research/open_llama_3b` and the matching tokenizer with:

```python
AutoModelForCausalLM.from_pretrained(
    "openlm-research/open_llama_3b",
    trust_remote_code=True
)
```

- Sets tokenizer padding token to EOS to avoid padding issues:

```python
tokenizer.pad_token = tokenizer.eos_token
```

---

### 5. NaN Detection Callback

Implements a custom `TrainerCallback` to detect NaNs during training:

```python
class CheckNaNCallback(TrainerCallback):
    def on_step_end(...):
        if has_nan(model.parameters()):
            raise ValueError("NaN detected!")
```

---

### 6. Training Arguments

```python
TrainingArguments(
    per_device_train_batch_size=4,
    per_device_eval_batch_size=4,
    evaluation_strategy="steps",
    eval_steps=5000,
    num_train_epochs=2,
    learning_rate=5e-6,
    logging_steps=10,
    gradient_accumulation_steps=4,
    optim="adamw_torch_fused",
    bf16=True,
    max_grad_norm=1.0,
    save_strategy="steps",
    save_steps=5000,
    save_total_limit=2,
    output_dir="./outputs",
    save_safetensors=True
)
```

---

### 7. Data Collator

- Uses `DataCollatorForLanguageModeling` with `mlm=False` for causal LM training:

```python
DataCollatorForLanguageModeling(tokenizer=tokenizer, mlm=False)
```

---

### 8. Trainer Initialization & Training

```python
trainer = Trainer(
    model=model,
    tokenizer=tokenizer,
    args=training_args,
    train_dataset=train_dataset,
    eval_dataset=eval_dataset,
    data_collator=collator,
    callbacks=[CheckNaNCallback()]
)

trainer.train()
```

---

### 9. Model & Tokenizer Saving

After training completes:

```python
trainer.save_model(output_dir)
tokenizer.save_pretrained(output_dir)
```

---

## 📤 Output Artifacts

- `./outputs/` — fine-tuned model and tokenizer
- `./logs/` — training logs (compatible with TensorBoard)
- `./checkpoints/` — model checkpoints saved every 5000 steps

---

## 🧪 Evaluation

- Evaluation automatically runs during training (`eval_steps=5000`)
- You can also manually run:

```python
trainer.evaluate()
```

Or use the model for inference with `pipeline()` or `model.generate()`.

---
