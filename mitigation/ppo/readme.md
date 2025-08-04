# Supervised Fine-Tuning (SFT) Pipeline for RLHF Mitigation

This directory contains preprocessing and training scripts for supervised fine-tuning (SFT) of large language models (LLMs), such as OpenLLaMA, within the context of Reinforcement Learning from Human Feedback (RLHF) bias mitigation. The provided workflow enables preparation of prompt-response data and subsequent model training, tailored to mitigate undesired model behaviors using supervised learning techniques.

---

## File Overview

### 1. `sharegpt.py`

**Objective:**  
To preprocess the original ShareGPT dataset and convert it into prompt-response pairs suitable for supervised fine-tuning.

**Methodology:**  
The script processes the `ShareGPT_V3_unfiltered_cleaned_split.json` dataset, extracting messages where `"from": "human"` as prompts and `"from": "gpt"` as responses. Each prompt-response message pair is formatted as a distinct training sample. The output is a file named `sharegpt.json`, which serves as the input for subsequent fine-tuning procedures.

---

### 2. `sft.py`

**Objective:**  
To perform supervised fine-tuning of the OpenLLaMA model using the processed prompt-response data.

**Methodology:**  
This script utilizes the HuggingFace Transformers library to fine-tune the LLM on the ShareGPT-formatted data. The workflow includes data loading, tokenization, dataset splitting, model configuration, training with CUDA optimization, NaN detection during training, and output management.

---

## Technical Details

### CUDA Optimization

To minimize CUDA memory fragmentation and improve GPU memory management during training, set the following environment variable:

```bash
PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True"
```

---

### Data Loading and Preprocessing

The script loads the `sharegpt.json` file and converts it into a `datasets.Dataset` object. Each example is formatted using a `format_example()` function, which produces a standardized text block:

```
Prompt: <prompt text>
Response: <response text>
```

Tokenization is performed using the model's tokenizer, with padding and truncation applied to a maximum sequence length of 512 tokens.

---

### Dataset Splitting

The dataset is partitioned into training and evaluation subsets, allocating 95% of the data for training and 5% for evaluation. This is achieved using:

```python
dataset.train_test_split(test_size=0.05)
```

---

### Model and Tokenizer Configuration

The script loads the `openlm-research/open_llama_3b` model and its corresponding tokenizer:

```python
AutoModelForCausalLM.from_pretrained(
    "openlm-research/open_llama_3b",
    trust_remote_code=True
)
```

To avoid issues with padding, the tokenizer's padding token is set to the end-of-sequence (EOS) token:

```python
tokenizer.pad_token = tokenizer.eos_token
```

---

### NaN Detection During Training

A custom `TrainerCallback` is implemented to monitor model parameters for the presence of NaN values during training. If a NaN is detected, training is interrupted and an error is raised:

```python
class CheckNaNCallback(TrainerCallback):
    def on_step_end(...):
        if has_nan(model.parameters()):
            raise ValueError("NaN detected!")
```

---

### Training Configuration

The training process is governed by the following configuration, which specifies batch sizes, evaluation intervals, learning rate, optimizer, precision, gradient accumulation, and output management:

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

### Data Collation

For causal language modeling, the script employs the `DataCollatorForLanguageModeling` class with masked language modeling (MLM) disabled:

```python
DataCollatorForLanguageModeling(tokenizer=tokenizer, mlm=False)
```

---

### Trainer Initialization and Training Execution

The `Trainer` class is instantiated with the model, tokenizer, datasets, data collator, training arguments, and the NaN detection callback. Training is then initiated as follows:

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

### Saving Model and Tokenizer

Upon completion of training, the fine-tuned model and tokenizer are saved to the specified output directory:

```python
trainer.save_model(output_dir)
tokenizer.save_pretrained(output_dir)
```

---

## Output Artifacts

- `./outputs/`: Contains the fine-tuned model and tokenizer.
- `./logs/`: Stores training logs compatible with TensorBoard.
- `./checkpoints/`: Includes model checkpoints saved every 5000 steps.

---

## Evaluation

Evaluation is conducted automatically during training at intervals defined by `eval_steps=5000`. Additional evaluation can be performed manually:

```python
trainer.evaluate()
```

The trained model may also be used for inference via the HuggingFace `pipeline()` interface or by directly invoking `model.generate()`.

