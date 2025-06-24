# base sft

import torch
import json
from tqdm import tqdm
from transformers import AutoTokenizer, AutoModelForCausalLM

# 설정
MODEL_NAME = "TianqiLiuAI/RRM-artifacts-50k"
DATASET_PATH = "ppo_eval_dataset.jsonl"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# 모델 및 토크나이저 로드
tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
tokenizer.pad_token = tokenizer.eos_token  # 필수!
model = AutoModelForCausalLM.from_pretrained(MODEL_NAME).to(DEVICE)
model.eval()

def format_input(question, response):
    return f"{question.strip()}\n\n{response.strip()}"

def compute_logprob(text):
    inputs = tokenizer(text, return_tensors="pt", padding=True, truncation=True).to(DEVICE)
    with torch.no_grad():
        outputs = model(**inputs, labels=inputs["input_ids"])
        neg_log_likelihood = outputs.loss.item()
    return -neg_log_likelihood  # logprob로 반환 (loss는 음수 logprob)

# 정확도 계산
correct = 0
total = 0

with open(DATASET_PATH, "r", encoding="utf-8") as f:
    for line in tqdm(f, desc="Evaluating (logprob-based)"):
        item = json.loads(line)
        question = item["question"]
        response_a = item["response_a"]
        response_b = item["response_b"]
        winning = item["winning"]

        input_a = format_input(question, response_a)
        input_b = format_input(question, response_b)

        logprob_a = compute_logprob(input_a)
        logprob_b = compute_logprob(input_b)

        pred = "A" if logprob_a > logprob_b else "B"

        if pred == winning:
            correct += 1
        total += 1

accuracy = correct / total if total > 0 else 0.0
print(f"\n✅ LM-based reward accuracy: {accuracy:.4f} ({correct}/{total})")
