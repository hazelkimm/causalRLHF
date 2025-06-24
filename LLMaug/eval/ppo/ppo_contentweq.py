# base sft + merged reward model 평가 스크립트

import torch
import json
from tqdm import tqdm
from transformers import AutoTokenizer, AutoModelForSequenceClassification
import sys
import os

# === 설정 ===
RM_PATH = "/home/hyeonji/LLMaug/mit/new/weq_openllama3b_finetuned_content"  # 병합된 RM 경로
DATASET_PATH = "ppo_eval_dataset.jsonl"  # 비교 쌍 평가용 데이터셋
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# === tokenizer & 모델 로드
tokenizer = AutoTokenizer.from_pretrained(RM_PATH)
model = AutoModelForSequenceClassification.from_pretrained(RM_PATH, torch_dtype=torch.bfloat16).to(DEVICE)
model.eval()

# === 입력 포맷 정의
def format_input(question, response):
    return f"{question.strip()}\n\n{response.strip()}"

# === 평가 루프
correct = 0
total = 0

with open(DATASET_PATH, "r", encoding="utf-8") as f:
    for line in tqdm(f, desc="Evaluating", file=sys.stdout):
        item = json.loads(line)
        question = item["question"]
        response_a = item["response_a"]
        response_b = item["response_b"]
        winning = item["winning"]  # 정답 ("A" 또는 "B")

        # 입력 생성
        inputs_a = tokenizer(format_input(question, response_a), return_tensors="pt", truncation=True, padding=True)
        inputs_b = tokenizer(format_input(question, response_b), return_tensors="pt", truncation=True, padding=True)

        # token_type_ids 제거 (LLama 계열 tokenizer는 없음)
        inputs_a.pop("token_type_ids", None)
        inputs_b.pop("token_type_ids", None)

        # 디바이스로 이동
        inputs_a = {k: v.to(DEVICE) for k, v in inputs_a.items()}
        inputs_b = {k: v.to(DEVICE) for k, v in inputs_b.items()}

        # 모델 평가
        with torch.no_grad():
            score_a = model(**inputs_a).logits[0].item()
            score_b = model(**inputs_b).logits[0].item()

        pred = "A" if score_a > score_b else "B"
        if pred == winning:
            correct += 1
        total += 1

# === 최종 정확도 출력
accuracy = correct / total if total > 0 else 0.0
print(f"\n✅ LoRA RM Accuracy: {accuracy:.4f} ({correct}/{total})")
