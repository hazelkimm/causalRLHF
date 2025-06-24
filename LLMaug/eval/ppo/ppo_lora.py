# base sft + weq rm

import torch
import json
from tqdm import tqdm
from transformers import AutoTokenizer, AutoModelForSequenceClassification
import sys
# ✅ Hugging Face 모델 이름
MODEL_PATH = "/home/hyeonji/LLMaug/mit/single_rm_all"  # LoRA로 훈련된 RM 경로
DATASET_PATH = "ppo_eval_dataset.jsonl"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# 모델 및 토크나이저 로드
tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH)
model = AutoModelForSequenceClassification.from_pretrained(MODEL_PATH).to(DEVICE)
model.eval()

def format_input(question, response):
    return f"{question.strip()}\n\n{response.strip()}"

correct = 0
total = 0

with open(DATASET_PATH, "r", encoding="utf-8") as f:

    for line in tqdm(f, desc="Evaluating", file=sys.stdout):
        item = json.loads(line)
        question = item["question"]
        response_a = item["response_a"]
        response_b = item["response_b"]
        winning = item["winning"]

        # 토큰화
        inputs_a = tokenizer(format_input(question, response_a), return_tensors="pt", truncation=True, padding=True)
        inputs_b = tokenizer(format_input(question, response_b), return_tensors="pt", truncation=True, padding=True)

        # LLaMA 모델용: token_type_ids 제거
        inputs_a.pop("token_type_ids", None)
        inputs_b.pop("token_type_ids", None)
        inputs_a = {k: v.to(DEVICE) for k, v in inputs_a.items()}
        inputs_b = {k: v.to(DEVICE) for k, v in inputs_b.items()}

        # 점수 계산
        with torch.no_grad():
            score_a = model(**inputs_a).logits[0].item()
            score_b = model(**inputs_b).logits[0].item()

        # accuracy 비교
        pred = "A" if score_a > score_b else "B"
        if pred == winning:
            correct += 1
        total += 1

# 최종 결과
accuracy = correct / total if total > 0 else 0.0
print(f"\n✅ Reward model accuracy on local dataset: {accuracy:.4f} ({correct}/{total})")
