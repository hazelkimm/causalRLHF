import torch
import json
from tqdm import tqdm
from transformers import AutoTokenizer, AutoModelForSequenceClassification

# 설정
MODEL_PATH = "../mit/new/openlm_finetuned_all"
DATASET_PATH = "rm_eval_dataset.jsonl"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# 모델 및 토크나이저 로드
tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH)
model = AutoModelForSequenceClassification.from_pretrained(MODEL_PATH).to(DEVICE)
model.eval()

# 입력 포맷 정의 (예시: question + response)
def format_input(question, response):
    return f"{question.strip()}\n\n{response.strip()}"

# 정확도 계산 루프
correct = 0
total = 0

with open(DATASET_PATH, "r", encoding="utf-8") as f:
    for line in tqdm(f, desc="Evaluating"):
        item = json.loads(line)
        question = item["question"]
        response_a = item["response_a"]
        response_b = item["response_b"]
        winning = item["winning"]

        # 각 응답을 점수로 변환
        # 각 응답을 점수로 변환
        inputs_a = tokenizer(format_input(question, response_a), return_tensors="pt", truncation=True, padding=True)
        inputs_b = tokenizer(format_input(question, response_b), return_tensors="pt", truncation=True, padding=True)

        # ❌ LLaMA는 token_type_ids 지원 안함
        inputs_a.pop("token_type_ids", None)
        inputs_b.pop("token_type_ids", None)

        # to(device)
        inputs_a = {k: v.to(DEVICE) for k, v in inputs_a.items()}
        inputs_b = {k: v.to(DEVICE) for k, v in inputs_b.items()}

        with torch.no_grad():
            logits_a = model(**inputs_a).logits[0]
            logits_b = model(**inputs_b).logits[0]

            # 두 개의 logit 중 보통 [1] (positive class) 선택
            score_a = logits_a[1].item()
            score_b = logits_b[1].item()



        # 예측 결과와 실제 winning 비교
        pred = "A" if score_a > score_b else "B"
        if pred == winning:
            correct += 1
        total += 1

# 결과 출력
accuracy = correct / total if total > 0 else 0.0
print(f"\n✅ Reward model accuracy: {accuracy:.4f} ({correct}/{total})")
