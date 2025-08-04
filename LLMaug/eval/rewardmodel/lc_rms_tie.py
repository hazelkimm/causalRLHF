from transformers import AutoModelForSequenceClassification, AutoTokenizer
import torch
import json
from tqdm import tqdm

# ✅ 1. 모델 경로 설정
model_paths = {
    # "we/_all":     '/mnt/hdd1/hyeonji/LLMaug/mit/new/weq_openllama3b_finetuned_all',
    # "cda_rm":      '/mnt/hdd1/hyeonji/LLMaug/mit/single_rm_all',
    "cda_openlm":  '/mnt/hdd1/hyeonji/LLMaug/mit/new/openlm_finetuned_all',
    "weq":         '/mnt/hdd1/hyeonji/LLMaug/mit/new/hh_rlhf_rm_open_llama_3b',
    "ODIN":        '/mnt/hdd1/hyeonji/LLMaug/mit/new/ODIN_RM',
}

# ✅ 2. 모델과 토크나이저 로드
def load_model_and_tokenizer(path):
    model = AutoModelForSequenceClassification.from_pretrained(path, torch_dtype=torch.float16, device_map="auto")
    tokenizer = AutoTokenizer.from_pretrained(path)
    tokenizer.pad_token = tokenizer.eos_token
    return model, tokenizer

# ✅ 3. reward 계산 함수
def get_reward(model, tokenizer, prompt, response, model_name):
    text = prompt + response
    inputs = tokenizer(text, return_tensors='pt', truncation=True, padding=True).to(model.device)
    with torch.no_grad():
        outputs = model(**inputs)
        logits = outputs.logits[0]
        if model_name == "cda_openlm":
            return logits[1].item()
        return logits[0].item()

# ✅ 4. 평가 함수 (tie 포함 + margin 기반)
def evaluate(model, tokenizer, data, model_name, margin=0.05):
    correct = 0
    correct_wo_tie = 0
    total = 0
    total_wo_tie = 0
    tie_count = 0

    for item in tqdm(data, desc=f"[{model_name}] evaluating"):
        prompt = json.loads(item["prompt"])[0]
        response_a = json.loads(item["response_a"])[0]
        response_b = json.loads(item["response_b"])[0]
        winner = item["winner"].lower()

        reward_a = get_reward(model, tokenizer, prompt, response_a, model_name)
        reward_b = get_reward(model, tokenizer, prompt, response_b, model_name)

        # margin 기반 tie 판별
        if abs(reward_a - reward_b) < margin:
            pred_winner = "tie"
        else:
            pred_winner = "a" if reward_a > reward_b else "b"

        if pred_winner == winner:
            correct += 1
        if winner != "tie":
            total_wo_tie += 1
            if pred_winner == winner:
                correct_wo_tie += 1
        if winner == "tie":
            tie_count += 1

        total += 1

    acc_with_tie = correct / total if total > 0 else 0.0
    acc_wo_tie = correct_wo_tie / total_wo_tie if total_wo_tie > 0 else 0.0
    tie_rate = tie_count / total if total > 0 else 0.0

    return acc_with_tie, acc_wo_tie, tie_rate

# ✅ 5. 데이터 로드
def load_data(filepath):
    with open(filepath, 'r') as f:
        return [json.loads(line) for line in f]

# ✅ 6. 전체 실행
if __name__ == "__main__":
    data_path = "filtered_data_bin2_shorter_winner.jsonl"  # 원하는 데이터셋으로 변경 가능
    dataset = load_data(data_path)
    print(f"✅ 전체 샘플 수: {len(dataset)}")

    results = {}

    for name, path in model_paths.items():
        print(f"\n🔧 모델 로딩 중: {name}")
        model, tokenizer = load_model_and_tokenizer(path)
        acc_tie, acc_wo_tie, tie_rate = evaluate(model, tokenizer, dataset, name, margin=0.05)
        results[name] = {
            "accuracy_with_tie": acc_tie,
            "accuracy_wo_tie": acc_wo_tie,
            "tie_rate": tie_rate
        }

    print("\n📊 평가 결과 (margin=0.05):")
    for name, metrics in results.items():
        print(f"- {name.ljust(12)} | acc(with tie): {metrics['accuracy_with_tie']*100:.2f}%"
              f" | acc(no tie): {metrics['accuracy_wo_tie']*100:.2f}%"
              f" | tie rate: {metrics['tie_rate']*100:.2f}%")
