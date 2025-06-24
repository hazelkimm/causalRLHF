import torch
import json
from tqdm import tqdm
from transformers import AutoTokenizer
from transformers.models.gemma import GemmaForCausalLM  # ✅ 핵심 수정

# 설정
DATASET_PATH = "rm_eval_dataset.jsonl"
MODEL_NAME = "Lichang-Chen/ODIN_L1_O1"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# ✅ trust_remote_code 꼭 True로
tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME, trust_remote_code=True)
tokenizer.pad_token = tokenizer.eos_token
from transformers import AutoModelForCausalLM

model = AutoModelForCausalLM.from_pretrained(
    MODEL_NAME,
    trust_remote_code=True,
    torch_dtype=torch.bfloat16,
    device_map="auto"
)
# model = GemmaForCausalLM.from_pretrained(
#     MODEL_NAME,
#     trust_remote_code=True,
#     torch_dtype=torch.bfloat16,
#     device_map="auto"
# )
model.eval()

def format_input(question, response):
    return f"{question.strip()}\n\n{response.strip()}"

def compute_logprob(text):
    inputs = tokenizer(text, return_tensors="pt", padding=True, truncation=True).to(DEVICE)
    with torch.no_grad():
        outputs = model(**inputs, labels=inputs["input_ids"])
        neg_log_likelihood = outputs.loss.item()
    return -neg_log_likelihood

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
