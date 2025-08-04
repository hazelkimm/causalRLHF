from transformers import AutoModelForSequenceClassification, AutoTokenizer
import torch
import json
from tqdm import tqdm

# 1. Set model paths
model_paths = {
    "CDA_HRO":     '/your/path/to/weq_openllama3b_finetuned_all',
    "CDA_lora":      '/your/path/to/single_rm_all',
    "CDA_openlm":  '/your/path/to/openlm_finetuned_all',
    "HRO":         '/your/path/to/hh_rlhf_rm_open_llama_3b',
    "ODIN":        '/your/path/to/ODIN_RM',
}

# 2. Load model and tokenizer
def load_model_and_tokenizer(path):
    model = AutoModelForSequenceClassification.from_pretrained(path, torch_dtype=torch.float16, device_map="auto")
    tokenizer = AutoTokenizer.from_pretrained(path)
    tokenizer.pad_token = tokenizer.eos_token  # Use EOS token as padding token
    return model, tokenizer

# 3. Reward calculation function
def get_reward(model, tokenizer, prompt, response, model_name):
    text = prompt + response  # Combine prompt and response
    inputs = tokenizer(text, return_tensors='pt', truncation=True, padding=True).to(model.device)
    with torch.no_grad():
        outputs = model(**inputs)
        logits = outputs.logits[0]
        if model_name == "cda_openlm":
            return logits[1].item()  # For this model, return the second logit value
        return logits[0].item()  # For other models, return the first logit value

# 4. Evaluation function (including ties + margin-based)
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
        winner = item["winner"].lower()  # Get the true winner (a, b, or tie)

        reward_a = get_reward(model, tokenizer, prompt, response_a, model_name)
        reward_b = get_reward(model, tokenizer, prompt, response_b, model_name)

        # Margin-based tie detection
        if abs(reward_a - reward_b) < margin:
            pred_winner = "tie"  # Consider as a tie if the difference is less than margin
        else:
            pred_winner = "a" if reward_a > reward_b else "b"  # Otherwise, pick the higher reward

        if pred_winner == winner:
            correct += 1  # Increment if the prediction matches the winner
        if winner != "tie":
            total_wo_tie += 1
            if pred_winner == winner:
                correct_wo_tie += 1  # Increment if the prediction matches the winner excluding ties
        if winner == "tie":
            tie_count += 1  # Increment if the winner is a tie

        total += 1

    acc_with_tie = correct / total if total > 0 else 0.0  # Calculate accuracy including ties
    acc_wo_tie = correct_wo_tie / total_wo_tie if total_wo_tie > 0 else 0.0  # Calculate accuracy excluding ties
    tie_rate = tie_count / total if total > 0 else 0.0  # Calculate the tie rate

    return acc_with_tie, acc_wo_tie, tie_rate

# 5. Data loading function
def load_data(filepath):
    with open(filepath, 'r') as f:
        return [json.loads(line) for line in f]

# 6. Full execution
if __name__ == "__main__":
    data_path = "lc_accuracy.jsonl"  # Can be changed to any desired dataset
    dataset = load_data(data_path)
    print(f"Total number of samples: {len(dataset)}")

    results = {}

    for name, path in model_paths.items():
        print(f"\nLoading model: {name}")
        model, tokenizer = load_model_and_tokenizer(path)
        acc_tie, acc_wo_tie, tie_rate = evaluate(model, tokenizer, dataset, name, margin=0.05)
        results[name] = {
            "accuracy_with_tie": acc_tie,
            "accuracy_wo_tie": acc_wo_tie,
            "tie_rate": tie_rate
        }

    print("\nEvaluation results (margin=0.05):")
    for name, metrics in results.items():
        print(f"- {name.ljust(12)} | acc(with tie): {metrics['accuracy_with_tie']*100:.2f}%"
              f" | acc(no tie): {metrics['accuracy_wo_tie']*100:.2f}%"
              f" | tie rate: {metrics['tie_rate']*100:.2f}%")
