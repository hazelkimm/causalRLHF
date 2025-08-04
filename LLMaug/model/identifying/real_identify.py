import os
import json
import torch
import pandas as pd
import numpy as np
import time
from tqdm import tqdm
from transformers import AutoTokenizer, AutoModelForSequenceClassification
from multiprocessing import Process, Manager

# ----- Global configuration -----
MODEL_NAME = "openlm-research/open_llama_3b"
INPUT_PATH = "../../sbert/crossencoder_filtered/filtered_content_fixed.jsonl"
ORIGINAL_LABEL_PATH = "scored_final_dataset.jsonl"
OUTPUT_PATH = "intermediate/flip_analysis_openllama.jsonl"
NUM_GPUS = torch.cuda.device_count()
assert NUM_GPUS > 0, "CUDA-enabled GPU not available."

# ----- Load model -----
def load_model():
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForSequenceClassification.from_pretrained(MODEL_NAME).cuda().eval()
    return tokenizer, model

# ----- Scoring -----
def score_pair(tokenizer, model, question, resp1, resp2, device):
    """Return (score1, score2) for two responses given the same question."""
    def prep(q, a):
        inputs = tokenizer(q, a, return_tensors="pt", padding=True, truncation=True, max_length=512)
        if "token_type_ids" in inputs:
            del inputs["token_type_ids"]
        return inputs.to(device)

    with torch.no_grad():
        logits1 = model(**prep(question, resp1)).logits.squeeze()
        logits2 = model(**prep(question, resp2)).logits.squeeze()
        score1 = logits1[1].item() if logits1.ndim > 0 else logits1.item()
        score2 = logits2[1].item() if logits2.ndim > 0 else logits2.item()
        return score1, score2

# ----- Per-GPU processing -----
def process_chunk(gpu_id, data_chunk, question_to_winning, return_list):
    """Process a subset of data on a specific GPU and append results to a shared list."""
    torch.cuda.set_device(gpu_id)
    device = torch.device(f"cuda:{gpu_id}")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForSequenceClassification.from_pretrained(MODEL_NAME).to(device).eval()

    chunk_results = []

    for row in tqdm(data_chunk, desc=f"[GPU {gpu_id}] Processing", position=gpu_id):
        try:
            question = row["question"]
            matched = row["matched_response"]
            augmented = row["augmented_response"]

            # Skip if we don't have the original winning label for this question
            if question not in question_to_winning:
                continue

            matched_score, augmented_score = score_pair(tokenizer, model, question, matched, augmented, device)
            original_winning = question_to_winning[question]
            response_type = row["response_type"]

            # Determine if the label is flipped relative to the original winner
            if original_winning == response_type:
                flip = augmented_score < matched_score
            else:
                flip = augmented_score > matched_score

            chunk_results.append({
                "question": question,
                "matched_response": matched,
                "augmented_response": augmented,
                "original_winning": original_winning,
                "response_type": response_type,
                "matched_score": matched_score,
                "augmented_score": augmented_score,
                "flip_condition": flip
            })
        except Exception as e:
            print(f"[GPU {gpu_id}] Error: {e}")
    
    return_list.append(chunk_results)

# ----- Multi-GPU execution -----
def run_multi_gpu_scoring(data, question_to_winning):
    """Split data across GPUs, run scoring in parallel, and gather all results."""
    chunks = np.array_split(data, NUM_GPUS)

    with Manager() as manager:
        return_list = manager.list()
        processes = []

        for gpu_id in range(NUM_GPUS):
            p = Process(target=process_chunk, args=(gpu_id, chunks[gpu_id].tolist(), question_to_winning, return_list))
            p.start()
            processes.append(p)

        for p in processes:
            p.join()

        all_results = [item for sublist in return_list for item in sublist]
        return all_results

# ----- Main -----
if __name__ == "__main__":

    print("Loading original label data...")
    original_df = pd.read_json(ORIGINAL_LABEL_PATH, lines=True)
    question_to_winning = dict(zip(original_df["question"], original_df["winning"]))

    print("Loading augmented data...")
    with open(INPUT_PATH, "r", encoding="utf-8") as f:
        filtered_data = [json.loads(line) for line in f]

    print(f"Starting multi-GPU flip detection with {NUM_GPUS} GPUs...")
    results = run_multi_gpu_scoring(filtered_data, question_to_winning)

    os.makedirs(os.path.dirname(OUTPUT_PATH), exist_ok=True)
    with open(OUTPUT_PATH, "w", encoding="utf-8") as f_out:
        for item in results:
            f_out.write(json.dumps(item, ensure_ascii=False) + "\n")

    print(f"Flip detection completed: {len(results):,} rows saved.")
