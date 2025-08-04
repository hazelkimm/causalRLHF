import os
import torch
import pickle
import numpy as np
import pandas as pd
from tqdm import tqdm
from transformers import AutoTokenizer, AutoModelForSequenceClassification
from multiprocessing import Process, Manager

# ---------- Configuration ----------
INPUT_PATH = "/your/path/to/final_dataset.pkl/from/length_bias.py"
OUTPUT_PATH = "scored_final_dataset.jsonl"
MODEL_NAME = "openlm-research/open_llama_3b"
MAX_LEN = 512
NUM_GPUS = torch.cuda.device_count()
BATCH_SIZE = 8

assert NUM_GPUS > 0, "CUDA GPU is required."

# ---------- Step 1: Parse each sample ----------
def parse_row(row):
    try:
        messages = row["messages"]
        user_msg = next((m["content"] for m in messages if m["role"] == "user"), None)
        if not user_msg:
            return None

        prompt = user_msg.split("[RESPONSE A]")[0].strip()
        response_a = response_b = None
        for m in messages:
            if "[RESPONSE A]" in m["content"]:
                split1 = m["content"].split("[RESPONSE A]")[1]
                if "[RESPONSE B]" in split1:
                    response_a = split1.split("[RESPONSE B]")[0].strip()
                    response_b = split1.split("[RESPONSE B]")[1].strip()

        return {
            "question": prompt,
            "response_a": response_a,
            "response_b": response_b
        }
    except Exception as e:
        print(f"[Error parsing row] {e}")
        return None

# ---------- Step 2: Load reward model ----------
def load_reward_model(model_name=MODEL_NAME):
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForSequenceClassification.from_pretrained(model_name).cuda().eval()
    return tokenizer, model

# ---------- Step 3: Compute reward scores ----------
def score_pair(tokenizer, model, question, response_a, response_b):
    device = torch.device("cuda")

    def prepare_inputs(q, a):
        inputs = tokenizer(q, a, return_tensors="pt", truncation=True, padding=True, max_length=MAX_LEN)
        if "token_type_ids" in inputs:
            del inputs["token_type_ids"]
        return inputs.to(device)

    inputs_a = prepare_inputs(question, response_a)
    inputs_b = prepare_inputs(question, response_b)

    with torch.no_grad():
        logits_a = model(**inputs_a).logits.squeeze()
        logits_b = model(**inputs_b).logits.squeeze()

        # Use score from class 1
        score_a = logits_a[1].item() if logits_a.ndim > 0 else logits_a.item()
        score_b = logits_b[1].item() if logits_b.ndim > 0 else logits_b.item()

    return score_a, score_b

# ---------- Step 4: Process a single row ----------
def process_and_score_row(row, tokenizer, model):
    parsed = parse_row(row)
    if not parsed:
        return None

    score_a, score_b = score_pair(tokenizer, model, parsed["question"], parsed["response_a"], parsed["response_b"])
    winning = "A" if score_a > score_b else "B"

    return {
        "question": parsed["question"],
        "response_a": parsed["response_a"],
        "response_b": parsed["response_b"],
        "score_a": score_a,
        "score_b": score_b,
        "winning": winning
    }

# ---------- Step 5: Parallel scoring on each GPU ----------
def score_chunk(gpu_id, data_chunk, return_list):
    torch.cuda.set_device(gpu_id)
    tokenizer, model = load_reward_model()
    results = []

    for row in tqdm(data_chunk, desc=f"[GPU {gpu_id}]"):
        result = process_and_score_row(row, tokenizer, model)
        if result:
            results.append(result)

    return_list.append(results)

def run_multi_gpu_scoring(data):
    chunks = np.array_split(data, NUM_GPUS)

    with Manager() as manager:
        return_list = manager.list()
        processes = []

        for gpu_id, chunk in enumerate(chunks):
            p = Process(target=score_chunk, args=(gpu_id, chunk.tolist(), return_list))
            p.start()
            processes.append(p)

        for p in processes:
            p.join()

        all_results = [item for sublist in return_list for item in sublist]
        return all_results

# ---------- Main execution ----------
if __name__ == "__main__":
    print(f"Loading dataset from: {INPUT_PATH}")
    with open(INPUT_PATH, "rb") as f:
        raw_data = pickle.load(f)

    print(f"Scoring with {NUM_GPUS} GPUs...")
    results = run_multi_gpu_scoring(raw_data)

    print(f"Saving {len(results)} results to {OUTPUT_PATH}")
    df = pd.DataFrame(results)
    df.to_json(OUTPUT_PATH, orient="records", lines=True, force_ascii=False)
    print("Done.")
