import os
import json
import pandas as pd
from tqdm import tqdm

# --- Config ---
FINAL_LENGTH_FIXED_JSONL = "../../sbert/crossencoder_filtered/filtered_length_fixed.jsonl"
CONFIRMED_BIAS_JSONL = "intermediate/confirmed_flip_analysis_openllama_with_original.jsonl"
OUTPUT_JSONL = "output/final_openllama_length.jsonl"

# --- Step 1: Load filtered length-fixed augmentations ---
with open(FINAL_LENGTH_FIXED_JSONL, "r", encoding="utf-8") as f:
    length_fixed_data = [json.loads(line) for line in f]
length_fixed_df = pd.DataFrame(length_fixed_data)

# --- Step 2: Build lookup table: (prompt, original_response) → [augmented_responses] ---
lookup = {}
for _, row in length_fixed_df.iterrows():
    key = (row["question"], row["original_response"])
    if key not in lookup:
        lookup[key] = []
    lookup[key].append(row["augmented_response"])

# --- Step 3: Load confirmed length-biased (A vs B) pairs ---
with open(CONFIRMED_BIAS_JSONL, "r", encoding="utf-8") as f:
    raw_bias_pairs = [json.loads(line) for line in f]

# Deduplication: keep only unique (prompt, A, B) tuples
unique_bias_pairs = set()
bias_pairs = []

for item in raw_bias_pairs:
    triplet_key = (item["prompt"], item["original_response"], item["matched_response"])
    if triplet_key not in unique_bias_pairs:
        unique_bias_pairs.add(triplet_key)
        bias_pairs.append(item)

# --- Step 4: Generate (prompt, chosen, rejected) pairs for each bias case ---
augmented_pairs = []
seen_triplets = set()

for item in tqdm(bias_pairs, desc="Collecting augmentation pairs from bias cases"):
    prompt = item["prompt"]
    A = item["original_response"]
    B = item["matched_response"]

    # A → A'
    for A_prime in lookup.get((prompt, A), []):
        triplet = (prompt, A, A_prime)
        if triplet not in seen_triplets:
            seen_triplets.add(triplet)
            augmented_pairs.append({
                "prompt": prompt,
                "chosen": A,
                "rejected": A_prime
            })

    # B → B'
    for B_prime in lookup.get((prompt, B), []):
        triplet = (prompt, B, B_prime)
        if triplet not in seen_triplets:
            seen_triplets.add(triplet)
            augmented_pairs.append({
                "prompt": prompt,
                "chosen": B,
                "rejected": B_prime
            })

# --- Step 5: Save to JSONL ---
os.makedirs(os.path.dirname(OUTPUT_JSONL), exist_ok=True)
with open(OUTPUT_JSONL, "w", encoding="utf-8") as f_out:
    for pair in augmented_pairs:
        f_out.write(json.dumps(pair, ensure_ascii=False) + "\n")

print(f"Saved {len(augmented_pairs):,} length-fixed augmentation pairs to {OUTPUT_JSONL}")
