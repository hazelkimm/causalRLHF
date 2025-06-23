import os
import json

# Paths
PAIR_FLIP_PATH = "output/final_openllama_content.jsonl"
AUGMENTED_PATH = "output/final_openllama_length.jsonl"
FINAL_OUTPUT_PATH = "output/final_openllama_all.jsonl"

# Load datasets
def load_jsonl(path):
    with open(path, "r", encoding="utf-8") as f:
        return [json.loads(line) for line in f]

pairs_from_flip = load_jsonl(PAIR_FLIP_PATH)
pairs_from_augmentation = load_jsonl(AUGMENTED_PATH)


print(f"[✓] Loaded {len(pairs_from_flip)} samples from {PAIR_FLIP_PATH}")
print(f"[✓] Loaded {len(pairs_from_augmentation)} samples from {AUGMENTED_PATH}")

# Merge
all_pairs = pairs_from_flip + pairs_from_augmentation
print(f"[+] Total before deduplication: {len(all_pairs)} examples")

# Optional: deduplicate
unique_set = set()
deduped_pairs = []

for pair in all_pairs:
    key = (pair["prompt"], pair["chosen"], pair["rejected"])
    if key not in unique_set:
        unique_set.add(key)
        deduped_pairs.append(pair)

print(f"[✓] Total after deduplication: {len(deduped_pairs)} examples")

# Save final dataset
os.makedirs(os.path.dirname(FINAL_OUTPUT_PATH), exist_ok=True)
with open(FINAL_OUTPUT_PATH, "w", encoding="utf-8") as f_out:
    for pair in deduped_pairs:
        f_out.write(json.dumps(pair, ensure_ascii=False) + "\n")

print(f"[🚀] Final reward fine-tuning dataset saved to {FINAL_OUTPUT_PATH}")
print("Length of the final dataset:", len(deduped_pairs))