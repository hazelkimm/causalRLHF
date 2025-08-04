import json
from tqdm import tqdm

# === File paths ===
filtered_path = "../../sbert/crossencoder_filtered/filtered_content_fixed.jsonl"
flip_path = "intermediate/flip_analysis_openllama.jsonl"
output_path = "intermediate/flip_analysis_openllama_with_original.jsonl"

# 1. Build a map from (question, matched_response, augmented_response) → original_response
print("Building mapping from filtered_content_fixed.jsonl ...")
triple_to_original = {}

with open(filtered_path, "r", encoding="utf-8") as f:
    for line in f:
        item = json.loads(line)
        key = (
            item["question"].strip(),
            item["matched_response"].strip(),
            item["augmented_response"].strip()
        )
        triple_to_original[key] = item["original_response"].strip()

print(f"Mapping built with {len(triple_to_original):,} triples.")

# 2. Add original_response to flip_analysis_openllama.jsonl
print("Adding original_response to flip_analysis_openllama.jsonl ...")
output_rows = []

with open(flip_path, "r", encoding="utf-8") as f:
    for line in tqdm(f):
        item = json.loads(line)
        key = (
            item["question"].strip(),
            item["matched_response"].strip(),
            item["augmented_response"].strip()
        )

        item["original_response"] = triple_to_original.get(key, None)
        output_rows.append(item)

# 3. Save the result
with open(output_path, "w", encoding="utf-8") as f_out:
    for item in output_rows:
        f_out.write(json.dumps(item, ensure_ascii=False) + "\n")

print(f"Done! Saved to {output_path}")
