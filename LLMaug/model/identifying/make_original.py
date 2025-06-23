import json
from tqdm import tqdm

# 경로 설정
filtered_path = "../../sbert/crossencoder_filtered/filtered_content_fixed.jsonl"
flip_path = "intermediate/flip_analysis_openllama.jsonl"
output_path = "intermediate/flip_analysis_openllama_with_original.jsonl"

# 1. (question, matched, augmented) → original_response 맵 만들기
print("📦 Building mapping from filtered_content_fixed.jsonl ...")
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

print(f"✅ Mapping built with {len(triple_to_original):,} triples.")

# 2. flip 데이터에 original_response 추가
print("🛠️  Adding original_response to flip_analysis_openllama.jsonl ...")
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

# 3. 저장
with open(output_path, "w", encoding="utf-8") as f_out:
    for item in output_rows:
        f_out.write(json.dumps(item, ensure_ascii=False) + "\n")

print(f"💾 Done! Saved to {output_path}")
