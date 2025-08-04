import json

# Load the original ShareGPT dataset
with open("ShareGPT_Vicuna_unfiltered/ShareGPT_V3_unfiltered_cleaned_split.json", "r", encoding="utf-8") as f:
    data = json.load(f)

# Convert to SFT (Supervised Fine-Tuning) format: prompt-response pairs
sft_data = []
for convo in data:
    messages = convo.get("conversations", [])
    for i in range(0, len(messages) - 1, 2):
        if messages[i]["from"] == "human" and messages[i+1]["from"] == "gpt":
            sft_data.append({
                "prompt": messages[i]["value"],
                "response": messages[i+1]["value"]
            })

# Save the converted dataset to JSON
with open("sharegpt.json", "w", encoding="utf-8") as f:
    json.dump(sft_data, f, ensure_ascii=False, indent=2)
