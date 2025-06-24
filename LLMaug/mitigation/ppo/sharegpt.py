import json

# 데이터셋 로드
with open("ShareGPT_Vicuna_unfiltered/ShareGPT_V3_unfiltered_cleaned_split.json", "r", encoding="utf-8") as f:
    data = json.load(f)

# SFT 학습용 형식으로 변환
sft_data = []
for convo in data:
    messages = convo.get("conversations", [])
    for i in range(0, len(messages) - 1, 2):
        if messages[i]["from"] == "human" and messages[i+1]["from"] == "gpt":
            sft_data.append({
                "prompt": messages[i]["value"],
                "response": messages[i+1]["value"]
            })

# 변환된 데이터 저장
with open("sharegpt.json", "w", encoding="utf-8") as f:
    json.dump(sft_data, f, ensure_ascii=False, indent=2)
