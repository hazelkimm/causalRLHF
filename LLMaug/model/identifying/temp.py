import pandas as pd

# 파일 로드
df = pd.read_json("intermediate/flip_analysis_openllama_with_original.jsonl", lines=True)

# winning 판별 컬럼 추가
df["winning"] = df.apply(lambda row: "T" if row["original_winning"] == row["response_type"] else "F", axis=1)

# 확인용 출력
print(df[["original_winning", "response_type", "winning"]].head())

# 저장 (선택)
df.to_json("intermediate/flip_analysis_openllama_with_winning.jsonl", lines=True, orient="records", force_ascii=False)
print("✅ Added 'winning' column and saved to intermediate/flip_analysis_openllama_with_winning.jsonl")
