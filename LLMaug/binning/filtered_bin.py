import numpy as np
import pandas as pd
import tiktoken
from datasets import load_dataset
import matplotlib.pyplot as plt


# Loading GPT-4o tokenizer
tokenizer = tiktoken.get_encoding("cl100k_base")

# Loading dataset
# dataset = load_dataset("RLHFlow/pair_preference_model_dataset")
# sampled_data = dataset["train"]
sampled_data = pd.read_pickle("resampled_dataset.pkl")

print(f"Dataset size: {len(sampled_data)}")  # 데이터셋 크기 확인

# Response A와 B의 토큰 개수 저장 리스트
response_a_tokens = []
response_b_tokens = []

for row in sampled_data:
    messages = row["messages"]
    
    response_a = None
    response_b = None
    
    for msg in messages:
        if "[RESPONSE A]" in msg["content"]:
            response_a = msg["content"].split("[RESPONSE A]")[1].strip()
            response_a = response_a.split("[RESPONSE B]")[0].strip()
            response_b = msg["content"].split("[RESPONSE B]")[1].strip()
    
    if response_a and response_b:
        response_a_tokens.append(len(tokenizer.encode(response_a)))
        response_b_tokens.append(len(tokenizer.encode(response_b)))

# 🔹 통계 계산 함수 (비어있는 경우 처리 추가)
def compute_stats(token_counts):
    if not token_counts:  # 리스트가 비어 있는 경우
        return {"min": None, "max": None, "std": None, "avg": None}
    
    return {
        "min": np.min(token_counts),
        "max": np.max(token_counts),
        "std": np.std(token_counts),
        "avg": np.mean(token_counts)
    }

# Response A와 B의 통계 계산
response_a_stats = compute_stats(response_a_tokens)
response_b_stats = compute_stats(response_b_tokens)

# 통계 정보를 DataFrame으로 변환
df_stats = pd.DataFrame({
    "Metric": ["Min", "Max", "Standard Deviation", "Average"],
    "Response A": [response_a_stats["min"], response_a_stats["max"], response_a_stats["std"], response_a_stats["avg"]],
    "Response B": [response_b_stats["min"], response_b_stats["max"], response_b_stats["std"], response_b_stats["avg"]]
})

df_stats
print(df_stats)


# 데이터셋을 5개의 bin으로 나누기 위해 적절한 구간을 계산
response_a_bins = np.quantile(response_a_tokens, [0, 0.2, 0.4, 0.6, 0.8, 1])
response_b_bins = np.quantile(response_b_tokens, [0, 0.2, 0.4, 0.6, 0.8, 1])

# Bin 이름 설정
bin_labels = ["Very Short", "Short", "Medium", "Long", "Very Long"]

# Response A와 B를 각 카테고리로 분류
response_a_categories = pd.cut(response_a_tokens, bins=response_a_bins, labels=bin_labels, include_lowest=True)
response_b_categories = pd.cut(response_b_tokens, bins=response_b_bins, labels=bin_labels, include_lowest=True)

# 각 카테고리별 개수 계산
response_a_counts = pd.Series(response_a_categories).value_counts().sort_index()
response_b_counts = pd.Series(response_b_categories).value_counts().sort_index()

# DataFrame 생성
df_token_bins = pd.DataFrame({
    "Category": bin_labels,
    "Response A Count": response_a_counts.values,
    "Response B Count": response_b_counts.values
})

print(df_token_bins)

# Bin 이름 설정
bin_labels = ["Very Short", "Short", "Medium", "Long", "Very Long"]

# 각 bin의 범위를 확인하기 위해 데이터프레임 생성
df_bin_ranges = pd.DataFrame({
    "Category": bin_labels,
    "Response A Bin Range": list(zip(response_a_bins[:-1], response_a_bins[1:])),
    "Response B Bin Range": list(zip(response_b_bins[:-1], response_b_bins[1:]))
})

print(df_bin_ranges)


# 512 토큰을 초과하는 문서 개수 계산
response_a_above_512 = sum(1 for x in response_a_tokens if x > 512)
response_b_above_512 = sum(1 for x in response_b_tokens if x > 512)

# 512 토큰 이상 문서 개수 출력
print("response a above 512 tokens:", response_a_above_512)
print("response b above 512 tokens:", response_b_above_512)


# 히스토그램 그리기
plt.figure(figsize=(12, 5))
plt.hist(response_a_tokens, bins=50, alpha=0.6, label="Response A", edgecolor="black")
plt.hist(response_b_tokens, bins=50, alpha=0.6, label="Response B", edgecolor="black")

# 그래프 설정
plt.xlabel("Token Count")
plt.ylabel("Frequency")
plt.title("Token Count Distribution for Response A and B")
plt.legend()
# plt.yscale("log/")  # 긴 문서가 많을 경우 로그 스케일로 표현

# 그래프 표시
plt.show(block = True)
plt.savefig("token_distribution.png", dpi=300)


'''
Dataset size: 230427
               Metric   Response A   Response B
0                 Min     1.000000     1.000000
1                 Max  3068.000000  2341.000000
2  Standard Deviation   180.862249   180.315538
3             Average   178.677316   178.234855
     Category  Response A Count  Response B Count
0  Very Short             46485             46309
1       Short             46029             46550
2      Medium             45762             45797
3        Long             46287             45936
4   Very Long             45864             45835
     Category Response A Bin Range Response B Bin Range
0  Very Short          (1.0, 42.0)          (1.0, 41.0)
1       Short         (42.0, 88.0)         (41.0, 88.0)
2      Medium        (88.0, 157.0)        (88.0, 157.0)
3        Long       (157.0, 289.0)       (157.0, 289.0)
4   Very Long      (289.0, 3068.0)      (289.0, 2341.0)
response a above 512 tokens: 12982 
response b above 512 tokens: 12936
'''

# 약 5.6%의 데이터만 길기 때문에, SBERT로도 커버 가능
