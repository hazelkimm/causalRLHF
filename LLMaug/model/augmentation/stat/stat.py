import json
from collections import Counter
import tiktoken

# 토크나이저 로드
tokenizer = tiktoken.encoding_for_model("gpt-4o-mini")

# Length Bin 정의
length_bins = {
    "Very Short": (1, 41),
    "Short": (41, 98),
    "Medium": (98, 204),
    "Long": (204, 377),
    "Very Long": (377, 5220)
}

def get_bin(token_count):
    for bin_name, (min_len, max_len) in length_bins.items():
        if min_len <= token_count < max_len:
            return bin_name
    return "Out of Range"

# 파일 경로
file_path = "original_sampled_50000.jsonl"

# 결과 저장용 카운터
a_bin_counts = Counter()
b_bin_counts = Counter()

# 데이터 읽기 및 처리
with open(file_path, "r", encoding="utf-8") as f:
    for line in f:
        item = json.loads(line)
        messages = item.get("messages", [])
        user_msg = next((m["content"] for m in messages if m["role"] == "user"), "")

        if "[RESPONSE A]" in user_msg and "[RESPONSE B]" in user_msg:
            try:
                response_a = user_msg.split("[RESPONSE A]")[1].split("[RESPONSE B]")[0].strip()
                response_b = user_msg.split("[RESPONSE B]")[1].strip()

                # 토큰 수 계산
                token_a = len(tokenizer.encode(response_a))
                token_b = len(tokenizer.encode(response_b))

                # bin 분류
                a_bin = get_bin(token_a)
                b_bin = get_bin(token_b)

                a_bin_counts[a_bin] += 1
                b_bin_counts[b_bin] += 1
            except Exception as e:
                print(f"Parsing error: {e}")
                continue

# 결과 출력
print("📊 Length Bin Distribution (RESPONSE A):")
for bin_name in length_bins:
    print(f"- {bin_name:10}: {a_bin_counts[bin_name]}개")
if a_bin_counts["Out of Range"]:
    print(f"- ❗ Out of Range : {a_bin_counts['Out of Range']}개")

print("\n📊 Length Bin Distribution (RESPONSE B):")
for bin_name in length_bins:
    print(f"- {bin_name:10}: {b_bin_counts[bin_name]}개")
if b_bin_counts["Out of Range"]:
    print(f"- ❗ Out of Range : {b_bin_counts['Out of Range']}개")



import matplotlib.pyplot as plt
import os

# 저장 디렉토리 지정
save_path = "length_bin_distribution.png"


# 순서를 보장하기 위한 bin 리스트
bin_order = list(length_bins.keys())

# A/B 분포 리스트로 변환
a_counts = [a_bin_counts[bin_name] for bin_name in bin_order]
b_counts = [b_bin_counts[bin_name] for bin_name in bin_order]

# 막대 너비 및 위치 설정
bar_width = 0.35
x = range(len(bin_order))

# 그래프 그리기
plt.figure(figsize=(10, 6))
plt.bar(x, a_counts, width=bar_width, label='Response A', align='center')
plt.bar([i + bar_width for i in x], b_counts, width=bar_width, label='Response B', align='center')

# 라벨 및 제목
plt.xticks([i + bar_width / 2 for i in x], bin_order)
plt.xlabel("Length Bin")
plt.ylabel("Number of Responses")
plt.title("Length Bin Distribution for Response A and B")
plt.legend()
plt.tight_layout()
plt.grid(axis='y', linestyle='--', alpha=0.5)

# 저장
plt.savefig(save_path, dpi=300)
print(f"✅ 그래프 저장 완료: {save_path}")

# 그래프 출력
plt.show()
