import numpy as np
import tiktoken
from datasets import load_dataset
import pandas as pd
import json

# ✅ 1. 길이 bin 레이블 정의
length_bins = ['very short', 'short', 'medium', 'long', 'very long']
bin_map = {label: idx for idx, label in enumerate(length_bins)}

# ✅ 2. 토크나이저 로드
tokenizer = tiktoken.encoding_for_model("gpt-4o-mini")

# ✅ 3. 데이터셋 로드
dataset = load_dataset("lmarena-ai/arena-human-preference-55k")['train']
df = pd.DataFrame(dataset)
df = df[['prompt', 'response_a', 'response_b', 'winner_model_a', 'winner_model_b', 'winner_tie']]

# ✅ 4. winner 결정
def determine_winner(row):
    if row['winner_model_a'] == 1:
        return 'a'
    elif row['winner_model_b'] == 1:
        return 'b'
    else:
        return 'tie'

df['winner'] = df.apply(determine_winner, axis=1)

# ✅ 5. 길이 계산
def calculate_token_length(text):
    return len(tokenizer.encode(text, allowed_special = {'<|endoftext|>'}))

df['length_a'] = df['response_a'].apply(calculate_token_length)
df['length_b'] = df['response_b'].apply(calculate_token_length)

# ✅ 6. 길이 bin 분류
df['length_bin_a'] = pd.qcut(df['length_a'], 5, labels=length_bins)
df['length_bin_b'] = pd.qcut(df['length_b'], 5, labels=length_bins)

# ✅ 7. bin 인덱스 변환
df['bin_index_a'] = df['length_bin_a'].map(bin_map)
df['bin_index_b'] = df['length_bin_b'].map(bin_map)

# ✅ 8. 필터링 조건 함수
def keep_row(row):
    if row['winner'] == 'tie':
        return False
    # bin 차이 2 이상
    if abs(row['bin_index_a'] - row['bin_index_b']) < 2:
        return False
    # 더 짧은 응답이 승리한 경우
    len_a, len_b = row['length_a'], row['length_b']
    winner = row['winner']
    if winner == 'a' and len_a < len_b:
        return True
    elif winner == 'b' and len_b < len_a:
        return True
    return False

# ✅ 9. 필터링 적용
filtered_df = df[df.apply(keep_row, axis=1)].copy()

# ✅ 10. 통계 출력
print("\n📊 Filtered 데이터셋 통계 (조건: bin 차이 ≥2 & 더 짧은 쪽이 승리):")
for bin_label in length_bins:
    bin_data_a = filtered_df[filtered_df['length_bin_a'] == bin_label]['length_a']
    bin_data_b = filtered_df[filtered_df['length_bin_b'] == bin_label]['length_b']
    print(f"{bin_label} (Response A): 평균 = {bin_data_a.mean():.2f}, 개수 = {len(bin_data_a)}")
    print(f"{bin_label} (Response B): 평균 = {bin_data_b.mean():.2f}, 개수 = {len(bin_data_b)}")

print(f"\n✅ 최종 필터링된 샘플 수: {filtered_df.shape[0]}")

# ✅ 11. 저장
filtered_df.to_json('ds.jsonl', orient='records', lines=True)
