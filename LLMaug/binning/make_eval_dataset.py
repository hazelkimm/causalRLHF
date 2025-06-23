import numpy as np
import tiktoken
import pickle
from datasets import load_dataset
import pandas as pd
import matplotlib.pyplot as plt
import json

# GPT-4o-mini 토크나이저 로드
tokenizer = tiktoken.encoding_for_model("gpt-4o-mini")

def count_tokens(text):
    """텍스트의 토큰 수를 계산하는 함수"""
    return len(tokenizer.encode(text))

def get_responses_from_message(messages):
    """messages에서 response A, response B를 추출하는 함수"""
    response_a, response_b, original_response = None, None, None

    for msg in messages:
        if "[RESPONSE A]" in msg["content"]:
            original_response = msg["content"].split("[RESPONSE A]")[0].strip()
            response_a = msg["content"].split("[RESPONSE A]")[1].strip().split("[RESPONSE B]")[0].strip()
            response_b = msg["content"].split("[RESPONSE B]")[1].strip()
            return original_response, response_a, response_b

    return None, None, None

def get_bin(token_count, bins):
    """토큰 수를 bin 범위에 맞게 변환하는 함수"""
    bin_index = np.digitize(token_count, bins, right=True) - 1
    return max(0, min(bin_index, len(bins) - 2))

def create_token_bins(token_counts):
    """토큰 개수를 기반으로 5개의 quantile bin 생성"""
    return np.quantile(token_counts, [0, 0.2, 0.4, 0.6, 0.8, 1]).tolist()

def resample_winning_shorter(dataset, response_a_bins, response_b_bins):
    """winning 응답이 더 짧고 bin 차이가 2 이상인 경우만 필터링"""
    bin_labels = ["Very Short", "Short", "Medium", "Long", "Very Long"]
    selected_data = []
    stats = []

    for row in dataset:
        messages = row["messages"]
        response_a, response_b, winning = None, None, None

        for msg in messages:
            if "[RESPONSE A]" in msg["content"]:
                response_a = msg["content"].split("[RESPONSE A]")[1].strip().split("[RESPONSE B]")[0].strip()
                response_b = msg["content"].split("[RESPONSE B]")[1].strip()
            if msg["role"] == "assistant":
                winning = msg["content"].strip()

        if response_a and response_b and winning:
            tokens_a = count_tokens(response_a)
            tokens_b = count_tokens(response_b)
            bin_a = get_bin(tokens_a, response_a_bins)
            bin_b = get_bin(tokens_b, response_b_bins)

            if winning == "A" and tokens_a < tokens_b and abs(bin_a - bin_b) >= 2:
                selected_data.append(row)
                stats.append((bin_labels[bin_a], bin_labels[bin_b]))
            elif winning == "B" and tokens_b < tokens_a and abs(bin_b - bin_a) >= 2:
                selected_data.append(row)
                stats.append((bin_labels[bin_b], bin_labels[bin_a]))

    # 저장 및 통계 출력
    with open("final_eval_dataset.pkl", "wb") as f:
        pickle.dump(selected_data, f)

    print(f"\nFiltered dataset where shorter response wins with large bin gap: {len(selected_data)}")
    df_stats = pd.DataFrame(stats, columns=["Winning Bin", "Losing Bin"])
    print("\nWinning (Shorter) vs Losing Bin Distribution (Gap ≥ 2):")
    print(df_stats.value_counts().unstack(fill_value=0))

    return selected_data

def save_as_jsonl(data, filename):
    """데이터를 JSONL로 저장"""
    with open(filename, "w", encoding="utf-8") as f:
        for item in data:
            f.write(json.dumps(item, ensure_ascii=False) + "\n")
    print(f"Saved {len(data)} rows to {filename}")

def preview_jsonl(filename, num_lines=2):
    """JSONL 파일 일부 미리보기"""
    print(f"\n--- Previewing first {num_lines} lines of {filename} ---")
    with open(filename, "r", encoding="utf-8") as f:
        for i, line in enumerate(f):
            if i >= num_lines:
                break
            print(json.loads(line))  # dict로 출력

def main():
    """메인 실행 함수"""
    # 데이터셋 로드
    dataset = load_dataset("RLHFlow/pair_preference_model_dataset")["train"]
    print(f"Original dataset size: {len(dataset)}")

    # 응답 길이 토큰화
    response_a_tokens = []
    response_b_tokens = []

    for row in dataset:
        _, response_a, response_b = get_responses_from_message(row["messages"])
        if response_a and response_b:
            response_a_tokens.append(count_tokens(response_a))
            response_b_tokens.append(count_tokens(response_b))

    # Token 길이 bin 생성
    response_a_bins = create_token_bins(response_a_tokens)
    response_b_bins = create_token_bins(response_b_tokens)

    # 사전 필터링된 데이터 로드
    with open("filtered_dataset.pkl", "rb") as f:
        filtered_dataset = pickle.load(f)

    # 조건에 맞는 샘플 추출
    shorter_win_large_gap = resample_winning_shorter(filtered_dataset, response_a_bins, response_b_bins)

    # JSONL로 저장 및 미리보기
    save_as_jsonl(shorter_win_large_gap, "final_eval_dataset.jsonl")
    preview_jsonl("final_eval_dataset.jsonl", num_lines=2)

    return shorter_win_large_gap

if __name__ == "__main__":
    final_eval_dataset = main()
