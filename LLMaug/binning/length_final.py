import pickle
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import tiktoken

# 토크나이저 로드
tokenizer = tiktoken.encoding_for_model("gpt-4o-mini")

def count_tokens(text):
    return len(tokenizer.encode(text))

def get_bin(token_count, bins):
    bin_index = np.digitize(token_count, bins, right=True) - 1
    return max(0, min(bin_index, len(bins) - 2))

def get_responses_from_message(messages):
    for msg in messages:
        if "[RESPONSE A]" in msg["content"]:
            content = msg["content"]
            response_a = content.split("[RESPONSE A]")[1].split("[RESPONSE B]")[0].strip()
            response_b = content.split("[RESPONSE B]")[1].strip()
            return response_a, response_b
    return None, None

def load_resampled_dataset(path="resampled_dataset.pkl"):
    with open(path, "rb") as f:
        return pickle.load(f)

def filter_extreme_bin_gap(dataset, response_a_bins, response_b_bins):
    filtered = []
    stats = []

    for row in dataset:
        response_a, response_b = get_responses_from_message(row["messages"])
        if not response_a or not response_b:
            continue

        tokens_a = count_tokens(response_a)
        tokens_b = count_tokens(response_b)
        bin_a = get_bin(tokens_a, response_a_bins)
        bin_b = get_bin(tokens_b, response_b_bins)

        assistant = next((m["content"].strip() for m in row["messages"] if m["role"] == "assistant"), None)
        if not assistant:
            continue

        win_bin = bin_a if assistant == "A" else bin_b
        lose_bin = bin_b if assistant == "A" else bin_a

        # 제외 조건: very long vs short 이하, or long vs very short
        if (win_bin == 4 and lose_bin <= 1) or (win_bin == 3 and lose_bin == 0):
            continue  # 극단적 페어 제외

        filtered.append(row)
        stats.append({
            "response_a_tokens": tokens_a,
            "response_b_tokens": tokens_b,
            "bin_a": bin_a,
            "bin_b": bin_b,
            "winning": assistant,
            "bin_diff": abs(bin_a - bin_b)
        })

    return filtered, pd.DataFrame(stats)

def plot_distributions(df):
    print("\n📊 통계 요약:")
    print(df.describe())

    # Token length histogram
    plt.figure()
    df["response_a_tokens"].hist(alpha=0.5, label="Response A", bins=30)
    df["response_b_tokens"].hist(alpha=0.5, label="Response B", bins=30)
    plt.title("Token Length Distribution")
    plt.xlabel("Token Count")
    plt.ylabel("Frequency")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.savefig("token_length_distribution.png")

    # Bin difference histogram
    plt.figure()
    df["bin_diff"].hist(bins=range(0, df["bin_diff"].max()+2), align='left', rwidth=0.8)
    plt.title("Bin Distance Distribution")
    plt.xlabel("|Bin A - Bin B|")
    plt.ylabel("Count")
    plt.grid(True)
    plt.tight_layout()
    plt.savefig("bin_difference_distribution.png")

def main():
    print("🔍 Loading dataset...")
    dataset = load_resampled_dataset()
    print(f"Loaded {len(dataset)} rows from resampled_dataset.pkl")

    # 길이 수집
    token_lengths_a = []
    token_lengths_b = []

    for row in dataset:
        response_a, response_b = get_responses_from_message(row["messages"])
        if response_a and response_b:
            token_lengths_a.append(count_tokens(response_a))
            token_lengths_b.append(count_tokens(response_b))

    # Bin 생성
    response_a_bins = np.quantile(token_lengths_a, [0, 0.2, 0.4, 0.6, 0.8, 1]).tolist()
    response_b_bins = np.quantile(token_lengths_b, [0, 0.2, 0.4, 0.6, 0.8, 1]).tolist()

    # 극단 길이차 제외
    final_dataset, stats_df = filter_extreme_bin_gap(dataset, response_a_bins, response_b_bins)
    print(f"✅ Final dataset size (after filtering extreme bin gap): {len(final_dataset)}")

    # 저장
    with open("final_dataset.pkl", "wb") as f:
        pickle.dump(final_dataset, f)
    stats_df.to_csv("final_dataset_stats.csv", index=False)
    print("✅ Saved final_dataset.pkl and final_dataset_stats.csv")

    # 시각화
    plot_distributions(stats_df)
    print("📈 Distribution plots saved: token_length_distribution.png, bin_difference_distribution.png")

if __name__ == "__main__":
    main()
