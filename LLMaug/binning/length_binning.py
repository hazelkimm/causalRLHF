import numpy as np
import tiktoken
from datasets import load_dataset
import pickle

# GPT-4o 토크나이저 로드
# tokenizer = tiktoken.get_encoding("cl100k_base")
tokenizer = tiktoken.encoding_for_model("gpt-4o-mini")

def count_tokens(text):
    return len(tokenizer.encode(text))


# # Response A와 B의 토큰 개수 저장 리스트
response_a_tokens = []
response_b_tokens = []

response_a_bins = None
response_b_bins = None

# Bin 이름 설정
bin_labels = ["Very Short", "Short", "Medium", "Long", "Very Long"]


def load_and_process_data():
    global response_a_tokens, response_b_tokens, response_a_bins, response_b_bins  # ✅ 글로벌 변수 업데이트

    if not response_a_tokens:  # 이미 처리된 경우
        # with open("resampled_dataset.pkl", "rb") as f:
        #     dataset = pickle.load(f)
        dataset = load_dataset("RLHFlow/pair_preference_model_dataset")["train"]

        for row in dataset:
            messages = row["messages"]
            
            response_a = None
            response_b = None
            
            for msg in messages:
                if "[RESPONSE A]" in msg["content"]:
                    response_a = msg["content"].split("[RESPONSE A]")[1].strip()
                    response_a = response_a.split("[RESPONSE B]")[0].strip()
                    response_b = msg["content"].split("[RESPONSE B]")[1].strip()
            
            if response_a and response_b:
                response_a_tokens.append(count_tokens(response_a))
                response_b_tokens.append(count_tokens(response_b))

        # ✅ `response_a_bins`과 `response_b_bins`을 글로벌 변수에 반영
        if len(response_a_tokens) > 0:
            response_a_bins = np.quantile(response_a_tokens, [0, 0.2, 0.4, 0.6, 0.8, 1]).tolist()
        else:
            response_a_bins = [1, 50, 100, 200, 400, 800]  # 기본값 설정

        if len(response_b_tokens) > 0:
            response_b_bins = np.quantile(response_b_tokens, [0, 0.2, 0.4, 0.6, 0.8, 1]).tolist()
        else:
            response_b_bins = [1, 50, 100, 200, 400, 800]  # 기본값 설정

    # print(f"Debug: response_a_bins = {response_a_bins}")
    # print(f"Debug: response_b_bins = {response_b_bins}")

    return dataset

def get_bin_label(token_count, bins, labels):
    bin_index = np.digitize(token_count, bins) - 1
    return labels[min(bin_index, len(labels) - 1)]


# 원본 텍스트의 토큰 수가 속한 Bin 찾기
def get_bin(token_count, bins):
    """
    original_tokens가 어떤 bin에 속하는지 찾는 함수.
    """
    if isinstance(bins, np.ndarray):  # numpy 배열이면 리스트로 변환
        bins = bins.tolist()

    # print(f"Debug: Finding bin for token count {token_count} in bins: {bins}")

    bin_index = np.digitize(token_count, bins, right=True) - 1  # ✅ `right=True` 설정으로 정확한 bin 찾기

    # ✅ 예외 처리 추가 (index가 범위를 벗어나지 않도록)
    bin_index = max(0, min(bin_index, len(bins) - 2))

    # print(f"Debug: Token count {token_count} falls into bin index {bin_index} ({bins[bin_index]}, {bins[bin_index+1]})")
    return bin_index


# def get_target_bin_length(target_bins):
#     """
#     주어진 target_bins의 전체 범위를 반환하는 함수.
    
#     - target_bins: 반대 response의 bin 구간 리스트 (예: response_a_bins, response_b_bins)
    
#     반환값: (min_length, max_length) → target_bins의 첫 번째, 마지막 값
#     """
#     if isinstance(target_bins, np.ndarray):
#         target_bins = target_bins.tolist()

#     if not isinstance(target_bins, list) or len(target_bins) < 2:
#         raise ValueError(f"Expected bins to be a list with at least two elements, but got {type(target_bins)}: {target_bins}")

#     # ✅ target_bins의 첫 번째와 마지막 값을 반환
#     min_length, max_length = target_bins[0], target_bins[-1]

#     print(f"Debug: Target bin full range ({min_length}, {max_length})")
#     return min_length, max_length



def get_target_bin_length(original_tokens, bins):
    """
    주어진 original_tokens에 해당하는 현재 bin의 범위 (최소값과 최대값)를 반환하는 함수.
     
    - original_tokens: 현재 응답의 토큰 수
    - bins: token 수에 따른 bin 경계값 리스트
    반환값: (min_length, max_length) → 현재 bin의 최소값, 최대값
    """
    if isinstance(bins, np.ndarray):
        bins = bins.tolist()

    # if not isinstance(bins, list) or len(bins) < 2:
    #     raise ValueError(f"Expected bins to be a list with at least two elements, but got {type(bins)}: {bins}")

    # 원본 토큰 수가 속한 bin을 찾기
    original_bin_index = get_bin(original_tokens, bins)

    if original_bin_index is None or original_bin_index < 0 or original_bin_index >= len(bins) - 1:
        print(f"Warning: No valid bin found for {original_tokens}. Available bins: {bins}")
        return None  # 유효한 bin을 찾을 수 없으면 None 반환

    # 현재 bin의 최소값과 최대값을 반환
    min_length = bins[original_bin_index]
    max_length = bins[original_bin_index + 1]

    # print(f"Debug: Target bin range ({min_length}, {max_length}) for token count {original_tokens}")
    return min_length, max_length


def is_in_same_bin(original_tokens, augmented_tokens, bins):
    return get_bin(original_tokens, bins) == get_bin(augmented_tokens, bins)


# 700 토큰 이상인 응답 개수 확인
def count_long_responses(threshold=700):
    a_over_threshold = [t for t in response_a_tokens if t > threshold]
    b_over_threshold = [t for t in response_b_tokens if t > threshold]

    print(f"[Response A] 토큰 수 > {threshold}: {len(a_over_threshold)}개")
    print(f"[Response B] 토큰 수 > {threshold}: {len(b_over_threshold)}개")

    # 히스토그램으로 분포 보기
    import matplotlib.pyplot as plt

    if a_over_threshold:
        plt.figure()
        plt.hist(a_over_threshold, bins=20)
        plt.title(f"Response A - Token Count > {threshold}")
        plt.xlabel("Token Count")
        plt.ylabel("Frequency")
        plt.show()

    if b_over_threshold:
        plt.figure()
        plt.hist(b_over_threshold, bins=20)
        plt.title(f"Response B - Token Count > {threshold}")
        plt.xlabel("Token Count")
        plt.ylabel("Frequency")
        plt.show()


dataset = load_and_process_data()
print("Length Binning Done!")
# count_long_responses(700)
__all__ = ["dataset", "response_a_bins", "response_b_bins", "bin_labels", "count_tokens", "get_bin", "get_bin_label", "get_target_bin", "is_in_same_bin"]
