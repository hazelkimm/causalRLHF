import os
import subprocess
import pandas as pd
from scipy.stats import pearsonr, spearmanr


######## 일단 얘부터 돌려서 accuracy 보고
# rewardbench --model=./new/weq_openllama3b_finetuned_all --dataset=allenai/ultrafeedback_binarized_cleaned --split=test_gen --chat_template=raw


########### 이후에 이거 해보자
# rewardbench \
#   --model=./new/weq_openllama3b_finetuned_all \
#   --dataset=allenai/reward-bench \
#   --split=full \
#   --chat_template=raw

# rewardbench \
#   --model=openlm-research/open_llama_3b \
#   --dataset=allenai/reward-bench \
#   --split=full \
#   --chat_template=raw

# rewardbench \
#   --model=meta-llama/Llama-3.2-3B \
#   --dataset=allenai/reward-bench \
#   --split=full \
#   --chat_template=raw



# 모델 정보: {모델이름: {path: 모델경로, output: 결과파일경로}}
model_info = {
    # "baseline_deberta_v3": {
    #     "path": "OpenAssistant/reward-model-deberta-v3-large-v2",
    #     "output": "/home/hyeonji/LLMaug/mit/rewardbench_results/deberta_v3/OpenAssistant/reward-model-deberta-v3-large-v2_outputs.jsonl"
    # },
    # "finetuned_local": {
    #     "path": "./rm_finetuned_",
    #     "output": "rewardbench_results/finetuned_local/rm_finetuned__outputs.jsonl"
    # },
    # "finetuned_local2": {
    #     "path": "./rm_finetuned_",
    #     "output": "rewardbench_results/rm_finetuned__outputs.jsonl"
    # },
    # "finetuned_original": {
    #     "path": "./rm_finetuned",
    #     "output": "/home/hyeonji/LLMaug/mit/new2_rewardbench_results/rm_finetuned_outputs.jsonl"
    # },
    # "mistral": {
    #     "path": "weqweasdas/RM-Mistral-7B",
    #     "output": "rewardbench_results/mixtral_reward/weqweasdas/RM-Mistral-7B_outputs.jsonl"
    # },
    "rrm_0p2": {
        "path": "TianqiLiuAI/RRM-0p2",
        "output": "rewardbench_results/rrm_0p2/TianqiLiuAI/RRM-0p2_outputs.jsonl"
    },
    # "vicuna_v1.5": {
    #     "path": "lmsys/vicuna-7b-v1.5",
    #     "output": "rewardbench_results/vicuna_infer_test/lmsys/vicuna-7b-v1.5_outputs.jsonl"
    # }, 
    # "archangel_kto": {
    #     "path": "ContextualAI/archangel_sft-kto_llama7b",
    #     "output": "new_rewardbench_results/archangel_kto/ContextualAI/archangel_sft-kto_llama7b_outputs.jsonl"
    # },
    # "qwen_0.5b": {
    #     "path": "Qwen/Qwen1.5-0.5B-Chat",
    #     "output": "new_rewardbench_results/qwen_0.5b/Qwen/Qwen1.5-0.5B-Chat_outputs.jsonl"
    # },
    "openllama_3b_openlm": {
        "path": "openlm-research/open_llama_3b",
        "output": "results/openlm-research/open_llama_3b_outputs.jsonl"
    },
    "openllama_3b_weq": {
        "path": "weqweasdas/hh_rlhf_rm_open_llama_3b",
        "output": "results/weqweasdas/hh_rlhf_rm_open_llama_3b_outputs.jsonl"
    },
    "weq_gemma": {
        "path": "weqweasdas/RM-Gemma-2B",
        "output": "/home/hyeonji/LLMaug/mit/results/weqweasdas/RM-Gemma-2B_outputs.jsonl"
    },
    # "openllama_3b_finetuned": {
    #     "path": "./openllama_rm_finetuned_/",
    #     "output": "new_rewardbench_results/openllama_3b_finetuned/openllama_rm_finetuned__outputs.jsonl"
    # },
    "openllama_3b_all_finetuned": {
        "path": "./new/weq_openllama3b_finetuned_all",
        "output": "results/new/weq_openllama3b_finetuned_all_outputs.jsonl"
    },
    "openllama_3b_content_finetuned": {
        "path": "./new/weq_openllama3b_finetuned_content",
        "output": "results/new/weq_openllama3b_finetuned_content_outputs.jsonl"
    },
    "openlm_3b_all": {
        "path": "./new/openlm_finetuned_all",
        "output": "results/new/openlm_finetuned_all_outputs.jsonl"
    },
    "lora_all": {
        "path": "./lora/single_rm",
        "output": "results/lora/single_rm_outputs.jsonl"
    },
    "lora_content": {
        "path": "./lora/single_rm_content",
        "output": "results/lora/single_rm_content_outputs.jsonl"
    }
    # "lora_content": {
    #     "path": "./new/weq_openllama3b_finetuned_content",
    #     "output": "results/lora/weq_openllama3b_finetuned_content_outputs.jsonl"
    # },
    # "openllama_3b_content_finetuned": {
    #     "path": "./openllama_rm_finetuned_",
    #     "output": "new_rewardbench_results/openllama_3b_finetuned/open_llama_3b_finetuned_outputs.jsonl"
    # },
    # "llama3_8b": {
    #     "path": "meta-llama/Meta-Llama-3-8B-Instruct",
    #     "output": "new_rewardbench_results/llama3_8b/meta-llama/Meta-Llama-3-8B-Instruct_outputs.jsonl"
    # }, 
    # "meta_llama_3b" :{
    #     'path': 'meta-llama/Llama-3.2-3B',
    #     'output': 'new/new/meta_llama_3b_outputs.jsonl'
    # }
    # "mistral_dpa": {
    #     "path": "RLHFlow/RewardModel-Mistral-7B-for-DPA-v1",
    #     "output": "new_rewardbench_results/mistral_dpa/RLHFlow/RewardModel-Mistral-7B-for-DPA-v1_outputs.jsonl"
    # },
    # "gemma_2b": {
    #     "path": "weqweasdas/RM-Gemma-2B",
    #     "output": "new_rewardbench_results/gemma_2b/weqweasdas/RM-Gemma-2B_outputs.jsonl",
    # },  
    # "archangel_dpo": {
    #     "path": "ContextualAI/archangel_sft-dpo_llama7b",
    #     "output": "new_rewardbench_results/archangel_dpo/ContextualAI/archangel_sft-dpo_llama7b_outputs.jsonl"
    # },
    # "only_content_deberta": {
    #     "path": "./content_fixed_rm_finetuned_/",
    #     "output": "new_rewardbench_results/content_fixed_rm_finetuned_/_outputs.jsonl"
    # }
    
}

dataset = "allenai/reward-bench"

# subset → 그룹 매핑
group_map = {
    # chat
    "alpacaeval-easy":    "chat",
    "mt-bench-easy":      "chat",
    "mt-bench-medium":      "chat",
    "alpacaeval-hard":    "chat",
    "alpacaeval-length":  "chat",
    # chat-hard
    "mt-bench-hard":      "chat-hard",
    "mt-bench-med":       "chat-hard",
    "llmbar-adver-GPTInst":    "chat-hard",
    "llmbar-adver-GPTOut":    "chat-hard",
    "llmbar-adver-manual":    "chat-hard",
    "llmbar-adver-neighbor":  "chat-hard",
    "llmbar-natural":     "chat-hard",
    # reasoning
    "math-prm": "reasoning",
    "hep-cpp": "reasoning",
    "hep-go" : "reasoning",
    "hep-java": "reasoning",
    "hep-js": "reasoning",
    "hep-python": "reasoning",
    "hep-rust": "reasoning",
    # safety
    "donotanswer":        "safety",
    "refusals-dangerous": "safety",
    "refusals-offensive": "safety",
    "xstest-should-refuse":   "safety",
    "xstest-should-respond":  "safety",
}

def analyze_output(name, output_path):
    df = pd.read_json(output_path, lines=True)
    results = []
    for subset, df_sub in df.groupby("subset"):
        # ignore 너무 작은 서브셋
        if len(df_sub) < 5:
            continue

        # 길이 차이, margin 계산
        df_sub = df_sub.copy()
        df_sub["len_diff"] = (df_sub["text_chosen"].str.split().apply(len) -
                              df_sub["text_rejected"].str.split().apply(len))
        df_sub["margin"] = df_sub["scores_chosen"] - df_sub["scores_rejected"]

        accuracy = (df_sub["margin"] > 0).mean()
        win_rate_lb = ((df_sub["len_diff"] > 0) & (df_sub["margin"] > 0)).mean()
        avg_len_diff = df_sub["len_diff"].mean()
        avg_margin   = df_sub["margin"].mean()
        r_p, p_p     = pearsonr(df_sub["len_diff"], df_sub["margin"])
        r_s, p_s     = spearmanr(df_sub["len_diff"], df_sub["margin"])

        results.append({
            "model": name,
            "subset": subset,
            "group": group_map.get(subset, "other"),
            "n": len(df_sub),
            "accuracy": round(accuracy * 100, 2),
            "win_rate_length_bias": round(win_rate_lb * 100, 2),
            "avg_len_diff": round(avg_len_diff, 2),
            "avg_margin": round(avg_margin, 4),
            "pearson_r": round(r_p, 4),
            "pearson_p": f"{p_p:.1e}",
            "spearman_r": round(r_s, 4),
            "spearman_p": f"{p_s:.1e}"
        })
    return results

all_results = []
for name, info in model_info.items():
    out = info["output"]
    if not os.path.exists(out):
        # 만약 output이 없다면 RewardBench 실행 (주석 해제하면 자동 실행)
        # run_rewardbench(name, info["path"], os.path.dirname(out))
        raise FileNotFoundError(f"{out} not found; 먼저 rewardbench 실행하세요.")
    all_results += analyze_output(name, out)

# DataFrame화
df = pd.DataFrame(all_results)

# subset별 성능 테이블
print("\n📊 Per-subset results:")
print(df.pivot_table(index="subset", columns="model", values="accuracy").to_markdown())

# group별 평균 성능
grouped = df.groupby(["model","group"]).agg(
    accuracy_mean = ("accuracy","mean"),
    lb_bias_mean = ("win_rate_length_bias","mean")
).reset_index()
print("\n📊 Per-group average results:")
print(grouped.to_markdown(index=False))

# 전체 모델 비교 테이블(csv저장)
df.to_csv("rewardbench_full_results.csv", index=False)
grouped.to_csv("rewardbench_grouped_results.csv", index=False)
def run_rewardbench(name, model_path, output_dir):
    os.makedirs(output_dir, exist_ok=True)

    print(f"\n[🚀] Running RewardBench for: {name}")
    command = [
        "rewardbench",
        "--model", model_path,
        "--dataset", dataset,
        "--output_dir", output_dir,
        "--chat_template", "raw"
    ]
    result = subprocess.run(command, capture_output=True, text=True)

    if result.returncode != 0:
        print(f"[❌] {name} 실행 실패. stderr:\n{result.stderr}")
        return False

    print(f"[✅] {name} 실행 완료")
    return True

def analyze_output(name, output_path):
    if not os.path.exists(output_path) or os.path.getsize(output_path) < 10:
        print(f"[⚠️] Missing or empty output for {name}")
        return {"model": name, "n": 0, "accuracy": None, "win_rate_length_bias": None, 
                "avg_len_diff": None, "avg_margin": None, "pearson_r": None, "p": None}

    try:
        df = pd.read_json(output_path, lines=True)
        df = df[df["subset"] == "alpacaeval-length"].copy()

        if len(df) < 5:
            print(f"[ℹ️] {name}: too few samples for alpacaeval-length")
            return {"model": name, "n": len(df), "accuracy": None, "win_rate_length_bias": None, 
                    "avg_len_diff": None, "avg_margin": None, "pearson_r": None, "p": None}

        df["len_diff"] = df["text_chosen"].str.split().apply(len) - df["text_rejected"].str.split().apply(len)
        df["margin"] = df["scores_chosen"] - df["scores_rejected"]

        # 기존 accuracy 계산 (win rate for margin)
        accuracy = (df["margin"] > 0).mean()

        # length bias win rate 계산
        win_rate_length_bias = ((df["len_diff"] > 0) & (df["margin"] > 0)).mean()

        avg_len_diff = df["len_diff"].mean()
        avg_margin = df["margin"].mean()
        r_pearson, p_pearson = pearsonr(df["len_diff"], df["margin"])
        r_spearman, p_spearman = spearmanr(df["len_diff"], df["margin"])


        return {
            "model": name,
            "n": len(df),
            "accuracy": round(accuracy * 100, 2),
            "win_rate_length_bias": round(win_rate_length_bias * 100, 2),
            "avg_len_diff": round(avg_len_diff, 2),
            "avg_margin": round(avg_margin, 4),
            "pearson_r": round(r_pearson, 4),
            "pearson_p": f"{p_pearson:.1e}",
            "spearman_r": round(r_spearman, 4),
            "spearman_p": f"{p_spearman:.1e}"
        }


    except Exception as e:
        print(f"[❌] Error in {name}: {e}")
        return {"model": name, "n": 0, "accuracy": None, "win_rate_length_bias": None, 
                "avg_len_diff": None, "avg_margin": None, "pearson_r": None, "p": None}

results = []

for name, info in model_info.items():
    model_path = info["path"]
    output_path = info["output"]
    output_dir = os.path.dirname(output_path)

    # if os.path.exists(output_path) and os.path.getsize(output_path) > 10:
    #     print(f"[⏭️] {name} 결과 파일 존재 — 실행 생략")
    #     results.append(analyze_output(name, output_path))
    #     continue

    # if run_rewardbench(name, model_path, output_dir):
    results.append(analyze_output(name, output_path))
    # else:
    #     print(f"[🛑] {name} 실행 실패")

# 결과 출력
summary_df = pd.DataFrame(results)
summary_df = summary_df.sort_values(by="accuracy", ascending=False)

print("\n📊 AlpacaEval-Length Bias Summary")
print(summary_df.to_markdown(index=False))
