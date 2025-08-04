import os
import re
import json
import subprocess
import multiprocessing
from tqdm import tqdm
from collections import defaultdict
import pandas as pd

NUM_RUNS = 3  # Number of times to run each model (for robustness)
AVAILABLE_GPUS = [0, 1, 2, 3]  # List of GPUs to use
OUTPUT_DIR = "rewardbench_results"  # Directory to save logs and results

# Model list: keys are identifiers, values are model paths or HF hub names
models = {
    "CDA_lora": "your/path/to/single_rm_all",
    "CDA_HRO(all)": "your/path/to/weq_openllama3b_finetuned_all",
    "CDA_HRO(content)": "your/path/to/weq_openllama3b_finetuned_content",
    "CDA_openlm(all)": "your/path/to/openlm_finetuned_all",
    "openlm": "openlm-research/open_llama_3b",
    "HRO": "weqweasdas/hh_rlhf_rm_open_llama_3b"
}

# Runs a single evaluation using rewardbench
def run_eval(model_path, tag, run_id):
    output_file = f"{OUTPUT_DIR}/{tag}_run{run_id}.log"
    result_file = f"{OUTPUT_DIR}/{tag}_run{run_id}_parsed.json"
    os.makedirs(os.path.dirname(output_file), exist_ok=True)

    cmd = [
        "rewardbench",
        "--model", model_path,
        "--dataset", "allenai/reward-bench",
        "--split", "full",
        "--chat_template", "raw",
    ]

    with open(output_file, "w") as f:
        process = subprocess.Popen(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1
        )

        full_output = ""
        for line in iter(process.stdout.readline, ''):
            tqdm.write(line.strip())
            f.write(line)
            full_output += line

        process.stdout.close()
        returncode = process.wait()

        if returncode != 0 or "Results:" not in full_output:
            raise RuntimeError(f"Rewardbench failed or incomplete on run {run_id} for model {tag}")

    # Attempt to extract result dictionary from stdout
    parsed_result = {}
    for line in full_output.strip().splitlines():
        if "Results:" in line and "{" in line:
            try:
                dict_str = line.split("Results:")[1].strip()
                parsed_result = json.loads(dict_str.replace("'", '"'))
                break
            except:
                pass

    with open(result_file, "w") as f:
        json.dump(parsed_result, f, indent=2)

    return output_file, result_file, parsed_result

# Extracts overall win rate score from log
def extract_overall_score(log_path):
    with open(log_path, "r") as f:
        content = f.read()
    match = re.search(r"Results:\s+([0-9.]+),\s+on", content)
    if match:
        return float(match.group(1))
    else:
        tqdm.write(f"'Results:' not found in {log_path}")
        return None

# Run evaluation for one model on one GPU
def run_model_on_gpu(gpu_id, tag, model_path, result_list):
    os.environ["CUDA_VISIBLE_DEVICES"] = str(gpu_id)
    print(f"Starting {tag} on GPU {gpu_id}")

    scores = []
    group_acc = defaultdict(list)
    per_run_groups = []

    for run in range(1, NUM_RUNS + 1):
        try:
            output_log, parsed_json_path, parsed_result = run_eval(model_path, tag, run)
            overall_score = extract_overall_score(output_log)

            if overall_score is not None:
                print(f"{tag} Run {run} on GPU {gpu_id}: win_rate = {overall_score:.4f}")
                scores.append(overall_score)
            else:
                print(f"{tag} Run {run} on GPU {gpu_id} has no win_rate")

            for group, val in parsed_result.items():
                group_acc[group].append(val)
            per_run_groups.append(parsed_result)

        except Exception as e:
            print(f"{tag} Run {run} failed on GPU {gpu_id}: {e}")

    if scores:
        result_list.append((tag, scores, dict(group_acc), per_run_groups))

# --- Main execution block ---
if __name__ == "__main__":
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    manager = multiprocessing.Manager()
    result_list = manager.list()
    jobs = []

    # Launch processes across multiple GPUs
    for i, (tag, model_path) in enumerate(models.items()):
        gpu_id = AVAILABLE_GPUS[i % len(AVAILABLE_GPUS)]
        p = multiprocessing.Process(target=run_model_on_gpu, args=(gpu_id, tag, model_path, result_list))
        jobs.append(p)
        p.start()

    for p in jobs:
        p.join()

    print("\nAll model evaluations complete.")

    # --- Save summary results ---
    summary = []
    rows = []
    for tag, scores, group_scores, per_run_groups in result_list:
        mean = sum(scores) / len(scores)
        std = (sum((s - mean) ** 2 for s in scores) / (len(scores) - 1)) ** 0.5 if len(scores) > 1 else 0
        ci95 = 1.96 * std / (len(scores) ** 0.5) if len(scores) > 1 else 0
        row = {
            "model": tag,
            "mean_winrate": round(mean, 4),
            "std": round(std, 4),
            "ci95": round(ci95, 4),
            "all_runs": ", ".join([f"{s:.4f}" for s in scores])
        }
        for group, vals in group_scores.items():
            group_mean = sum(vals) / len(vals)
            row[f"{group}_mean"] = round(group_mean, 4)
        summary.append(row)

        for i, run_group in enumerate(per_run_groups, 1):
            run_row = {"model": tag, "run": i}
            for g, v in run_group.items():
                run_row[g] = v
            rows.append(run_row)

    df = pd.DataFrame(summary)
    df.to_csv(os.path.join(OUTPUT_DIR, "summary.csv"), index=False)

    df_detail = pd.DataFrame(rows)
    df_detail.to_csv(os.path.join(OUTPUT_DIR, "per_run_group_scores.csv"), index=False)

    print("\nSummary saved to:", os.path.join(OUTPUT_DIR, "summary.csv"))
    print("Per-run group scores saved to:", os.path.join(OUTPUT_DIR, "per_run_group_scores.csv"))
