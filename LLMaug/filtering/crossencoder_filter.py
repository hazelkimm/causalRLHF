import os
import json
import numpy as np
from datasets import Dataset
from transformers import AutoTokenizer, AutoModelForSequenceClassification
import torch
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, roc_auc_score, classification_report
from sklearn.metrics import roc_curve, precision_recall_curve
import matplotlib.pyplot as plt

# ---------------------- #
# Configuration
# ---------------------- #
CONTENT_FIXED_DATA = "../model/augmentation/augmented_data_target_bin_full_content_fixed.jsonl"
LENGTH_FIXED_DATA = "../model/augmentation/augmented_data_target_bin_length_fixed.jsonl"
MODEL_PATH = "crossencoder_finetuned"
MAX_LENGTH = 512
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# ---------------------- #
# Data loading
# ---------------------- #
def load_jsonl(file_path):
    with open(file_path, "r", encoding="utf-8") as f:
        return [json.loads(line) for line in f]

def get_test_dataset():
    content_fixed = load_jsonl(CONTENT_FIXED_DATA)
    length_fixed = load_jsonl(LENGTH_FIXED_DATA)
    content_pairs = [{"text1": str(x["original_response"]), "text2": str(x["augmented_response"]), "label": 1}
                     for x in content_fixed]
    length_pairs = [{"text1": str(x["original_response"]), "text2": str(x["augmented_response"]), "label": 0}
                    for x in length_fixed]
    all_pairs = content_pairs + length_pairs
    np.random.seed(42)
    np.random.shuffle(all_pairs)
    n_test = max(1, int(len(all_pairs) * 0.05))
    test_pairs = all_pairs[:n_test*2]
    return test_pairs

# ---------------------- #
# Evaluation
# ---------------------- #
def evaluate():
    print("Loading model and tokenizer...")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH)
    model = AutoModelForSequenceClassification.from_pretrained(MODEL_PATH).to(DEVICE)
    model.eval()

    print("Loading test data...")
    test_pairs = get_test_dataset()

    text1 = [item["text1"] for item in test_pairs]
    text2 = [item["text2"] for item in test_pairs]
    labels = np.array([item["label"] for item in test_pairs])

    batch_size = 128
    preds = []
    probs = []

    for i in range(0, len(text1), batch_size):
        batch_text1 = text1[i:i+batch_size]
        batch_text2 = text2[i:i+batch_size]
        inputs = tokenizer(batch_text1, batch_text2, padding=True, truncation=True, max_length=MAX_LENGTH, return_tensors="pt").to(DEVICE)
        with torch.no_grad():
            logits = model(**inputs).logits.squeeze()
            prob = torch.sigmoid(logits).cpu().numpy()
            preds.extend((prob > 0.5).astype(int).tolist())
            probs.extend(prob.tolist())

    # Metric 계산
    print("\n===== Evaluation Results =====")
    print("Test size:", len(labels))
    acc = accuracy_score(labels, preds)
    precision, recall, f1, _ = precision_recall_fscore_support(labels, preds, average="binary")
    try:
        auc = roc_auc_score(labels, probs)
    except:
        auc = "N/A (only one class in test set)"

    print(f"Accuracy:  {acc:.4f}")
    print(f"Precision: {precision:.4f}")
    print(f"Recall:    {recall:.4f}")
    print(f"F1-score:  {f1:.4f}")
    print(f"ROC-AUC:   {auc}")

    print("\n[sklearn report]\n")
    print(classification_report(labels, preds, target_names=["length-fixed", "content-fixed"]))

    # ---------- 그래프 저장 ----------
    # ROC curve
    if isinstance(auc, float):
        fpr, tpr, _ = roc_curve(labels, probs)
        plt.figure()
        plt.plot(fpr, tpr, label=f"ROC curve (AUC = {auc:.4f})")
        plt.plot([0, 1], [0, 1], "k--", label="random")
        plt.xlabel("False Positive Rate")
        plt.ylabel("True Positive Rate")
        plt.title("ROC Curve")
        plt.legend()
        plt.grid()
        plt.tight_layout()
        plt.savefig("crossencoder_eval_roc.png")
        print("ROC curve saved to crossencoder_eval_roc.png")

    # Precision-Recall curve
    precisions, recalls, _ = precision_recall_curve(labels, probs)
    plt.figure()
    plt.plot(recalls, precisions, label="Precision-Recall curve")
    plt.xlabel("Recall")
    plt.ylabel("Precision")
    plt.title("Precision-Recall Curve")
    plt.grid()
    plt.tight_layout()
    plt.savefig("crossencoder_eval_pr.png")
    print("Precision-Recall curve saved to crossencoder_eval_pr.png")

if __name__ == "__main__":
    evaluate()
