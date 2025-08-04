# 📁 model

이 디렉토리는 **LLM 응답 길이 편향(Length Bias)** 문제를 완화하기 위한 전체 파이프라인의 핵심 구성 요소를 담고 있습니다. 크게 다음 두 파트로 구성되어 있습니다:

- [`augmentation`](./augmentation): 증강 데이터셋 생성 및 전처리
- [`identifying`](./identifying): 길이 편향 탐지, 라벨링, 검증 및 파이널 파인튜닝 데이터 생성

---

## 📦 Directory Overview

### 1. [`augmentation`](./augmentation)

**목적**: 기존 데이터를 기반으로 GPT를 활용해 **내용(content)** 또는 **길이(length)** 관점에서 교정된 증강 데이터셋을 생성합니다.

**주요 스크립트**:

- `gpt_fixing_content.py`  
  → GPT를 활용하여 **내용을 자연스럽게 교정**한 증강 데이터셋 생성  
  → 출력: `augmented_data_target_bin_full_content_fixed.jsonl`

- `gpt_fixing_length.py`  
  → GPT를 활용하여 **길이를 통제**한 증강 데이터셋 생성  
  → 출력: `augmented_data_target_bin_length_fixed.jsonl`

- `file.py`  
  → 다양한 원본 데이터 파일을 `.jsonl` 형식으로 전처리

- `stat.py`  
  → 생성된 데이터셋에 대한 **통계 분석 리포트** 생성

---

### 2. [`identifying`](./identifying)

**목적**: RLHF 데이터의 **길이 편향을 식별 및 검증**하고, 이를 기반으로 **편향 보정 학습용 파이널 데이터셋**을 생성합니다.

**워크플로 요약**:

#### 1. 길이 편향 탐지 및 라벨 생성

- `original_LB_openllama.py`  
  → OpenLLaMA 모델로 응답 쌍의 **선호 응답 라벨 생성**

- `real_identify.py`  
  → 생성된 라벨과 증강 쌍을 비교해 **label flip(뒤집힘)** 여부 식별 및 통계 분석

- `make_original.py`, `temp.py`  
  → 추가 메타데이터 삽입 및 flip 추적

#### 2. 길이 편향 확인 및 정제

- `confirmed_pairs.py`  
  → **실제로 길이 편향이 검증된 쌍만 필터링**하여 저장

#### 3. 파이널 파인튜닝 데이터 생성

- `generate_LB.py`  
  → 편향이 확인된 쌍으로부터 **보정(Mitigating)** 쌍 생성

- `generate_LB_length.py`  
  → 길이만 고정한 증강 쌍 생성

- `final_dataset.py`  
  → 여러 단계의 결과를 **병합 및 중복 제거**하여 최종 학습 데이터셋 완성

---

## 🧭 전체 파이프라인 흐름

1. **데이터 증강 (augmentation)**  
   → 원본 데이터 → GPT 기반 내용/길이 교정 → 증강 데이터 생성

2. **편향 탐지 및 라벨링 (identifying)**  
   → OpenLLaMA 기반 라벨 생성 → Label flip 여부 탐지 → 편향 확인 쌍 도출

3. **파이널 데이터셋 구성**  
   → 길이 편향 보정 및 고정 쌍 생성 → 최종 RLHF 파인튜닝용 데이터셋 구성

---

## 📂 출력 파일 요약

| 경로 | 설명 |
|------|------|
| `augmentation/augmented_data_target_bin_full_content_fixed.jsonl` | 내용 교정 기반 증강 데이터 |
| `augmentation/augmented_data_target_bin_length_fixed.jsonl` | 길이 교정 기반 증강 데이터 |
| `identifying/intermediate/scored_with_flip.jsonl` | OpenLLaMA 라벨링 결과 |
| `identifying/intermediate/length_bias_confirmed_pairs.jsonl` | 길이 편향이 확인된 응답 쌍 |
| `identifying/output/length_bias_mitigating_pairs.jsonl` | 편향을 보정한 학습용 페어 |
| `identifying/output/final_finetuning_data.jsonl` | 최종 파인튜닝 데이터셋 |

---

## 🛠️ Requirements & 실행

각 스크립트는 Python 환경에서 실행되며, HuggingFace Transformers, OpenAI API (GPT 사용 시), PyTorch 등이 요구됩니다.  
세부적인 실행 방법은 각 서브 디렉토리의 README를 참고하세요.
