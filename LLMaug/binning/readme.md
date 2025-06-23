# RLHFlow Length-Aware Data Processing & Evaluation Pipeline

본 프로젝트는 RLHF(Reward Learning from Human Feedback) 쌍 데이터셋(`RLHFlow/pair_preference_model_dataset`)을  
**길이(bin) 기반 분포 분석 및 편향 필터링**으로 정제하고,  
Reward Model과 RLHF length bias 성능 평가를 위한 **특수 목적 평가셋**도 함께 구축하는 파이프라인입니다.

---

## 1. Data Augmentation & Preprocessing for RLHF Dataset

### 목적  
- **응답 길이(토큰 수)** 기준 binning, 통계, 편향 필터링을 통해  
  **모델 훈련/평가에 적합한 데이터셋** 생성

### 주요 스크립트

#### **`length_binning.py`**
- **기능:**  
  - 원본 데이터셋을 토큰 길이 분위수(bin)로 나누고,  
  - 각 bin별 분포, 경계값, 통계(최소/최대/평균 등) 확인  
- **활용:**  
  - 전체 데이터 길이 분포 및 편향, 필터 기준 점검

#### **`length_bias.py`**
- **기능:**  
  - Step 1: **bin이 서로 다른 쌍만 선별** (filtered_dataset)
  - Step 2: **더 긴 응답이 승리한** 쌍만 추출 (resampled_dataset)
  - Step 3: **극단적 길이차(very long vs very short, 등) 제거** (final_dataset)
- **활용:**  
  - 평가/선호에 실제로 영향을 줄 수 있는 **합리적 길이 차이 페어만 남기기**

#### **`length_final.py`**
- **기능:**  
  - 이미 전처리된(resampled) 데이터에서  
    최종 usable 쌍만 엄선, 저장 (final_dataset)
- **활용:**  
  - 실제 모델 학습/평가에 바로 투입 가능

#### **`length_bias_binning.py`**
- **기능:**  
  - bin별 통계 및 실제 토큰 범위 출력  
  - 각 bin의 데이터 개수, 구간별 최소/최대/평균 토큰 수 등 정밀 분석  
- **활용:**  
  - 전처리 후 데이터셋 **균형/대표성/품질 수치적 검증**

---

### **데이터 전처리 단계 요약**

1. **Binning/분포 점검:**  
   - `length_binning.py`
2. **길이 차이+승리자 필터:**  
   - `length_bias.py`
3. **최종 usable 쌍 저장:**  
   - `length_final.py`
4. **통계/분포 분석:**  
   - `length_bias_binning.py`

**산출물:**  
- `filtered_dataset.pkl`, `resampled_dataset.pkl`, `final_dataset.pkl` 등 단계별로 저장  
- bin 경계 및 필터 기준은 목적에 맞게 커스터마이즈 가능

---

## 2. Evaluation Dataset Construction (for Reward Model & Length Bias Analysis)

### 목적  
- **길이 차이가 많이 나는 쌍에서 "더 짧은 답변"이 이긴 경우**만 추출  
- Reward Model/RLHF 모델의 **length bias 평가**에 특화된 "골든셋" 구축

### 주요 스크립트

#### **`make_eval_dataset.py`**
- **기능:**  
  - 기존 filtered_dataset(길이차 쌍만) 활용  
  - **분위수 bin 차이가 2 이상**이면서  
    **더 짧은 쪽이 승리한** 쌍만 추출  
  - 산출물:
    - `final_eval_dataset.pkl` (pickle)
    - `final_eval_dataset.jsonl` (JSONL)
  - 샘플 미리보기 및 bin 통계 제공

#### **`parse_eval_dataset.py`**
- **기능:**  
  - `final_eval_dataset.jsonl`에서 실제 평가에 필요한  
    `"question"`, `"response_a"`, `"response_b"`, `"winning"`  
    4개 필드만 남기는 **심플 평가셋(`parse_eval_dataset.jsonl`) 생성**
- **활용:**  
  - A/B 평가, 리더보드 제출, 휴먼 평가 등  
    **간결한 평가용 골든셋** 생성

---

### **평가셋 전처리 단계 요약**

1. **길이차+더 짧은 쪽 승리+bin gap≥2** 추출  
   - `make_eval_dataset.py`
2. **필드 추출 및 jsonl 변환**  
   - `parse_eval_dataset.py`

**산출물:**  
- `final_eval_dataset.pkl`, `final_eval_dataset.jsonl`  
- `parse_eval_dataset.jsonl` (최종 평가셋)

---

## 데이터 처리 흐름 요약

```mermaid
graph TD
A[원본 RLHFlow 데이터셋] --> B[length_binning.py<br>길이 binning/분포/통계]
B --> C[length_bias.py<br>길이차+승리자+극단치제거]
C --> D[length_final.py<br>최종 usable 데이터셋]
D --> E[length_bias_binning.py<br>최종 분포/통계 점검]
C --> F[make_eval_dataset.py<br>길이차+짧은 쪽 승리]
F --> G[parse_eval_dataset.py<br>평가셋 필드 추출]
