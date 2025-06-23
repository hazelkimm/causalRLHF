# model/identifying

RLHF 데이터의 **길이 편향(length bias) 식별, 라벨링, 검증 및 파이널 파인튜닝 데이터 생성** 전체 파이프라인입니다.

---

## 주요 스크립트 및 워크플로

### 1. 라벨 생성 및 편향 식별

#### **`original_LB_openllama.py`**
- **기능:**  
  - OpenLLaMA 모델을 이용하여 데이터셋의 각 쌍에 **라벨(선호 응답)**을 생성
  - 결과는 intermediate/scored_with_flip.jsonl에 저장

#### **`real_identify.py`**
- **기능:**  
  - 증강(augmented)된 쌍과 OpenLLaMA가 생성한 라벨을 비교  
  - **정답 라벨이 flip(뒤집힘)됐는지** 여부를 판단, 통계/히스토그램 출력
  - flip 통계: `intermediate/flip_analysis_openllama.json`  
  - 히스토그램: `intermediate/flip_analysis_openllama.png`

#### **`make_original.py`**
- **기능:**  
  - flip만 모아둔 파일에 **original_response 행 추가**  
  - 후속 분석 및 페어 추적에 활용

#### **`temp.py`**
- **기능:**  
  - `original_winning`, `response_type` 정보로 winning 행 추가  
  - (주로 `generate_LB`에서 사용)

---

### 2. 길이 편향 확정 및 추출

#### **`confirmed_pairs.py`**
- **기능:**  
  - **길이 편향(Length Bias)이 실제로 검증된 페어**만  
    - `identifying/intermediate/length_bias_confirmed_pairs.jsonl`에 저장

---

### 3. 파이널 데이터셋 생성

#### **`generate_LB.py`**
- **기능:**  
  - 확정된 length bias 페어로부터  
    **길이 편향 보정(length bias mitigating) 페어** 생성  
  - 산출물: `identifying/output/length_bias_mitigating_pairs.jsonl`

#### **`generate_LB_length.py`**
- **기능:**  
  - 길이만 고정한 증강 쌍(length fixed augmented pairs) 생성  
  - 산출물: `identifying/output/length_fixed_augmented_pairs.jsonl`

#### **`final_dataset.py`**
- **기능:**  
  - 여러 단계의 데이터셋을 합쳐 **최종 파인튜닝용 데이터셋** 완성 및 deduplication(중복 제거)
  - 산출물: `identifying/output/final_finetuning_data.jsonl`

---

## 전체 데이터 처리 흐름

1. **OpenLLaMA 기반 라벨 생성 및 flip 탐지**  
   - `original_LB_openllama.py` → `real_identify.py` → `make_original.py` / `temp.py`
2. **길이 편향이 확인된 페어 확정**  
   - `confirmed_pairs.py`
3. **길이 편향 보정·증강 및 파이널 파인튜닝 데이터 완성**  
   - `generate_LB.py`, `generate_LB_length.py`, `final_dataset.py`

