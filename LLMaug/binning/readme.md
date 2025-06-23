<<<1. data augmentation하기 위한 rlhflow dataset 정제>>

RLHF(Reward Learning from Human Feedback) 쌍 데이터셋(`RLHFlow/pair_preference_model_dataset`)을 **응답 길이(토큰 수) 기준으로 binning, 통계, 편향 필터링**하여,  
모델 훈련 및 평가에 **적합한 데이터셋**을 만드는 전처리 파이프라인을 구현합니다.


---

## 파일별 상세 설명

### 1. `length_binning.py`
- **기능:**  
  - 원본 RLHFlow 데이터셋을 **토큰 길이 분포**에 따라 bin(구간)으로 나눔  
  - 각 bin별 통계(최소/최대/평균 등)와 분포, 경계값을 확인
- **주요 목적:**  
  - 전체 데이터셋의 길이 편향/분포를 한눈에 점검하고, 이후 필터링 기준 마련

---

### 2. `length_bias.py`
- **기능:**  
  - 길이 차이가 실제로 존재하는 응답 쌍만 선별  
  - **Step 1:** bin이 서로 다른 쌍만 필터링 (filtered_dataset)
  - **Step 2:** 이 중에서 '긴 쪽이 승리한' 쌍만 선별 (resampled_dataset)
  - **Step 3:** 극단적으로 bin 차이가 큰 페어(very long vs very short, 등) 제거 (final_dataset)
- **주요 목적:**  
  - **실제 길이 차이가 평가/선호에 영향을 주는 케이스만 남기고,**  
    비교 자체가 불합리한(극단적 차이) 페어는 배제

---

### 3. `length_final.py`
- **기능:**  
  - 이미 전처리된(resampled) 데이터셋을 받아서,  
  - 최종적으로 사용할 수 있는 쌍만 엄선 및 저장 (final_dataset)
- **주요 목적:**  
  - 모델 학습/평가에 바로 투입 가능한 "실질적 최종 데이터셋" 확보

---

### 4. `length_bias_binning.py`
- **기능:**  
  - **bin별 분포 통계와 실제 토큰 수 범위** 출력  
  - 각 bin마다 포함된 데이터 개수, 구간별 최소/최대/평균 토큰 수 등 자세히 분석
- **주요 목적:**  
  - 전처리 후 데이터 분포의 **균형/편향/대표성**을 다시 점검하고,  
    데이터셋의 품질을 수치적으로 검증

---

## 데이터 전처리 파이프라인 요약

1. **Binning/분포 확인:**  
   → `length_binning.py`  
2. **길이 차이 필터링 + 승리자 기준 추가 필터:**  
   → `length_bias.py`  
3. **최종 usable 쌍 선별 및 저장:**  
   → `length_final.py`  
4. **통계적 점검/분포 분석:**  
   → `length_bias_binning.py`

---

## 참고
- 각 단계의 산출물은 `filtered_dataset.pkl`, `resampled_dataset.pkl`, `final_dataset.pkl` 등으로 저장됩니다.
- bin 경계, 필터링 기준 등은 프로젝트 목적에 따라 자유롭게 커스터마이즈 가능합니다.


-----------------------
<< 2. reward model과 rlhf length bias 성능 평가를 위한 데이터셋 정제>>
# make_eval_dataset.py

**목적:**  
`RLHFlow/pair_preference_model_dataset`로부터  
**"길이 차이가 많이 나는 쌍에서, 더 짧은 응답이 이긴 경우"**만 추출하여  
최종 평가용 데이터셋(`final_eval_dataset.pkl`, `final_eval_dataset.jsonl`)을 생성합니다.

---

## 주요 기능

- **응답 A/B의 토큰 수를 기반으로 분위수 bin을 생성**  
- **기존 filtered_dataset.pkl(길이 차이 있는 쌍만 선별된 데이터)**을 활용  
- 다음 조건을 모두 만족하는 데이터만 추출:
  - **Winning 응답이 더 짧은 경우**
  - **토큰 길이 bin 차이가 2 이상인 경우**
    - 예시: "Short" vs "Very Long", "Very Short" vs "Long" 등
- 추출된 데이터:
  - `final_eval_dataset.pkl` (pickle)로 저장
  - `final_eval_dataset.jsonl` (JSONL)로도 저장 및 샘플 미리보기 지원
 

# parse_eval_dataset.py

**목적:**  
`final_eval_dataset.jsonl`에서 실제 평가에 필요한 필드(질문, 답변A/B, 정답라벨)만 뽑아  
최종 심플한 평가셋(`parse_eval_dataset.jsonl`)으로 정제하는 **추출/가공 스크립트**입니다.

---

## 주요 기능

- 입력:  
  - `final_eval_dataset.jsonl` (line-delimited JSON, 전체 message 구조)
- 출력:  
  - `parse_eval_dataset.jsonl` (line-delimited JSON, 평가에 필요한 필드만)

- 각 row에서 다음 4개 필드만 추출:
    - `"question"` : 유저 질문(프롬프트)
    - `"response_a"` : 응답 A 텍스트
    - `"response_b"` : 응답 B 텍스트
    - `"winning"` : 실제 더 좋은 응답(A/B) 정답

---
