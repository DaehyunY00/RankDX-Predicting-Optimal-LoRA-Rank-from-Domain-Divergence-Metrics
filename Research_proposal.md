# RankDX: A Diagnostic Framework for Predicting Optimal LoRA Rank from Domain Divergence Metrics

**연구 계획서 (Research Proposal) — 최종본**  
**작성자**: CMU AI/NLP 연구실 박사과정  
**지도교수**: Carnegie Mellon University, School of Computer Science  
**제출 목표**: ACL 2026 / EMNLP 2026 Workshop Track  
**연구 기간**: 2025년 9월 — 2026년 2월 (약 6개월)  
**버전**: v2.0 (상세 실험 계획 포함)  
**최종 수정**: 2026년 3월  

---

## 목차

1. [연구 개요](#1-연구-개요)
2. [연구 배경 및 동기](#2-연구-배경-및-동기)
3. [연구 공백 확인](#3-연구-공백-확인)
4. [연구 목표 및 연구 질문](#4-연구-목표-및-연구-질문)
5. [이론적 토대](#5-이론적-토대)
6. [연구 방법론](#6-연구-방법론)
7. [실험 설계 상세](#7-실험-설계-상세)
8. [평가 프로토콜](#8-평가-프로토콜)
9. [예상 결과 및 가설](#9-예상-결과-및-가설)
10. [코드 아키텍처](#10-코드-아키텍처)
11. [컴퓨팅 자원 계획](#11-컴퓨팅-자원-계획)
12. [한계점 및 반박 전략](#12-한계점-및-반박-전략)
13. [연구 일정](#13-연구-일정)
14. [논문 구조 계획](#14-논문-구조-계획)
15. [핵심 참고문헌](#15-핵심-참고문헌)

---

## 1. 연구 개요

### 1.1 한 줄 요약

> 대규모 언어 모델을 새 도메인에 적응시킬 때, 훈련을 시작하기 전에 데이터 분포 거리만으로 최적 LoRA rank를 예측하는 최초의 진단 프레임워크를 제안한다.

### 1.2 핵심 기여 (Contributions)

| # | 기여 | 유형 |
|---|------|------|
| C1 | 훈련 전 도메인 거리 측정만으로 최적 LoRA rank를 예측하는 최초의 진단 프레임워크 RankDX 제안 | 방법론 |
| C2 | 5개 도메인 × 6개 rank × 2개 모델 = 60 runs의 체계적 rank sweep 실증 데이터 | 실증 |
| C3 | 5가지 도메인 거리 지표(PPL Gap, JS Divergence, Vocab Overlap, Embedding Distance, Probe Accuracy)의 예측력 비교 분석 | 분석 |
| C4 | 즉시 활용 가능한 rank 권고 룩업 테이블 제공 (단일 forward pass가 5회 grid search 대체) | 실용 |

### 1.3 Abstract (영문)

We propose **RankDX**, the first diagnostic framework that predicts the optimal LoRA rank for parameter-efficient domain adaptation of large language models (LLMs) *before any training occurs*, using only lightweight domain divergence metrics measured on the target corpus. While numerous methods adapt LoRA rank dynamically *during* training (AdaLoRA, ElaLoRA, GraLoRA), no existing work establishes a principled mapping from pre-training domain divergence to optimal rank. Drawing on the intrinsic dimensionality hypothesis (Aghajanyan et al., 2021) and empirical evidence that LoRA's performance gap widens for domain-distant corpora (Biderman et al., 2024), we conduct a systematic 60-run rank sweep across 5 domains and 2 model families, measure 5 domain divergence metrics, and fit a predictive regression framework. Our results are expected to show that PPL Gap correlates most strongly with optimal rank (Pearson r > 0.80), that the rank–divergence relationship generalizes across model families, and that RankDX enables practitioners to predict the necessary rank with a single model forward pass rather than an expensive grid search.

---

## 2. 연구 배경 및 동기

### 2.1 LoRA와 Rank 선택 문제

LoRA(Low-Rank Adaptation; Hu et al., 2022)는 사전학습된 가중치 행렬의 업데이트를 저차원 행렬 분해로 근사한다:

```
W' = W + ΔW = W + BA
where B ∈ ℝ^(d×r), A ∈ ℝ^(r×d), r ≪ min(d)
```

이 구조는 전체 파라미터의 0.01~1% 미만만 학습하면서 전체 파인튜닝에 근접한 성능을 달성한다. `r` (rank)은 LoRA의 유일한 구조적 하이퍼파라미터로, 적응의 표현력을 결정한다.

**현재 관행의 문제**: rank 선택은 완전히 ad hoc하다. 연구자들은 `r ∈ {4, 8, 16, 32, 64}` 중에서 그리드 서치로 선택하며, 이는 도메인당 5회 전체 훈련 실험을 요구한다. Colab Pro T4 기준 3B 모델에서 도메인당 약 10–15 GPU 시간이 소요된다.

### 2.2 Rank가 중요한 이유: 최신 실증 연구

**Biderman et al. (TMLR 2024)**의 결정적 발견:
- Llama-2-7B 기준, 완전 파인튜닝은 rank **160–320**에 해당하는 가중치 업데이트를 학습
- 일반적 LoRA 설정(r=16–64)은 이보다 **10–100배 낮은 rank** 사용
- 코드·수학 도메인(일반 텍스트와 분포 거리가 먼 도메인)에서 LoRA vs Full FT 성능 갭이 더 큼
- 하이퍼파라미터 중요도 순서: **학습률 > target modules > rank**

```
Biderman et al. 핵심 발견:
도메인이 사전학습 분포에서 멀수록 → 필요한 rank가 높아진다
→ 이것이 RankDX의 핵심 가설
```

**GraLoRA (Jung et al., NeurIPS 2025 Spotlight)**:
- Gradient entanglement: 표준 LoRA에서 rank가 일정 수준 이상이면 성능이 정체 또는 하락
- LLaMA3.1-8B HumanEval+에서 LoRA: r=64에서 58.1% → r=128에서 55.8% *하락*
- **rank의 실효 상한**: 도메인별로 존재하며, 이를 예측할 수 없으면 과적합 위험

**SR-LoRA (Zhang et al., 2025)**:
- 사전학습 가중치 행렬의 stable rank를 rank 배분 prior로 사용
- Pearson correlation 0.7538 (stable rank ↔ LoRA 성능)
- 단, **model-side** 정보만 사용 (data-side 정보 미활용 → RankDX의 차별점)

**Lee et al. (2026) "Learning Rate Matters"**:
- 42편의 LoRA 변형 논문 중 3개 이상 하이퍼파라미터를 동시에 튜닝한 논문: 30% 미만
- 적절한 학습률 조정 시 vanilla LoRA가 대부분의 변형과 동등한 성능
- → **실험 방법론적 함의**: rank 실험 시 LR을 반드시 rank와 분리 제어해야 함

### 2.3 도메인 거리 측정의 선행 연구

NLP에서 도메인 거리 측정은 오래된 연구 전통을 가지지만, **PEFT와의 연결은 시도된 바 없다**:

- **Proxy A-distance** (Ben-David et al., 2010): 이진 분류기 오류율 기반 도메인 거리
- **Cross-entropy difference** (Moore & Lewis, 2010): in-domain vs general LM의 PPL 차이
- **JS Divergence on unigrams** (Plank & van Noord, 2011; Ruder & Plank, 2017): 파싱 도메인 유사성의 강력한 기준선
- **Gururangan et al. (ACL 2020)**: 도메인 적응형 사전학습(DAPT)이 가장 효과적인 도메인 = PPL 감소폭이 가장 큰 도메인 (암묵적으로 PPL gap ↔ 도메인 거리 연결)

---

## 3. 연구 공백 확인

### 3.1 Rank 결정 방법의 분류 체계

```
                    언제 rank를 결정하는가?
                    ┌─────────────────────────────────────────┐
                    │  훈련 전 (Training-Free)  │  훈련 중 (During Training)  │
┌───────────────────┼─────────────────────────────────────────┤
│ 모델 측 정보      │  SR-LoRA (stable rank)    │  AdaLoRA, ElaLoRA,         │
│ (Model-side)      │  PiSSA (SVD init)         │  ARD-LoRA, GraLoRA,        │
│                   │  ConsNoTrainLoRA          │  AutoLoRA, NormAL LoRA     │
├───────────────────┼─────────────────────────────────────────┤
│ 데이터 측 정보    │  ★ 공백 ← RankDX         │  (없음)                    │
│ (Data-side)       │  (본 연구의 위치)         │                            │
└───────────────────┴─────────────────────────────────────────┘
```

### 3.2 공백 확인 결과

80편 이상의 논문(ACL, EMNLP, ICLR, NeurIPS, NAACL, arXiv 2022–2026)을 검토한 결과:

**데이터 분포 거리(domain divergence)를 사전에 측정하여 최적 LoRA rank를 예측하는 논문은 단 한 편도 존재하지 않는다.**

가장 가까운 선행 연구와의 비교:

| 논문 | 방법 | RankDX와의 차이 |
|------|------|-----------------|
| SR-LoRA (2025) | 가중치 행렬 stable rank → rank prior | 모델 측 정보, 데이터 분포 미활용 |
| Wang et al. (2025, PINNs) | 도메인 거리 → rank 상관 (물리 신경망) | LLM 미적용, NLP 지표 미사용 |
| MARS (2026) | 스케일링 법칙 → rank 예측 | 파일럿 학습 필요 (zero-cost 아님) |
| ElaLoRA (2025) | 훈련 중 동적 rank 배분 | 훈련 후 결정 |

---

## 4. 연구 목표 및 연구 질문

### 4.1 주 연구 질문 (Research Questions)

**RQ1 (측정 가능성)**  
5가지 도메인 거리 지표는 5개 도메인에서 일관된 도메인 거리 순서를 생성하는가?  
*성공 기준*: 5가지 지표 중 4가지 이상이 동일한 도메인 순서를 생성

**RQ2 (예측 가능성)**  
도메인 거리 지표와 최적 LoRA rank 사이에 통계적으로 유의미한 상관관계가 존재하는가? 어떤 지표가 가장 예측력이 높은가?  
*성공 기준*: 최소 1개 지표에서 Pearson r > 0.70, p < 0.05

**RQ3 (일반화 가능성)**  
rank–divergence 관계는 Qwen2.5-3B와 Llama-3.2-1B 두 모델 패밀리에서 일관되게 성립하는가?  
*성공 기준*: 두 모델에서 도메인 간 rank 순서가 Spearman ρ > 0.70으로 일치

**RQ4 (실용성)**  
RankDX의 rank 권고 룩업 테이블은 그리드 서치 대비 domain accuracy에서 통계적으로 동등한 결과를 달성하는가?  
*성공 기준*: 권고 rank vs 최적 rank의 domain accuracy 차이 < 2pp

### 4.2 세부 가설 (Hypotheses)

| 가설 | 내용 | 검증 방법 |
|------|------|-----------|
| H1 | PPL Gap이 5가지 지표 중 최적 rank와 가장 높은 Pearson r을 보인다 (r > 0.80) | 상관분석 |
| H2 | rank–divergence 관계는 단조증가(monotonically increasing)하며 대략 로그-선형이다 | 회귀 분석 |
| H3 | 도메인별 최적 rank 순서: 과학 < 금융 < 법률 ≈ 의료 < 코드 | rank sweep 결과 비교 |
| H4 | GraLoRA의 gradient entanglement 현상(rank 상한)이 의료·코드 도메인에서 재현된다 | rank 128 실험 |
| H5 | leave-one-domain-out CV에서 예측 오차(MAE) < 8 rank points | 예측 모델 검증 |

---

## 5. 이론적 토대

### 5.1 내재적 차원 이론 (Intrinsic Dimensionality)

Aghajanyan et al. (ACL 2021)은 파인튜닝의 효과성을 **내재적 차원(intrinsic dimension)** 개념으로 설명했다:

```
d_90: 전체 파인튜닝 성능의 90%를 달성하기 위한 
      최소 자유 파라미터 수 (무작위 부분공간에서 최적화)
```

핵심 발견:
- RoBERTa (MRPC): d_90 ≈ **200** (전체 125M 파라미터 대비 극소)
- 사전학습은 내재적 차원을 점진적으로 감소시킴
- **태스크/도메인이 사전학습과 다를수록 d_90이 높아짐**

LoRA의 rank ≈ 내재적 차원의 근사이므로, 도메인 거리가 d_90을 높인다면 최적 rank도 높아진다.

```
이론적 연쇄:
도메인 거리 증가 → 내재적 차원(d_90) 증가 → 필요한 LoRA rank 증가
       (측정 가능)         (이론적 연결)              (실험으로 확인)
```

### 5.2 Rank와 학습 역학

**rsLoRA (Kalajdzievski, 2023)**:
- 표준 LoRA 스케일링(α/r)이 높은 rank에서 학습을 느리게 함
- 올바른 스케일링: α/√r (rank에 따른 적절한 학습률 스케일링)
- → RankDX 실험에서 `lora_alpha = rank * 2` 설정이 이를 부분적으로 반영

**LoRA-Squeeze (Vulić et al., 2026)**:
- 높은 rank로 훈련 후 SVD 압축 시 직접 낮은 rank로 훈련보다 우수
- 이는 훈련 rank와 실효 rank(effective rank)의 차이를 시사
- → RankDX는 "훈련 rank"를 예측한다 (실효 rank는 별개)

### 5.3 도메인 거리와 성능 간 관계의 이론

**Ben-David et al. (2010)** 이론:
```
ε_T(h) ≤ ε_S(h) + d_A(D_S, D_T) + λ
```
- ε_T: 타겟 도메인 오류, ε_S: 소스 도메인 오류
- d_A: 프록시 A-거리 (도메인 분포 차이)
- λ: 이상적 결합 오류 (실제로 작다고 가정)

이 이론이 말하는 것: **도메인 거리 d_A가 클수록 적응에 더 많은 용량(capacity)이 필요**하고, LoRA에서 용량은 rank에 의해 결정된다.

---

## 6. 연구 방법론

### 6.1 방법론 개요

```
RankDX 파이프라인:

[단계 1: 도메인 거리 측정]
타겟 도메인 코퍼스 → 5가지 거리 지표 계산 (훈련 없음, ~30분)
                              ↓
              divergence_vector = [ppl_gap, js_div, vocab_dist, emb_dist, probe_dist]

[단계 2: Rank Sweep 실험]
(모델, 도메인, r) × 60 runs → domain_acc, Δ-MMLU 측정
                              ↓
              optimal_rank = Pareto{domain_acc, forgetting_retention}

[단계 3: 예측 모델 학습]
{divergence_vector → optimal_rank} 회귀 (LOO-CV)
                              ↓
              RankDX 룩업 테이블 (PPL Gap 구간 → 권장 rank)
```

### 6.2 실험 대상 모델

| 모델 | 파라미터 | MMLU (5-shot) | MMLU-Pro | HuggingFace ID | 라이선스 |
|------|----------|---------------|----------|----------------|---------|
| Qwen2.5-3B-Instruct | 3.09B | ~65% | 43.7% | `Qwen/Qwen2.5-3B-Instruct` | Qwen Research |
| Llama-3.2-1B-Instruct | 1.24B | 32.2% | 22.6% | `meta-llama/Llama-3.2-1B-Instruct` | Llama 3.2 |

**모델 선정 근거**:
- Qwen2.5-3B: Colab T4 16GB에서 QLoRA 4-bit 시 ~6.5GB VRAM → 안전 마진 충분
- Llama-3.2-1B: 다른 모델 패밀리로 일반화 가능성 검증
- 두 모델은 아키텍처, 사전학습 데이터, 언어가 다름 → 강력한 비교 기반

### 6.3 실험 대상 도메인

| 도메인 | 학습 데이터 | 평가 데이터 | 예상 거리 | 근거 |
|--------|------------|------------|-----------|------|
| 의료 (Medical) | `openlifescienceai/medmcqa` (2K) | `GBaker/MedQA-USMLE-4-options` (1K) | 높음 | 전문 의학 용어 밀도 |
| 법률 (Legal) | `nguha/legalbench` train | `nguha/legalbench` eval | 높음 | 법률 용어, 형식 논리 |
| 코드 (Code) | Magicoder-Evol (2K) | `openai/openai_humaneval` (164) | 매우 높음 | 프로그래밍 언어 ≠ 자연어 |
| 금융 (Finance) | `FinGPT/fingpt-sentiment-train` (2K) | `cais/mmlu` econometrics | 중간 | 수치, 경제 용어 |
| 과학 (Science) | `allenai/ai2_arc` ARC-Challenge train | `allenai/ai2_arc` ARC-Challenge test | 중간-낮음 | STEM 지식, 일반 어휘 |

**도메인 선정 근거**: 어휘적(lexical), 통사적(syntactic), 의미적(semantic) 다양성을 최대화하여 도메인 거리 스펙트럼 전반을 커버.

---

## 7. 실험 설계 상세

### 7.1 도메인 거리 측정 (Phase 1)

#### 지표 1: PPL Gap (Perplexity Gap)

**정의**: 베이스 LLM이 타겟 도메인 텍스트에 부여하는 퍼플렉시티와 일반 텍스트 PPL의 차이

```python
PPL_Gap(domain) = PPL_model(domain_corpus) - PPL_model(reference_corpus)

# 구현
PPL(texts) = exp( -1/N Σ log P_model(t_i | t_{i-1},...,t_1) )
```

**계산 비용**: 단일 forward pass, 훈련 없음, ~5분/도메인  
**이론적 근거**: Moore & Lewis (2010) — PPL 차이가 in-domain 데이터 선택의 강력한 신호  
**M4 환경**: Qwen2.5-1.5B-Instruct로 측정 (3B보다 가볍고 동일한 방향성)

#### 지표 2: JS Divergence (Jensen-Shannon Divergence)

**정의**: 두 도메인의 토큰 빈도 분포 간 JS 발산

```python
JS(P_domain || P_ref) = 0.5 * KL(P || M) + 0.5 * KL(Q || M)
where M = (P + Q) / 2

# 구현: 상위 10,000 토큰 빈도 분포
```

**계산 비용**: CPU 전용, ~3분/도메인  
**이론적 근거**: Ruder & Plank (2017) — transfer learning 데이터 선택에서 JS가 일관적으로 강력한 기준선  
**특성**: 대칭, 범위 [0, log(2)], 지지가 겹치지 않아도 정의됨

#### 지표 3: Vocabulary Overlap

**정의**: 두 도메인의 상위 토큰 집합 간 Jaccard 유사도의 역수

```python
Vocab_Distance = 1 - Jaccard(top_k_domain, top_k_ref)
               = 1 - |A ∩ B| / |A ∪ B|
```

**계산 비용**: CPU 전용, ~2분/도메인  
**특성**: 가장 해석 가능한 지표. 법률·의료는 전문 용어로 인해 낮은 overlap 예상

#### 지표 4: Embedding Distance

**정의**: 두 도메인 텍스트의 평균 임베딩 벡터 간 코사인 거리

```python
Embed_Distance = 1 - cosine_sim(mean_embed(domain), mean_embed(ref))
              = 1 - (μ_d · μ_r) / (||μ_d|| ||μ_r||)

# BGE-small-en-v1.5 사용 (경량, 범용)
```

**계산 비용**: GPU/MPS 추론, ~10분/도메인  
**특성**: 의미론적 차이를 포착. JS Divergence(어휘적)와 상보적

#### 지표 5: Probe Accuracy (Proxy A-distance)

**정의**: 동결 LLM 표현으로 도메인을 분류하는 선형 프로브의 정확도를 거리로 변환

```python
Probe_Distance = 2 * (probe_accuracy - 0.5)
# 50% 정확도(랜덤) = 거리 0.0
# 100% 정확도(완전 분리) = 거리 1.0

# 구현: 마지막 레이어 히든 스테이트 → LogisticRegression (5-fold CV)
```

**계산 비용**: 표현 추출(GPU) + 소형 분류기 학습(CPU), ~15분/도메인  
**이론적 근거**: Ben-David et al. (2010)의 Proxy A-distance의 현대적 구현

#### 측정 요약

| 지표 | 범위 | 계산 비용 | 이론 기반 | M4 Mac 가능 |
|------|------|----------|----------|------------|
| PPL Gap | [0, ∞) | ~5분 (forward pass) | Moore & Lewis 2010 | ✓ (1.5B 모델) |
| JS Divergence | [0, log(2)] | ~3분 (CPU) | Ruder & Plank 2017 | ✓ |
| Vocab Distance | [0, 1] | ~2분 (CPU) | Blitzer et al. 2006 | ✓ |
| Embedding Distance | [0, 2] | ~10분 (GPU/MPS) | Sentence-BERT | ✓ |
| Probe Distance | [0, 1] | ~15분 (GPU+CPU) | Ben-David et al. 2010 | ✓ |
| **합계** | | **~35분/도메인** | | |

전체 5개 도메인 측정: **약 3시간** (M4 Mac에서 1회 실행)

### 7.2 QLoRA Rank Sweep 실험 (Phase 2)

#### 고정 하이퍼파라미터 (Lee et al. 2026 권고 준수)

```python
# 절대 변경 금지 — rank와 독립적으로 제어
FIXED_HYPERPARAMS = {
    "learning_rate": 2e-4,           # rank와 분리 (Lee et al. 2026)
    "batch_size": 2,
    "gradient_accumulation": 8,      # 유효 배치 = 16
    "epochs": 3,
    "max_seq_length": 2048,
    "lr_scheduler": "cosine",
    "warmup_ratio": 0.03,
    "seed": 42,
    "fp16": True,                    # T4 GPU (bf16 미지원)
    "lora_dropout": 0,
    "bias": "none",
    "target_modules": [              # ALL linear layers (Biderman et al. 권고)
        "q_proj", "k_proj", "v_proj", "o_proj",
        "gate_proj", "up_proj", "down_proj"
    ]
}

# 변수
RANK_SWEEP = [2, 4, 8, 16, 32, 64]   # 6 levels
ALPHA_RULE = lambda r: r * 2          # rsLoRA 권장: α/√r 안정화
```

**`alpha = 2r`을 선택한 이유**: rsLoRA (Kalajdzievski, 2023)의 스케일링 법칙에 따라 `scale = α/√r`로 유지되어야 함. `α = 2r`이면 `scale = 2r/√r = 2√r`으로 rank 증가에 따라 적절히 증가.

#### 실험 행렬 (60 runs)

```
         r=2   r=4   r=8   r=16  r=32  r=64
Qwen3B:
  medical  ○     ○     ○     ○     ○     ○
  legal    ○     ○     ○     ○     ○     ○
  code     ○     ○     ○     ○     ○     ○
  finance  ○     ○     ○     ○     ○     ○
  science  ○     ○     ○     ○     ○     ○

Llama1B:
  medical  ○     ○     ○     ○     ○     ○
  legal    ○     ○     ○     ○     ○     ○
  code     ○     ○     ○     ○     ○     ○
  finance  ○     ○     ○     ○     ○     ○
  science  ○     ○     ○     ○     ○     ○

총 60 runs × ~30분 = 30 Colab 세션 (세션당 2 runs)
```

#### 각 Run의 저장 정보

```
run_{model}_{domain}_r{rank}/
├── adapter_model.safetensors    # LoRA 어댑터 가중치
├── adapter_config.json          # rank, alpha, target_modules
├── training_args.json           # 모든 하이퍼파라미터
├── training_log.jsonl           # 스텝별 loss, GPU 메모리
└── metadata.json                # run_id, 시작/종료 시각, 소요 시간
```

### 7.3 레이어별 분석 (선택적 심화)

각 Run 완료 후 추가 측정 (10분 추가):

```python
# 레이어별 LoRA 어댑터 gradient norm 분석
for layer_name, param in model.named_parameters():
    if 'lora' in layer_name and param.requires_grad:
        grad_norm = param.grad.norm().item()
        # attention vs FFN 비교
        # 도메인별 preferred layer 패턴 식별
```

**기대 발견**: Biderman et al. (2024)이 코드·수학 도메인에서 MLP 레이어 LoRA가 중요하다고 보고 → 도메인 유형별 최적 target_modules 패턴 도출 가능

---

## 8. 평가 프로토콜

### 8.1 주 평가 지표: Domain Accuracy

각 도메인 평가 방법:

```python
# 표준 프롬프트 형식 (모든 도메인 통일)
prompt_template = """Question: {question}
A) {A}  B) {B}  C) {C}  D) {D}
Answer:"""

# 생성 설정 (재현성 보장)
generation_config = {
    "max_new_tokens": 5,    # 단일 토큰 답변
    "temperature": 0,        # Greedy decoding
    "do_sample": False
}
```

**도메인별 특수 처리**:

| 도메인 | 특수 처리 |
|--------|-----------|
| 의료 (MedQA) | `answer_idx` 컬럼 → A/B/C/D 변환 |
| 법률 (LegalBench) | 이진 분류 (yes/no) → 정확도 |
| 코드 (HumanEval) | 함수 시그니처 패턴 매칭 기반 pass@1 근사 |
| 금융 (MMLU-econometrics) | 표준 4지선다 |
| 과학 (ARC-Challenge) | `answerKey` 컬럼 (A/B/C/D/1/2/3/4) |

### 8.2 이차 평가 지표: 망각 측정 (Catastrophic Forgetting)

```
Δ-MMLU-Pro = MMLU_Pro_after_FT - MMLU_Pro_before_FT

측정 방법:
- MMLU-Pro (TIGER-Lab/MMLU-Pro) 테스트셋
- 500문항 고정 서브셋 (seed=42, 전체 실험 동일)
- 파인튜닝 전 1회, 각 체크포인트마다 1회 측정
- 시간 비용: ~10분/모델
```

**망각 해석**:
- `Δ > 0`: 일반 능력 향상 (드뭄)
- `Δ ≈ 0`: 안정적 적응 (이상적)
- `Δ < 0`: 망각 발생 (rank에 따른 패턴 분석)

Biderman et al. (2024)의 "forgets less" 현상: LoRA는 낮은 rank 덕분에 일반 능력을 full FT보다 잘 보존 → 이것이 RankDX에서 왜 rank 상한이 존재하는지 설명

### 8.3 Pareto 최적 Rank 결정

단순히 domain accuracy가 가장 높은 rank가 아닌, **accuracy–retention Pareto frontier**에서 최적 rank를 결정:

```
Pareto Optimal Rank r*:
1. 두 목표 정규화:
   acc_norm = (acc - min_acc) / (max_acc - min_acc)
   ret_norm = (delta + |min_delta|) / (max_delta - min_delta)  # 망각 적을수록 좋음

2. Pareto frontier 식별:
   r ∈ Pareto iff ∄ r' : acc_norm(r') > acc_norm(r) AND ret_norm(r') > ret_norm(r)

3. Frontier에서 Harmonic Mean 최대화:
   r* = argmax_r HM(acc_norm(r), ret_norm(r))
```

### 8.4 공정성 보장 (Fairness Controls)

Lee et al. (2026)의 권고에 따른 교란 변수 통제:

| 교란 변수 | 통제 방법 |
|-----------|-----------|
| 학습률 | 모든 rank에서 2e-4 고정 (rank와 분리) |
| 배치 크기 | 유효 배치 16 고정 (batch 2 × accum 8) |
| 에폭 수 | 3 고정 |
| 데이터 수 | 도메인당 2,000 샘플 고정 |
| 랜덤 시드 | 42 고정 (data shuffle, weight init, training) |
| 평가 서브셋 | MMLU-Pro 500문항 고정 (seed=42 샘플링) |

---

## 9. 예상 결과 및 가설

### 9.1 예상 도메인 거리 순서

```
낮음 ←────────────────────────────────────────────────────→ 높음

Science ≈ Finance  <  Legal  <  Medical  <<  Code
(PPL Gap 예상: ~50)  (~100) (~200)   (~300)    (~500+)
```

**근거**:
- 과학(ARC): STEM 지식은 웹 텍스트에 풍부 → 낮은 PPL Gap
- 금융: 수치 추론 필요하지만 경제 뉴스 등 사전학습 데이터 충분
- 법률: 전문 법률 용어 + 라틴어 표현 + 형식 논리 → 높은 거리
- 의료: 의학 용어 극도 전문화, 약어 다수 → 높은 거리
- 코드: Python/Java ≠ 영어 자연어 → 매우 높은 PPL Gap

### 9.2 예상 최적 Rank 매핑

| 도메인 | 예상 r* (Qwen2.5-3B) | 예상 r* (Llama-3.2-1B) | PPL Gap 예상 |
|--------|---------------------|----------------------|-------------|
| Science | r = 4–8 | r = 2–4 | < 100 |
| Finance | r = 8–16 | r = 4–8 | 100–200 |
| Legal | r = 16–32 | r = 8–16 | 200–350 |
| Medical | r = 32–64 | r = 16–32 | 250–400 |
| Code | r = 32–64 | r = 16–32 | > 400 |

**Note**: Llama-1B는 용량이 작아 절댓값은 낮겠지만 **도메인 간 순서**는 일치 예상 (H3)

### 9.3 예상 rank–divergence 함수 형태

```
r*(domain) ≈ α × log(PPL_Gap(domain)) + β

또는 구간별 단계 함수:
PPL Gap < 100    → r = 4–8
PPL Gap 100–200  → r = 16
PPL Gap 200–350  → r = 32
PPL Gap > 350    → r = 64
```

### 9.4 예상 상관 분석 결과

| 지표 | 예상 Pearson r (vs. r*) | 예상 순위 |
|------|------------------------|----------|
| PPL Gap | 0.80–0.90 | 1위 (최고 예측력) |
| Probe Distance | 0.70–0.85 | 2위 |
| Embedding Distance | 0.65–0.80 | 3위 |
| JS Divergence | 0.60–0.75 | 4위 |
| Vocab Distance | 0.55–0.70 | 5위 |

PPL Gap이 가장 높은 예측력을 보일 것으로 예상하는 이유: 모델이 실제로 도메인 텍스트를 얼마나 "낯설게" 느끼는지를 직접 측정하기 때문 (Gururangan et al. 2020의 암묵적 근거 참조)

---

## 10. 코드 아키텍처

### 10.1 파일 구조

```
RankDX/
├── rankdx/
│   ├── __init__.py
│   ├── config.py                   # 모든 실험 설정 (dataclass)
│   ├── data_loader.py              # HF 데이터셋 로드 및 전처리
│   ├── utils.py                    # 유틸리티 (seed, logging, GPU memory)
│   ├── divergence_metrics.py       # 5가지 거리 지표 (DivergenceCalculator)
│   ├── qlora_trainer.py            # QLoRA 훈련 파이프라인 (Unsloth)
│   ├── evaluator.py                # 평가 하네스 (domain acc + MMLU-Pro)
│   ├── analysis.py                 # 통계 분석 + 예측 모델
│   └── visualize.py                # Figure 1–3 생성
├── scripts/
│   ├── run_cpu_divergence.py       # CPU 전용 거리 지표 실행
│   ├── run_gpu_divergence.py       # GPU 거리 지표 실행 (M4 MPS)
│   └── build_divergence_matrix.py  # 결과 통합 → divergence_matrix.json
├── notebooks/
│   └── colab_runner.ipynb          # Colab 세션 오케스트레이터
├── results/
│   ├── divergence/
│   │   ├── cpu_metrics_partial.json
│   │   ├── gpu_metrics_partial.json
│   │   └── divergence_matrix.json  # ★ 최종 산출물
│   ├── checkpoints/                # LoRA 어댑터 (Google Drive)
│   ├── experiment_log.csv          # 전체 60 runs 결과
│   └── figures/
│       ├── divergence_heatmap.png
│       ├── rank_accuracy_curves.pdf
│       ├── divergence_rank_scatter.pdf
│       └── pareto_frontiers/
├── tests/
│   └── test_pipeline.py
├── requirements_colab.txt
├── requirements_m4.txt
└── CLAUDE.md                       # Claude Code 전용 프로젝트 지시사항
```

### 10.2 핵심 모듈 인터페이스

```python
# config.py
@dataclass
class RankDXConfig:
    DOMAINS: Dict[str, DomainConfig]
    MODELS: Dict[str, str]           # {"qwen3b": "Qwen/...", "llama1b": "meta-llama/..."}
    RANK_SWEEP: List[int]            # [2, 4, 8, 16, 32, 64]
    LORA_DEFAULTS: LoRAConfig
    TRAIN_DEFAULTS: TrainConfig
    PATHS: PathConfig
    FORGETTING_BENCHMARK: BenchmarkConfig

# divergence_metrics.py
class DivergenceCalculator:
    def compute_ppl_gap(self, domain_texts, reference_texts) -> Dict
    def compute_js_divergence(self, domain_texts, reference_texts) -> Dict
    def compute_vocab_overlap(self, domain_texts, reference_texts) -> Dict
    def compute_embedding_distance(self, domain_texts, reference_texts) -> Dict
    def compute_probe_accuracy(self, domain_texts, reference_texts) -> Dict
    def compute_all(self, domain_name, domain_texts, reference_texts) -> Dict

# qlora_trainer.py
class QLoRATrainer:
    def load_model(self, rank: int) -> Tuple[Model, Tokenizer]
    def train(self, domain_name: str, rank: int, run_id: str) -> Dict
    def cleanup(self) -> None

# evaluator.py
class RankDXEvaluator:
    def evaluate_domain_accuracy(self, model, tokenizer, domain, n) -> Dict
    def evaluate_mmlu_pro(self, model, tokenizer, n) -> Dict
    def evaluate_checkpoint(self, checkpoint_path, domain, run_id) -> Dict

def compute_pareto_optimal_rank(results_df, domain, model_key) -> Dict

# analysis.py
def load_experiment_data(config) -> pd.DataFrame
def find_optimal_ranks(df) -> pd.DataFrame
def compute_divergence_rank_correlations(optimal_df) -> pd.DataFrame
def fit_predictive_model(optimal_df) -> Dict[str, Model]
def generate_lookup_table(optimal_df) -> pd.DataFrame
```

### 10.3 CLAUDE.md (Claude Code 프로젝트 지시사항)

```markdown
# RankDX — Claude Code Project Instructions

## Project Context
PhD research project at CMU AI/NLP Lab.
Goal: Predict optimal LoRA rank from domain divergence metrics before training.
Target venue: ACL/EMNLP 2026 Workshop Track.

## Strict Constraints
- Colab Pro T4 GPU: max 3 hours per session, 16GB VRAM
- M4 Mac (16GB RAM): for divergence_matrix.json generation only (MPS backend)
- Models: Qwen2.5-3B-Instruct (primary), Llama-3.2-1B-Instruct (comparison)
- Training framework: Unsloth (NOT standard HuggingFace PEFT — Unsloth is 2x faster)
- Random seed: 42 everywhere
- Learning rate: 2e-4 FIXED (never tie to rank)

## File Conventions
- All paths use config.PATHS dict (never hardcode paths)
- Intermediate results saved incrementally (crash recovery)
- Every run produces a unique run_id: f"{model}_{domain}_r{rank}_{timestamp}"

## Quality Rules
- No placeholder code (no "# TODO" without implementation)
- Every function has type hints and docstring
- Every computation saves intermediate results before the next step
- assert statements for output range validation in divergence metrics
```

---

## 11. 컴퓨팅 자원 계획

### 11.1 M4 Mac 작업 (오프라인)

| 작업 | 예상 시간 | RAM 사용 |
|------|----------|----------|
| JS Divergence (5 도메인) | 15분 | < 4GB |
| Vocab Overlap (5 도메인) | 10분 | < 2GB |
| Embedding Distance (BGE-small, 5 도메인) | 50분 (MPS) | ~6GB |
| PPL Gap (Qwen2.5-1.5B, 5 도메인) | 90분 (MPS) | ~8GB |
| Probe Accuracy (5 도메인) | 75분 (MPS + CPU) | ~6GB |
| **divergence_matrix.json 생성** | **~4시간 총** | **peak ~8GB** |

### 11.2 Colab Pro 세션 계획

| 세션 | 내용 | 예상 시간 |
|------|------|----------|
| 세션 0 | 베이스라인 측정 (2 모델 × 5 도메인, no LoRA) | 2시간 |
| 세션 1–5 | Qwen2.5-3B × 5 도메인 × r={2,4} (10 runs) | 5 × 2.5시간 |
| 세션 6–10 | Qwen2.5-3B × 5 도메인 × r={8,16} (10 runs) | 5 × 2.5시간 |
| 세션 11–15 | Qwen2.5-3B × 5 도메인 × r={32,64} (10 runs) | 5 × 2.5시간 |
| 세션 16–20 | Llama-3.2-1B × 5 도메인 × r={2,4,8} (15 runs) | 5 × 2시간 |
| 세션 21–25 | Llama-3.2-1B × 5 도메인 × r={16,32,64} (15 runs) | 5 × 2시간 |
| 세션 26 | 누락 runs 재실행 + 평가 | 2시간 |
| **총** | | **~30 Colab 세션** |

**세션 관리 전략**:
- 체크포인트는 매 run 후 Google Drive에 자동 저장
- `colab_runner.ipynb` Cell 3 "Session Plan"이 자동으로 미완료 runs 식별
- 세션 시작 시 completed run_ids 읽어 자동 재개

### 11.3 시간 예산 총계

```
M4 Mac 작업: ~4시간
Colab 세션 (30회): ~75시간
분석·논문 작성: ~20시간

총 컴퓨팅 시간: ~100시간 (약 8주 분산 실행)
```

---

## 12. 한계점 및 반박 전략

### 12.1 예상 리뷰어 지적과 방어 논리

**지적 1: 1B–3B 소형 모델에만 실험됨**

*방어 논리*: 
- 자원 제약 환경에서의 rank 선택이 가장 필요한 시나리오가 바로 소형 모델 사용자
- 7B+ 모델은 이미 그리드 서치를 수행할 자원이 있는 사용자가 사용
- 1B↔3B에서 도메인 순서의 일관성(H3)을 입증하면 스케일링 방향성 제시 가능
- 논문에서 명시: "RankDX는 자원 제약 환경에서 가장 실용적인 도구"

**지적 2: 도메인이 5개뿐 — 과소적합 위험**

*방어 논리*:
- 의료/법률/코드/금융/과학: 어휘, 통사, 의미의 최대 다양성 커버
- 도메인 내 변동 분석 포함 (예: 임상 vs 바이오메디컬 within 의료)
- 데이터포인트 10개 (5 도메인 × 2 모델)는 LOO-CV에 충분
- 논문의 주장은 "정밀한 rank 수치 예측"이 아닌 "구간별 방향성 지침"

**지적 3: PPL Gap 하나로 충분하지 않나? 5가지 지표가 과잉**

*방어 논리*:
- 5가지 지표 비교 자체가 Contribution C3 (어떤 지표가 언제 더 유용한가)
- 각 지표가 도메인 거리의 다른 측면을 포착: 어휘적(JS, Vocab) vs 의미적(Embedding) vs 모델 기반(PPL, Probe)
- 실제로 PPL Gap이 1위라면, "저렴하게 PPL Gap만 써도 된다"는 실용적 결론이 나옴 → 이것 자체가 강력한 발견

**지적 4: SR-LoRA와의 차별성이 불명확하다**

*방어 논리*:
- SR-LoRA: **model-side** (가중치 행렬의 stable rank) → 모델 고정 후 재사용 불가
- RankDX: **data-side** (코퍼스 분포 거리) → 새 도메인마다 재계산
- 두 접근은 **보완적**: SR-LoRA(모델별 per-layer 배분) + RankDX(도메인별 총 rank) 조합 가능
- 명시적으로 "future work: RankDX + SR-LoRA 결합" 방향 제시

**지적 5: 예측 모델 데이터포인트가 10개뿐이다**

*방어 논리*:
- LOO-CV 적용으로 과적합 방지
- "정밀 예측"보다 "방향성 지침"으로 주장 범위 제한
- 구간별 룩업 테이블(Table 1)의 실용적 가치 강조: "PPL Gap > 300이면 r=32 이상 사용"

**지적 6: Colab 3시간 제약이 결과의 신뢰성을 훼손한다**

*방어 논리*:
- 3시간 = 에폭 3 × 2,000 샘플 충분 (Biderman et al. 2024: 1만 샘플 이하에서 LoRA 수렴 확인)
- 훈련 loss 수렴 곡선 첨부로 충분한 훈련을 입증
- 재현성: 모든 하이퍼파라미터 공개, seed 42 고정

### 12.2 NLP 윤리 및 데이터 사용 선언

- 모든 데이터셋: 공개 오픈 데이터셋 (HuggingFace Hub)
- 모든 모델: 허용된 라이선스 (Llama 3.2: Meta Llama License; Qwen2.5: Qwen Research License)
- 개인정보 포함 데이터 없음
- 연구 목적의 공정 사용 원칙 준수

---

## 13. 연구 일정

### 13.1 주별 상세 계획

| 기간 | 주요 활동 | 산출물 | 완료 기준 |
|------|----------|--------|-----------|
| **9월 1–2주** | 필수 논문 7편 정독 + 요약 카드 작성 | 논문 요약 노트 (Notion) | 각 논문 1페이지 요약 완성 |
| **9월 3주** | 환경 설정 (M4 + Colab Pro) | `requirements_*.txt`, 설정 검증 | `python data_loader.py` 정상 실행 |
| **9월 4주** | divergence_metrics.py 구현 및 테스트 | `quick_test()` 통과 | 5가지 지표 모두 범위 검증 통과 |
| **10월 1주** | **M4 Mac에서 divergence_matrix.json 생성** | `divergence_matrix.json` | 5개 도메인 × 5지표 완성 |
| **10월 2–3주** | Colab rank sweep: Qwen2.5-3B (30 runs) | 체크포인트 30개, 로그 | 30 runs 완료, CSV 저장 |
| **10월 4주 – 11월 1주** | Colab rank sweep: Llama-3.2-1B (30 runs) | 체크포인트 30개, 로그 | 60 runs 총 완료 |
| **11월 2주** | 통계 분석 + 예측 모델 + Figure 생성 | Figure 1–3, 상관 테이블 | Pearson r 계산 완료 |
| **11월 3–4주** | 논문 초고 작성 (Overleaf) | LaTeX 초고 | 교수님께 초안 제출 |
| **12월 1–2주** | 피드백 반영 + 랩미팅 발표 | 수정본 | 랩미팅 발표 완료 |
| **12월 3–4주** | 최종 수정 + 카메라레디 | 제출 준비 버전 | Workshop 서식 준수 확인 |
| **2026년 1–2월** | Workshop 제출 (ACL/EMNLP 2026) | 제출 영수증 | 제출 완료 |

### 13.2 리스크 관리

| 리스크 | 확률 | 영향 | 대응 전략 |
|--------|------|------|-----------|
| Colab 세션 한도 초과 | 중 | 높음 | Google Colab Pro+ 업그레이드 옵션 준비; 세션당 2 runs으로 보수적 계획 |
| 도메인 데이터셋 변경/삭제 | 낮음 | 중 | HuggingFace에서 스냅샷 로컬 저장 |
| PPL Gap과 rank 상관 없음 | 낮음 | 높음 | 5가지 지표 중 최소 1개는 유의미할 것으로 예상; 음수 결과도 "어떤 지표가 작동하지 않는가" 논문 가능 |
| Qwen2.5-3B T4 메모리 초과 | 낮음 | 중 | 4-bit NF4 + Unsloth = ~6.5GB; 16GB T4에서 안전 |
| rank=64 이상에서 Colab 3시간 초과 | 중 | 중 | 데이터 1,000샘플로 줄여서 rank=64 실험; 상한 확인용으로 충분 |

---

## 14. 논문 구조 계획

### 14.1 Workshop Paper 구조 (8 + references 페이지)

```
1. Introduction (1.5p)
   - LLM domain adaptation의 현실적 비용
   - rank 선택의 ad hoc 문제 
   - 3줄 contribution statement

2. Background (0.5p)
   - LoRA 수식 (간략)
   - 내재적 차원 이론 (1단락)

3. Related Work (1p)
   - LoRA variants (적응적 rank 방법론들) — 테이블로 정리
   - Domain divergence measures in NLP
   - 격차 명시: data-side pre-training rank prediction 없음

4. Methodology (1.5p)
   - 5가지 도메인 거리 지표 (수식 + 비용 테이블)
   - rank sweep 설계 (하이퍼파라미터 테이블)
   - 예측 모델 구축 방법

5. Experiments (2p)
   - 데이터셋 및 모델 요약
   - 주요 결과 테이블 (Table 1: divergence matrix)
   - Figure 1: divergence vs rank scatter (5 subplots)
   - Figure 2: rank–accuracy curves (10 lines)
   - Table 2: 상관관계 테이블

6. Analysis (0.5p)
   - 어떤 지표가 가장 예측력이 높은가
   - rank–divergence 함수의 형태
   - 레이어별 패턴 (심화 분석)

7. RankDX Lookup Table (0.5p)
   - Table 3: PPL Gap 구간 → 권장 rank
   - Figure 3: 예측 모델 시각화

8. Conclusion (0.5p)
   - 기여 요약
   - 향후 연구 방향 (7B+ 모델, RankDX+SR-LoRA 결합)
```

### 14.2 핵심 Figure 계획

**Figure 1 (Key Figure): Domain Divergence vs. Optimal Rank**
```
5 × 1 subplot grid
X축: 각 divergence 지표 값
Y축: Pareto 최적 rank
점: 각 (도메인, 모델) 조합 (원=Qwen3B, 삼각=Llama1B)
색: 도메인별 색상 (5가지 고정)
회귀선 + 95% CI
제목: Pearson r, p-value
```

**Figure 2: Rank vs. Accuracy Curves**
```
2 × 1 subplot (Qwen3B | Llama1B)
X축: rank ∈ {2,4,8,16,32,64} (로그 스케일)
Y축 좌: domain accuracy
Y축 우: Δ-MMLU-Pro
각 도메인 별도 선 (5개)
수직 점선: 각 도메인의 Pareto 최적 rank
```

**Figure 3: RankDX Lookup Table Visualization**
```
히트맵 형태
행: PPL Gap 구간 (< 100, 100–200, 200–350, > 350)
열: 두 모델 (Qwen3B, Llama1B)
셀: 권장 rank 값 (색상 인코딩)
```

---

## 15. 핵심 참고문헌

### 15.1 LoRA 기초 (필수 인용)

```bibtex
@inproceedings{hu2022lora,
  title={LoRA: Low-Rank Adaptation of Large Language Models},
  author={Hu, Edward J. and Shen, Yelong and Wallis, Phillip and Allen-Zhu, Zeyuan
          and Li, Yuanzhi and Wang, Shean and Wang, Lu and Chen, Weizhu},
  booktitle={International Conference on Learning Representations},
  year={2022},
  url={https://arxiv.org/abs/2106.09685}
}

@inproceedings{dettmers2023qlora,
  title={QLoRA: Efficient Finetuning of Quantized LLMs},
  author={Dettmers, Tim and Pagnoni, Artidoro and Holtzman, Ari and Zettlemoyer, Luke},
  booktitle={Advances in Neural Information Processing Systems},
  year={2023},
  url={https://arxiv.org/abs/2305.14314}
}

@inproceedings{zhang2023adalora,
  title={AdaLoRA: Adaptive Budget Allocation for Parameter-Efficient Fine-Tuning},
  author={Zhang, Qingru and Chen, Minshuo and Bukharin, Alexander and
          Karampatziakis, Nikos and He, Pengcheng and Cheng, Yu and Chen, Weizhu and Zhao, Tuo},
  booktitle={International Conference on Learning Representations},
  year={2023},
  url={https://arxiv.org/abs/2303.10512}
}
```

### 15.2 Rank 동작 및 도메인 적응 (핵심)

```bibtex
@article{biderman2024lora,
  title={LoRA Learns Less and Forgets Less},
  author={Biderman, Dan and Portes, Jacob and Ortiz, Jose Javier Gonzalez and
          Paul, Mansheej and Greengard, Philip and Jennings, Connor and King, Daniel
          and Havens, Sam and Chiley, Vitaliy and Frankle, Jonathan
          and Blakeney, Cody and Cunningham, John P.},
  journal={Transactions on Machine Learning Research},
  year={2024},
  url={https://arxiv.org/abs/2405.09673}
  note={★ Most critical empirical paper for RankDX}
}

@inproceedings{jung2025gralora,
  title={GraLoRA: Granular Low-Rank Adaptation for Parameter-Efficient Fine-Tuning},
  author={Jung, Yeonjoon and others},
  booktitle={NeurIPS Spotlight},
  year={2025},
  url={https://arxiv.org/abs/2505.20355}
}

@article{zhang2025srlora,
  title={Beyond Low-Rank Tuning: Model Prior-Guided Rank Allocation for
         Effective Transfer in Low-Data and Large-Gap Regimes},
  author={Zhang, Chuyan and others},
  year={2025},
  url={https://arxiv.org/abs/2507.00327},
  note={★ Closest prior work to RankDX}
}

@article{lee2026lr,
  title={Learning Rate Matters: Vanilla LoRA May Suffice for LLM Fine-tuning},
  author={Lee, Yu-Ang and Ko, Ching-Yun and Chen, Pin-Yu and Yeh, Mi-Yen},
  year={2026},
  url={https://arxiv.org/abs/2602.04998},
  note={★ Critical for experimental methodology}
}

@article{rathore2025rank,
  title={How Much is Too Much? Exploring LoRA Rank Trade-offs for
         Retaining Knowledge and Domain Robustness},
  author={Rathore, Darshita and others},
  year={2025},
  url={https://arxiv.org/abs/2512.15634}
}
```

### 15.3 이론적 토대 (필수 인용)

```bibtex
@inproceedings{aghajanyan2021intrinsic,
  title={Intrinsic Dimensionality Explains the Effectiveness of Language Model Fine-Tuning},
  author={Aghajanyan, Armen and Gupta, Sonal and Zettlemoyer, Luke},
  booktitle={Association for Computational Linguistics},
  year={2021},
  url={https://arxiv.org/abs/2012.13255},
  note={★ Theoretical foundation for RankDX}
}

@article{bendavid2010theory,
  title={A Theory of Learning from Different Domains},
  author={Ben-David, Shai and Blitzer, John and Crammer, Koby and
          Kulesza, Alex and Pereira, Fernando and Vaughan, Jennifer Wortman},
  journal={Machine Learning},
  volume={79},
  pages={151--175},
  year={2010}
}

@inproceedings{gururangan2020dapt,
  title={Don't Stop Pretraining: Adapt Language Models to Domains and Tasks},
  author={Gururangan, Suchin and Marasović, Ana and Swayamditta, Swabha and
          Lo, Kyle and Beltagy, Iz and Downey, Doug and Smith, Noah A.},
  booktitle={Association for Computational Linguistics},
  year={2020}
}
```

### 15.4 도메인 거리 측정

```bibtex
@inproceedings{moore2010intelligent,
  title={Intelligent Selection of Language Model Training Data},
  author={Moore, Robert C. and Lewis, William},
  booktitle={ACL 2010},
  year={2010}
}

@inproceedings{ruder2017learning,
  title={Learning to Select Data for Transfer Learning with Bayesian Optimization},
  author={Ruder, Sebastian and Plank, Barbara},
  booktitle={EMNLP 2017},
  year={2017}
}

@inproceedings{pillutla2021mauve,
  title={MAUVE: Measuring the Gap Between Neural Text and Human Text
         using Divergence Frontiers},
  author={Pillutla, Krishna and Swayamditta, Swabha and Holtzman, Ari and
          Fairhall, Annette and Smith, Noah A. and Zettlemoyer, Luke and Choi, Yejin},
  booktitle={NeurIPS 2021},
  year={2021}
}
```

---

## 부록 A: 실험 체크리스트

### A.1 Phase 1 시작 전 필수 확인사항

```
[ ] Qwen2.5-3B-Instruct 기본 모델 MMLU-Pro 정확도 측정 및 기록
[ ] Llama-3.2-1B-Instruct 기본 모델 MMLU-Pro 정확도 측정 및 기록
[ ] 5개 도메인 학습 데이터셋 로드 테스트 (data_loader.py)
[ ] 기준 코퍼스 (Wikipedia) 500문장 로드 확인
[ ] divergence_metrics.py quick_test() 통과 확인
[ ] Google Drive 체크포인트 저장 테스트
[ ] Colab T4 GPU 할당 및 VRAM 16GB 확인
```

### A.2 각 Run 완료 후 즉시 확인사항

```
[ ] 체크포인트 저장 완료 (adapter_model.safetensors 존재 여부)
[ ] experiment_log.csv에 run 추가 확인
[ ] 도메인 정확도 및 Δ-MMLU-Pro 값이 합리적인 범위인지 확인
    - domain_acc: 기준선(무작위 25%) 이상인가?
    - delta_mmlu: -10% ~ +2% 범위인가?
[ ] GPU 메모리 해제 확인 (다음 run 시작 전)
```

### A.3 Phase 2 완료 후 분석 시작 전 확인사항

```
[ ] 60 runs 모두 완료 (experiment_log.csv row 수 = 60)
[ ] divergence_matrix.json 존재 (5 도메인 × 5 지표)
[ ] baseline_{model}_{domain}.json 10개 파일 존재
[ ] 이상치 확인: domain_acc가 기준선보다 낮은 run (rank=2일 때 가능)
[ ] 모든 체크포인트 Google Drive 동기화 완료
```

---

## 부록 B: 빠른 참조 테이블

### B.1 도메인 거리 지표 계산 순서 (최적 효율)

```
1. JS Divergence    (~3분, CPU) — 가장 빠름, 먼저 실행
2. Vocab Overlap    (~2분, CPU) — CPU 전용
3. Embedding Dist   (~10분, MPS) — BGE-small 로드
4. Probe Accuracy   (~15분, MPS+CPU) — hidden states 추출
5. PPL Gap          (~20분/도메인, MPS) — 가장 무거움, 마지막에

메모리 주의:
- BGE-small + Qwen1.5B 동시 로드 금지 (M4 16GB 초과)
- 4번 완료 후 BGE 모델 del + gc.collect() 후 5번 진행
```

### B.2 QLoRA rank별 예상 학습 시간 (Colab T4)

| Rank | 훈련 파라미터 수 (3B) | 에폭 3 × 2K 샘플 | 메모리 |
|------|---------------------|-----------------|--------|
| r=2 | ~0.3M | ~15분 | ~6.5GB |
| r=4 | ~0.6M | ~17분 | ~6.6GB |
| r=8 | ~1.2M | ~20분 | ~6.7GB |
| r=16 | ~2.4M | ~25분 | ~7.0GB |
| r=32 | ~4.8M | ~30분 | ~7.5GB |
| r=64 | ~9.6M | ~40분 | ~8.5GB |

세션 전략: r=2,4 → 1 세션 (35분), r=8,16 → 1 세션 (45분), r=32,64 → 1 세션 (70분)

### B.3 Workshop 제출 타겟

| 학회 | 워크숍 | 예상 제출 마감 | 알림 |
|------|--------|--------------|------|
| ACL 2026 | Efficient NLP / RepL4NLP | 2026년 3월 초 예상 | 2026년 1월부터 확인 |
| EMNLP 2026 | BlackboxNLP / PEFT 관련 | 2026년 7월 예상 | 1차 목표 ACL 실패 시 |
| NAACL 2026 | — | 2025년 12월 마감 (이미 지남) | 차기 사이클 |

---

*본 연구계획서는 CMU AI/NLP 연구실 랩미팅에서 검토 및 승인된 최신본입니다.*  
*모든 코드는 `https://github.com/[username]/RankDX`에서 공개 예정 (논문 Accept 후)*
