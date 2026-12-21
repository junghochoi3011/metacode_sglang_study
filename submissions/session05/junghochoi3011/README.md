# Session 05 과제 — 최정호 / junghochoi3011

## 0. 한 줄 요약

> RTX 4090 + Qwen3-1.7B에서 decode CUDA graph를 끄면, 켰을 때보다 decode 한 step이 batch 1에서 **3.2배**, batch 128에서 **1.15배** 느렸다(입력 512). 입력 2048에서는 batch 16에서 이미 **1.7배**(입력 512는 2.6배)로 줄었다. batch와 입력이 커질수록 효과가 줄었지만, 잰 범위에서는 사라지지 않았다.

## 1. 실험 환경

- GPU: NVIDIA RTX 4090 (24564 MiB), driver 595.112.07, **RunPod** ([env.txt](logs/env.txt))
- CPU: AMD EPYC 75F3 ([cpu.txt](logs/cpu.txt))
- SGLang 0.5.23, PyTorch 2.14.1+cu130, CUDA 13.0
- 모델: Qwen/Qwen3-1.7B (BF16)
- 측정일: 2026-12-21
- 서버 없이 `python -m sglang.benchmark.one_batch`(`onebatch_sweep.sh`)로 decode step 시간만 쟀다.
- 수업 결과 파일이 없어서 입력 512도 같은 Pod에서 다시 쟀다.

## 2. 실험 설계

- 고정: GPU, 모델, 출력 64 token, attention backend(기본값)
- 바꾼 것: decode CUDA graph ON(기본) / OFF(`--cuda-graph-backend-decode disabled`)
  - prefill graph는 두 쪽 모두 켜져 있다(로그 8개 모두 `Capture target prefill CUDA graph end`).
- 축: batch 1·16·64·128(입력 512), batch 1·16(입력 2048)
- warm-up: 실행마다 batch 1로 한 번 돌린 뒤 쟀다. 값은 decode step 63개의 중앙값이다.
- 반복: 조건마다 2번(r1, r2). r2는 실행 순서를 거꾸로 했다.

```bash
BS="1 16 64 128" IN=512 OUT=64 bash session05_execution/code/onebatch_sweep.sh base
BS="1 16 64 128" IN=512 OUT=64 bash session05_execution/code/onebatch_sweep.sh nograph --cuda-graph-backend-decode disabled
BS="1 16" IN=2048 OUT=64 bash session05_execution/code/onebatch_sweep.sh base_2k
BS="1 16" IN=2048 OUT=64 bash session05_execution/code/onebatch_sweep.sh nograph_2k --cuda-graph-backend-decode disabled
# r2는 같은 4개를 거꾸로(tag 뒤에 _r2). 로컬 분석: code/add_repeat.py → compare_arms.py --repeat repeat → code/make_s05_plots.py
```

## 3. 실험 전 예상

[H100 참고 결과](../../../docs/worked-results/session05.md)(수업 저장소에 있는 예시 결과)를 수업 §3 식으로 해석해서 4090 결과를 예상했다. decode step 시간 = CPU 준비 + **커널 launch overhead** + weight 읽기 + KV 읽기 + sampling이고, CUDA graph는 이 중 launch overhead를 줄인다.

**예상 1. ON은 batch와 입력이 커질수록 길어질 것이다.**

- 이유: H100에서 ON은 입력 512, batch 1 → 128에서 2.5 → 6.0 ms로 늘었다. graph를 켜면 launch overhead는 거의 없어진다. 남는 일 중 CPU 준비와 weight 읽기는 batch가 커져도 거의 그대로이고, KV 읽기만 batch와 입력이 클수록 많아지기 때문이다(KV 읽기 비중 1.8% → 69.9%).

**예상 2. OFF는 batch와 입력에 상관없이 약 11 ms로 거의 일정할 것이다.**

- 이유: H100에서 OFF는 모든 조건에서 10.6 ~ 12.0 ms였다. graph를 끄면 CPU가 커널을 하나씩 보내는 시간이 GPU 시간보다 길어서, step 시간을 CPU가 정하기 때문이다. CPU가 정하는 값이라 GPU가 4090으로 바뀌어도 비슷하다고 봤다.

**예상 3. 효과(OFF/ON)는 batch 1에서 가장 크고, batch와 입력이 커질수록 줄어들 것이다.**

- 이유: OFF는 일정한데 ON만 길어지기 때문이다. H100에서도 입력 512에서 batch 1 → 128에 4.25 → 1.90배로 줄었고, batch 16에서는 입력 512 → 2048에 3.76 → 3.06배로 줄었다.

**예상 4. 모든 점에서 H100보다 효과가 작을 것이다.**

- 이유: 4090은 메모리 대역폭이 H100의 약 1/3(1008 vs 3350 GB/s)이라 같은 일에도 ON이 더 길다. OFF는 비슷하다고 봤으므로 OFF/ON이 H100보다 작아진다.

## 4. 결과 및 해석

### 결과

![CUDA graph 효과와 decode step 시간](figures/s05_graph_effect.png)

**OFF/ON 배율** ([s05_graph_effect.csv](results/s05_graph_effect.csv), 원본 [s05_onebatch.csv](results/s05_onebatch.csv))

| 입력 | batch | ON (ms) | OFF (ms) | OFF/ON (r1 / r2) | H100 (참고) |
|---:|---:|---:|---:|---:|---:|
| 512 | 1 | 4.87 | 15.64 | **3.19 / 3.24** | 4.25 |
| 512 | 16 | 6.45 | 16.57 | **2.55 / 2.59** | 3.76 |
| 512 | 64 | 10.03 | 17.12 | **1.68 / 1.73** | 2.58 |
| 512 | 128 | 14.74 | 16.88 | **1.15 / 1.14** | 1.90 |
| 2048 | 1 | 5.00 | 15.29 | **3.06 / 3.05** | 4.35 |
| 2048 | 16 | 9.46 | 16.40 | **1.75 / 1.72** | 3.06 |

- ON, OFF는 r1·r2 평균이다. 두 번 모두 같은 방향이었고, 배율 차이는 최대 0.05배였다.

### 해석 1. batch가 커지면 효과가 줄어드는 이유

- OFF는 batch와 입력에 상관없이 15.3 ~ 17.4 ms로 거의 일정했다. 읽는 양(weight 3.44 GB + KV, KV = batch × (입력 + 32) × 112 KiB)이 3.3배(3.50 → 11.43 GB) 늘어도 그대로라서, OFF는 GPU가 아니라 CPU가 커널을 보내는 시간이 정한다.
- ON은 읽는 양을 따라 늘었다(입력 512에서 4.87 → 14.74 ms). 6점을 직선으로 맞추면 0.64 ms + 읽는 양 ÷ 807 GB/s로, 4090 최대 대역폭(1008 GB/s)의 80%로 읽었다. 0.64 ms는 CPU 준비처럼 읽는 양과 상관없이 드는 시간이다.
- 그래서 graph가 줄인 시간(OFF − ON)이 batch 1 → 16 → 64 → 128에서 10.8 → 10.1 → 7.1 → 2.1 ms로 줄었다(입력 512).

### 해석 2. 입력이 길면 효과가 더 빨리 줄어드는 이유

- batch 1에서는 KV가 읽는 양의 1.8%(입력 512) → 6.5%(입력 2048)뿐이라 ON이 4.87 → 5.00 ms로 거의 그대로였고, 효과도 3.2 → 3.1배로 비슷했다.
- batch 16에서는 KV 비중이 22.5% → 52.6%로 커져서 ON이 6.45 → 9.46 ms가 됐고, 효과가 2.6 → 1.7배로 줄었다.
- 입력 길이는 batch가 커서 KV를 많이 읽을 때만 효과를 줄인다.


### 정리

> decode CUDA graph는 CPU가 커널을 보내는 시간(이 Pod에서 약 16 ms)을 대부분 없앤다. 그래서 GPU 일이 적은 작은 batch·짧은 입력에서 효과가 가장 크고(3.2배), batch나 입력이 커져 GPU 시간이 16 ms에 가까워질수록 사라진다.

## 5. 한계

- OFF는 Pod의 CPU에 따라 달라서 다른 Pod에서는 배율이 바뀔 수 있다(이번엔 Pod 1개).
- batch 128보다 큰 batch는 재지 않았다. "약 148에서 사라진다"는 추정이다. KV 비중도 계산식으로 낸 추정이다.
- 모델은 1.7B 하나, 출력은 64 token만, 조건마다 2번만 쟀다.

## 6. GPU 사용 기록

| 날짜 | GPU | 시작 (KST) | 종료 (KST) | 단가 ($/h) | 비용 | 한 일 |
|---|---|---|---|---:|---:|---|
| 2026-12-21 | RTX 4090 (RunPod) | 11:39 | 11:55 | 0.90 (추정) | 약 $0.24 | 설치, `one_batch` graph ON/OFF (입력 512·2048) × 2회 |

합계 16분(그중 측정 명령 7분)이고 과제 예산 $1.5 안이다. 단가는 S02 Pod 단가로 추정했다. ([gpu_usage_log.csv](gpu_usage_log.csv))
