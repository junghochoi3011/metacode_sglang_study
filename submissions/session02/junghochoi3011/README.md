# Session 02 과제 — 최정호 / junghochoi3011

## 0. 한 줄 요약

> RTX 4090 + Qwen3-1.7B에서 SLO(p95 TTFT ≤ 500 ms, p95 ITL ≤ 50 ms)를 지키는 최고 동시성은 입력 512일 때 **32**, 입력 2048일 때 **8**이었다(측정한 grid 기준, 3회 반복 모두 같은 판정).

## 1. 실험 환경

- GPU: NVIDIA RTX 4090 (24564 MiB), driver 595.112.07, RunPod Secure Cloud
- SGLang 0.5.23, PyTorch 2.14.1+cu130, CUDA 13.0
- 모델: Qwen/Qwen3-1.7B
- 측정일: 2026-12-07, Pod `svbe7tda65k10d` ([env.txt](logs/env.txt))
- 서버: `python3 -m sglang.launch_server --model-path Qwen/Qwen3-1.7B --host 127.0.0.1 --port 30000 --log-level info` (기본 설정)

과제 측정은 전부 이 Pod 하나에서 했다. 수업 실습은 로컬 RTX 3090에서 했기 때문에 A1도 다시 쟀다.

## 2. 실험 전 예상

- A1, A2 모두 동시성을 올릴수록 throughput은 거의 비례해서 늘겠지만, 어느 순간 p95 TTFT가 500 ms를 넘어 SLO에 실패할 것이다.
- Open-loop는 closed-loop 마지막 통과점의 처리 속도(λ\*)로 요청을 보내니까, 50%에서는 여유 있게 통과하고 100%에서는 한계에 가까워 p95 TTFT가 500 ms 근처까지 오를 것이다.

## 3. 실험 설계

- SLO: p95 TTFT ≤ 500 ms, p95 ITL ≤ 50 ms
- A1: 입력 512 / 출력 256, A2: 입력 2048 / 출력 256
- Closed-loop 동시성: 1, 8, 32, 64, 128 (요청 수 = 동시성 × 4, 최소 32)
- seed 7, 매 점마다 cache flush, warm-up 요청 2개
- 마지막 통과점과 첫 실패점을 서버를 새로 켜서 2번 더 측정
- Open-loop: A1 마지막 통과점 req/s의 50%, 100%로 요청 64개씩
- A3(선택)는 하지 않았다

## 4. 결과

### A1: 입력 512

| 동시성 | 완료 요청 | req/s | output tok/s | p95 TTFT (ms) | p95 ITL (ms) | SLO |
|---:|---:|---:|---:|---:|---:|:---:|
| 1 | 32 | 0.88 | 226.5 | 111.1 | 4.5 | PASS |
| 8 | 32 | 5.30 | 1,355.7 | 197.5 | 5.7 | PASS |
| **32** | 128 | 13.38 | 3,425.0 | **399.1** | 8.4 | **PASS** |
| 64 | 256 | 11.33 | 2,901.4 | **754.2** | 21.3 | **FAIL** |
| 128 | 512 | 19.89 | 5,091.4 | 1,444.4 | 20.9 | FAIL |

### A2: 입력 2048

| 동시성 | 완료 요청 | req/s | output tok/s | p95 TTFT (ms) | p95 ITL (ms) | SLO |
|---:|---:|---:|---:|---:|---:|:---:|
| 1 | 32 | 0.83 | 212.3 | 78.9 | 4.5 | PASS |
| **8** | 32 | 3.64 | 932.7 | **408.3** | 7.2 | **PASS** |
| 32 | 128 | 6.27 | 1,604.0 | **1,519.3** | 14.5 | **FAIL** |
| 64 | 256 | 6.50 | 1,665.2 | 7,990.8 | 20.8 | FAIL |
| 128 | 512 | 6.59 | 1,687.0 | 16,219.6 | 20.7 | FAIL |

처음 grid의 최고점(128)이 둘 다 실패해서 256 이상으로 확장하지 않았다.

### SLO 경계

| 실험 | 최고 통과 동시성 | output tok/s | 첫 실패 동시성 | 실패 항목 |
|---|---:|---:|---:|---|
| A1 (512) | **32** | 3,425 | 64 | p95 TTFT |
| A2 (2048) | **8** | 933 | 32 | p95 TTFT |

![동시성 → output throughput](figures/s02_concurrency.png)

A1은 64에서 throughput이 한 번 꺾였다가 128에서 다시 올랐다(5절). A2는 32부터 1,600 tok/s 근처에서 멈췄다.

![output throughput → p95 TTFT](figures/s02_curve.png)

꽉 찬 점이 PASS, 빈 점이 FAIL이다. 점선(500 ms) 위로 올라가는 순간 실패한다.

### 반복 실험

| 실험 | 동시성 | 회차 | output tok/s | p95 TTFT (ms) | p95 ITL (ms) | SLO |
|---|---:|---:|---:|---:|---:|:---:|
| A1 | 32 | 1 | 3,425.0 | 399.1 | 8.4 | PASS |
| A1 | 32 | 2 | 3,511.1 | 390.2 | 8.1 | PASS |
| A1 | 32 | 3 | 3,506.7 | 405.9 | 8.2 | PASS |
| A1 | 64 | 1 | 2,901.4 | 754.2 | 21.3 | FAIL |
| A1 | 64 | 2 | 2,956.7 | 765.1 | 19.8 | FAIL |
| A1 | 64 | 3 | 2,928.2 | 766.6 | 19.9 | FAIL |
| A2 | 8 | 1 | 932.7 | 408.3 | 7.2 | PASS |
| A2 | 8 | 2 | 929.4 | 414.7 | 7.3 | PASS |
| A2 | 8 | 3 | 929.6 | 415.8 | 7.2 | PASS |
| A2 | 32 | 1 | 1,604.0 | 1,519.3 | 14.5 | FAIL |
| A2 | 32 | 2 | 1,604.1 | 1,520.2 | 14.6 | FAIL |
| A2 | 32 | 3 | 1,603.8 | 1,528.9 | 14.4 | FAIL |

![반복 실험](figures/s02_repeat.png)

- 3번 사이 차이는 4% 안쪽이고 판정이 바뀐 적은 없다.
- 다만 통과점도 400 ms 근처라 기준(500 ms)까지 여유가 20% 정도뿐이다.

### Open-loop

| 도착률 (req/s) | 완료 요청 | 실제 req/s | output tok/s | p95 TTFT (ms) | p95 ITL (ms) | 최대 동시 요청 | SLO |
|---:|---:|---:|---:|---:|---:|---:|:---:|
| 6.69 (50%) | 64/64 | 6.10 | 1,562.7 | 41.8 | 12.5 | 20 | PASS |
| 13.38 (100%) | 64/64 | 10.25 | 2,625.0 | 50.9 | 14.8 | 45 | PASS |


## 5. 해석

### 팀장 답변

> 이 grid에서 관측한 최고 통과점은 입력 512 기준 **동시성 32**(약 3,400 tok/s, 초당 요청 13.4개)이고, 입력이 2K로 길어지면 **동시성 8**(약 930 tok/s)로 내려갑니다. 바로 다음 점(64, 32)은 응답 시작 p95가 기준을 넘었고, 경계를 3번씩 재도 판정은 같았지만 통과점의 여유는 20% 정도뿐입니다. 32와 64 사이, 8과 32 사이는 재지 않았으니 실제 한계는 그 사이 어딘가입니다. 여기서 동시성은 "동시에 답을 기다리는 요청 수"라서, 사용자가 답을 읽고 다음 질문까지 쉬는 시간이 길면 실제로 받을 수 있는 사람은 더 많습니다. 초당 13.4개 도착률로 짧게 확인했을 때도 응답 시작 p95는 51 ms로 여유가 있었지만, 64개짜리 짧은 확인이라 최대 용량은 아닙니다.

### A1 동시성 64에서 throughput이 떨어진 이유

- 4090에서 decode CUDA graph는 기본 설정으로 batch 48까지만 지원한다. 동시성 64는 이를 넘어서 graph 없이 돌았고, decode 한 번이 느려져 throughput이 떨어졌다.
- 동시성 128에서 다시 오른 건 동시성이 올라갔기 때문이다. 64와 똑같이 graph 없이 돌지만, 한 번에 처리하는 요청이 2배라 throughput도 다시 늘었다.

실제 서버 로그(`logs/server_s02_base.log`)로도 확인했다. 서버를 켤 때 decode CUDA graph를 batch 48까지만 만들었고, 동시성 32의 decode 줄은 26줄 모두 `cuda graph: True`, 동시성 64는 26줄 중 25줄이 `cuda graph: False`였다.

```text
# 25번째 줄: 서버 시작 시 decode CUDA graph를 만든 batch 크기 (최대 48)
[2026-12-07 01:59:30] Capture target decode CUDA graph end. bs=[1, 2, 4, 8, 12, 16, 24, 32, 40, 48], elapsed=14.97 s, mem usage=0.14 GB, avail mem=5.24 GB.

# 458번째 줄: 동시성 32 → 요청 32개, graph 사용
[2026-12-07 02:02:00] Decode batch, #running-req: 32, #token: 19736, token usage: 0.16, cuda graph: True, gen throughput (token/s): 4429.32, #queue-req: 0

# 689번째 줄: 동시성 64 → 요청 64개, graph 사용 안 함
[2026-12-07 02:02:30] Decode batch, #running-req: 64, #token: 39647, token usage: 0.33, cuda graph: False, gen throughput (token/s): 3295.20, #queue-req: 0
```

### A2(입력 2K)에서 throughput이 멈춘 이유

![A2 서버 로그](figures/s02_log_a2.png)

![A1 서버 로그 (비교용)](figures/s02_log_a1_aligned.png)

같은 형식의 A1(입력 512) 그림과 비교하면 차이가 보인다. 가로축을 A2와 똑같이 맞췄기 때문에, A1 선이 일찍 끝난 곳은 측정이 끝난 것이다(동시성 32는 약 11초, 128은 약 26초). 동시성 32에서 A1은 1.5초 안에 32개가 다 들어가고 대기 줄도 최대 8이지만, A2는 2~3초에 걸쳐 들어가고 줄이 23까지 생긴다. 동시성 128에서 A1은 128개가 모두 돌고 메모리도 0.83에서 멈추지만, A2는 50개에서 막히고 메모리가 1.00까지 찬다.

같은 동시성에서 A1과 A2의 서버 로그를 비교했다 (`server_s02_base.log`, `server_in2k.log`, cache flush 위치로 점마다 나눔).

| 동시성 | 입력 | 대기 줄 최대 | 동시 실행 최대 | token usage 최대 | prefill 1번에 들어간 요청 최대 | p95 TTFT |
|---:|---|---:|---:|---:|---:|---:|
| 32 | 512 | 8 | 32 | 0.21 | 9 | 399 ms |
| 32 | 2048 | 23 | 32 | 0.63 | 3 | 1,519 ms |
| 128 | 512 | 85 | 128 | 0.83 | 9 | 1,444 ms |
| 128 | 2048 | 115 | **50** | **1.00** | 4 | 16,220 ms |

**원인 1. prefill이 무거워서 차례를 기다린다 (동시성 32, 그림 왼쪽)**

- prefill은 한 번에 4,096토큰까지만 처리한다. 그래서 한 번에 넣을 수 있는 요청이 입력 512는 9개, 입력 2048은 3개뿐이었다.
- 메모리(token usage 0.63)는 남는데도 대기 줄이 23까지 생겼다. 메모리가 아니라 prefill 차례를 기다리는 줄이다.
- 스케줄러는 새 요청이 있으면 prefill을 먼저 한다(6절). 그동안 이미 돌던 요청의 decode가 밀려서 median ITL도 7.5 → 13.7 ms로 늘었다. 입력이 길어 KV를 더 많이 읽는 효과도 섞여 있어서 둘을 나눌 수는 없다.

**원인 2. KV cache 자리가 꽉 차서 50개까지만 돈다 (동시성 64 이상, 그림 오른쪽)**

- 동시성을 128로 올려도 동시 실행은 **50에서 멈췄고**, token usage는 1.00까지 찼다.
- 요청 하나가 2048 + 256 = 2,304토큰 자리를 쓰니까 50개면 약 11.5만 토큰으로, KV pool 121,149토큰과 거의 같다.
- 나머지 최대 115개는 줄을 서서 p95 TTFT가 16초까지 커졌고, throughput은 더 오르지 않았다.
- A1은 768토큰 × 128 ≈ 9.8만 토큰이라 128개가 다 돌았다(usage 0.83).

같은 GPU라도 입력이 길어지면 받을 수 있는 동시성이 줄어든다(이번 실험에서는 32 → 8). 그래서 서비스의 입력 길이를 보고 동시성 상한을 정하고, 가능하면 입력을 줄이는 것이 SLO를 지키는 방법이다.


## 6. Part C — 아키텍처 다이어그램

SGLang 서버는 일을 프로세스 3개로 나눠서 한다. 프로세스끼리는 ZMQ로 메시지를 주고받는다.

| 프로세스 | 하는 일 |
|---|---|
| ① TokenizerManager | 요청을 받아 글자를 토큰(숫자)으로 바꾸고, 결과를 사용자에게 돌려준다 |
| ② Scheduler | 어떤 요청을 GPU에 넣을지 정하고 모델을 돌린다 |
| ③ DetokenizerManager | 모델이 만든 토큰을 다시 글자로 바꾼다 |

![프로세스 3개와 통신](figures/s02_partc_processes_fn.png)

![TTFT와 ITL 구간](figures/s02_partc_ttft_itl_fn.png)

- TTFT가 길어진 건 주로 "줄 서서 기다림" 때문이었다 (동시성 128에서 대기 줄 85~115개).
- ITL은 decode 한 번 걸리는 시간이다. 중간에 다른 요청의 prefill이 끼어들면 늘어난다.


## 7. 재현 방법

저장소 루트에서 실행한다 (Pod).

```bash
# A1
bash common/stop.sh
bash common/launch.sh s02_base
bash session02_architecture_batching/code/sweep_concurrency.sh base "1 8 32 64 128" 512 256
python3 session02_architecture_batching/code/bench_to_csv.py results/s02_base.jsonl --tag base

# A2
bash common/stop.sh
bash common/launch.sh in2k
bash session02_architecture_batching/code/sweep_concurrency.sh in2k "1 8 32 64 128" 2048 256
python3 session02_architecture_batching/code/bench_to_csv.py results/s02_in2k.jsonl --tag in2k

# 반복: A1은 "32 64", A2는 "8 32"를 회차마다 서버를 새로 켜서 측정
for rep in 2 3; do
  bash common/stop.sh
  bash common/launch.sh "base_r${rep}"
  bash session02_architecture_batching/code/sweep_concurrency.sh "base_r${rep}" "32 64" 512 256
  python3 session02_architecture_batching/code/bench_to_csv.py "results/s02_base_r${rep}.jsonl" --tag "base_r${rep}"
done
for rep in 2 3; do
  bash common/stop.sh
  bash common/launch.sh "in2k_r${rep}"
  bash session02_architecture_batching/code/sweep_concurrency.sh "in2k_r${rep}" "8 32" 2048 256
  python3 session02_architecture_batching/code/bench_to_csv.py "results/s02_in2k_r${rep}.jsonl" --tag "in2k_r${rep}"
done

# Open-loop (λ* = 13.3788)
bash common/stop.sh
bash common/launch.sh s02_open
bash session02_architecture_batching/code/sweep_rate.sh open "6.68941 13.3788" 512 256 64
python3 session02_architecture_batching/code/bench_to_csv.py results/s02_open.jsonl --tag open
bash common/stop.sh

# 로그 요약
python3 common/logparse.py logs/server_s02_base.log > results/s02_base_log_summary.txt
python3 common/logparse.py logs/server_in2k.log > results/s02_in2k_log_summary.txt
python3 common/logparse.py logs/server_s02_open.log > results/s02_open_log_summary.txt
```

그래프는 이 폴더에서 로컬로 만들었다: `python code/make_s02_plots.py`, `python code/make_s02_extra_plots.py`

원본 파일: `results/`(CSV·JSONL, 로그 요약), `logs/`(실험별 서버 로그 7개, 점마다 벤치마크 출력, env.txt)

## 8. 한계

- 입력 512·2048, 출력 256인 경우만 측정했다. 입력이나 출력 길이가 다르면 결과가 달라질 수 있다.
- 실제 서비스처럼 요청이 실시간으로 계속 들어오는 상황은 알 수 없다. Open-loop는 요청 64개짜리 짧은 확인뿐이다.
- Qwen3-1.7B 같은 아주 작은 모델 하나로만 측정했다. 모델이 커지면 KV cache 자리가 줄어서 통과점도 달라진다.

## 9. GPU 사용 기록

| 날짜 | GPU | 시작 (KST) | 종료 (KST) | 단가 ($/h) | 비용 | 한 일 |
|---|---|---|---|---:|---:|---|
| 2026-12-07 | RTX 4090 (Secure Cloud) | 10:53 | 11:38 | 0.90 | 약 $0.68 | setup, A1, A2, 반복 4회, open-loop |

45분 × $0.90/h로 계산했다. 목표 예산 $1.2의 약 57%다. ([gpu_usage_log.csv](gpu_usage_log.csv))
