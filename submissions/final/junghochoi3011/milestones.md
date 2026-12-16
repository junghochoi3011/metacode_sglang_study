# 최종 프로젝트 milestones — 최정호 / junghochoi3011

- 트랙: **`prefix`** (공유 prefix 상담 서비스)
- 배정 seed: **2027** (`python3 final_projects/allocate.py --seed 2027 mynozgg-boop cypark7 junghochoi3011`)
- 핵심 질문: **같은 공유 prefix를 가진 요청이 몰리는데 KV 메모리가 좁을 때, 설정만 바꿔서 p95 TTFT를 줄일 수 있나?**
- 장비: RunPod RTX 4090, Qwen3-1.7B, SGLang 0.5.23

---

## M1. 배정과 설계

### 1. workload 한눈에 보기

상담 챗봇에 질문이 몰리는 상황이다. 질문마다 앞에는 **공유 prefix**, 뒤에는 **고객 질문**이 붙는다.

```text
요청 하나 = [공유 prefix 1,536 token] + [고객 질문 512 token]  →  답 64 token
             같은 그룹끼리 똑같다      요청마다 다르다           모든 요청이 정확히 64
```

| 항목 | standard | stress |
|---|---|---|
| 총 요청 | 96개 | 96개 |
| client 동시성 | 32 | 32 |
| 공유 prefix 종류 (prefix 그룹) | **8개** (그룹마다 12개 요청) | **24개** (그룹마다 4개 요청) |
| 요청 순서 | 0, 1, …, 7, 0, 1, … → 같은 공유 prefix가 **8칸마다** | 0, 1, …, 23, 0, 1, … → 같은 공유 prefix가 **24칸마다** |
| KV pool | 24,576 token (`--max-total-tokens 24576`) | 같음 |

- standard와 stress는 **공유 prefix 종류 수만 다르다.** 순서는 둘 다 정해져 있고 랜덤이 아니다.
- seed는 고객 질문 512 token의 내용만 바꾼다. 공유 prefix와 순서는 seed가 바뀌어도 같다.
- seed 11로 실제 요청을 만들어(`make_workload`) 위 내용을 확인했다.

### 2. 구조: 요청이 어디서 기다리나

```text
┌─ client (run.py) ─────────────────────────┐
│ 요청 96개 중 항상 32개를 서버에 보내 둔다   │
│ 하나 끝나면 바로 다음 요청을 하나 보낸다     │
└───────────────┬───────────────────────────┘
                ▼ HTTP (최대 32개)
┌─ SGLang 서버 ─────────────────────────────┐
│ ① 대기열   받았지만 아직 못 돌리는 요청      │
│      │  KV 자리가 있을 때만 들여보낸다        │
│      ▼                                      │
│ ② 실행 중  GPU에서 prefill → decode          │
│                                             │
│ KV pool 24,576 = [공유 prefix 캐시] + [실행 중 요청] │
└───────────────────────────────────────────┘
```

- 동시성 32는 **보내는 쪽(client)** 숫자다. 서버가 실제로 동시에 돌리는 수는 KV pool이 정한다.
- 그래서 **TTFT = 서버 대기열에서 기다린 시간 + prefill 시간**이다.

### 3. 캐시는 어떻게 재사용되나

- 서버는 공유 prefix가 8종류라는 걸 **미리 모른다.** 계산한 KV를 일단 남겨 두고(radix tree), 새 요청의 앞부분이 남겨 둔 것과 같으면 그만큼 재사용할 뿐이다.
- **그룹마다 첫 요청**이 공유 prefix를 새로 계산하고, 그 KV가 캐시에 남는다. 같은 그룹의 다음 요청은 그걸 같이 가리키고 질문 512만 새로 계산한다.
- 실행 중인 요청이 쓰는 공유 prefix는 **잠겨서(lock)** 버려지지 않는다.
- 요청이 끝나면 질문 + 답(576)은 "버려도 되는 캐시"가 된다. **새 요청이 자리가 모자랄 때만** LRU(가장 오래 안 쓴 것) 순서로 지운다.

### 4. 측정 전에 계산할 것

**계산에 쓴 내 4090 숫자 (Session 2)**
- 입력 2,048, 동시성 1의 TTFT 중앙값 **72.3 ms** ([S02 bench_in2k_c1.log](https://github.com/junghochoi3011/metacode_sglang_study/blob/hw/s02-junghochoi3011/submissions/session02/junghochoi3011/logs/bench_in2k_c1.log))
- prefill 속도 ≈ 2,048 ÷ 0.0723초 ≈ **28,300 token/s**

**Q1. 공유 prefix 전체가 KV pool에 들어가나?**

| | 공유 prefix 전체 | pool 24,576 대비 |
|---|---:|---|
| standard | 8 × 1,536 = **12,288** | 들어간다 (절반을 차지) |
| stress | 24 × 1,536 = **36,864** | **안 들어간다** (1.5배, 최대 16개만 담김) |

**Q2. 동시에 실행될 수 있는 요청 수**

요청 하나가 잡는 자리 = 새로 계산할 token + 출력 예약 64 (Session 4 admission).

standard를 요청 순서대로 쌓아 보면:

```text
요청 0~7  (공유 prefix 새로 계산): 8 × (2,048 + 64) = 16,896
요청 8~   (공유 prefix 재사용):    하나당 512 + 64 = 576 추가

16,896 + n × 576 ≤ 24,576  →  n = 13  →  동시에 약 21개
```

| | 동시 실행 상한 | client 32개 중 서버 대기열에 서는 요청 |
|---|---:|---:|
| standard | 약 **21개** | 약 11개 |
| stress | 약 **11개** (재사용이 거의 없어서 요청마다 2,112) | 약 21개 |

- prefill 한도도 있다. 한 iteration에 prefill은 4,096 token까지라(4090 기본 `chunked_prefill_size`), 공유 prefix가 없는 요청은 2개씩, 공유 prefix가 있는 요청은 8개씩 들어간다.
- 실행 중인 요청의 출력 예약은 `new_token_ratio`만큼만 잡혀서, 실제로는 몇 개 더 들어갈 수 있다.

**Q3. 총 prefill 양과 시간**

| 경우 | 총 prefill token | 4090 시간 |
|---|---:|---:|
| 재사용 없음 | 96 × 2,048 = **196,608** | **6.9초** |
| 완벽한 재사용, standard | 8 × 1,536 + 96 × 512 = **61,440** | **2.2초** |
| 완벽한 재사용, stress | 24 × 1,536 + 96 × 512 = **86,016** | **3.0초** |

**Q4. 이론상 최대 cache hit rate**

그룹마다 첫 요청은 공유 prefix를 새로 계산해야 한다. hit = (96 − 그룹 수) × 1,536 ÷ 196,608.

| | 최대 hit rate |
|---|---:|
| standard | (96 − 8) × 1,536 ÷ 196,608 = **68.75%** |
| stress | (96 − 24) × 1,536 ÷ 196,608 = **56.25%** |

**Q5. 같은 공유 prefix가 다시 올 때까지 무슨 일이 생기나 (LRU)**

| | 그 사이 들어오는 다른 공유 prefix | pool 24,576 대비 | 예상 |
|---|---:|---|---|
| standard | 7개 = 10,752 | 작다 | 8개가 계속 남아 있어서 **최대치에 가까운 hit** |
| stress | 23개 = **35,328** | **크다** | **hit가 0%에 가깝다** |

- stress에서 공유 prefix A가 다시 올 때쯤이면 그 사이 다른 공유 prefix 23개가 들어와 pool이 넘친다. LRU는 "가장 오래 안 쓴 것"을 버리는데, 그게 바로 **곧 다시 쓸 공유 prefix A**다. 과거 기록으로 하는 추측이 이 순서에서는 정반대로 맞지 않는다.
- 요청을 하나씩 처리하는 단순 LRU로 seed 11 순서를 돌려 보니 **standard 88개 hit(68.75%), stress 0개(0%)**였다.
- stress도 첫 32개 안에 24그룹이 모두 나와서, 처음부터 공유 prefix 24종류가 필요하다. 하지만 다 담을 수 없어서 저장했다가 버리고 다시 계산하기를 반복할 것이다.

### 5. 예상 병목

- **standard: 서버 대기열.** 공유 prefix는 다 담기지만 동시에 약 21개만 돌아서, 나머지는 앞 요청이 끝날 때까지 줄을 선다. 뒤로 밀린 요청의 **대기 시간**이 p95 TTFT를 만들 것이다.
- **stress: 공유 prefix를 매번 다시 계산.** LRU가 곧 쓸 공유 prefix를 버려서 prefill이 약 3배(61,440 → 약 196,608 token)로 늘고, 동시 실행도 약 11개로 줄어 대기까지 길어진다.
- 근거: Session 3에서 prefix cache가 맞으면 새로 계산할 token이 줄어 TTFT가 줄었다. Session 4 Part A에서 메모리 예약이 승인 수를 먼저 막는 것을 계산했다.

### 6. 목표 지표와 한도

- 목표 지표: **p95 TTFT (`ttft_ms_p95`) ↓**
- 한도: prefix 트랙은 추가 한도가 없다. **96개 모두 완료**만 확인한다.
- 함께 보고: `cache_hit_rate`, `uncached_input_tokens`, `output_tok_per_s`, `output_mismatch_count` / `output_comparisons` / `output_match_percent`
- 주의: cache hit가 오르는 것이 목표가 아니다. 캐시가 맞는 요청만 먼저 처리하면 hit는 올라도 뒤로 밀린 요청 때문에 p95가 나빠질 수 있다(H100 예시의 LPM).
- 개선 판단: 본 실험 3 seed에서 같은 seed끼리 차이(후보 − baseline)의 95% 구간이 0보다 확실히 작을 때만 "줄었다"고 쓴다.

### 7. baseline 예측 (FCFS + LRU, seed 11)

| | cache hit rate | 새로 계산할 입력 token | p95 TTFT |
|---|---:|---:|---:|
| standard | 약 68% | 약 61,000 ~ 66,000 | 약 0.9초 |
| stress | 0 ~ 5% | 약 190,000 ~ 196,608 | 약 2초 (standard의 약 2배) |

- p95 TTFT 근거: 처음 32개가 한꺼번에 오고, 뒤쪽 요청은 앞 요청들의 prefill이 끝나길 기다린다. standard 첫 32개의 prefill은 12,288 + 32 × 512 = 28,672 token이라 약 1.0초다. stress는 재사용이 거의 없어서 약 2배로 봤다.
- 가설이다. M2 baseline 실측으로 확인한다.

### 8. 자기 후보

- 아직 정하지 않았다. M2 baseline을 본 뒤, M3 탐색 전에 이 아래에 후보 이름, 바꿀 값, 수치 예측을 적고 커밋한다.
- 손댈 수 있는 곳: 처리 순서(`--schedule-policy`), 버리는 기준(`--radix-eviction-policy`), 받는 양(`--max-running-requests`, `--schedule-conservativeness` 등).

### 9. seed

- 탐색 seed: **11**
- 본 실험 seed: **22, 33, 44** (탐색과 겹치지 않음)

---

## M2. pilot과 baseline

### 1. 로컬 mock pilot (완료)

- 명령: `python3 common/mock_server.py --port 30000` → `python3 final_projects/run.py prefix --profiles pilot --mock-url http://127.0.0.1:30000 --out results/final/mock-prefix`
- 결과: [results/mock-prefix/](results/mock-prefix/) (`manifest.json`, `runs.csv`, `raw/baseline_pilot_s11.json`)
- 요청 8개 중 8개 완료. 분석 결과 `smoke-only`, `output_match_percent=100.000`
- 실행 환경: Windows 11, Python 3.13.5

### 2. RTX 4090 baseline pilot과 baseline (완료)

- 측정일: 2026-12-15, RunPod RTX 4090 (24564 MiB, driver 595.112.07), SGLang 0.5.23, torch 2.14.1 ([env.txt](results/pod_logs/env.txt), `manifest.json`의 `gpu`·`sglang`도 같다)
- 결과 경로 3개

| 경로 | 내용 | 요청 수 |
|---|---|---|
| [results/mock-prefix/](results/mock-prefix/) | 로컬 mock pilot | 8 / 8 |
| [results/prefix-pilot/](results/prefix-pilot/) | 4090 pilot | 8 / 8 |
| [results/prefix-baseline/](results/prefix-baseline/) | 4090 baseline, standard·stress, seed 11 | 96 / 96, 96 / 96 |

- 세 경로 모두 `manifest.json`, `runs.csv`, raw 요청(`text`, `output_sha256`)이 있다.
- 분석([analyze.txt](results/prefix-baseline/analyze.txt)): standard·stress 모두 `pass`(96개 완료), `output_mismatch_count=0/96`, `output_match_percent=100.000`
- run별 서버 로그: `extract_log.py`로 자른 [standard](results/prefix-baseline/baseline-standard-s11.log), [stress](results/prefix-baseline/baseline-stress-s11.log)와 `logparse.py` 요약(`*.logparse.txt`)

### 3. M1 예측 vs 실측 (seed 11)

| | 항목 | M1 예측 | 실측 | 판정 |
|---|---|---:|---:|---|
| standard | 동시 실행 최대 (`#running-req`) | 약 21 | **21** | 맞음 |
| | 대기열 최대 (`#queue-req`) | 약 11 | **25** | 더 많음 |
| | cache hit | 약 68% (최대 68.75%) | **67.19%** | 맞음 |
| | 새로 계산한 입력 | 61,000 ~ 66,000 | **64,512** | 맞음 |
| | p95 TTFT | 약 0.9초 | **1.33초** | **틀림 (1.5배)** |
| stress | 동시 실행 최대 | 약 11 | **11** | 맞음 |
| | cache hit | 0 ~ 5% | **0.0%** | 맞음 |
| | 새로 계산한 입력 | 190,000 ~ 196,608 | **196,608** | 맞음 |
| | p95 TTFT | 약 2초 | **2.39초** | 비슷 |
| 공통 | prefill 속도 | 28,300 token/s | 4,096 token batch에서 **약 42,000 ~ 46,000 token/s** | 틀림 (더 빠름) |

([runs.csv](results/prefix-baseline/runs.csv), logparse 요약의 `running_req_max`·`queue_req_max`, 로그 `Prefill batch` 줄의 `input throughput`)

**맞은 것**
- 동시 실행 수가 계산과 정확히 같았다. standard 21개, stress 11개다.
- stress는 **96개 요청 모두 cache hit 0**이었다. 같은 공유 prefix가 다시 올 때마다 이미 버려져 있었다는 뜻이다(Q5).

**가장 크게 틀린 것: standard p95 TTFT (0.9초 → 1.33초)**
- prefill은 예측보다 **오히려 빨랐다**(Session 2의 1개짜리 TTFT에는 HTTP와 첫 decode가 섞여 있었다). 그런데도 TTFT가 길었다. 그러니 원인은 prefill이 아니라 **대기**다.

### 4. 데이터로 확인할 것 (분석 질문)

**Q1. `#running-req`와 `#queue-req`가 예측과 맞나?**
- 동시 실행은 맞았다(21 / 11). 대기열은 standard 최대 25로 예측(11)보다 많았다.
- 대기열이 많은 이유(가설): 처음 32개가 한꺼번에 도착했을 때는 아직 prefill이 덜 돼서 실행 중이 몇 개뿐이었다. 그래서 대기열이 순간적으로 25까지 찼다(`#running-req: 3, #queue-req: 25`).
- 무엇이 막나: 초반에는 **prefill 한도**(iteration당 4,096 token, 처음엔 2개씩)가, 그 뒤에는 **KV 자리**(`token usage` 0.90 ~ 0.99)가 막았다.

**Q2. stress의 FCFS + LRU에서 cache hit는? 도착 순서와 eviction 순서로 설명되나?**
- **0.0%**다. 예측대로 설명된다. 같은 공유 prefix가 다시 오기 전에 다른 23개가 들어오고, 동시에 11개만 돌아서 실행 중이 아닌 prefix는 LRU로 먼저 버려진다.
- M1에서는 초반 24~31번(그룹 0~7)이 0~7번의 prefix를 받을 수도 있다고 봤다. 하지만 이들도 hit 0이었다. 0~7번이 끝나고 prefix가 버려진 뒤에야 24~31번이 들어간 것으로 보인다(가설, 동시 실행이 11개뿐이라).

### 5. 한도

- prefix 트랙은 추가 한도가 없다. **96개 모두 완료**만 확인하고, 이번 baseline은 두 profile 모두 통과했다.
- 판단 기준은 M1 6절 그대로다(p95 TTFT, 본 실험 3 seed의 짝별 차이와 95% 구간). 바꾸지 않는다.

### 6. 설치·실행에서 생긴 문제와 해결

- Pod의 `/workspace`에 예전에 받은 저장소 폴더가 있어서 `git clone`이 실패했다. 그 폴더는 fork의 기본 브랜치 `master`(초기 커밋만 있음)였다. 같은 폴더에서 `git checkout main && git pull`로 바꿔 진행했다.
- 그 외 오류는 없었다. `setup_pod.sh`에서 SGLang 0.5.23이 확인됐고, runner의 버전 검사도 통과했다.

### 7. GPU 사용

- 시작 06:47:12 UTC (15:47 KST), 측정 끝 06:58:29 UTC (15:58 KST), Terminate 약 07:05 UTC (16:05 KST)
- 첫 명령부터 Terminate까지 약 18분이다. Pod 배포부터 첫 명령까지의 시간은 기록하지 못해서, 실제 과금 시간은 이보다 조금 길다.
- 단가는 확인 후 적는다.
