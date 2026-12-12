# Session 04 과제 — 최정호 / junghochoi3011

## 0. 한 줄 요약

> RTX 3090 + Qwen3-1.7B, 채팅 사용자 16명이 답을 받는 중에 긴 문서가 들어오면 `chunk1024`는 모든 사용자가 **0.71초(8K) / 1.47초(16K)** 동안 멈췄다. mixed(`chunk1024mx`)를 켜면 최악 멈춤이 **6.6배(8K) / 10.7배(16K)** 줄었지만, **SLO(100 ms 이하)를 통과한 설정은 없었다.**

## 1. 실험 환경

- GPU: NVIDIA RTX 3090 (24576 MiB), driver 610.88, **로컬 PC (WSL2 Ubuntu)** ([env.txt](logs/env.txt))
- SGLang 0.5.23, PyTorch 2.14.1+cu130, CUDA 13.0
- 모델: Qwen/Qwen3-1.7B
- 측정일: 2026-12-12
- 서버: `python3 -m sglang.launch_server --model-path Qwen/Qwen3-1.7B --host 127.0.0.1 --port 30000 --log-level info --chunked-prefill-size 1024`
  - `chunk1024mx`는 여기에 `--enable-mixed-chunk`를 붙였다.
- RunPod 로그인이 풀려서 이번 과제만 로컬 RTX 3090으로 했다.
  - 수업(RTX 4090)과 GPU가 달라서 16K 결과도 수업 자료를 쓰지 않고 같은 3090에서 다시 쟀다.
  - 3090에서는 서버를 켤 때 flashinfer가 커널을 컴파일한다. 설치된 컴파일러(13.5)와 CUDA 헤더(13.0)의 버전이 달라서 실패했고, 컴파일러를 13.0으로 맞춰서 해결했다([§6 재현 방법](#6-재현-방법)). 서버 설정은 바꾸지 않았다.

Part D(코드 리딩)는 하지 않았다.

## 2. 실험 전 예상

- `chunk1024`는 긴 요청을 1024 token씩 잘라도 조각들이 연달아 돌아서, **기존 사용자는 긴 요청의 prefill 전체 동안 멈출 것**이다.
- mixed를 켜면 조각마다 기존 사용자의 decode도 같이 해서 **멈춤이 조각 하나 정도로 줄 것**이다. 대신 조각마다 일이 늘어서 **긴 요청의 TTFT는 조금 늘 것**이다.

## 3. Part A — 손 계산

수업 이론 §2.2의 공식을 썼다.

```text
남은 메모리 예산 = (빈 슬롯 + evictable 캐시) − Σ running 요청의 min(max_new − 생성한 수, 4096) × ratio
새 요청 하나의 비용 = 새로 prefill할 token + min(max_new_tokens, 4096)
비용 < 남은 예산이면 승인하고, 승인할 때마다 예산에서 비용을 뺀다
```

### A1. 메모리 예산 기준 승인 수 → **6개**

```text
running 예약   = 20 × min(2048 − 500, 4096) × 0.3 = 20 × 1548 × 0.3 =  9,288
남은 예산      = 20,000 + 5,000 − 9,288                           = 15,712
새 요청 비용   = 300 + min(2048, 4096)                              =  2,348
```

| 승인 순서 | 받기 전 남은 예산 | 승인 |
|---:|---:|---|
| 1 | 15,712 | O |
| 2 | 13,364 | O |
| 3 | 11,016 | O |
| 4 | 8,668 | O |
| 5 | 6,320 | O |
| 6 | 3,972 | O |
| 7 | 1,624 | X (비용 2,348보다 작다) |

15,712 ÷ 2,348 = 6.69라서 6개다.

### A2. 계산량 제한 → **`rem_chunk_tokens`가 먼저 막힌다**

- `rem_input_tokens` 16,384: 16,384 ÷ 300 = 54.6이라 **54개**까지 온전히 처리한다. 대기 50개가 모두 들어간다.
- `rem_chunk_tokens` 4,096: 4,096 ÷ 300 = 13.6이라 **13개**까지 온전히 처리한다. 14번째는 남은 196 token만 잘려서 들어간다.
- 둘 중에는 chunk 예산(13개)이 먼저 막힌다. 다만 메모리 예산(6개)이 그보다 더 먼저 막혀서, 이번 iteration 승인 수는 **6개**다.

### A3. 모두 `ignore_eos=True`라면 → **0개**

```text
running 예약 = 20 × 1548 × 1.0 = 30,960      ← ratio 0.3 대신 1.0
남은 예산    = 25,000 − 30,960  = −5,960      ← 이미 음수
```

- 실행 중인 요청이 앞으로 만들 몫을 전부 예약해서 남는 예산이 없다. 새 요청은 하나도 받지 못한다.
- 대기 요청의 비용은 원래도 `max_new_tokens` 전체로 세서 바뀌지 않는다. 바뀌는 건 running 쪽 예약뿐이다.

## 4. 실험 설계 (Part B)

- 고정: 기존 사용자(피해자) 16명, 입력 256 token, 출력 768 token / 긴 요청(가해자) 1개, 출력 8 token
- 바꾼 것: 긴 요청의 입력 **8000(과제) / 16000(수업 설정)**, 설정 `chunk1024` / `chunk1024mx`
- **긴 요청 도착 시각은 2.0초로 바꿨다.** (4개 설정 모두 같은 값)
  - 기본값 0.5초로 먼저 돌렸더니, 도착 시각에 답을 받고 있던 피해자가 16K `chunk1024`는 1/16, 8K `chunk1024mx`는 4/16뿐이었다. 3090이 느려서 0.5초에는 피해자들이 아직 첫 token을 받기 전이었다.
  - 2.0초로 바꾼 뒤에는 12번 측정 모두 `스트리밍 중 16/16`이었다.
  - 첫 시도 자료는 [extra/try1_at0.5/](extra/try1_at0.5/)에 따로 두었다.
- 서버를 한 번 띄울 때마다 3번 측정했다. 1번째(`run_id=1`)는 과제 표와 SLO 판정에 쓰고, 2·3번째(`r2`, `r3`)는 `s04_interference_repeats.csv`에 따로 저장했다.
- 실행 명령은 [§6 재현 방법](#6-재현-방법)에 있다.

## 5. 결과 및 해석 (Part B, C)

### 결과

**입력 길이별 결과** ([8K](results/s04_homework/s04_interference.csv), [16K](results/s04_interference.csv), [SLO 판정](results/s04_homework/s04_slo.csv))

| 긴 요청의 입력 길이 | 설정 | worst-gap mean / max (ms), 1차 | pooled p99 (ms), 보조 | 가해자 TTFT (ms) |
|---:|---|---:|---:|---:|
| 8000 (과제) | chunk1024 | 706.5 / **707.1** | 34.5 | 773.3 |
| 8000 (과제) | chunk1024mx | 101.0 / **106.3** | 54.1 | 653.3 |
| 16000 (수업 설정) | chunk1024 | 1,464.7 / **1,465.2** | 28.3 | 1,522.4 |
| 16000 (수업 설정) | chunk1024mx | 132.3 / **134.3** | 107.6 | 1,797.8 |

16000도 수업 자료가 아니라 같은 3090에서 다시 잰 값이다.

![slo](figures/s04_slo.png)

**반복 3회 (run 1 / r2 / r3)** (각 폴더의 `s04_interference_repeats.csv`)

| 입력 | 설정 | worst-gap max (ms) | 평균 | 가해자 TTFT (ms) | 평균 | pooled p99 (ms) |
|---:|---|---|---:|---|---:|---|
| 8K | chunk1024 | 707.1 / 721.3 / 713.7 | 714.0 | 773 / 837 / 828 | 812.5 | 34.5 / 44.7 / 36.5 |
| 8K | chunk1024mx | 106.3 / 100.5 / 116.2 | 107.7 | 653 / 696 / 719 | 689.6 | 54.1 / 63.3 / 52.0 |
| 16K | chunk1024 | 1,465.2 / 1,633.5 / 1,547.1 | 1,548.6 | 1,522 / 1,732 / 1,616 | 1,623.5 | 28.3 / 32.4 / 31.3 |
| 16K | chunk1024mx | 134.3 / 158.1 / 143.4 | 145.3 | 1,798 / 1,736 / 1,629 | 1,720.9 | 107.6 / 90.7 / 103.4 |

- 세 번 모두 같은 방향이었다. mixed를 켜면 최악 멈춤은 크게 줄고 pooled p99는 올라갔다.
- 같은 설정 안에서도 최악 멈춤이 최대 약 170 ms, TTFT가 최대 약 210 ms 흔들렸다.

### 해석 1. SLO를 통과한 설정이 없다 (C1)

- 그래프 위 패널에서 빨간 점선(100 ms) 아래에 있는 점이 없다. **두 입력 길이 모두 SLO를 만족하는 설정이 없어서 고르지 않는다.** `analyze_interference.py`도 둘 다 "SLO를 만족하는 설정이 없습니다"라고 판정했다.
- 가장 가까운 건 **8K `chunk1024mx`**다. 하지만 3번 모두 100 ms를 넘었다(100.5 ~ 116.2 ms).

**공식 지표에는 긴 요청과 상관없는 멈춤도 들어간다.**

`victim_worst_gap_ms_max`는 피해자 응답 전체에서 가장 긴 간격이다. 그래서 피해자들이 처음 시작할 때(0.1 ~ 0.5초)의 멈춤도 들어간다. 타임라인 파일에서 구간을 나눠 봤다.

| 입력 | 설정 | 전체 최악 (공식) | 긴 요청 구간 최악 | 시작 직후 최악 |
|---:|---|---|---|---|
| 8K | chunk1024mx | 106.3 / 100.5 / 116.2 | **99.9** / 100.5 / 116.2 | **106.3** / 77.1 / 83.5 |
| 16K | chunk1024mx | 134.3 / 158.1 / 143.4 | 134.3 / 158.1 / 143.4 | 112.3 / 114.5 / 130.4 |

- "긴 요청 구간"은 긴 요청 도착부터 첫 token + 0.2초까지다.
- 8K mixed 1번째 측정의 최악값 106.3 ms는 **0.19 ~ 0.29초**, 즉 피해자 16명이 자기 입력을 처리하던 때에 생겼다. 긴 요청 구간만 보면 99.9 ms였다.
- 하지만 2·3번째는 긴 요청 구간도 100.5, 116.2 ms였다. 그래서 결론은 같다. **8K mixed는 100 ms 경계에 걸쳐 있어서 안정적으로 통과한다고 볼 수 없다.**

### 해석 2. pooled p99는 1차 지표와 반대로 움직였다 (C1)

| 입력 | worst-gap max: chunk1024 → mx | pooled p99: chunk1024 → mx |
|---:|---|---|
| 8K | 707.1 → 106.3 (줄어듦) | 34.5 → 54.1 (늘어남) |
| 16K | 1,465.2 → 134.3 (줄어듦) | 28.3 → 107.6 (늘어남) |

- `chunk1024`의 긴 멈춤은 피해자 1명당 **한 번**뿐이다. 피해자 16명 × 768 token의 간격 중 16개라서, 전체를 모은 p99에는 거의 안 보인다.
- mixed는 긴 멈춤이 없는 대신 **100 ~ 130 ms 간격이 조각마다 여러 번** 생긴다(16K는 16번). 그래서 p99가 올라간다.
- p99만 보면 mixed가 더 나빠 보인다. 한 사용자가 겪는 긴 멈춤은 p99로는 잡히지 않는다.

### 해석 3. 긴 공백은 긴 요청의 prefill 구간과 겹친다 (C2)

16K 1번째 측정의 두 설정을 그렸다.

![timeline](figures/s04_itl_timeline.png)

**`chunk1024` (위)**
- 긴 요청은 **2.00초**에 도착했고 TTFT가 1,522 ms라서 첫 token이 약 **3.53초**에 나왔다.
- 그 사이 **2.07 ~ 3.54초** 동안 피해자 16명 모두 점이 없다. 3.55초 근처에 1,465 ms짜리 점 하나가 찍혔다.
- 가장 긴 공백은 **피해자 2번, 2.074 → 3.540초, 1,465.2 ms**다. 16명 모두 1,463.9 ~ 1,465.2 ms로 거의 같았다. 모두 함께 멈췄다는 뜻이다.
- 공백이 끝난 시각(3.540초)이 긴 요청의 첫 token(3.53초)과 거의 같다. 8K도 같았다. 피해자 9번, 2.098 → 2.806초, 707.1 ms이고 긴 요청 TTFT는 773 ms였다.

**`chunk1024mx` (아래)**
- 같은 구간(2.0 ~ 3.8초)에도 점이 약 100 ~ 130 ms 간격으로 계속 찍힌다. 피해자들이 느리게나마 계속 token을 받았다.
- 가장 긴 공백은 **피해자 6번, 3.255 → 3.390초, 134.3 ms**다. 긴 요청 도착(2.01초)과 첫 token(약 3.81초) 사이다.

점과 수직선은 **클라이언트가 받은 시각**이다. SSE chunk 하나에 token이 여러 개 실려 올 수도 있어서, 이 그림만으로 "130 ms = 조각 하나의 prefill 시간"이라고 할 수는 없다.

### 해석 4. 서버 로그로 확인한 실행 순서 (C3)

**`chunk1024` 16K** ([server_chunk1024_16k.log](logs/server_chunk1024_16k.log) 73 ~ 89번째 줄)

```text
[15:48:46] Prefill batch, #new-seq: 1, #new-token: 1024, #running-req: 16, #pending-token: 14976   ← 73번째 줄
... (같은 줄이 15번 연달아, #pending-token만 1024씩 줄어든다)
[15:48:47] Prefill batch, #new-seq: 1, #new-token: 640,  #running-req: 16, #pending-token: 0       ← 88번째 줄
[15:48:48] Decode batch, #running-req: 16, ... gen throughput (token/s): 317.50                    ← 89번째 줄
```

- 1024 × 15 + 640 = 16,000이다. 긴 요청의 조각 16개가 **중간에 Decode 줄 없이 연달아** 돌았고, 그 뒤에 decode가 다시 나왔다.
- 다시 나온 Decode 줄의 decode 속도가 317 tok/s로 평소(1,300 ~ 1,500)보다 크게 낮다. 그 사이에 decode가 거의 진행되지 않았다는 뜻이다.

**`chunk1024mx` 16K** ([server_chunk1024mx_16k.log](logs/server_chunk1024mx_16k.log) 72 ~ 88번째 줄)

```text
[15:51:31] Prefill batch, #new-seq: 1, #new-token: 1008, #running-req: 16, #pending-token: 14992   ← 72번째 줄
... (1008짜리가 15번)
[15:51:32] Prefill batch, #new-seq: 1, #new-token: 880,  #running-req: 16, #pending-token: 0       ← 87번째 줄
```

- 조각이 1024가 아니라 **1008**이다(1008 × 15 + 880 = 16,000). 1024 − 1008 = **16 = 답을 받고 있던 피해자 수**다.
- mixed는 chunk 예산 1024를 피해자 16명의 decode token과 나눠 쓴다. 그래서 **조각마다 피해자 16명의 decode가 같이 들어갔다**고 볼 수 있다.
- 피해자들이 시작할 때의 조각도 1023 / 1020 / 1016(= 1024 − 실행 중이던 1 / 4 / 8명)으로 같은 규칙이었다(65 ~ 67번째 줄).

**로그로 말할 수 있는 것과 없는 것**

| 주장 | 근거 | 가능? |
|---|---|---|
| 긴 공백은 긴 요청의 연속 조각 때문이다 | 조각 16개가 연달아 돌고 그 뒤 decode 재개 + 클라이언트 공백이 긴 요청 prefill 구간과 겹침 | 가능 |
| mixed에서는 조각마다 피해자도 진행했다 | 조각 크기 1008 = 1024 − 16 | 가능 |
| 조각 하나의 시간은 약 100 ms다 | 로그 시각이 **1초 단위**이고 request ID, forward별 시간 기록이 없다 | **불가능** |

- 클라이언트 쪽 숫자로 어림하면 mixed 16K는 1.8초 동안 16단계라 한 단계에 약 110 ms다. 하지만 이건 추정이다.
- Decode 줄은 40 step마다 한 번만 찍힌다(`decode_log_interval: 40`). 그래서 "Decode 줄이 없다"만으로는 decode가 멈췄다는 증거가 안 된다. 위에서는 조각 연속 + Decode 줄 없음 + 클라이언트 공백을 함께 근거로 썼다.

### 해석 5. mixed를 켰을 때 무엇이 바뀌었나 (C4)

3회 평균이다. 12번 모두 `스트리밍 중 16/16`이라 요청이 제대로 겹쳤다.

| 입력 | 최악 멈춤 (worst-gap max) | 긴 요청 TTFT |
|---:|---|---|
| 8K | 714.0 → 107.7 ms (**6.6배 감소**) | 812.5 → 689.6 ms (**15% 감소**) |
| 16K | 1,548.6 → 145.3 ms (**10.7배 감소**) | 1,623.5 → 1,720.9 ms (**6% 증가**) |

- 최악 멈춤은 예상대로 크게 줄었다(§2).
- 16K의 TTFT는 예상대로 조금 늘었다.
- **8K의 TTFT는 예상과 달리 줄었다.** 3번 모두 그랬고 범위도 겹치지 않았다(773 ~ 837 vs 653 ~ 719 ms). 요청이 겹쳤는지(16/16)는 확인했지만 원인은 찾지 못했다.

### 정리

> `--enable-mixed-chunk`를 켠 `chunk1024mx`를 추천한다. 기존 사용자의 최악 멈춤이 8K 문서에서 0.71초 → 0.11초, 16K 문서에서 1.55초 → 0.15초로 줄고, 대가는 16K 문서 사용자의 TTFT 6% 증가(약 0.1초)와 pooled p99 증가 정도다. 다만 3090에서는 8K도 100 ~ 116 ms, 16K는 134 ~ 158 ms라 SLO 100 ms를 넘으므로, 더 긴 문서나 더 많은 동시 사용자, 긴 문서가 여러 개 동시에 들어오는 경우에는 실패하고, 맞추려면 chunk를 더 줄이거나(예: 512) `--prefill-decode-interval`을 추가로 재 봐야 한다.

## 6. 재현 방법

```bash
# 3090 로컬 전용: flashinfer 컴파일러 버전 맞추기 (새 conda 환경 안에서만)
python3 -m uv pip install --python "$(which python3)" "nvidia-cuda-nvcc~=13.0.0" "nvidia-cuda-crt~=13.0.0" "nvidia-nvvm~=13.0.0"
export CUDA_HOME="$CONDA_PREFIX/lib/python3.11/site-packages/nvidia/cu13"
export PATH="$CUDA_HOME/bin:$PATH"
mkdir -p /tmp/s04/cudalib && ln -sf "$CUDA_HOME/lib/libcudart.so.13" /tmp/s04/cudalib/libcudart.so
export LIBRARY_PATH="/tmp/s04/cudalib:$CUDA_HOME/lib"

# Part B: 설정마다 서버 1번, 3회 측정 (run 1 → 과제 CSV, r2·r3 → repeats CSV)
for AIN in 16000 8000; do
  if [ $AIN = 16000 ]; then RD=$PWD/results; SFX=16k; else RD=$PWD/results/s04_homework; SFX=8k; fi
  for TAG in chunk1024 chunk1024mx; do
    EXTRA="--chunked-prefill-size 1024"; [ $TAG = chunk1024mx ] && EXTRA="$EXTRA --enable-mixed-chunk"
    bash common/launch.sh $TAG $EXTRA
    for RID in 1 r2 r3; do
      if [ $RID = 1 ]; then OUT=$RD/s04_interference.csv; TL=$RD/s04_timeline_$TAG.json
      else OUT=$RD/s04_interference_repeats.csv; TL=$RD/s04_timeline_${TAG}_$RID.json; fi
      python3 session04_scheduler/code/interference.py --tag $TAG --run-id $RID \
        --aggressor-in $AIN --aggressor-at 2.0 --victim-out 768 --out $OUT --timeline $TL
    done
    bash common/stop.sh
    cp logs/server_$TAG.log logs/server_${TAG}_$SFX.log
  done
done

# SLO 판정, 그래프 (과제 명령 그대로)
python3 session04_scheduler/code/analyze_interference.py \
  results/s04_homework/s04_interference.csv results/s04_interference.csv \
  --slo-worst-gap-ms 100 --out results/s04_homework/s04_slo.csv --plot figures/s04_slo.png
python3 session04_scheduler/code/plot_timeline.py \
  results/s04_timeline_chunk1024.json results/s04_timeline_chunk1024mx.json \
  --out figures/s04_itl_timeline.png
```

전체 실행 출력은 [run_all.log](logs/run_all.log)에 있다.

## 7. 한계

- 수업(RTX 4090)과 다른 **RTX 3090**에서 쟀다. 4090이면 조각 하나가 더 빨리 끝나서 mixed가 SLO를 통과했을 수도 있다. 이건 재보지 않았다.
- 긴 요청 도착 시각을 기본값 0.5초에서 2.0초로 바꿨다(§4).
- 설정마다 3번만 쟀다.
- `chunk1024`, `chunk1024mx` 두 설정만 쟀다. chunk 512나 `--prefill-decode-interval`은 재지 않았다.
- 조각 하나의 시간은 서버 쪽 forward별 시간 기록이 없어서 주장하지 않았다(해석 4).
- 8K mixed에서 TTFT가 줄어든 원인은 찾지 못했다(해석 5).

## 8. GPU 사용 기록

| 날짜 | GPU | 시작 (KST) | 종료 (KST) | 단가 ($/h) | 비용 | 한 일 |
|---|---|---|---|---:|---:|---|
| 2026-12-12 | RTX 3090 (로컬) | 15:20 | 15:57 | 0 | $0 | 설치, flashinfer 컴파일 문제 해결, 첫 시도(도착 0.5초), Part B (8K/16K × 2설정 × 3회) |

합계 37분이고, 로컬 GPU라 비용은 들지 않았다. ([gpu_usage_log.csv](gpu_usage_log.csv))
