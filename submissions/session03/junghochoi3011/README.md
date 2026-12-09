# Session 03 과제 — 최정호 / junghochoi3011

## 0. 한 줄 요약

> RTX 4090 + Qwen3-1.7B, 동시성 16에서 입력 2048 중 75%를 공유하면 prefix cache 덕분에 throughput은 **1.81배**, TTFT p50은 **2.27배** 좋아졌다. cache를 끄면 같은 입력이어도 이득이 **0**이었다.

## 1. 실험 환경

- GPU: NVIDIA RTX 4090 (24564 MiB), driver 595.112.07, RunPod
- SGLang 0.5.23, PyTorch 2.14.1+cu130, CUDA 13.0
- 모델: Qwen/Qwen3-1.7B
- 측정일: 2026-12-08
  - Part B: Pod `h0w5ly9m9a798p` ([env.txt](logs/env.txt))
  - Part C: Pod `3zy7q2gsqcvtrz` ([env_partc.txt](logs/env_partc.txt))
- 서버 (Part B, 기본 설정): `python3 -m sglang.launch_server --model-path Qwen/Qwen3-1.7B --host 127.0.0.1 --port 30000 --log-level info`
  - 대조군은 여기에 `--disable-radix-cache`, Part C1은 `--page-size 16`을 붙였다.

Part A(radix tree 손 추적)는 하지 않았다.

## 2. 실험 전 예상

- 공유 비율이 높을수록 새로 계산할 prefill이 줄어서 **TTFT는 크게 줄 것**이다.
- prefix cache가 아끼는 건 prefill뿐이고 decode는 그대로라서, **throughput 개선 폭은 TTFT보다 작을 것**이다.

## 3. 실험 설계 (Part B)

- 고정: 동시성 16, 요청 64개, 입력 2048 token, 출력 128 token, 서버 기본 설정
- 바꾼 것: 공유 prefix 비율 0% / 50% / 75% (공유 0, 1024, 1536 + 고유 2048, 1024, 512)
- 측정마다 `--flush`로 cache를 비우고 시작. loadgen 기본 warm-up 요청 2개(32 token)는 flush 전에 버린다.
- `cache_hit_rate`는 서버 로그에서 뽑았다. 서버 로그 하나에 세 조건이 이어서 쌓이므로, 조건마다 그 구간만 잘라 `logs/server_share*.log`로 저장한 뒤 `logparse.py`로 합계를 냈다.
- 선택 대조군: 공유 75%를 `--disable-radix-cache` 서버에서 한 번 더 측정
- 실행 명령은 [§7 재현 방법](#7-재현-방법)에 있다.

## 4. 결과 및 해석 (Part B)

### 결과

**공유 비율별 결과** ([s03_share.csv](results/s03_share.csv))

| 공유 비율 | throughput (tok/s) | TTFT p50 (ms) | TTFT p95 (ms) | ITL p50 (ms) | cache_hit_rate |
|---:|---:|---:|---:|---:|---:|
| 0% | 1,084 | 424.6 | 706.9 | 8.95 | 0.000 |
| 50% | 1,541 (**1.42배**) | 260.6 (**1.63배**) | 425.3 | 7.08 | 0.477 |
| 75% | 1,959 (**1.81배**) | 186.7 (**2.27배**) | 284.8 | 6.15 | 0.715 |

괄호 안은 공유 0%보다 몇 배 좋아졌는지다.

![share](figures/s03_share.png)

**cache_hit_rate: 입력 토큰 중 캐시에서 가져온 비율**

| 공유 비율 | 이론상 최대 (공유 비율 × 63/64) | 실측 | 캐시를 쓴 요청 |
|---:|---:|---:|---:|
| 50% | 0.492 | 0.477 | 61 / 64 |
| 75% | 0.738 | 0.715 | 61 / 64 |

- 이론상 최대는 **첫 요청 1개만** 캐시를 못 쓴다고 가정한 값이다. 첫 요청은 캐시가 비어 있으니 직접 계산해야 한다.
- 실제로는 **3개**가 캐시를 못 썼다. 첫 요청이 계산을 끝내 캐시에 저장하기 전에, 다음 요청 2개가 먼저 GPU에 올라갔기 때문이다.
- 서버 로그([server_share1536.log](logs/server_share1536.log))의 첫 두 `Prefill batch` 줄에서 확인했다. 요청 1개, 요청 2개가 차례로 올라갔고 둘 다 `#cached-token: 0`이었다. 그다음부터는 모두 캐시를 썼다.

**선택 대조군: 캐시 ON / OFF** ([s03_noradix.csv](results/s03_noradix.csv))

| 조건 | throughput (tok/s) | TTFT p50 (ms) | TTFT p95 (ms) | ITL p50 (ms) | cache_hit_rate |
|---|---:|---:|---:|---:|---:|
| 공유 0%, 캐시 ON | 1,084 | 424.6 | 706.9 | 8.95 | 0 |
| **공유 75%, 캐시 OFF** | **1,074** | **447.3** | **720.4** | **8.95** | **0** |
| 공유 75%, 캐시 ON | 1,959 | 186.7 | 284.8 | 6.15 | 0.715 |

- 캐시를 끄면 입력의 75%가 같아도 **공유 0%와 결과가 거의 같다.** 아래에서 설명하는 개선은 모두 캐시 덕분이다.
- 공유 0%와 75%는 입력 내용도 다르다. 그래서 캐시 효과만 보려면 75% OFF와 75% ON을 비교한다.

### 해석 1. Throughput이 좋아진 이유

만든 출력 토큰 수는 64 × 128 = 8,192개로 똑같은데, **걸린 시간이 7.56초에서 4.18초로 줄었다.** 시간이 줄어든 이유는 두 가지다.

- **입력 계산(prefill)이 줄었다.** 공유 부분은 캐시에서 가져오니까, 새로 계산한 토큰이 131,136개에서 37,440개로 **3.5배 적어졌다.** (서버 로그 `sum_new_token`)
- **답 생성(decode)도 빨라졌다.** 토큰 하나 만드는 시간이 9.0 ms에서 6.2 ms가 됐다(해석 3).

### 해석 2. TTFT가 좋아진 이유

TTFT는 **"줄 서서 기다린 시간 + 입력 계산 시간"**이다. 캐시는 둘 다 줄였다.

**① 요청 하나의 입력 계산이 줄었다.** 공유 75%면 2048토큰 중 1536은 캐시에서 가져오고 512만 새로 계산한다.

**② 한 번에 더 많은 요청을 GPU에 올릴 수 있어서 줄이 빨리 빠졌다.**
- GPU는 입력 계산을 한 번에 **4,096토큰까지만** 한다.
- 캐시에서 가져온 토큰은 이 4,096에 들어가지 않는다. 그래서 요청이 가벼워지면 한 번에 더 많이 올라간다.

| 공유 비율 | 요청 하나가 새로 계산할 토큰 | 한 번에 GPU에 올라간 요청 (최대) | 64개를 처리한 횟수 |
|---:|---:|---:|---:|
| 0% | 2048 | 2개 | 36번 |
| 50% | 1024 | 4개 | 25번 |
| 75% | 512 | **8개** | **17번** |

- 0%는 한 번에 2개씩만 올라가서 나머지는 줄을 서야 했다.
- 75%는 8개씩 올라가서 같은 64개를 17번 만에 끝냈다.
- 그래서 TTFT p50은 2.27배, p95는 2.48배(706.9 → 284.8 ms) 줄었다.
- 서버 로그의 `Prefill batch` 줄에서 `#new-seq`(한 번에 올라간 요청 수)를 세어 확인했다.

### 해석 3. ITL이 좋아진 이유 (답 생성이 빨라진 이유)

**예상과 달랐던 점이다.** 캐시는 입력 계산만 줄여 주니까 답 생성(decode)은 그대로일 거라고 예상했다(§2). 그런데 decode도 빨라졌다.

| 조건 | GPU에 저장된 KV (`#token`) | 토큰 1개 만드는 시간 | ITL p50 |
|---|---:|---:|---:|
| 공유 0%, 캐시 ON | 33,424 | 9.0 ms | 8.95 ms |
| 공유 50%, 캐시 ON | 18,064 | 7.1 ms | 7.08 ms |
| 공유 75%, 캐시 ON | **10,384** | **6.2 ms** | **6.15 ms** |
| 공유 75%, 캐시 OFF | 33,424 | 9.0 ms | 8.95 ms |

`#token`은 서버 로그 Decode 줄의 값이다. 토큰 1개 만드는 시간은 같은 줄의 decode 속도(gen throughput, 16개 요청이 동시에 돌 때의 중앙값)로 계산했다.

**① 읽어야 할 양이 줄었다**
- decode는 토큰 하나를 만들 때마다 **모델과 KV를 GPU 메모리에서 전부 읽는다.** 계산보다 이 읽는 시간이 더 오래 걸린다.

**② 중간에 끊기는 일이 줄었다**
- 새 요청이 입력 계산을 하는 동안, 답을 만들던 요청들은 잠깐 멈춘다.
- 입력 계산이 줄어서 멈추는 시간도 줄었다. 그래서 ITL 평균은 11.5 ms에서 6.7 ms로 더 많이 줄었다.

### 해석 4. 왜 TTFT와 Throughput 개선 폭이 다른가

둘 다 좋아졌지만 TTFT는 **2.27배**, throughput은 **1.81배**였다.

- **TTFT는 prefill만 끝나면 나온다.** 그래서 캐시가 줄여 준 prefill 효과(새로 계산한 토큰 3.5배 감소)를 그대로 받는다.
- **throughput은 prefill과 decode를 합친 전체 시간에 달려 있다.** 이번 실험은 답이 128토큰이라 요청 하나에 prefill은 1번, decode는 128번이다. 그래서 시간 대부분이 decode다.
- 그런데 decode는 **1.45배**(9.0 → 6.2 ms)만 빨라졌다. 그래서 throughput은 TTFT보다 덜 좋아졌다.

TTFT도 입력 계산이 줄어든 만큼(3.5배)은 줄지 않았다.
- 처음 3개 요청은 캐시를 못 쓰고 2048토큰을 전부 계산했다.
- 새로 계산하는 512토큰도 앞의 2048토큰 전체를 참고해야 한다.
- 새 요청은 이미 돌고 있는 답 생성 한 단계가 끝나야 입력 계산을 시작할 수 있다.

### 정리

> 캐시는 입력 계산을 3.5배 줄이고 한 번에 더 많은 요청을 GPU에 올려서 **TTFT를 2.27배** 줄였다. 공유 KV를 한 벌만 저장해서 답 생성도 1.45배 빨라졌다. 하지만 요청 시간의 대부분이 답 생성이라 **throughput은 1.81배**만 좋아졌다.

## 5. Part C1 — page_size 16

`--page-size 16`으로 서버를 띄우고 `prefix_basics.py`를 두 번 돌렸다. 2번째 실행을 수업 실습 2(page_size 1, 기본값)의 2번째 실행과 비교했다.
- page 16: [c1_page16_run2.log](logs/c1_page16_run2.log)
- page 1: [lab_prefix_basics_run2_1207.log](logs/lab_prefix_basics_run2_1207.log)

| 요청 | page 1 cached | page 16 cached | 16의 배수 | TTFT page 1 → 16 (ms) |
|---|---:|---:|---|---:|
| 1) P + Q1 (처음) | 0 | 0 | | 39.4 → 37.1 |
| 2) P + Q2 | 1000 | **992** | 62 × 16 | 19.4 → 17.2 |
| 3) P + Q1 (같은 요청) | 1049 | **1040** | 65 × 16 | 29.1 → **16.8** |
| 4) P만 | 999 | **992** | 62 × 16 | 25.5 → **17.3** |
| 5) OTHER | 0 | 0 | | 35.6 → 35.1 |
| 6) P + Q1 + 출력 16 + Q2 | 1065 | **1056** | 66 × 16 | 19.2 → 17.5 |

- cached가 모두 16의 배수로 잘렸다. (1000 → 992, 1049 → 1040)
- 재사용이 줄긴 했지만 요청당 8~9토큰뿐이라 큰 차이는 없었다.
- 앞부분이 전혀 다른 프롬프트(5번)는 page 크기와 상관없이 재사용이 0이었다.
- 3번, 4번은 재사용이 덜 됐는데 TTFT는 오히려 줄었다(29.1 → 16.8 ms, 25.5 → 17.3 ms).
  - 새로 계산할 토큰이 1개든 10개든 GPU에 보내는 명령 수는 같다.
  - 그런데 CUDA graph는 4토큰 이상만 준비돼 있다. page 1은 1토큰이라 `cuda graph: False`로 명령을 하나씩 보내서 느렸고, page 16은 8~10토큰이라 `cuda graph: True`로 한 번에 보내서 빨랐다.

**page_size를 키우는 장단점**
- 장점: 관리할 칸이 16분의 1로 줄어 메모리 관리가 가벼워진다.
- 장점: KV가 16토큰씩 붙어 있어 GPU가 한 번에 읽기 좋다.
- 장점: KV를 CPU나 다른 서버로 옮길 때 큰 덩어리로 옮길 수 있다.
- 단점: 캐시 재사용이 16 단위로 잘려서 요청당 최대 15토큰을 다시 계산한다. 이번 실험에서는 8~9토큰이라 TTFT 차이는 거의 없었다.

## 6. Part D — 코드 리딩 (SGLang v0.5.23)

과제는 `RadixCache`(`radix_cache.py`) 기준이지만, 0.5.23은 실제로 **`UnifiedRadixCache`**를 만든다. 이번에 띄운 서버 3개 로그 모두 28번째 줄이 이렇다.

```text
Tree cache initialized: source=default impl=UnifiedRadixCache hybrid_swa=False hybrid_ssm=False hicache_attached=False
```

### D1. Qwen3-1.7B를 기본 설정으로 띄우면 어떤 prefix cache가 만들어지나

**`UnifiedRadixCache`** (구성 요소는 `FULL` 하나)

[`registry.py` `default_radix_cache_factory`](https://github.com/sgl-project/sglang/blob/v0.5.23/python/sglang/srt/mem_cache/registry.py#L83-L146)는 위에서부터 조건을 검사한다. Qwen3-1.7B 기본 설정은 어디에도 걸리지 않는다.

| 줄 | 조건 | 기본 설정 |
|---:|---|---|
| 91 | `if ctx.disable_radix_cache:` | False |
| 101 | `if get_memory().enable_lmcache:` | False |
| 124 | `if get_memory().enable_unified_cache_external_linker:` | False |
| 127 | `if is_pure_swa:` | False (dense 모델) |
| 132 | `if get_memory().enable_flexkv:` | False |
| **146** | **`return create_unified_radix_cache(ctx)`** | 여기 도착 |

`create_unified_radix_cache`는 `tree_components = [ComponentType.FULL]`(165줄)로 두고 `cache = (cache_class or UnifiedRadixCache)(params)`(191줄)로 만든다.

### D2. `--disable-radix-cache`를 주면 무엇이 만들어지나, `match_prefix`는 무엇을 반환하나

**똑같이 `UnifiedRadixCache`가 만들어지고, `disable=True` 표시만 붙는다. `match_prefix`는 항상 "일치 0"을 반환한다.**

```python
# registry.py#L91-L99
if ctx.disable_radix_cache:
    if (is_pure_swa and ...):          # 해당 없음
        return PureSWARadixCache(params=params)
    return create_unified_radix_cache(ctx)

# kv_cache_builder.py#L389-L390
params = CacheInitParams(
    disable=disable_radix_cache,

# unified_radix_cache.py#L619-L621
def _match_tree(self, params):
    if self.disable:
        return self.tree_core.empty_match_result

# unified_tree_core.py#L538-L544
self._empty_match_result = MatchResult(
    device_prefix_len=0,
    last_device_node=self.root_node.id, ...)
```

- 반환값은 일치 길이 0, 마지막 노드 root다. 그래서 입력 전체를 처음부터 계산한다.
- `insert()`도 `if self.disable: return InsertResult(prefix_len=0)`([L661-L663](https://github.com/sgl-project/sglang/blob/v0.5.23/python/sglang/srt/mem_cache/unified_radix_cache.py#L661-L663))라서 tree에 아무것도 저장하지 않는다.
- 실측과도 맞는다. 대조군 서버 로그도 `impl=UnifiedRadixCache`였고, 공유 75%인데 `sum_cached_token 0`이었다.

링크: [registry.py#L91-L99](https://github.com/sgl-project/sglang/blob/v0.5.23/python/sglang/srt/mem_cache/registry.py#L91-L99) · [kv_cache_builder.py#L389-L390](https://github.com/sgl-project/sglang/blob/v0.5.23/python/sglang/srt/mem_cache/kv_cache_builder.py#L389-L390) · [unified_radix_cache.py#L619-L621](https://github.com/sgl-project/sglang/blob/v0.5.23/python/sglang/srt/mem_cache/unified_radix_cache.py#L619-L621) · [unified_tree_core.py#L538-L544](https://github.com/sgl-project/sglang/blob/v0.5.23/python/sglang/srt/mem_cache/unified_cache/unified_tree_core.py#L538-L544)

### D3. `_split_node`에서 `new_node.lock_ref = child.lock_ref`인 이유

`lock_ref`는 "지금 이 노드를 쓰고 있는 요청 수"다. 0보다 크면 eviction 대상에서 빠진다.

```python
# radix_cache.py#L582-L595  요청이 노드를 쓰기 시작하면 root까지 모든 조상의 lock_ref를 +1
def inc_lock_ref(self, node):
    while node != self.root_node:
        node.lock_ref += 1
        node = node.parent

# radix_cache.py#L790-L793  lock_ref > 0이면 지울 수 있는 leaf 목록에서 뺀다
if node.evicted or node.lock_ref > 0:
    if node in self.evictable_leaves:
        self.evictable_leaves.remove(node)

# radix_cache.py#L684
new_node.lock_ref = child.lock_ref
```

예: 요청 A가 `SYSTEMHELLO` 노드를 쓰는 중(lock_ref=1)에 `SYSTEMBYE`가 들어와 split이 난다.

```text
split 전:  root ─ [SYSTEMHELLO] lock_ref=1 (요청 A 사용 중)
split 후:  root ─ [SYSTEM] ─ [HELLO] lock_ref=1
                 new_node  └ [BYE]
```

A는 split 전부터 `SYSTEM` 부분도 쓰고 있었고, 그 부분이 new_node로 떨어져 나왔을 뿐이다. 그래서 new_node도 child와 같은 lock_ref여야 한다. 0으로 두면 두 가지가 깨진다.
1. **쓰는 중인 KV가 지워질 수 있다.** new_node가 eviction 대상이 되어 실행 중인 A의 prefix KV가 free될 수 있다.
2. **요청이 끝날 때 숫자가 꼬인다.** A가 끝나면 `dec_lock_ref`가 child부터 root까지 모두 −1을 한다. new_node는 −1이 되고, `evictable_size_`/`protected_size_` 계산도 틀어진다.

child를 잠근 요청은 모두 그 앞부분(new_node)도 쓰고 있었으니, child의 값을 그대로 복사하는 게 정확하다.

0.5.23에서 실제로 쓰는 `UnifiedRadixCache`는 같은 일을 [`components/full.py#L151`](https://github.com/sgl-project/sglang/blob/v0.5.23/python/sglang/srt/mem_cache/unified_cache/components/full.py#L147-L151)에서 한다. 이유는 같다.

```python
new_parent.component_data[ct].lock_ref = child.component_data[ct].lock_ref
```

링크: [radix_cache.py#L582-L595](https://github.com/sgl-project/sglang/blob/v0.5.23/python/sglang/srt/mem_cache/radix_cache.py#L582-L595) · [#L677-L690](https://github.com/sgl-project/sglang/blob/v0.5.23/python/sglang/srt/mem_cache/radix_cache.py#L677-L690) · [#L790-L793](https://github.com/sgl-project/sglang/blob/v0.5.23/python/sglang/srt/mem_cache/radix_cache.py#L790-L793)

## 7. 재현 방법

```bash
# Part B: 조건마다 서버 로그 구간을 잘라 cache_hit_rate를 계산한다
bash common/launch.sh baseline
for SHARE in 0 1024 1536; do
  SUFFIX=$((2048 - SHARE))
  START=$(wc -l < logs/server_baseline.log)
  python3 common/loadgen.py --num 64 --concurrency 16 --shared-prefix-len $SHARE --input-len $SUFFIX \
    --output-len 128 --flush --tag share$SHARE --out results/s03_share.csv \
    --raw-dir results/s03_share_raw | tee logs/bench_share$SHARE.log
  tail -n +$((START+1)) logs/server_baseline.log > logs/server_share$SHARE.log
  python3 common/logparse.py logs/server_share$SHARE.log | grep -E "cache_hit_rate|sum_new_token|sum_cached_token"
done

# 선택 대조군
bash common/stop.sh
bash common/launch.sh noradix --disable-radix-cache
python3 common/loadgen.py --num 64 --concurrency 16 --shared-prefix-len 1536 --input-len 512 \
  --output-len 128 --flush --tag noradix1536 --out results/s03_noradix.csv \
  --raw-dir results/s03_noradix_raw | tee logs/bench_noradix1536.log
python3 common/logparse.py logs/server_noradix.log | grep -E "cache_hit_rate|sum_new_token|sum_cached_token"
bash common/stop.sh

# 그래프 (로컬)
python3 common/plot.py results/s03_share.csv --x sharing_ratio \
  --y output_tok_per_s,ttft_ms_p50 --out figures/s03_share.png

# Part C1 (새 Pod)
bash common/launch.sh page16 --page-size 16
python3 session03_kvcache_radix/code/prefix_basics.py | tee logs/c1_page16_run1.log
python3 session03_kvcache_radix/code/prefix_basics.py | tee logs/c1_page16_run2.log
bash common/stop.sh
```

## 8. 한계

- 동시성 16, 출력 128 한 가지 조합만 쟀다. 출력이 짧으면 decode 비중이 줄어 throughput 개선이 TTFT 개선에 더 가까워질 것이다. 이것은 재보지 않았다.
- 공유 25%, 95%는 측정하지 않았다.
- 조건마다 1회만 측정했다.
- decode가 빨라진 이유는 "읽어야 할 양"으로 계산해서 맞춰 본 것이다. profiler로 GPU 메모리 읽기를 직접 재지는 않았다.

## 9. GPU 사용 기록

| 날짜 | GPU | 시작 (KST) | 종료 (KST) | 단가 ($/h) | 비용 | 한 일 |
|---|---|---|---|---:|---:|---|
| 2026-12-08 | RTX 4090 | 13:04 | 13:22 | 0.90 | 약 $0.27 | setup, Part B (0/50/75%), cache OFF 대조군 |
| 2026-12-08 | RTX 4090 | 13:24 | 13:32 | 0.90 | 약 $0.12 | setup, Part C1 (page_size 16) |

합계 26분, 약 $0.39로 예산 $1.2의 33%다. ([gpu_usage_log.csv](gpu_usage_log.csv))
