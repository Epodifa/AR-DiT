# AoE-DiT

이 저장소의 기본 구현은 고정 작업별 전문가를 사용하는 사진 초해상도 실험 패키지입니다. 기존 class-conditional shared-basis 모델과 비교한 [교체 근거와 이전 코드 접근 방법](docs/implementation-decision.md)을 확인할 수 있습니다. 이전 `AoE_DiT`/`AR_DiT` Python API와 checkpoint 형식은 새 패키지와 호환되지 않습니다.

입력 사진의 상태와 현재 디노이징 단계에 따라 **고정된 작업별 DiT 전문가의 파라미터 변화량**을 섞는 초해상도 연구 코드입니다. 기본 작업은 `noise`, `blur`, `jpeg`이고, 기본 확대 배율은 4배입니다.

공개 **DiT4SR-q backbone 한 개 + 작업별 LoRA 세 개**를 사용합니다. 먼저 각 LoRA를 작업별 데이터로 학습하고, 이후 backbone과 LoRA 전체를 고정한 채 입력 특징 추출 CNN과 라우터만 학습합니다. 매 단계에 DiT를 한 번 실행합니다.

```math
\alpha(y,t)=\operatorname{softmax}(g_\phi(c_\phi(y),t)),\qquad
W_\ell(y,t)=W_\ell^{SR}+\sum_{k\in\{noise,blur,jpeg\}}\alpha_k(y,t)s_kB_{\ell,k}A_{\ell,k}
```

`A`, `B`를 각각 평균내지 않습니다. 각 linear 층에서 `W0(x) + Σ α[k] B[k](A[k](x))`를 계산해 정확한 LoRA 변화량 합을 구현합니다. 사진마다 다른 계수를 사용하며, 모든 DiT block은 그 사진/단계의 계수를 공유합니다. 입력 CNN은 LR RGB와 고주파 잔차를 읽고 열화 종류의 정답 라벨을 요구하지 않습니다.

## 두 VRAM 프로파일

| 설정 | `32gb` | `80gb` |
| --- | ---: | ---: |
| 전체 VRAM 목표 상한 | 32 GB | 80 GB |
| 비-allocator 여유 공간 | 2 GB | 4 GB |
| 공유 DiT4SR-q 파라미터 | 2,716,814,144 | 동일 |
| 전문가당 LoRA rank | 8 | 32 |
| 전문가당 학습 파라미터 | 6,586,368 | 26,345,472 |
| 전문가 세 개의 FP32 가중치 합 | 약 79 MB | 약 316 MB |
| HR 정사각 crop/tile | 512×512 | 512×512 |
| 학습 microbatch | 1 | 2 |
| gradient accumulation | 8 | 4 |
| 유효 batch | 8 | 8 |
| 기본 추론 단계 | 40 | 40 |
| backbone / trainable 파라미터 | BF16 / FP32 | BF16 / FP32 |

공유 모델의 BF16 파라미터 약 5.434 GB와 위치 임베딩 buffer 약 0.453 GB는 실제 내려받은 checkpoint를 로딩해 확인했습니다. **이 숫자는 학습 피크 VRAM이 아닙니다.** Activation, gradient, Adam 상태, CUDA workspace가 추가됩니다. 두 프로파일은 목표 상한이며, 실제 GPU에서 `preflight`가 통과해야 해당 환경에서 실행 가능하다고 판단할 수 있습니다.

VAE와 텍스트 인코더를 training GPU에 상주시켜 두지 않습니다. HR/LR VAE latent는 미리 캐시하고, 공개 null-prompt 임베딩을 사용해 텍스트 인코더를 아예 로딩하지 않습니다. 추론 VAE는 CPU에서 한 타일씩 처리합니다. 이것은 메모리를 줄이는 대신 CPU 전처리/복호화 시간을 사용합니다.

`MemoryGuard`는 **decimal GB** 기준으로 PyTorch allocator 한도를 설정하고 기존 GPU 사용량을 공제합니다. 실제 forward/backward/Adam step의 allocated/reserved 피크와 단계별 전체 GPU 사용량을 기록합니다. PyTorch 외부의 순간적인 할당까지 강제로 제한하는 기능은 아니므로 여유 공간과 측정을 함께 사용합니다. 예산 초과/OOM을 성공으로 처리하지 않습니다.

## 현재 확인된 범위

- 공식 DiT4SR 소스 두 파일과 **6,588,529,984-byte DiT4SR-q 가중치**를 실제 가져왔고, BF16 CPU 로딩과 196개 LoRA 대상 층 장착을 확인했습니다.
- 호환되는 사전학습 `noise/blur/jpeg` 전용 DiT4SR bank는 찾지 못했습니다. 포함된 것은 범용 SR backbone이며, 세 작업 전문가는 코드로 학습해야 합니다. `q/f/r1` 변형을 서로 다른 작업 전문가로 취급하지 않습니다.
- 작은 **실제 DiT4SR 아키텍처**로 전문가 학습 → 고정 bank 라우터 학습 → 체크포인트 재로딩 → 디노이징을 검증했습니다. 이는 pretrained SR 성능이나 GPU 메모리 검증을 대신하지 않습니다.
- 현재 개발 호스트는 CUDA가 없는 macOS입니다. **32GB/80GB 실측, 실제 사진 복원 품질, 장시간 학습 수렴은 아직 검증하지 않았습니다.**
- SD3.5 VAE·스케줄러 다운로드는 사용자 계정의 Hugging Face 접근 승인/로그인이 필요해 현재 미완료입니다. 승인 후 아래 `fetch --component base`로 이어갈 수 있습니다.

검증 기록은 `verification/`에 있습니다. 원본 소스와 라이선스는 [THIRD_PARTY.md](THIRD_PARTY.md)를 확인하세요. **DiT4SR 소스는 비상업 연구용 조건**입니다.

## 설치

GitHub 저장소를 clone한 뒤 저장소 루트에서 아래 명령을 실행하세요. 과거 `experiments/dit4sr-sr` 경로에 올라갔던 패키지를 루트로 옮겼습니다.

Python 3.11/3.12, BF16을 지원하는 NVIDIA CUDA GPU를 대상으로 합니다. Linux CUDA 설치 예시는 다음과 같습니다. GPU 드라이버에 맞는 wheel은 [PyTorch 공식 설치표](https://pytorch.org/get-started/previous-versions/)를 따르세요.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install torch==2.9.1 --index-url https://download.pytorch.org/whl/cu128
python -m pip install -e '.[dit4sr,dev]'
pytest -q
aoe-dit smoke --output runs/smoke
```

macOS/CPU에서 검증하려면 CUDA wheel 설치 줄을 생략하세요. `uv.lock`도 포함돼 있으며 `uv sync --extra dit4sr --extra dev`로 의존성을 고정할 수 있습니다. CUDA 런타임/드라이버 호환성은 해당 서버에서 별도로 확인해야 합니다.

macOS에서 editable 설치 후 `ModuleNotFoundError: aoe_dit`가 발생하면 `.pth` 파일의 Finder hidden flag 때문에 Python이 건너뛰는 경우가 있습니다. 이 작업 환경에서는 해당 현상을 확인했으며, 일반 설치 `python -m pip install --force-reinstall --no-deps .` 또는 배포 wheel 설치로 `.pth` 의존성을 없앨 수 있습니다.

LPIPS가 필요하면 `python -m pip install -e '.[dit4sr,metrics]'` 후 평가에 `--lpips`를 붙입니다. LPIPS는 CPU에서 계산합니다. 기본 PSNR·SSIM에는 추가 모델 다운로드가 없습니다.

## 외부 모델 가져오기

```bash
# public DiT4SR-q + 실제 null-prompt tensor
aoe-dit fetch --component dit --assets assets

# SD3.5 모델 페이지에서 본인 계정으로 조건을 수락한 뒤 실행
hf auth login
aoe-dit fetch --component base --assets assets
aoe-dit verify-assets --assets assets
```

개발 호스트에서는 public DiT 가중치를 다운로드해 검증했으며, GitHub 저장소에는 가중치를 포함하지 않습니다. 새 clone에서는 위 명령으로 내려받고, 기존 로컬 다운로드가 있으면 캐시를 재사용합니다. 계정 토큰을 코드, 명령 인수, Git에 넣지 않습니다. 다운로드 revision과 SHA256은 `assets/*_provenance.json`에 남습니다. `assets/`와 학습 결과는 Git에서 제외됩니다.

## 데이터 준비

직접 사용할 권한이 있는 HR 사진을 **train과 validation으로 원본 단위 분리**하세요. 각 사진의 짧은 변은 기본 512픽셀 이상이어야 합니다. 캐시 폴더와 결과 폴더는 비어 있어야 합니다.

```bash
aoe-dit prepare --images /absolute/path/to/train-HR \
  --output data/train-cache --assets assets --profile 32gb \
  --variants 4 --seed 42 --device cpu

aoe-dit make-eval --images /absolute/path/to/validation-HR \
  --output data/eval --profile 32gb --variants 1 --seed 10000
```

두 프로파일의 해상도/배율은 같으므로 같은 캐시와 평가 데이터를 재사용합니다. `prepare`는 HR crop별로 noise, blur, jpeg, mixed 사례를 만듭니다. 노이즈는 LR RGB Gaussian, 블러는 HR Gaussian blur 후 축소, JPEG는 LR 압축입니다. Mixed는 blur → 축소 → noise → JPEG입니다. 종류·강도·seed는 manifest에 기록합니다. VAE posterior **mode**를 캐시해 재현성을 확보합니다.

이 열화 모델은 첫 통제 실험용입니다. 카메라 RAW 노이즈, motion blur, 공간별 혼합 열화, 여러 차례 재압축까지 포괄하는 현실 열화 모델로 검증된 것은 아닙니다. 캐시는 각 variant의 고정 crop/열화를 재사용하므로 충분한 원본과 variant를 준비하세요.

## 메모리 사전 점검

```bash
aoe-dit preflight --profile 32gb --assets assets --output runs/preflight-32gb.json
aoe-dit preflight --profile 80gb --assets assets --output runs/preflight-80gb.json
```

실제 크기의 DiT를 로딩하고 각 단계에서 기본 3회의 optimizer update를 수행합니다. 각 update에 해당 프로파일의 accumulation을 적용하며, Adam 상태가 생성된 뒤의 메모리도 포함합니다. 라우터 점검용 가상 전문가 변화량은 **점검에만 사용하고 전문가 checkpoint로 저장하지 않습니다.** 이미 학습한 bank를 점검하려면 `--bank runs/32gb/bank`를 붙이세요.

OOM이면 출력 JSON을 확인하고 `--microbatch 1 --accumulation 8` 등으로 조정해 새 이름의 보고서를 만드세요. HR 크기를 줄이면 latent 캐시도 같은 `--hr-size`로 다시 만들어야 합니다. 코드가 해상도나 배율을 몰래 바꾸지는 않습니다.

## 두 실험 실행

```bash
bash scripts/run_32gb.sh data/train-cache data/eval runs/32gb
bash scripts/run_80gb.sh data/train-cache data/eval runs/80gb
```

각 명령은 **순차적으로** 다음을 실행합니다.

1. 실제 GPU 메모리 점검.
2. noise·blur·jpeg 전문가를 각각 학습. 기본 각 2,000 optimizer step.
3. 세 전문가와 backbone을 고정하고 `constant`, `time`, `input`, `both` 라우터를 **각각 별도로 학습**. 기본 각 1,000 step.
4. 동일 bank·평가 이미지·seed·40단계로 base, 각 단일 전문가, uniform, 네 라우터를 비교.
5. 이미지, 단계별 혼합 계수, 작업별 PSNR/SSIM, 시간, 메모리 보고서 저장.

2,000/1,000 step은 실행 가능한 초기 예산이며 수렴을 보장하는 값이 아닙니다. 전체 경로 점검은 먼저 작은 데이터로 다음처럼 실행할 수 있습니다.

```bash
bash scripts/run_32gb.sh data/train-cache data/eval runs/quick-32gb \
  --expert-steps 10 --router-steps 5 --modes both --denoise-steps 4
```

Rank 이외의 조건을 맞춘 비교를 원하면 80GB 실험에 `--rank 8`을 붙이세요. 기본 rank 8 대 32 비교는 메모리 예산에 따른 용량 비교이며, 라우팅 방식의 효과는 **각 프로파일 내부의 고정 bank 비교**로 판단합니다.

## 개별 학습·재개·외부 bank

```bash
aoe-dit train-expert --task noise --profile 32gb --assets assets \
  --cache data/train-cache --steps 2000 --output runs/noise

# 같은 설정으로 총 4,000 step까지 이어가기. 새 output 폴더 사용.
aoe-dit train-expert --task noise --profile 32gb --assets assets \
  --cache data/train-cache --steps 4000 --output runs/noise-continued \
  --resume runs/noise/checkpoint-0002000

aoe-dit train-router --profile 32gb --assets assets --cache data/train-cache \
  --bank runs/32gb/bank --mode both --steps 1000 --output runs/router-both
```

기본 손실은 uniform training timestep을 사용한 flow velocity MSE입니다.
`z_t=(1-sigma)z_hr+sigma*noise`, target은 `noise-z_hr`입니다.
`--objective reconstruction`은 `z_t-sigma*v`와 `z_hr`의 MSE를 사용합니다.
이 옵션들은 동일하지 않으며, 원 논문의 모든 weighting 설정을 재현한다고 주장하지 않습니다.
시간 조건은 loop index가 아닌 scheduler의 실제 timestep을 정규화합니다.

호환 외부 전문가가 있다면 다음 구조로 가져와 `--import-bank /path/to/bank`를 `experiment`에 전달할 수 있습니다.

```text
bank/
  noise/{adapter.safetensors,manifest.json}
  blur/{adapter.safetensors,manifest.json}
  jpeg/{adapter.safetensors,manifest.json}
```

`save_expert()`가 만드는 `aoe-dit-expert-v1` 형식을 사용합니다. Backbone ID/revision, 원본 코드 revision, task, rank, LoRA scale, 대상 층, tensor shape, SHA256, 학습 step을 검증합니다. SDXL/UNet LoRA나 서로 다른 DiT backbone의 가중치를 이름만 바꿔 가져올 수 없습니다. 라우터도 학습 당시 **세 expert 파일 전체의 fingerprint**와 묶이며 다른 bank에는 재사용을 거부합니다. 다른 라이브러리 형식의 자동 변환기는 포함하지 않습니다.

## 사진 한 장 업샘플링

```bash
aoe-dit infer --profile 32gb --assets assets \
  --bank runs/32gb/bank --router runs/32gb/routers/both/checkpoint-0001000 \
  --input /absolute/path/to/photo.jpg --output runs/photo-x4.png
```

직사각형 사진은 정사각 HR 타일로 나누고 중첩 영역을 가중 합산하여 정확한 4배 크기로 복원합니다. 기본 중첩은 HR 64픽셀입니다. GPU에는 한 타일만 올립니다. 원본 DiT4SR의 control MLP는 정사각 토큰 격자를 가정하므로 직사각형 latent를 직접 전달하지 않습니다. 타일 경계나 타일별 질감 차이는 실사진 검증 대상입니다.

기본은 공식 null-prompt 조건과 CFG=1입니다. 따라서 caption/LLava/CFG를 사용하는 공식 DiT4SR 결과와 동일 조건이 아닙니다. `--text`는 동일 기반 모델의 `[1,L,4096] text`와 `[1,2048] pooled` safetensors를 받으며, 라우터 학습과 추론의 text 해시가 같아야 합니다.

`--policy uniform|noise|blur|jpeg|base`는 비교용입니다. `--policy argmax`는 학습된 soft router를 argmax로 바꾼 **추론 진단**으로, 별도 학습한 hard-routing 모델을 뜻하지 않습니다.

## 평가와 산출물

```bash
aoe-dit evaluate --profile 32gb --assets assets \
  --bank runs/32gb/bank --router runs/32gb/routers/both/checkpoint-0001000 \
  --eval-set data/eval --train-cache data/train-cache --output runs/eval-both
```

PSNR/SSIM은 `[0,1]` RGB, border crop 없음으로 계산합니다. SSIM은 Gaussian 11×11, sigma 1.5, valid window입니다. 다른 논문의 Y-channel/shaved-border 숫자와 바로 비교하지 마세요. `experiment`는 train/eval 원본의 파일 SHA256 중복을 거부합니다. 근접 중복이나 동일 사진의 다른 인코딩은 별도로 제거해야 합니다.

- `comparison.json`: 전체 실험의 작업별 비교표.
- `evaluation/*/metrics.json`: 이미지별·작업별 품질과 시간.
- `evaluation/*/*.routing.json`: 타일·디노이징 단계별 expert 계수.
- `*/memory.json`, `preflight.json`: GPU 종류, 예산, allocated/reserved 피크, 전체 GPU 샘플.
- `experts/*/checkpoint-*`, `routers/*/checkpoint-*`: safetensors·manifest·재개용 Adam state.
- `loss.jsonl`, `run.json`, `latest.json`: 학습 곡선과 설정/최신 checkpoint 위치.

작업별 전문가가 실제로 해당 작업에 강해졌는지 먼저 확인하고, `both`가 고정 혼합·시간만·입력만보다 좋아지는지 평가하세요. 전문성이 부족하거나 독립 LoRA 간 간섭이 크면 frozen convex mixing만으로 성능이 개선되지 않을 수 있습니다. 이 결과는 실험으로 판단해야 하며 코드가 개선을 보장하지 않습니다.

## 코드 위치

| 파일 | 역할 |
| --- | --- |
| `mixing.py` | 정확한 LoRA 합, 전문가 동결, checkpoint 재계산 시 혼합 계수 보존 |
| `router.py` | 입력 CNN + timestep 라우터와 네 조건 ablation |
| `training.py` | 작업별 전문가 학습, 고정 bank 라우터 학습, optimizer 재개 |
| `data.py` | 열화 생성, VAE cache, tile geometry |
| `inference.py` | FlowMatch Euler 추론과 타일 병합 |
| `memory.py`, `preflight.py` | 32/80 GB cap, 실제 연산 메모리 측정 |
| `checkpoints.py`, `assets.py` | 외부 모델/전문가 호환성과 provenance |
| `experiment.py`, `cli.py` | 두 실험의 실행 경로 |

Remix-DiT의 basis·계수 공동학습을 그대로 재현하는 저장소는 아닙니다. 해당 연구의 **parameter mixing**을 고정 작업별 전문가·입력 조건·SR로 확장한 실험 코드입니다. 근거와 pinned source는 [THIRD_PARTY.md](THIRD_PARTY.md)에 기록했습니다.
