# 기본 구현 교체 판단 — 2026-11-28

**현재 목표에는 고정 작업별 LoRA bank를 사용하는 새 SR 패키지가 더 가깝다.** 따라서 이를 저장소 루트의 기본 구현으로 채택한다. 이 판단은 요구사항에 대한 코드 경로 비교이며, 두 모델의 복원 품질을 측정해 우열을 확인했다는 뜻은 아니다.

사용자가 확정한 목표는 노이즈 제거·블러 복원·압축 손상 복원 전문가를 준비하고, 그 가중치를 고정한 뒤 입력 사진 상태와 디노이징 단계로 혼합 비율을 학습하여 업샘플링하는 것이다. 추가 요구는 32GB·80GB VRAM 실험 경로와 실행 가능한 코드다.

검토한 기존 구현은 [main의 75079aa](https://github.com/Epodifa/AoE-DiT/tree/75079aa0c5f95eefcd00a227aedcd47948a00d8c)의 `AoE-DiT.py`, import adapter, README 및 두 테스트 파일이다.

| 기준 | 기존 shared-basis 구현 | 새 기본 SR 패키지 |
| --- | --- | --- |
| 전문가의 의미 | 각 linear 층의 학습 가능한 `n_basis` 전체 가중치. `n_experts`는 timestep 구간 수 | 같은 pretrained SR backbone의 noise·blur·jpeg LoRA |
| 전문가 고정 절차 | 기본 basis가 `requires_grad=True`; 작업별 사전학습 후 동결하는 trainer 없음 | 작업별 adapter만 학습하고, bank 전체를 고정한 뒤 router/CNN만 최적화 |
| 입력 조건 | `forward(x,t,y)`의 `y`는 class label. content/region router가 현재 `x`를 읽음 | 별도 LR 관측 사진이 router의 입력이며, LR latent를 DiT4SR control 조건으로 전달 |
| 파라미터 혼합 | 이미 구현됨. global/per-sample effective weight 또는 patch별 linear 결과 합 | 공유 weight + 정확한 LoRA product 합; A와 B를 각각 평균내지 않음 |
| 사진 업샘플링 경로 | latent/image와 같은 공간 크기의 prediction을 내는 모델 컴포넌트; 별도 SR pipeline 없음 | LR 확대, VAE encoding, 조건부 flow denoising, decoding, 타일 병합 |
| 실험 실행 | 모델·정규화·라우팅 회귀 테스트 | 데이터 열화/캐시, 두 단계 학습·재개, 네 router ablation, 추론·평가 |
| 메모리 예산 | 별도 32GB/80GB 프로파일·실측 경로 없음 | rank/batch 프로파일, checkpointing, GPU allocator cap, preflight 및 메모리 보고서 |
| 공간별 라우팅 | 패치마다 서로 다른 계수를 지원 | 각 이미지/타일·timestep의 global 계수. 패치별 라우팅은 아직 없음 |

기존 구현의 혼합 자체가 잘못되었다는 판단은 아니다. `MixedLinear`의 patch별 linear 결과 합도 위치별 가중치 혼합과 동등하다. 기존 코드는 지역별 라우팅 연구에 유용하지만, 확정된 작업 전문가 동결·SR 실험을 실행하려면 학습/조건/샘플링 경로를 추가해야 한다.

## 코드 근거

- 기존 [basis 정의](https://github.com/Epodifa/AoE-DiT/blob/75079aa0c5f95eefcd00a227aedcd47948a00d8c/AoE-DiT.py#L20-L90)는 `[n_basis,out,in]` 가중치를 직접 학습한다.
- 기존 [모델 초기화와 시간 구간](https://github.com/Epodifa/AoE-DiT/blob/75079aa0c5f95eefcd00a227aedcd47948a00d8c/AoE-DiT.py#L576-L668), [forward](https://github.com/Epodifa/AoE-DiT/blob/75079aa0c5f95eefcd00a227aedcd47948a00d8c/AoE-DiT.py#L739-L817)에서 `n_experts`, `x`, `y`의 역할을 확인했다.
- 기존 [`load_dit_state_dict`](https://github.com/Epodifa/AoE-DiT/blob/75079aa0c5f95eefcd00a227aedcd47948a00d8c/AoE-DiT.py#L845-L953)는 일반 DiT 가중치를 각 basis에 복제한다. 서로 다른 복원 작업 전문가를 불러오는 함수가 아니다.
- 새 [expert bank](../src/aoe_dit/mixing.py), [두 단계 trainer](../src/aoe_dit/training.py), [LR 조건 backend](../src/aoe_dit/backend.py), [메모리 프로파일](../src/aoe_dit/config.py), [추론](../src/aoe_dit/inference.py)에 요구된 경로가 있다.

## 검증 범위와 한계

CPU 테스트 20개는 정확한 delta 혼합, 전문가 불변성, router gradient, 입력/시간 ablation, checkpoint 재계산, 재개 일치, tile coverage 및 작은 실제 DiT/VAE 아키텍처의 전체 실험 경로를 검증한다. 실제 DiT4SR-q 가중치도 다운로드하여 BF16 CPU 로딩을 확인했다. [검증 기록](../verification/README.md)을 참고한다.

실제 GPU의 32GB/80GB 피크, task specialist의 학습 수렴, 실사진 복원 품질은 미검증이다. SD3.5 VAE/스케줄러는 사용자 Hugging Face 계정의 접근 승인·로그인이 필요하다. 공개된 호환 작업별 pretrained expert bank를 확보한 것은 아니며, 제공한 코드로 세 LoRA를 학습해야 한다. DiT4SR 소스는 비상업 연구용 조건이다.

## 이전 구현과 호환성

`AoE-DiT.py`, `aoe_dit.py`, `ar_dit.py`와 해당 root 테스트를 현재 기본 실행 경로에서 제거했다. 옛 `from aoe_dit import AoE_DiT`, `AR_DiT*`, class-label forward 및 일반 DiT checkpoint는 새 CLI·adapter bank의 인터페이스가 아니다. 새 경로는 README의 `aoe-dit prepare/train-expert/train-router/infer/experiment` 명령을 따른다.

기존 구현은 Git 이력에서 그대로 보존되어 위의 고정 commit에서 볼 수 있다. 별도 checkout이 필요하면 다음처럼 복구할 수 있다.

```bash
git worktree add ../AoE-DiT-shared-basis 75079aa0c5f95eefcd00a227aedcd47948a00d8c
```
