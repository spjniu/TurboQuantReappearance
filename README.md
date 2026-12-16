# TurboQuant 재구현

[arXiv:2504.19874](https://arxiv.org/abs/2504.19874) "TurboQuant: Online Vector Quantization with Near-optimal Distortion Rate" 논문의 KV 캐시 양자화 기법을 처음부터 다시 구현한 프로젝트입니다.

## 배경

원래 우리FISA 부트캠프에서 했던 프로젝트인데, 그 사이 GitHub 계정이 정지됐다 풀리는 과정에서 원본 저장소가 사라졌습니다. 복구가 안 되어 논문을 다시 읽고 처음부터 재구현했습니다. (수료증에 이 프로젝트 수행 사실이 적혀 있어 검증 가능합니다.)

## 지금 상태

1단계(양자화 알고리즘 구현 + 검증)까지 끝났고, 아직 실제 LLM에는 안 붙여봤습니다.

- [x] 1단계 — 알고리즘 구현, Theorem 1/2 검증
- [ ] 2단계 — Mistral-7B(4bit)에 붙여서 NIAH/LongBench-E/PPL 실측
- [ ] 3단계 — (여유되면) 24GB GPU 잠깐 빌려서 FP16으로도 재측정

## 사용 예시

```python
from turboquant.quantizer import TurboQuantConfig, TurboQuantMSE

cfg = TurboQuantConfig(head_dim=128, bit_width=3)
q = TurboQuantMSE(cfg)

idx = q.quantize(x)      # x: (..., 128), 유닛 벡터
x_hat = q.dequantize(idx)
```

norm이 1이 아닌 실제 KV 벡터 + 아웃라이어 채널 mixed precision까지 쓰려면 `turboquant/kv_cache.py`의 `MixedPrecisionKVQuantizer`를 보면 됩니다.

테스트는 그냥:
```
pip install -r requirements.txt
pytest
```

## 뭘 구현했는지

- `rotation.py` — 무작위 직교회전. QR 분해로 만드는데, 논문이 안 알려주는 Haar 부호보정(Mezzadri 2007)을 추가로 넣었습니다.
- `distribution.py` — 구면좌표 분포를 Beta 분포로 표현해서, Lloyd-Max 코드북 계산을 수치적분 없이 닫힌해로 처리합니다.
- `quantizer.py` — Algorithm 1(`TurboQuantMSE`), Algorithm 2(`TurboQuantProd` — QJL 잔차 보정으로 내적을 비편향으로 추정).
- `kv_cache.py` — norm/방향 분리 + 아웃라이어 채널 mixed precision (Sec. 4.3).

`assets/`의 그래프는 `scripts/generate_charts.py`로 생성합니다 (README의 숫자가 바뀌면 스크립트 안의 값도 같이 업데이트해야 합니다).

## 논문 읽으면서 걸렸던 것들

- Sec. 4.3의 "32채널@3bit + 96채널@2bit = 2.5bit" 예시, 직접 계산하면 2.25bit입니다. 그래서 여기선 32@4bit + 96@2bit (정확히 2.5bit)로 바꿔 씁니다.
- 압축률 숫자가 섹션마다 다릅니다 (서론 5배, 4.2절 4배, 4.3절 4.5배).
- 서론엔 좌표 분포가 N(1, 1/d)로 수렴한다고 적혀 있는데 본문 증명은 N(0, 1/d)입니다. 오타로 보입니다.
- 아웃라이어 채널을 어떻게 고르는지 기준이 본문에 없습니다(다른 논문만 인용). 여기선 RMS 크기 top-k로 처리했는데, 이건 제가 정한 방식이지 논문 내용은 아닙니다.

## 디버깅하다 찾은 버그

- mixed precision 첫 버전은 채널을 쪼갠 서브벡터를 재정규화하지 않아서, 2.5bit가 flat 2bit보다도 더 안 좋게 나왔습니다. 그룹별로 따로 정규화하니 해결됐고, 결과는 아래 표에 있습니다.
- 왜곡률 테스트를 논문의 점근값(d→∞)에 그대로 비교했더니 FAIL이 났는데, 유한한 d에서는 원래 그보다 살짝 높은 게 정상입니다. 코드북 자체의 analytic 최적값과 비교하는 걸로 바꿨습니다.
- attention 테스트는 처음에 완전 무작위 Q/K로 top-1 일치율만 봤는데, 무작위 벡터끼리는 점수가 다 고만고만해서 의미 없는 수치였습니다. query를 타겟 key의 노이즈 버전으로 바꾸고 recall을 재는 걸로 다시 설계했습니다.

## 결과 (1단계, 직접 측정)

Theorem 1 — 측정 왜곡률 vs 코드북 자체의 analytic 최적값 (논문 점근값은 참고용):

![MSE 왜곡률: 측정값 vs 논문 점근값](assets/distortion_bounds.png)

| d | bits | 측정 | analytic | 논문(점근값) |
|---|---|---|---|---|
| 64 | 1 | 0.359 | 0.358 | 0.360 |
| 64 | 2 | 0.115 | 0.115 | 0.117 |
| 64 | 3 | 0.034 | 0.033 | 0.030 |
| 64 | 4 | 0.009 | 0.009 | 0.009 |
| 128 | 1 | 0.362 | 0.361 | 0.360 |
| 128 | 2 | 0.117 | 0.116 | 0.117 |
| 128 | 3 | 0.035 | 0.034 | 0.030 |
| 128 | 4 | 0.010 | 0.009 | 0.009 |

Theorem 2 — `TurboQuantProd`는 모든 조합에서 편향이 노이즈 수준이었고, 일반 `TurboQuantMSE`는 뚜렷하게 편향됐습니다 (QJL 보정이 제대로 동작).

Attention retrieval (query = 타겟 key의 노이즈 버전, 500개, seq_len 256, head_dim 64): 2~4bit 전부 recall 100%, FP 대비 하락 없음.

KV mixed precision (head_dim 128, 아웃라이어 32채널):

![아웃라이어 채널 분리 효과](assets/kv_mixed_precision.png)

| 방식 | bits/value | MSE |
|---|---|---|
| flat 2-bit | 2.0 | 381.3 |
| flat 3-bit | 3.0 | 111.6 |
| mixed (32@4bit + 96@2bit) | 2.5 | 39.7 |

## 한계

- RTX 3060(12GB)에서만 테스트했습니다. 원래 쓰던 3090Ti(24GB)는 지금 없습니다.
- 위 결과는 양자화기 자체 검증이지 실제 모델 검증은 아닙니다 — 2단계에서 확인할 부분입니다.
- 논문 게재 학회(ICLR 2026 등)는 arXiv만으로는 확인이 안 돼서, 여기선 그냥 arXiv preprint로 표기했습니다.

## 참고

- 코드 작성과 디버깅 일부는 Claude(Anthropic)와 페어프로그래밍으로 진행했습니다.
- [OmarHory/turboquant](https://github.com/OmarHory/turboquant) — 개발 중 결과가 그럴듯한지 비교하는 용도로만 참고했고, 코드는 가져오지 않았습니다.
- 논문: [arXiv:2504.19874](https://arxiv.org/abs/2504.19874)
