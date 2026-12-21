# 태권도 기본동작 분류 (MediaPipe 3D 키포인트 + 1D-CNN)

영상에서 MediaPipe BlazePose로 3D 관절 좌표를 뽑고, PyTorch 모델로 태권도 기본동작 6가지를 분류합니다.

| 클래스 | 폴더 이름 |
|---|---|
| 준비서기 | `ready` |
| 몸통지르기 | `punch` |
| 아래막기 | `low_block` |
| 올려막기 | `high_block` |
| 앞차기 | `front_kick` |
| 옆차기 | `side_kick` |

- 최종 모델: 1D-CNN + 속도 입력 + 학습 증강 (실험 E14)
- 교차검증 정확도: **72.0 ± 7.6%**, macro-F1 0.643 (원본 영상 단위 5-fold × 시드 3개)
- 기준선 MLP(E1)는 58.6 ± 8.8%, macro-F1 0.524
- 실험 과정과 실패 분석 전체: [results/EXPERIMENTS.md](results/EXPERIMENTS.md)
- 그래프별 설명: [results/FIGURE_ANALYSIS.md](results/FIGURE_ANALYSIS.md)

![실험별 정확도](results/figures/fig4_experiments.png)

## 설치

Python 3.10 기준입니다.

```bash
pip install -r requirements.txt
```

GPU가 없어도 됩니다. 최종 모델 학습은 CPU에서 몇 분이면 끝납니다.

## 저장소에 들어 있는 것과 없는 것

| 들어 있음 | 위치 |
|---|---|
| 학습 클립 48개의 키포인트 | `data/raw_keypoints/<클래스>/*.npz` |
| 클립 출처와 구간 (YouTube 주소, 시작·끝 시각) | `data/raw_videos/segments.csv` |
| 뺀 영상과 이유 | `data/raw_videos/excluded.csv` |
| 고정한 5-fold 분할 | `results/folds.json` |
| 실험별 결과 (E0~E17) | `results/E*/` |
| 학습된 모델 | `checkpoints/final_cnn.pth` (최종), `final_mlp.pth` (비교용) |

**영상 파일은 넣지 않았습니다** (저작권, 개인정보). 키포인트가 들어 있어서 아래 2단계부터는 영상 없이 그대로 다시 실행할 수 있습니다.

## 실행 순서

모든 명령은 이 폴더(`final_project/`)에서 실행합니다.

| 단계 | 명령 | 하는 일 |
|---|---|---|
| 1 | `python scripts/p1_create_raw_keypoints.py` | 영상 → 키포인트 `.npz` (영상이 있을 때만) |
| 2 | `python scripts/p3_kfold_eval.py --model cnn --augment --velocity --class-weight --ready-stride 3 --step-aug --jitter-aug --name E14_step_jitter` | 최종 설정을 교차검증으로 평가 → `results/E14_step_jitter/` |
| 3 | `python scripts/p3_train_final.py` | 최종 모델을 학습 클립 전체로 학습 → `checkpoints/final_cnn.pth` |
| 3-1 | `python scripts/p3_train_final.py --model mlp` | 비교용 MLP → `checkpoints/final_mlp.pth` |
| 4 | `python scripts/p5_test_and_demo.py` | `data/test_videos/<클래스>/` 영상으로 테스트 평가 + 라벨이 그려진 데모 영상 → `results/test/` |
| 5 | `python scripts/make_report_figures.py` | 보고서 그래프 → `results/figures/` |

- 1단계는 `data/raw_videos/<클래스>/`(학습)와 `data/test_videos/<클래스>/`(테스트)의 영상을 읽습니다. 이미 만든 `.npz`는 건너뜁니다.
- 4단계는 영상 하나만 넣을 수도 있습니다: `python scripts/p5_test_and_demo.py --input 영상.mp4 --name trial`
- 4단계에 `--kick-gate 0.2`를 붙이면 발 높이 규칙(E17)이 켜집니다. 걸으면서 동작이 이어지는 영상에서 걸음을 차기로 읽는 오류를 줄입니다. `--no-video`는 데모 영상 없이 점수만 냅니다.

### 학습 클립을 영상부터 다시 만들려면

1. `segments.csv`의 YouTube 주소에서 원본을 받아 `data/raw_videos/_source/<클래스>/<영상ID>.mp4`로 둡니다.
2. `python data/raw_videos/_cut_segments.py data/raw_videos` (ffmpeg 필요, 구간을 잘라 30fps로 다시 인코딩)
3. `python scripts/p1_create_raw_keypoints.py`

## 실험 옵션 표

`scripts/p3_kfold_eval.py`에 아래 옵션을 붙여 실행하면 각 실험을 다시 돌릴 수 있습니다. 결과는 `results/<--name>/`에 저장됩니다. 모든 실험은 같은 분할(`results/folds.json`), 30에폭 고정, 시드 3개를 씁니다.

| 실험 | 바꾼 것 | 옵션 (`--name` 제외) | 정확도 | 채택 |
|---|---|---|---|---|
| E1 | 기준선 MLP, 5-fold 평가 | (없음) | 58.6 ± 8.8% | 기준선 |
| E2 | 정지 구간을 준비서기로 재라벨 | `--relabel-still` | 54.9 ± 9.7% | ✗ |
| E3 | 몸 방향 정규화 | `--normalize-yaw` | 57.1 ± 9.0% | ✗ |
| E4 | 1D-CNN | `--model cnn` | 65.3 ± 11.5% | ✓ |
| E5 | 라벨 오류가 있던 클립 수정 | `--model cnn` (데이터만 바뀜) | 65.5 ± 10.3% | ✓ |
| E6 | 데이터 증강 | `--model cnn --augment` | 69.0 ± 8.1% | ✓ |
| E7 | weight decay + dropout | `--model cnn --augment --weight-decay 0.01 --conv-dropout 0.2` | 68.2 ± 8.8% | ✗ |
| E8 | 표준 골격 | `--model cnn --augment --standard-skeleton` | 68.2 ± 8.3% | ✗ |
| E9 | 속도 입력 | `--model cnn --augment --velocity` | 70.1 ± 8.0% | ✓ |
| E10 | 클래스 가중치 | E9 + `--class-weight` | 68.9 ± 8.6% | E12에 포함 |
| E11 | 준비서기 구간 촘촘히 | E9 + `--ready-stride 3` | 69.9 ± 7.7% | E12에 포함 |
| E12 | E10 + E11 | E9 + `--class-weight --ready-stride 3` | 70.3 ± 7.0% | ✓ |
| E13 | 가짜 걸음 증강 | E12 + `--step-aug` | 71.8 ± 6.4% | ✓ |
| **E14** | **떨림 증강 추가** | **E12 + `--step-aug --jitter-aug`** | **72.0 ± 7.6%** | **✓ 최종** |
| E15 | 키포인트 정리 | E14 + `--clean` | 71.1 ± 7.1% | ✗ |
| E16 | 큰 걸음 | E14 + `--big-step` | 69.9 ± 8.2% | ✗ |
| E17 | 발 높이 규칙 (예측 후처리) | E14 + `--kick-gate 0.2` | 66.0 ± 7.2% | 데모용 옵션 |

E0은 수업 기본 코드(`p2_create_dataset.py` → `p3_train_mlp.py`)를 단일 분할로 돌린 출발점입니다. 실험마다 무엇을 보고 무엇을 바꿨는지는 [EXPERIMENTS.md](results/EXPERIMENTS.md)에 있습니다.

## 결과

### 교차검증 (학습 클립 48개, 원본 영상 31개)

| | E1 MLP | E14 최종 |
|---|---|---|
| 정확도 | 58.6 ± 8.8% | **72.0 ± 7.6%** |
| macro-F1 | 0.524 | **0.643** |
| 아래막기 재현율 | 41% | **82%** |
| 몸통지르기 재현율 | 42% | **58%** |
| 준비서기 재현율 | 41% | **57%** |
| 올려막기 재현율 | 62% | 71% |
| 앞차기 재현율 | 81% | 86% |
| 옆차기 재현율 | 66% | 68% |

![혼동 행렬 비교](results/figures/fig6_confusion_E1_vs_final.png)

남은 가장 큰 오류는 준비서기를 올려막기로(27%), 옆차기를 앞차기로(22%), 몸통지르기를 아래막기로(20%) 예측하는 경우입니다.

### 처음 보는 영상

- 학습에 쓰지 않은 YouTube 영상 3개로 시험했습니다. 정면에서 한 동작씩 하는 영상은 대부분 맞혔습니다.
- 태극 1장(쉬지 않고 이어지는 품새)은 프레임 정확도가 26%에 그쳤습니다. 학습 클립은 모두 제자리 동작이라, 걸으면서 하는 막기·지르기를 앞차기로 읽습니다. 발 높이 규칙을 켜면 38%가 됩니다. 정답 구간과 점수는 `results/taegeuk1/`에 있습니다.

### 직접 찍은 테스트 영상 (2026-12-21)

57초짜리 영상 하나를 동작별 클립 11개로 잘라 1초 구간 90개로 평가했습니다. 구간은 `data/test_videos/segments.csv`, 결과는 `results/test/`에 있습니다.

| | MLP | 최종 1D-CNN |
|---|---|---|
| 정확도 | 54.4% (49/90) | **72.2% (65/90)** |
| macro-F1 | 0.537 | **0.715** |

- 몸통지르기, 올려막기, 준비서기는 100%, 옆차기는 89%였습니다.
- 아래막기는 25%였습니다. 12구간 중 6개를 준비서기로 읽었습니다. 막은 뒤 주먹이 아래에 머무는 자세가 준비서기와 비슷한 것으로 봅니다(가설).
- 앞차기는 36%였습니다. 차기 사이에 겨루기 자세로 서 있는 구간을 옆차기나 준비서기로 읽었습니다.
- 발 높이 규칙(`--kick-gate 0.2`)을 켜면 67.8%로 낮아집니다(`results/test_kickgate/`).
- 구간이 90개뿐이라 한두 개 차이로 몇 %p가 움직입니다.

## 스크립트

| 파일 | 하는 일 |
|---|---|
| `p1_create_raw_keypoints.py` | 클래스 폴더의 영상에서 키포인트 추출 (학습, 테스트) |
| `p2_create_dataset.py` | 30프레임 윈도우 데이터셋 생성, 영상 ID 단위 분할 (수업 기본 흐름) |
| `p3_train_mlp.py` | 수업 기본 MLP 학습 (E0) |
| `p3_kfold_eval.py` | 영상 단위 5-fold × 시드 3개 교차검증 (E1~E17) |
| `p3_train_final.py` | 최종 모델 학습. 옵션 없이 실행하면 E14, `--e12`는 이전 모델 |
| `p4_predict.py` | 수업 기본 예측 코드 (키포인트 파일 하나 → 라벨) |
| `p5_test_and_demo.py` | 테스트 평가, 혼동 행렬, 실패 장면, 라벨 오버레이 데모 영상 |
| `compare_runs.py` | 두 실험을 같은 윈도우끼리 비교 |
| `keypoint_filters.py` | 키포인트 정리 필터 (좌우 뒤바뀜, 이상치, 스무딩) |
| `make_report_figures.py` | 보고서 그래프 생성 |
| `make_report_pptx.py` | 보고서 PPT 생성 (수업 템플릿 필요) |
| `p1_1_extract_clips.py` | 학습 클립 폴더만 키포인트 추출 (p1의 일부 기능) |
| `p1_2_post_processing.py` | 키포인트 후처리와 모션 CSV 내보내기 (선택, 학습에는 쓰지 않음) |

## 참고

- 같은 YouTube 영상에서 자른 클립이 여러 클래스에 들어 있습니다(예: 준비서기 + 앞차기). 그래서 학습과 검증은 항상 **원본 영상 단위**로 나눕니다.
- Windows에서는 `scipy.signal`과 `torch`를 한 프로세스에서 함께 불러오면 OpenMP 충돌이 날 수 있습니다. 그래서 학습 쪽 코드는 numpy로 만든 필터(`keypoint_filters.py`)를 씁니다.
