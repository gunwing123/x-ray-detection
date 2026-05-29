# Chest X-ray Classification

NIH ChestX-ray14 data를 사용해 흉부 X-ray 이미지의 다중 질환 라벨을 분류하는 PyTorch 실험 저장소입니다.

## Repository Contents

- `main.ipynb`: DenseNet 기반 multi-label classification 학습 및 Grad-CAM 확인
- `EDA.ipynb`: `Data_Entry_2017.csv` 기반 라벨 분포와 메타데이터 탐색
- `unzip.ipynb`: 원본 이미지 압축 해제 유틸리티
- `requirements.txt`: 노트북 실행에 필요한 주요 Python 패키지

## Data

이 저장소는 대용량 원본 데이터와 학습된 체크포인트를 git에 포함하지 않습니다.

필요한 파일을 `X-ray/` 아래에 배치한 뒤 노트북을 실행하세요.

- `Data_Entry_2017.csv`
- `BBox_List_2017.csv`
- `train_val_list.txt`
- `test_list.txt`
- NIH ChestX-ray14 이미지 폴더
- 선택 사항: `*.pth`, `*.pt` 체크포인트

## Results

현재 노트북 기준 최고 성능은 다음과 같습니다.

| Metric | Score |
| --- | ---: |
| Mean AUC | 0.8150 |
| Micro AUC | 0.8271 |
| Best class AUC | 0.9103 (Edema) |

질환별 AUC:

| Class | AUC |
| --- | ---: |
| Atelectasis | 0.7985 |
| Cardiomegaly | 0.8924 |
| Consolidation | 0.8034 |
| Edema | 0.9103 |
| Effusion | 0.8932 |
| Emphysema | 0.8774 |
| Fibrosis | 0.7542 |
| Hernia | 0.8638 |
| Infiltration | 0.6973 |
| Mass | 0.8337 |
| Nodule | 0.7419 |
| Pleural_Thickening | 0.7866 |
| Pneumonia | 0.7201 |
| Pneumothorax | 0.8371 |

## Workflow

1. 의존성 설치

```bash
pip install -r requirements.txt
```

2. 데이터 압축 해제 또는 경로 확인

```bash
jupyter lab unzip.ipynb
```

3. EDA 실행

```bash
jupyter lab EDA.ipynb
```

4. 학습 및 Grad-CAM 확인

```bash
jupyter lab main.ipynb
```

## Notes

- `main.ipynb`는 CUDA 환경을 기준으로 작성되어 있습니다.
- 원본 이미지, CSV, PDF, 체크포인트는 상위 `.gitignore`에서 제외됩니다.
