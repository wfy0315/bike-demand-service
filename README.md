# 공유자전거 대여 수요 예측 서비스 (Bike Demand Service)

공개 데이터셋(UCI Bike Sharing, 시간 단위 17,379건)으로 **시간당 대여 건수를 예측하는 회귀 모델**을 만들고,
그 모델을 활용해 공유자전거 운영을 돕는 **CLI 애플리케이션**을 구현한 프로젝트입니다.

## 주제와 3가지 기능

큰 주제: **공유자전거(따릉이) 운영 지원**

| 기능 | 설명 |
|---|---|
| 기능 A. 시간대별 대여 수요 예측 | 날짜·시간·날씨 조건을 입력하면 해당 시간대의 예상 대여 건수를 예측 |
| 기능 B. 일일 예상 수익 계산 | 하루 24시간 수요를 모두 예측해 예상 대여 건수와 매출을 계산 |
| 기능 C. 수요 등급 판정 | 예측 수요를 학습 데이터 분포와 비교해 S~D 등급을 매기고 재배치 조치를 권고 |

## 파일 구성

```
bike-demand-service/
├── data/
│   ├── hour.csv                 # 원시 데이터 (UCI Bike Sharing, 시간 단위)
│   ├── day.csv                  # 일 단위 데이터 (참고용, 모델에는 미사용)
│   └── Readme.txt               # 데이터셋 원본 설명
├── models/
│   ├── bike_demand_model.joblib # 학습된 모델 (joblib 저장)
│   └── model_meta.json          # 성능 지표, 특성 목록, 등급 기준값
├── train_model.py               # 모델 생성 코드 (전처리 → 알고리즘 비교 → 튜닝 → 저장)
├── app.py                       # 모델을 불러와 사용하는 응용 SW (CLI)
├── requirements.txt
└── README.md
```

## 실행 방법

```bash
pip install -r requirements.txt

# 1) 모델 학습 및 저장 (models/ 폴더에 joblib 파일 생성)
python train_model.py

# 2) 서비스 실행
python app.py
```

`app.py` 는 모델을 다시 학습하지 않고 `joblib.load()` 로 저장된 모델을 불러오기만 합니다.

## 모델 및 성능

- 목표 변수: `cnt` (시간당 총 대여 건수)
- 전처리: `casual`/`registered` 제거(타깃 누수 방지), 시·월·요일 주기성을 sin/cos 로 변환,
  계절·날씨 원-핫 인코딩 → 최종 21개 특성
- 검증 방식: 시계열 순서를 지켜 앞 80%(13,903시간) 학습 / 뒤 20%(3,476시간) 평가
- 알고리즘 비교(평가셋 R²): LinearRegression 0.444 / Ridge 0.444 / RandomForest 0.862 /
  GradientBoosting 0.751 / **HistGradientBoosting 0.900**
- 하이퍼파라미터 튜닝: GridSearchCV + TimeSeriesSplit(3 fold), 24개 조합 탐색
- 최종 성능: **R² = 0.9069**, MAE = 44.81건, RMSE = 67.29건 (목표 R² 0.80 이상 달성)

## 데이터 출처

Fanaee-T, H. and Gama, J., "Event labeling combining ensemble detectors and background knowledge",
Progress in Artificial Intelligence (2013), Springer.
UCI Machine Learning Repository, Bike Sharing Dataset (ID 275), https://archive.ics.uci.edu/dataset/275/bike+sharing+dataset