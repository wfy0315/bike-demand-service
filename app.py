"""
공유자전거(따릉이) 수요 예측 서비스 - 응용 SW (app)

[역할]
- train_model.py 가 joblib 로 저장한 모델을 불러와(재학습 없이) 예측에만 사용한다.
- 하나의 주제(공유자전거 운영 지원) 아래 3가지 기능을 제공한다.
    기능 A. 시간대별 대여 수요 예측
    기능 B. 일일 예상 수익 계산
    기능 C. 수요 등급 판정 및 재배치 권고

[실행]  python app.py
"""

import json
import os
import sys

import joblib
import numpy as np
import pandas as pd

MODEL_PATH = os.path.join("models", "bike_demand_model.joblib")
META_PATH = os.path.join("models", "model_meta.json")

LINE = "=" * 62
SUB = "-" * 62

SEASON_NAME = {1: "봄", 2: "여름", 3: "가을", 4: "겨울"}
WEATHER_NAME = {1: "맑음/구름 조금", 2: "안개/흐림", 3: "비 또는 눈", 4: "폭우/폭설"}
WEEKDAY_NAME = {0: "일", 1: "월", 2: "화", 3: "수", 4: "목", 5: "금", 6: "토"}


# ---------------------------------------------------------------
# 모델 및 메타데이터 로드
# ---------------------------------------------------------------
def load_assets():
    if not os.path.exists(MODEL_PATH):
        print("모델 파일이 없습니다. 먼저 'python train_model.py' 를 실행하세요.")
        sys.exit(1)
    model = joblib.load(MODEL_PATH)          # 학습된 모델 불러오기
    with open(META_PATH, "r", encoding="utf-8") as f:
        meta = json.load(f)
    return model, meta


# ---------------------------------------------------------------
# 입력 처리 유틸
# ---------------------------------------------------------------
def ask_int(prompt, low, high, default=None, mapping=None):
    """범위를 벗어나거나 숫자가 아니면 다시 묻는다."""
    while True:
        hint = f" [{default}]" if default is not None else ""
        raw = input(f"{prompt}{hint}: ").strip()
        if raw == "" and default is not None:
            return default
        try:
            value = int(raw)
        except ValueError:
            print("  숫자로 입력해 주세요.")
            continue
        if not low <= value <= high:
            print(f"  {low} ~ {high} 사이의 값을 입력해 주세요.")
            continue
        if mapping:
            print(f"  → {mapping[value]}")
        return value


def ask_float(prompt, low, high, default=None):
    while True:
        hint = f" [{default}]" if default is not None else ""
        raw = input(f"{prompt}{hint}: ").strip()
        if raw == "" and default is not None:
            return float(default)
        try:
            value = float(raw)
        except ValueError:
            print("  숫자로 입력해 주세요.")
            continue
        if not low <= value <= high:
            print(f"  {low} ~ {high} 사이의 값을 입력해 주세요.")
            continue
        return value


def ask_yn(prompt, default="n"):
    while True:
        raw = input(f"{prompt} (y/n) [{default}]: ").strip().lower()
        if raw == "":
            raw = default
        if raw in ("y", "yes", "ㅛ"):
            return 1
        if raw in ("n", "no", "ㅜ"):
            return 0
        print("  y 또는 n 으로 입력해 주세요.")


# ---------------------------------------------------------------
# 입력값 → 모델 특성 벡터
# ---------------------------------------------------------------
def build_row(meta, month, weekday, hour, season, weather, temp_c, hum_pct, wind_kmh,
              holiday, workingday, year):
    """
    학습 때와 동일한 21개 특성 순서로 한 행을 만든다.
    - temp, atemp, hum, windspeed 는 데이터셋 정의대로 정규화해서 넣는다.
    - season, weathersit 은 원-핫 인코딩된 더미 열로 넣는다.
    """
    row = {col: 0.0 for col in meta["feature_columns"]}

    row["yr"] = 1.0 if year == 2012 else 0.0
    row["holiday"] = float(holiday)
    row["workingday"] = float(workingday)

    row["temp"] = temp_c / 41.0          # 데이터셋: 섭씨 / 41
    row["atemp"] = temp_c / 50.0         # 체감온도는 기온과 같다고 가정
    row["hum"] = hum_pct / 100.0         # 습도 / 100
    row["windspeed"] = wind_kmh / 67.0   # 풍속 / 67

    row["hr_sin"] = np.sin(2 * np.pi * hour / 24)
    row["hr_cos"] = np.cos(2 * np.pi * hour / 24)
    row["mnth_sin"] = np.sin(2 * np.pi * month / 12)
    row["mnth_cos"] = np.cos(2 * np.pi * month / 12)
    row["wd_sin"] = np.sin(2 * np.pi * weekday / 7)
    row["wd_cos"] = np.cos(2 * np.pi * weekday / 7)

    season_col = f"season_{season}"
    weather_col = f"weather_{weather}"
    if season_col in row:
        row[season_col] = 1.0
    if weather_col in row:
        row[weather_col] = 1.0

    return pd.DataFrame([row], columns=meta["feature_columns"])


def predict_count(model, meta, **kwargs):
    """모델로 시간당 대여 건수를 예측한다(최소 1건)."""
    X = build_row(meta, **kwargs)
    value = float(model.predict(X)[0])
    return max(1.0, value)


def read_common_conditions(meta):
    """세 기능이 공통으로 쓰는 날짜/날씨 조건을 입력받는다."""
    print(SUB)
    print("예측 조건을 입력하세요. (Enter 만 누르면 [ ] 값이 적용됩니다)")
    month = ask_int("월 (1~12)", 1, 12, default=6)
    weekday = ask_int("요일 (0=일 ~ 6=토)", 0, 6, default=2,
                      mapping=WEEKDAY_NAME)
    season = ask_int("계절 (1=봄 2=여름 3=가을 4=겨울)", 1, 4,
                     default=2 if month in (6, 7, 8) else 3,
                     mapping=SEASON_NAME)
    weather = ask_int("날씨 (1=맑음 2=흐림 3=비/눈 4=폭우)", 1, 4, default=1,
                      mapping=WEATHER_NAME)
    temp_c = ask_float("기온 (℃, -8~39)", -8, 39, default=22)
    hum_pct = ask_float("습도 (%, 0~100)", 0, 100, default=50)
    wind_kmh = ask_float("풍속 (km/h, 0~67)", 0, 67, default=10)
    holiday = ask_yn("공휴일 입니까?", default="n")
    default_work = 0 if (weekday in (0, 6) or holiday == 1) else 1
    workingday = ask_yn("평일(근무일) 입니까?", default="y" if default_work else "n")
    year = ask_int("예측 기준 연도 (2011 또는 2012)", 2011, 2012, default=2012)

    return dict(month=month, weekday=weekday, season=season, weather=weather,
                temp_c=temp_c, hum_pct=hum_pct, wind_kmh=wind_kmh,
                holiday=holiday, workingday=workingday, year=year)


# ---------------------------------------------------------------
# 기능 A. 시간대별 대여 수요 예측
# ---------------------------------------------------------------
def feature_a(model, meta):
    print(f"\n[기능 A] 시간대별 대여 수요 예측")
    print("특정 날짜·시간의 날씨 조건을 넣으면 그 시간대의 대여 건수를 예측합니다.")
    cond = read_common_conditions(meta)
    hour = ask_int("시각 (0~23)", 0, 23, default=18)

    pred = predict_count(model, meta, hour=hour, **cond)

    print(SUB)
    print(f"예측 결과: {cond['month']}월 {WEEKDAY_NAME[cond['weekday']]}요일 "
          f"{hour:02d}시, {SEASON_NAME[cond['season']]}·{WEATHER_NAME[cond['weather']]}")
    print(f"  ▸ 예상 대여 건수: 약 {pred:.0f} 건 / 시간")
    print(f"  ▸ 시간당 평균(189건) 대비 {(pred / 189.5 - 1) * 100:+.0f}%")
    if pred >= 300:
        print("  ▸ 판단: 수요가 많은 시간대입니다. 자전거 확보가 필요합니다.")
    elif pred >= 150:
        print("  ▸ 판단: 평균 수준의 수요가 예상됩니다.")
    else:
        print("  ▸ 판단: 수요가 적은 시간대입니다.")


# ---------------------------------------------------------------
# 기능 B. 일일 예상 수익 계산
# ---------------------------------------------------------------
def feature_b(model, meta):
    print(f"\n[기능 B] 일일 예상 수익 계산")
    print("하루 24시간의 수요를 모두 예측해 예상 대여 건수와 매출을 계산합니다.")
    cond = read_common_conditions(meta)
    fare = ask_float("1회 대여당 평균 요금 (원)", 0, 100000,
                     default=meta.get("default_fare", 1000))

    hourly = []
    for h in range(24):
        cond_hour = dict(cond)
        pred = predict_count(model, meta, hour=h, **cond_hour)
        hourly.append((h, pred))

    total = sum(p for _, p in hourly)
    revenue = total * fare
    top3 = sorted(hourly, key=lambda x: x[1], reverse=True)[:3]

    print(SUB)
    print(f"예상 일일 대여 건수: 약 {total:.0f} 건")
    print(f"1회 {fare:,.0f}원 기준 예상 매출: 약 {revenue:,.0f} 원")
    print(f"건당 요금을 100원 올리면: 약 {(total * (fare + 100)):,.0f} 원 "
          f"({total * 100:+,.0f}원)")
    print("수요가 몰리는 시간대 TOP 3:")
    for h, p in top3:
        print(f"  ▸ {h:02d}시 : 약 {p:.0f} 건 (약 {p * fare:,.0f}원)")
    print(SUB)
    print("시간대별 예측 분포 (건)")
    for start in range(0, 24, 6):
        block = hourly[start:start + 6]
        bar = " ".join(f"{h:02d}시:{p:4.0f}" for h, p in block)
        print("  " + bar)


# ---------------------------------------------------------------
# 기능 C. 수요 등급 판정 및 재배치 권고
# ---------------------------------------------------------------
def feature_c(model, meta):
    print(f"\n[기능 C] 수요 등급 판정 및 재배치 권고")
    print("예측 수요를 학습 데이터 분포와 비교해 등급을 매기고 운영 조치를 제안합니다.")
    cond = read_common_conditions(meta)
    hour = ask_int("시각 (0~23)", 0, 23, default=8)

    pred = predict_count(model, meta, hour=hour, **cond)
    q = meta["cnt_quantiles"]           # q50, q75, q90, q97

    if pred >= q["q97"]:
        grade, action = "S", "매우 혼잡 예상. 자전거 추가 배치 + 거치대 확보 필요"
    elif pred >= q["q90"]:
        grade, action = "A", "혼잡 예상. 피크 30분 전 사전 재배치 권장"
    elif pred >= q["q75"]:
        grade, action = "B", "보통 이상. 현재 배치 유지, 모니터링 권장"
    elif pred >= q["q50"]:
        grade, action = "C", "보통 수준. 특별 조치 불필요"
    else:
        grade, action = "D", "수요 적음. 일부 자전거를 인근 거치대로 이동 가능"

    print(SUB)
    print(f"예측 수요: 약 {pred:.0f} 건 / 시간")
    print(f"수요 등급: {grade}")
    print(f"권고 조치: {action}")
    print("기준값(학습 데이터 분포):")
    print(f"  ▸ 중앙값(q50) {q['q50']:.0f}건 | 75% {q['q75']:.0f}건 | "
          f"90% {q['q90']:.0f}건 | 97% {q['q97']:.0f}건")
    ratio = pred / q["q50"]
    print(f"  ▸ 중앙값 대비 {ratio:.2f}배")


# ---------------------------------------------------------------
# 메인 메뉴
# ---------------------------------------------------------------
def show_intro(meta):
    print(LINE)
    print("  공유자전거 수요 예측 서비스 (Bike Demand Service)")
    print(LINE)
    m = meta["metrics"]
    print(f"  모델: HistGradientBoostingRegressor  |  "
          f"R² {m['r2']:.4f}  MAE {m['mae']:.1f}건")
    print(f"  학습 데이터: {meta['train_rows']:,}시간  |  "
          f"평가 데이터: {meta['test_rows']:,}시간")
    print(LINE)


def main():
    model, meta = load_assets()
    show_intro(meta)

    while True:
        print("\n메뉴를 선택하세요.")
        print("  1. 시간대별 대여 수요 예측")
        print("  2. 일일 예상 수익 계산")
        print("  3. 수요 등급 판정 및 재배치 권고")
        print("  0. 종료")
        choice = input("선택: ").strip()

        if choice == "1":
            feature_a(model, meta)
        elif choice == "2":
            feature_b(model, meta)
        elif choice == "3":
            feature_c(model, meta)
        elif choice == "0":
            print("\n서비스를 종료합니다.")
            break
        else:
            print("  0~3 사이의 숫자를 입력해 주세요.")


if __name__ == "__main__":
    try:
        main()
    except (KeyboardInterrupt, EOFError):
        print("\n\n서비스를 종료합니다.")