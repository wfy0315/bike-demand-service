"""
공유자전거(따릉이) 대여 수요 예측 모델 - 학습 스크립트 (train)

[역할]
- 원시 데이터(data/hour.csv)를 읽어 전처리하고, 여러 회귀 알고리즘을 비교한다.
- 가장 성능이 좋은 모델을 GridSearchCV로 튜닝한 뒤 joblib 파일로 저장한다.
- app.py 는 이 파일을 joblib.load() 로 불러와 예측에만 사용한다.

[실행]  python train_model.py
"""

import json
import os
import warnings

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import (
    GradientBoostingRegressor,
    HistGradientBoostingRegressor,
    RandomForestRegressor,
)
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GridSearchCV, TimeSeriesSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")

DATA_PATH = os.path.join("data", "hour.csv")
MODEL_DIR = "models"
MODEL_PATH = os.path.join(MODEL_DIR, "bike_demand_model.joblib")
META_PATH = os.path.join(MODEL_DIR, "model_meta.json")
RANDOM_STATE = 42

# 서비스에서 사용하는 기본 대여 요금(원). 앱에서 사용자가 변경할 수 있다.
DEFAULT_FARE = 1000


# ---------------------------------------------------------------
# 1. 데이터 수집
# ---------------------------------------------------------------
def load_raw(path=DATA_PATH):
    """UCI 공유자전거 데이터셋(시간 단위)을 읽는다."""
    df = pd.read_csv(path)
    print(f"[1] 원시 데이터 로드: {df.shape[0]}행 x {df.shape[1]}열")
    return df


# ---------------------------------------------------------------
# 2. 탐색적 분석(EDA) - 보고서에 쓰는 수치 확인
# ---------------------------------------------------------------
def explore(df):
    print("\n[2] 탐색적 분석")
    print(f"    - 결측치 총합: {int(df.isna().sum().sum())}")
    print(f"    - 기간: {df['dteday'].min()} ~ {df['dteday'].max()}")
    print(f"    - 대여건수(cnt) 평균 {df['cnt'].mean():.1f} / 중앙값 {df['cnt'].median():.0f} "
          f"/ 최대 {df['cnt'].max()}")
    print(f"    - casual + registered == cnt 인 행의 비율: "
          f"{(df['casual'] + df['registered'] == df['cnt']).mean():.3f}  (→ 두 열은 타깃 누수이므로 제외)")

    num = ["temp", "atemp", "hum", "windspeed", "hr", "cnt"]
    print("    - 주요 변수 상관계수(cnt 기준):")
    for c in num[:-1]:
        print(f"        {c:10s} {df[c].corr(df['cnt']):+.3f}")

    # 이상치 확인(IQR 기준) - 제거하지 않고 기록만 남긴다
    q1, q3 = df["cnt"].quantile([0.25, 0.75])
    iqr = q3 - q1
    upper = q3 + 1.5 * iqr
    print(f"    - cnt 상한 이상치 경계(IQR): {upper:.0f}, 초과 행 수: {(df['cnt'] > upper).sum()}")


# ---------------------------------------------------------------
# 3. 전처리 및 파생 변수 생성
# ---------------------------------------------------------------
def build_features(df):
    """
    - casual/registered 는 cnt 의 구성요소이므로 제외(타깃 누수 방지)
    - instant, dteday 는 식별자/날짜 문자열이므로 제외
    - hr, mnth, weekday 는 주기성을 살리기 위해 sin/cos 로 변환
    - season, weathersit 은 명목형이므로 원-핫 인코딩
    """
    d = df.copy()

    d["hr_sin"] = np.sin(2 * np.pi * d["hr"] / 24)
    d["hr_cos"] = np.cos(2 * np.pi * d["hr"] / 24)
    d["mnth_sin"] = np.sin(2 * np.pi * d["mnth"] / 12)
    d["mnth_cos"] = np.cos(2 * np.pi * d["mnth"] / 12)
    d["wd_sin"] = np.sin(2 * np.pi * d["weekday"] / 7)
    d["wd_cos"] = np.cos(2 * np.pi * d["weekday"] / 7)

    d = pd.get_dummies(d, columns=["season", "weathersit"],
                       prefix=["season", "weather"], dtype=int)

    drop_cols = ["instant", "dteday", "casual", "registered", "cnt",
                 "hr", "mnth", "weekday"]
    X = d.drop(columns=drop_cols)
    y = d["cnt"]
    return X, y


def split_time_series(X, y, train_ratio=0.8):
    """시계열 특성을 고려해 앞쪽 80%로 학습, 뒤쪽 20%로 평가한다."""
    k = int(len(X) * train_ratio)
    return X.iloc[:k], X.iloc[k:], y.iloc[:k], y.iloc[k:]


# ---------------------------------------------------------------
# 4. 모델링
# ---------------------------------------------------------------
def evaluate(name, y_true, y_pred):
    r2 = r2_score(y_true, y_pred)
    mae = mean_absolute_error(y_true, y_pred)
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    print(f"    {name:24s} R2={r2:.4f}  MAE={mae:7.2f}  RMSE={rmse:7.2f}")
    return {"model": name, "r2": round(float(r2), 4),
            "mae": round(float(mae), 2), "rmse": round(float(rmse), 2)}


def compare_algorithms(Xtr, Xte, ytr, yte):
    """3개 이상의 알고리즘을 같은 조건에서 비교한다."""
    print("\n[4] 알고리즘 비교 (학습: 앞 80%, 평가: 뒤 20%)")
    models = {
        "LinearRegression": Pipeline([("scaler", StandardScaler()),
                                      ("model", LinearRegression())]),
        "Ridge(alpha=1.0)": Pipeline([("scaler", StandardScaler()),
                                     ("model", Ridge(alpha=1.0))]),
        "RandomForest": RandomForestRegressor(n_estimators=300, random_state=RANDOM_STATE,
                                              n_jobs=-1),
        "GradientBoosting": GradientBoostingRegressor(random_state=RANDOM_STATE),
        "HistGradientBoosting": HistGradientBoostingRegressor(random_state=RANDOM_STATE),
    }

    results = []
    for name, model in models.items():
        model.fit(Xtr, ytr)
        results.append(evaluate(name, yte, model.predict(Xte)))
    return results


def tune_best_model(Xtr, ytr):
    """HistGradientBoosting 에 대해 하이퍼파라미터 튜닝(시계열 교차검증)."""
    print("\n[5] 하이퍼파라미터 튜닝 (GridSearchCV + TimeSeriesSplit)")
    param_grid = {
        "learning_rate": [0.05, 0.1],
        "max_iter": [300],
        "max_leaf_nodes": [15, 31, 63],
        "min_samples_leaf": [20, 50],
        "l2_regularization": [0.0, 1.0],
    }
    base = HistGradientBoostingRegressor(random_state=RANDOM_STATE)
    cv = TimeSeriesSplit(n_splits=3)
    search = GridSearchCV(base, param_grid, cv=cv, scoring="r2", n_jobs=-1, verbose=0)
    search.fit(Xtr, ytr)
    print(f"    - 탐색 조합 수: {len(search.cv_results_['params'])} x 3 fold")
    print(f"    - 최적 파라미터: {search.best_params_}")
    print(f"    - 교차검증 최고 R2: {search.best_score_:.4f}")
    return search.best_estimator_, search.best_params_, float(search.best_score_)


# ---------------------------------------------------------------
# 5. 평가 및 저장
# ---------------------------------------------------------------
def main():
    df = load_raw()
    explore(df)

    X, y = build_features(df)
    Xtr, Xte, ytr, yte = split_time_series(X, y)
    print(f"\n[3] 전처리 완료: 특성 {X.shape[1]}개 "
          f"(학습 {len(Xtr)}행 / 평가 {len(Xte)}행)")

    comparison = compare_algorithms(Xtr, Xte, ytr, yte)

    best_model, best_params, best_cv = tune_best_model(Xtr, ytr)
    final_metric = evaluate("튜닝 후 최종 모델", yte, best_model.predict(Xte))

    print("\n[6] 변수 중요도 (permutation importance, 평가셋 기준 상위 8개)")
    perm = permutation_importance(best_model, Xte, yte, n_repeats=5,
                                  random_state=RANDOM_STATE, scoring="r2")
    order = np.argsort(perm.importances_mean)[::-1][:8]
    importance = []
    for i in order:
        importance.append({"feature": X.columns[i],
                           "importance": round(float(perm.importances_mean[i]), 4)})
        print(f"    {X.columns[i]:14s} {perm.importances_mean[i]:+.4f}")

    os.makedirs(MODEL_DIR, exist_ok=True)
    joblib.dump(best_model, MODEL_PATH)
    print(f"\n[7] 모델 저장 완료: {MODEL_PATH}")

    # 서비스의 '수요 등급 판정' 기능에서 사용할 분위수 기준값
    quantiles = {f"q{int(q*100)}": float(y.quantile(q)) for q in (0.5, 0.75, 0.9, 0.97)}

    meta = {
        "model_file": os.path.basename(MODEL_PATH),
        "target": "cnt (시간당 대여 건수)",
        "feature_columns": list(X.columns),
        "train_rows": int(len(Xtr)),
        "test_rows": int(len(Xte)),
        "best_params": best_params,
        "cv_best_r2": round(best_cv, 4),
        "metrics": final_metric,
        "comparison": comparison,
        "feature_importance": importance,
        "cnt_quantiles": quantiles,
        "default_fare": DEFAULT_FARE,
        "trained_at": pd.Timestamp.now().strftime("%Y-%m-%d %H:%M"),
    }
    with open(META_PATH, "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)

    print(f"[8] 메타데이터 저장 완료: {META_PATH}")
    print(f"\n최종 성능: R2={final_metric['r2']:.4f} "
          f"MAE={final_metric['mae']:.2f} RMSE={final_metric['rmse']:.2f}")
    if final_metric["r2"] >= 0.8:
        print("→ 목표 정확도(R2 0.80 이상) 달성")
    else:
        print("→ 목표 정확도 미달")


if __name__ == "__main__":
    main()