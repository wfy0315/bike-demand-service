"""보고서 삽입용 그림 생성 (matplotlib)"""
import json
import os

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib import font_manager

for f in ["C:/Windows/Fonts/malgun.ttf", "C:/Windows/Fonts/malgunbd.ttf"]:
    if os.path.exists(f):
        font_manager.fontManager.addfont(f)
plt.rcParams["font.family"] = "Malgun Gothic"
plt.rcParams["axes.unicode_minus"] = False

FIG_DIR = "figures"
os.makedirs(FIG_DIR, exist_ok=True)

df = pd.read_csv(os.path.join("data", "hour.csv"))

# 그림 1: 시간대별 평균 대여 건수 (평일 vs 주말)
pivot = df.groupby(["hr", "workingday"])["cnt"].mean().unstack()
plt.figure(figsize=(7, 3.6))
plt.plot(pivot.index, pivot[1], marker="o", ms=3, label="평일(근무일)")
plt.plot(pivot.index, pivot[0], marker="s", ms=3, label="주말·공휴일")
plt.xlabel("시간(시)")
plt.ylabel("평균 대여 건수")
plt.title("시간대별 평균 대여 건수")
plt.xticks(range(0, 24, 2))
plt.grid(alpha=0.3)
plt.legend()
plt.tight_layout()
plt.savefig(os.path.join(FIG_DIR, "fig1_hourly.png"), dpi=200)
plt.close()

# 그림 2: 평가셋 실제값 vs 예측값
meta = json.load(open(os.path.join("models", "model_meta.json"), encoding="utf-8"))
model = joblib.load(os.path.join("models", meta["model_file"]))
X = df.copy()
X["hr_sin"] = np.sin(2 * np.pi * X["hr"] / 24)
X["hr_cos"] = np.cos(2 * np.pi * X["hr"] / 24)
X["mnth_sin"] = np.sin(2 * np.pi * X["mnth"] / 12)
X["mnth_cos"] = np.cos(2 * np.pi * X["mnth"] / 12)
X["wd_sin"] = np.sin(2 * np.pi * X["weekday"] / 7)
X["wd_cos"] = np.cos(2 * np.pi * X["weekday"] / 7)
X = pd.get_dummies(X, columns=["season", "weathersit"], prefix=["season", "weather"], dtype=int)
X = X[meta["feature_columns"]]
y = df["cnt"]
k = meta["train_rows"]
Xte, yte = X.iloc[k:], y.iloc[k:]
pred = model.predict(Xte)

plt.figure(figsize=(4.2, 4.0))
plt.scatter(yte, pred, s=6, alpha=0.35, color="#2f6fb3")
lim = max(yte.max(), pred.max()) * 1.05
plt.plot([0, lim], [0, lim], "--", color="crimson", lw=1, label="완벽한 예측(y=x)")
plt.xlabel("실제 대여 건수")
plt.ylabel("예측 대여 건수")
plt.title(f"평가 데이터 예측 결과 (R²={meta['metrics']['r2']:.3f})")
plt.legend(fontsize=8)
plt.tight_layout()
plt.savefig(os.path.join(FIG_DIR, "fig2_pred.png"), dpi=200)
plt.close()

# 그림 3: 변수 중요도
imp = meta["feature_importance"][:8][::-1]
plt.figure(figsize=(5.4, 3.2))
plt.barh([i["feature"] for i in imp], [i["importance"] for i in imp], color="#4f9d69")
plt.xlabel("R² 감소량(permutation importance)")
plt.title("주요 변수 중요도 상위 8개")
plt.grid(axis="x", alpha=0.3)
plt.tight_layout()
plt.savefig(os.path.join(FIG_DIR, "fig3_importance.png"), dpi=200)
plt.close()

print("saved:", os.listdir(FIG_DIR))