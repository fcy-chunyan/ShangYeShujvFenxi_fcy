from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats
from statsmodels.formula.api import ols
from statsmodels.stats.outliers_influence import variance_inflation_factor

BASE_DIR = Path(__file__).resolve().parent
OUTPUT_DIR = BASE_DIR / "复现结果"
OUTPUT_DIR.mkdir(exist_ok=True)
plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

raw = pd.read_excel(BASE_DIR / "LR_practice.xlsx")
data = raw.drop(columns=["id", "Acc", "edad2"], errors="ignore").drop_duplicates().copy()
data["avg_exp"] = pd.to_numeric(data["avg_exp"], errors="coerce")
avg_exp_fill = data["avg_exp"].mean()
data["avg_exp"] = data["avg_exp"].fillna(avg_exp_fill)
data["gender"] = data["gender"].replace({"Male": 1, "Female": 0})
data["gender"] = pd.to_numeric(data["gender"], errors="coerce")
edu_missing_count = int(data["edu_class"].isna().sum())
data["edu_class"] = data["edu_class"].fillna(data["edu_class"].mode().iloc[0]).astype(str)

age_zscore = stats.zscore(data["Age"], nan_policy="omit")
age_outlier = np.abs(age_zscore) > 3
data["Age"] = data["Age"].astype(float)
age_replacement = data.loc[~age_outlier, "Age"].mean()
data.loc[age_outlier, "Age"] = age_replacement
pd.DataFrame([{
    "初始行数": len(raw),
    "去重后行数": len(data),
    "avg_exp缺失填补值": float(avg_exp_fill),
    "edu_class缺失数": edu_missing_count,
    "Age异常值数量": int(age_outlier.sum()),
    "Age异常值填补值": float(age_replacement),
}]).to_csv(OUTPUT_DIR / "线性回归_数据清洗记录.csv", index=False, encoding="utf-8-sig")

dummies = pd.get_dummies(data["edu_class"], prefix="edu", drop_first=True, dtype=int)
data = pd.concat([data, dummies], axis=1)
dummy_terms = list(dummies.columns)
common_terms = ["gender", "Age", "Income", "Ownrent", "Selfempl", "dist_home_val"] + dummy_terms

formulas = {
    "模型1_含收入距离": "avg_exp ~ " + " + ".join(common_terms + ["dist_avg_income"]),
    "模型2_去收入距离": "avg_exp ~ " + " + ".join(common_terms),
}
models = {}
for name, formula in formulas.items():
    models[name] = ols(formula, data=data).fit()
    (OUTPUT_DIR / f"{name}_模型摘要.txt").write_text(models[name].summary().as_text(), encoding="utf-8")

data["ln_avg_exp"] = np.log(data["avg_exp"].clip(lower=1e-8))
models["模型3_对数消费"] = ols("ln_avg_exp ~ " + " + ".join(common_terms), data=data).fit()
data["Age_sq"] = data["Age"] ** 2
models["模型4_加入年龄平方项"] = ols("ln_avg_exp ~ " + " + ".join(common_terms + ["Age_sq"]), data=data).fit()
data["Age_gender"] = data["Age"] * data["gender"]
models["模型5_加入年龄性别交互"] = ols("ln_avg_exp ~ " + " + ".join(common_terms + ["Age_sq", "Age_gender"]), data=data).fit()
for name in ["模型3_对数消费", "模型4_加入年龄平方项", "模型5_加入年龄性别交互"]:
    (OUTPUT_DIR / f"{name}_模型摘要.txt").write_text(models[name].summary().as_text(), encoding="utf-8")

model_comparison = pd.DataFrame([
    {"模型": name, "样本数": int(model.nobs), "R平方": model.rsquared, "调整R平方": model.rsquared_adj,
     "AIC": model.aic, "BIC": model.bic, "F统计量": model.fvalue, "模型p值": model.f_pvalue}
    for name, model in models.items()
])
model_comparison.to_csv(OUTPUT_DIR / "线性回归_模型比较.csv", index=False, encoding="utf-8-sig")

vif_features = ["gender", "Age", "Income", "Ownrent", "Selfempl", "dist_home_val", "dist_avg_income"] + dummy_terms
vif_frame = data[vif_features].astype(float).dropna()
vif_values = []
for position, feature in enumerate(vif_frame.columns):
    vif_values.append({"变量": feature, "VIF": variance_inflation_factor(vif_frame.to_numpy(), position)})
pd.DataFrame(vif_values).to_csv(OUTPUT_DIR / "线性回归_VIF共线性诊断.csv", index=False, encoding="utf-8-sig")

final_model = models["模型5_加入年龄性别交互"]
coef = final_model.params.rename("系数").to_frame()
coef["标准误"] = final_model.bse
coef["t值"] = final_model.tvalues
coef["p值"] = final_model.pvalues
coef["95%置信区间下限"] = final_model.conf_int()[0]
coef["95%置信区间上限"] = final_model.conf_int()[1]
coef.to_csv(OUTPUT_DIR / "线性回归_最终模型系数.csv", encoding="utf-8-sig")

residuals = models["模型2_去收入距离"].resid
fitted = models["模型2_去收入距离"].fittedvalues
fig, ax = plt.subplots(figsize=(7, 5))
ax.scatter(fitted, residuals, alpha=0.7, color="#176B87")
ax.axhline(0, color="#D97941", linestyle="--")
ax.set_xlabel("拟合值")
ax.set_ylabel("残差")
ax.set_title("模型2 残差与拟合值")
ax.grid(alpha=0.2)
fig.tight_layout()
fig.savefig(OUTPUT_DIR / "线性回归_残差诊断图.png", dpi=180)
plt.close(fig)

fig, ax = plt.subplots(figsize=(7, 5))
stats.probplot(models["模型3_对数消费"].resid, dist="norm", plot=ax)
ax.set_title("对数消费模型残差正态 Q-Q 图")
fig.tight_layout()
fig.savefig(OUTPUT_DIR / "线性回归_残差正态Q-Q图.png", dpi=180)
plt.close(fig)

fig, ax = plt.subplots(figsize=(7, 5))
ax.scatter(data["Income"], data["avg_exp"], alpha=0.7, color="#36A2A8")
ax.set_xlabel("收入 Income")
ax.set_ylabel("平均消费 avg_exp")
ax.set_title("收入与平均消费")
ax.grid(alpha=0.2)
fig.tight_layout()
fig.savefig(OUTPUT_DIR / "线性回归_收入消费散点图.png", dpi=180)
plt.close(fig)

print(f"线性回归完成：有效样本 {len(data)} 条；模型2 R_squared={models['模型2_去收入距离'].rsquared:.4f}；结果位于 {OUTPUT_DIR}")