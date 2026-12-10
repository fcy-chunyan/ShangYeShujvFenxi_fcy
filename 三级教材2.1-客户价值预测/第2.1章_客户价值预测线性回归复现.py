"""
三级2.1 客户价值预测（线性回归）Python复现
功能：数据清洗、相关分析、普通与多元线性回归、变量筛选、残差诊断、共线性分析、岭回归、Lasso和弹性网络。
"""
from pathlib import Path
import os
import warnings

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import statsmodels.api as sm
from statsmodels.formula.api import ols
from statsmodels.stats.outliers_influence import OLSInfluence
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import RidgeCV, Ridge, LassoCV, Lasso, ElasticNetCV

warnings.filterwarnings("ignore")

BASE_DIR = Path(__file__).resolve().parent
OUTPUT_DIR = BASE_DIR / "复现结果"
OUTPUT_DIR.mkdir(exist_ok=True)

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False
pd.set_option("display.max_columns", 12)


def forward_select(data, response):
    """按最小AIC逐步加入变量的向前选择。"""
    remaining = set(data.columns)
    remaining.remove(response)
    selected = []
    current_score = float("inf")

    while remaining:
        candidates = []
        for candidate in sorted(remaining):
            formula = f"{response} ~ {' + '.join(selected + [candidate])}"
            model = ols(formula=formula, data=data).fit()
            candidates.append((model.aic, candidate))

        best_new_score, best_candidate = min(candidates, key=lambda item: (item[0], item[1]))
        if current_score > best_new_score:
            remaining.remove(best_candidate)
            selected.append(best_candidate)
            current_score = best_new_score
            print(f"AIC={current_score:.4f}，加入变量：{best_candidate}")
        else:
            print("向前选择结束！")
            break

    formula = f"{response} ~ {' + '.join(selected)}" if selected else f"{response} ~ 1"
    print("最终公式：", formula)
    return ols(formula, data=data).fit()


def vif(df, y_col):
    x_cols = [column for column in df.columns if column != y_col]
    formula = y_col + " ~ " + " + ".join(x_cols)
    rsquared = ols(formula, df).fit().rsquared
    return 1.0 / (1.0 - rsquared)


def plot_resid(resid, x, y_hat, title_prefix, filename):
    fig, axes = plt.subplots(2, 1, figsize=(8, 8))
    axes[0].scatter(x, resid, s=18, color="#176B87", alpha=0.75)
    axes[0].axhline(0, color="#888888", linewidth=1)
    axes[0].set_xlabel("自变量")
    axes[0].set_ylabel("残差")
    axes[0].set_title(f"{title_prefix}：残差-X散点图")
    axes[0].grid(alpha=0.2)

    axes[1].scatter(y_hat, resid, s=18, color="#D97941", alpha=0.75)
    axes[1].axhline(0, color="#888888", linewidth=1)
    axes[1].set_xlabel("预测值")
    axes[1].set_ylabel("残差")
    axes[1].set_title(f"{title_prefix}：残差-Y估计散点图")
    axes[1].grid(alpha=0.2)

    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / filename, dpi=180)
    plt.close(fig)


print("【1. 数据读取与清洗】")
raw_data = pd.read_csv(BASE_DIR / "creditcard_exp.csv", skipinitialspace=True)
out_of_sample_data = pd.read_csv(BASE_DIR / "creditcard_exp_out_of_sample.csv", skipinitialspace=True)

train = raw_data.loc[raw_data["avg_exp"].notna()].copy().iloc[:, 2:].drop(columns=["age2"])
oos_data = out_of_sample_data.copy().drop(columns=["age2"])
train.to_csv(OUTPUT_DIR / "训练集清洗后数据.csv", index=False)
print("训练集行数：", len(train), "；待预测行数：", len(oos_data))
print("训练集描述统计：\n", train.describe(include="all").round(4))

print("\n【2. 相关性分析】")
correlation = train[["Income", "avg_exp", "Age", "dist_home_val"]].corr(method="pearson")
print(correlation.round(4))
correlation.to_csv(OUTPUT_DIR / "主要变量Pearson相关系数.csv")

fig, ax = plt.subplots(figsize=(8, 6))
ax.scatter(train["Income"], train["avg_exp"], s=24, color="#176B87", alpha=0.75)
ax.set_xlabel("年收入（万元）")
ax.set_ylabel("月均信用卡支出（元）")
ax.set_title("收入与信用卡支出散点图")
ax.grid(alpha=0.2)
fig.tight_layout()
fig.savefig(OUTPUT_DIR / "收入与信用卡支出散点图.png", dpi=180)
plt.close(fig)

print("\n【3. 简单与多元线性回归】")
simple_model = ols("avg_exp ~ Income", data=train).fit()
print("简单回归参数：\n", simple_model.params.round(6))
print(simple_model.summary())

multiple_model = ols("avg_exp ~ Income + dist_home_val + dist_avg_income", data=train).fit()
print("多元回归参数：\n", multiple_model.params.round(6))
print(multiple_model.summary())

train_prediction = simple_model.predict(train)
train_resid = simple_model.resid
pd.DataFrame({"Pred_avg_exp": train_prediction, "resid": train_resid}).to_csv(
    OUTPUT_DIR / "简单回归训练集预测与残差.csv", index=False
)
print("简单回归待预测前5条：\n", simple_model.predict(oos_data).head())

print("\n【4. 向前变量选择】")
select_data = train[["avg_exp", "Income", "Age", "dist_home_val", "dist_avg_income"]]
forward_model = forward_select(select_data, "avg_exp")
print("向前选择模型R²：", round(forward_model.rsquared, 6))

print("\n【5. 对数变换与残差诊断】")
train["Income_ln"] = np.log(train["Income"])
oos_data["Income_ln"] = np.log(oos_data["Income"])

linear_model1 = ols("avg_exp ~ Income", data=train).fit()
linear_model2 = ols("avg_exp_ln ~ Income", data=train).fit()
linear_model3 = ols("avg_exp_ln ~ Income_ln", data=train).fit()

plot_resid(linear_model1.resid, train["Income"], linear_model1.predict(train),
           "y~x", "残差诊断_y对收入.png")
plot_resid(linear_model2.resid, train["Income"], linear_model2.predict(train),
           "ln(y)~x", "残差诊断_ln支出对收入.png")
plot_resid(linear_model3.resid, train["Income_ln"], linear_model3.predict(train),
           "ln(y)~ln(x)", "残差诊断_ln支出对ln收入.png")

fig, ax = plt.subplots(figsize=(6, 6))
sm.qqplot(linear_model3.resid, fit=True, line="45", ax=ax)
ax.set_title("ln(支出)~ln(收入)残差QQ图")
fig.tight_layout()
fig.savefig(OUTPUT_DIR / "残差QQ图.png", dpi=180)
plt.close(fig)

r_squares = pd.DataFrame({
    "模型": ["avg_exp ~ Income", "ln(avg_exp) ~ Income", "ln(avg_exp) ~ ln(Income)"],
    "R_squared": [linear_model1.rsquared, linear_model2.rsquared, linear_model3.rsquared],
})
print(r_squares)
r_squares.to_csv(OUTPUT_DIR / "对数变换模型R方比较.csv", index=False)

print("\n【6. 强影响点分析】")
train["resid"] = linear_model3.resid
student_resid = (train["resid"] - train["resid"].mean()) / train["resid"].std()
outliers = train.loc[np.abs(student_resid) > 2].copy()
print("学生化残差绝对值大于2的行数：", len(outliers))
outliers.to_csv(OUTPUT_DIR / "强影响点_学生化残差大于2.csv", index=False)

influence = OLSInfluence(linear_model3).summary_frame()
influence.to_csv(OUTPUT_DIR / "线性模型影响点诊断指标.csv", index=False)
train = train.loc[np.abs(student_resid) <= 2].copy()
linear_model4 = ols("avg_exp_ln ~ Income_ln", train).fit()
print("剔除强影响点后的R²：", round(linear_model4.rsquared, 6))
plot_resid(linear_model4.resid, train["Income_ln"], linear_model4.predict(train),
           "剔除强影响点后ln(y)~ln(x)", "残差诊断_剔除强影响点.png")

print("\n【7. 多重共线性与变量筛选】")
train["dist_home_val_ln"] = np.log(train["dist_home_val"])
train["dist_avg_income_ln"] = np.log(train["dist_avg_income"])
oos_data["dist_home_val_ln"] = np.log(oos_data["dist_home_val"])
oos_data["dist_avg_income_ln"] = np.log(oos_data["dist_avg_income"])

linear_model5 = ols("avg_exp_ln ~ Age + Income_ln + dist_home_val_ln + dist_avg_income_ln", train).fit()
print(linear_model5.summary())
exog = train[["Age", "Income_ln", "dist_home_val_ln", "dist_avg_income_ln"]]
vif_original = pd.Series({column: vif(exog, column) for column in exog.columns}, name="VIF")
print("原变量VIF：\n", vif_original.round(4))
vif_original.to_csv(OUTPUT_DIR / "原变量VIF.csv", header=True)

train["high_avg_ratio"] = train["high_avg"] / train["dist_avg_income"]
oos_data["high_avg_ratio"] = oos_data["high_avg"] / oos_data["dist_avg_income"]
exog_replaced = train[["Age", "high_avg_ratio", "dist_home_val_ln", "dist_avg_income_ln"]]
vif_replaced = pd.Series({column: vif(exog_replaced, column) for column in exog_replaced.columns}, name="VIF")
print("替代变量VIF：\n", vif_replaced.round(4))
vif_replaced.to_csv(OUTPUT_DIR / "替代变量VIF.csv", header=True)

var_select_data = train[["avg_exp_ln", "Age", "high_avg_ratio", "dist_home_val_ln", "dist_avg_income_ln"]]
linear_model6 = forward_select(var_select_data, "avg_exp_ln")
print("变量筛选后R²：", round(linear_model6.rsquared, 6))

print("\n【8. 离散变量与交互项模型】")
formula7 = "avg_exp_ln ~ dist_avg_income_ln + dist_home_val_ln + C(gender) + C(Ownrent) + C(Selfempl) + C(edu_class)"
linear_model7 = ols(formula7, train).fit()
print(linear_model7.summary())

formula8 = "avg_exp_ln ~ dist_avg_income_ln + dist_home_val_ln + C(Selfempl) + C(gender) * C(edu_class)"
linear_model8 = ols(formula8, train).fit()
print(linear_model8.summary())

# 教材原逻辑将教育等级0概化为1
if "edu_class" in oos_data:
    oos_data["edu_class"] = oos_data["edu_class"].replace({0: 1})
oos_data["Pred_avg_exp"] = np.exp(linear_model8.predict(oos_data))
oos_output = oos_data[["id", "gender", "Age", "Income", "Pred_avg_exp"]].copy()
oos_output.to_csv(OUTPUT_DIR / "线性回归待预测客户支出.csv", index=False)

print("\n【9. 岭回归、Lasso与弹性网络】")
continuous_xcols = ["Age", "Income", "dist_home_val", "dist_avg_income"]
scaler = StandardScaler()
scaler.fit(train[continuous_xcols])
X = scaler.transform(train[continuous_xcols])
oos_scale = scaler.transform(oos_data[continuous_xcols])
y = train["avg_exp_ln"]

alphas = np.logspace(-2, 3, 100, base=10)
ridge_cv = RidgeCV(alphas=alphas, cv=3)
ridge_cv.fit(X, y)
ridge_prediction_ln = ridge_cv.predict(oos_scale)
print("岭回归最优alpha：", ridge_cv.alpha_, "；系数：", ridge_cv.coef_.round(6))

lasso_alphas = np.logspace(-3, 0, 100, base=10)
lasso_cv = LassoCV(alphas=lasso_alphas, cv=10, max_iter=10000)
lasso_cv.fit(X, y)
lasso_prediction_ln = lasso_cv.predict(oos_scale)
print("Lasso最优alpha：", lasso_cv.alpha_, "；系数：", lasso_cv.coef_.round(6))

elastic_cv = ElasticNetCV(l1_ratio=[0.01, 0.1, 0.2, 0.4, 0.8, 0.95, 0.99, 1],
                          alphas=np.logspace(-3, 0, 100, base=10), n_jobs=-1, cv=4, max_iter=10000)
elastic_cv.fit(X, y)
elastic_prediction_ln = elastic_cv.predict(oos_scale)
print("弹性网络最优alpha：", elastic_cv.alpha_, "；l1_ratio：", elastic_cv.l1_ratio_)

ridge_manual = Ridge(alpha=10).fit(X, y)
lasso_manual = Lasso(alpha=0.02, max_iter=10000).fit(X, y)

regularized = pd.DataFrame({
    "id": oos_data["id"],
    "RidgeCV_Pred_avg_exp": np.exp(ridge_prediction_ln),
    "LassoCV_Pred_avg_exp": np.exp(lasso_prediction_ln),
    "ElasticNetCV_Pred_avg_exp": np.exp(elastic_prediction_ln),
    "Ridge_alpha10_Pred_avg_exp": np.exp(ridge_manual.predict(oos_scale)),
    "Lasso_alpha002_Pred_avg_exp": np.exp(lasso_manual.predict(oos_scale)),
})
regularized.to_csv(OUTPUT_DIR / "正则化模型待预测支出.csv", index=False)

ridge_coefs = []
for alpha in alphas:
    ridge_coefs.append(Ridge(alpha=alpha).fit(X, y).coef_)
fig, ax = plt.subplots(figsize=(8, 5))
ax.plot(alphas, ridge_coefs)
ax.set_xscale("log")
ax.set_xlabel("alpha")
ax.set_ylabel("回归系数")
ax.set_title("岭回归岭迹图")
ax.grid(alpha=0.2)
fig.tight_layout()
fig.savefig(OUTPUT_DIR / "岭回归岭迹图.png", dpi=180)
plt.close(fig)

lasso_coefs = []
for alpha in lasso_alphas:
    lasso_coefs.append(Lasso(alpha=alpha, max_iter=10000).fit(X, y).coef_)
fig, ax = plt.subplots(figsize=(8, 5))
ax.plot(lasso_alphas, lasso_coefs)
ax.set_xscale("log")
ax.set_xlabel("alpha")
ax.set_ylabel("回归系数")
ax.set_title("Lasso系数路径图")
ax.grid(alpha=0.2)
fig.tight_layout()
fig.savefig(OUTPUT_DIR / "Lasso系数路径图.png", dpi=180)
plt.close(fig)

model_metrics = pd.DataFrame([
    {"模型": "简单线性回归", "R_squared": simple_model.rsquared, "AIC": simple_model.aic},
    {"模型": "多元线性回归", "R_squared": multiple_model.rsquared, "AIC": multiple_model.aic},
    {"模型": "对数收入对数支出（剔除强影响点前）", "R_squared": linear_model3.rsquared, "AIC": linear_model3.aic},
    {"模型": "对数收入对数支出（剔除强影响点后）", "R_squared": linear_model4.rsquared, "AIC": linear_model4.aic},
    {"模型": "连续变量多元对数模型", "R_squared": linear_model5.rsquared, "AIC": linear_model5.aic},
    {"模型": "离散变量模型", "R_squared": linear_model7.rsquared, "AIC": linear_model7.aic},
    {"模型": "离散变量交互模型", "R_squared": linear_model8.rsquared, "AIC": linear_model8.aic},
    {"模型": "岭回归CV", "R_squared": ridge_cv.score(X, y), "AIC": np.nan},
    {"模型": "LassoCV", "R_squared": lasso_cv.score(X, y), "AIC": np.nan},
    {"模型": "ElasticNetCV", "R_squared": elastic_cv.score(X, y), "AIC": np.nan},
])
model_metrics.to_csv(OUTPUT_DIR / "模型指标汇总.csv", index=False)

print("\n复现完成！结果已保存至：", OUTPUT_DIR)
