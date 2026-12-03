from pathlib import Path
import warnings
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_score, recall_score, roc_curve, roc_auc_score
from sklearn.model_selection import train_test_split

BASE_DIR = Path(__file__).resolve().parent
OUTPUT_DIR = BASE_DIR / "复现结果"
OUTPUT_DIR.mkdir(exist_ok=True)
plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

data = pd.read_csv(BASE_DIR / "telecom_churn.csv")
train, test = train_test_split(data, test_size=0.30, random_state=666, stratify=data["churn"])

single_model = smf.logit("churn ~ duration", data=train).fit(disp=False, maxiter=200)
(OUTPUT_DIR / "单变量逻辑回归_模型摘要.txt").write_text(single_model.summary().as_text(), encoding="utf-8")

multi_formula = (
    "churn ~ duration + AGE + incomeCode + peakMinDiff + call_10086 "
    "+ C(edu_class) + C(feton) + C(posTrend) + C(negTrend) + C(curPlan) "
    "+ C(avgplan) + C(gender)"
)
multi_model = smf.logit(multi_formula, data=train).fit(disp=False, maxiter=300)
(OUTPUT_DIR / "多变量逻辑回归_模型摘要.txt").write_text(multi_model.summary().as_text(), encoding="utf-8")

prediction_model = multi_model
if not multi_model.mle_retvals.get("converged", False):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        prediction_model = smf.logit(multi_formula, data=train).fit_regularized(
            method="l1", alpha=0.1, maxiter=2000, disp=False
        )
    (OUTPUT_DIR / "多变量模型拟合说明.txt").write_text(
        "教材公式的未惩罚最大似然拟合未收敛，可能受 curPlan 与 avgplan 的相关性及稀疏类别影响。"
        "训练集预测、ROC与阈值评估因此采用 alpha=0.1 的 L1 正则化拟合；"
        "未收敛的MLE系数不用于推断。",
        encoding="utf-8",
    )
    coef = prediction_model.params.rename("L1正则化系数").to_frame()
    coef["优势比"] = np.exp(coef["L1正则化系数"].clip(-700, 700))
else:
    coef = multi_model.params.rename("系数").to_frame()
    coef["标准误"] = multi_model.bse
    coef["p值"] = multi_model.pvalues
    coef["优势比"] = np.exp(multi_model.params.clip(-700, 700))
    confidence_interval = multi_model.conf_int().clip(-700, 700)
    coef["优势比_95%下限"] = np.exp(confidence_interval[0])
    coef["优势比_95%上限"] = np.exp(confidence_interval[1])
coef.to_csv(OUTPUT_DIR / "多变量逻辑回归_系数与优势比.csv", encoding="utf-8-sig")

prediction_frames = []
for split_name, frame in [("train", train), ("test", test)]:
    result = frame[["subscriberID", "churn", "duration"]].copy()
    result["预测概率"] = prediction_model.predict(frame)
    result["预测类别_阈值0.5"] = (result["预测概率"] >= 0.5).astype(int)
    result["数据集"] = split_name
    prediction_frames.append(result)
predictions = pd.concat(prediction_frames, ignore_index=True)
predictions.to_csv(OUTPUT_DIR / "逻辑回归_训练与测试预测.csv", index=False, encoding="utf-8-sig")

y_true = test["churn"].astype(int)
y_probability = prediction_model.predict(test)
fpr, tpr, thresholds = roc_curve(y_true, y_probability)
auc_value = roc_auc_score(y_true, y_probability)
youden_index = int(np.argmax(tpr - fpr))
optimal_threshold = float(thresholds[youden_index])

metric_rows = []
for threshold in [0.3, 0.5, optimal_threshold]:
    y_pred = (y_probability >= threshold).astype(int)
    metric_rows.append({
        "阈值": threshold,
        "准确率": accuracy_score(y_true, y_pred),
        "精确率": precision_score(y_true, y_pred, zero_division=0),
        "召回率": recall_score(y_true, y_pred, zero_division=0),
        "特异度": recall_score(1 - y_true, 1 - y_pred, zero_division=0),
        "F1": f1_score(y_true, y_pred, zero_division=0),
        "AUC": auc_value,
    })
pd.DataFrame(metric_rows).to_csv(OUTPUT_DIR / "逻辑回归_测试集评估指标.csv", index=False, encoding="utf-8-sig")

for name, threshold in [("阈值0.5", 0.5), ("Youden最优阈值", optimal_threshold)]:
    matrix = confusion_matrix(y_true, (y_probability >= threshold).astype(int), labels=[0, 1])
    pd.DataFrame(matrix, index=["实际未流失", "实际流失"], columns=["预测未流失", "预测流失"]).to_csv(
        OUTPUT_DIR / f"逻辑回归_混淆矩阵_{name}.csv", encoding="utf-8-sig"
    )

fig, ax = plt.subplots(figsize=(7, 6))
ax.plot(fpr, tpr, color="#176B87", linewidth=2, label=f"测试集 ROC (AUC={auc_value:.3f})")
train_fpr, train_tpr, _ = roc_curve(train["churn"], prediction_model.predict(train))
ax.plot(train_fpr, train_tpr, color="#D97941", linestyle="--", linewidth=1.5, label="训练集 ROC")
ax.plot([0, 1], [0, 1], color="#777777", linestyle=":")
ax.set_xlabel("假正率")
ax.set_ylabel("真正率")
ax.set_title("电信客户流失逻辑回归 ROC 曲线")
ax.legend(frameon=False)
ax.grid(alpha=0.2)
fig.tight_layout()
fig.savefig(OUTPUT_DIR / "逻辑回归_ROC曲线.png", dpi=180)
plt.close(fig)

fig, ax = plt.subplots(figsize=(7, 5))
ax.hist(y_probability[y_true == 0], bins=25, alpha=0.7, label="未流失", color="#36A2A8")
ax.hist(y_probability[y_true == 1], bins=25, alpha=0.7, label="流失", color="#D97941")
ax.axvline(0.5, color="#333333", linestyle="--", label="阈值 0.5")
ax.axvline(optimal_threshold, color="#6A6A9E", linestyle=":", label=f"Youden 阈值 {optimal_threshold:.3f}")
ax.set_xlabel("预测流失概率")
ax.set_ylabel("客户数")
ax.set_title("测试集预测概率分布")
ax.legend(frameon=False)
fig.tight_layout()
fig.savefig(OUTPUT_DIR / "逻辑回归_预测概率分布.png", dpi=180)
plt.close(fig)

print(f"逻辑回归完成：train={len(train)}, test={len(test)}, test AUC={auc_value:.4f}, Youden阈值={optimal_threshold:.4f}")