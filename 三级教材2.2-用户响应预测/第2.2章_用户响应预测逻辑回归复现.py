"""复现《敏捷数据挖掘》2.2 用户响应预测（逻辑回归）案例。"""
from pathlib import Path
import warnings
import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from sklearn.feature_selection import RFECV
from sklearn.linear_model import LogisticRegression, LogisticRegressionCV
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.preprocessing import StandardScaler
from woe import WoE
warnings.filterwarnings("ignore", category=FutureWarning)
BASE_DIR = Path(__file__).resolve().parent
RESULT_DIR = BASE_DIR / "复现结果"
PROCESSED_DIR = BASE_DIR / "data_processed"
MODEL_DIR = BASE_DIR / "model"
for directory in (RESULT_DIR, PROCESSED_DIR, MODEL_DIR):
    directory.mkdir(exist_ok=True)

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

print("【1. 读取与预处理数据】")
data = pd.read_csv(BASE_DIR / "creditcard_exp.csv", skipinitialspace=True)
oos_data = pd.read_csv(BASE_DIR / "creditcard_exp_out_of_sample.csv", skipinitialspace=True)
data = data.drop(columns=["avg_exp", "avg_exp_ln", "age2"])
oos_data = oos_data.drop(columns=["age2"])
train = data.sample(frac=0.7, random_state=1234).copy()
test = data.loc[~data.index.isin(train.index)].copy()
print(f"训练集样本量：{len(train)}；测试集样本量：{len(test)}；样本外样本量：{len(oos_data)}")

print("\n【2. statsmodels逻辑回归与阈值评估】")
stats_model = smf.logit("Acc ~ Income", data=train).fit(disp=False)
test["Pred_Acc_Probability"] = stats_model.predict(test)
threshold_rows = []
for threshold in np.arange(0.1, 1.0, 0.2):
    prediction = (test["Pred_Acc_Probability"] >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(test["Acc"], prediction, labels=[0, 1]).ravel()
    threshold_rows.append({
        "threshold": threshold,
        "precision": precision_score(test["Acc"], prediction, zero_division=0),
        "recall": recall_score(test["Acc"], prediction, zero_division=0),
        "specificity": tn / (tn + fp) if tn + fp else 0.0,
        "f1": f1_score(test["Acc"], prediction, zero_division=0),
        "accuracy": accuracy_score(test["Acc"], prediction),
    })
threshold_metrics = pd.DataFrame(threshold_rows)
threshold_metrics.to_csv(RESULT_DIR / "不同阈值评估.csv", index=False, encoding="utf-8-sig")
print(stats_model.summary())
print(threshold_metrics.round(4).to_string(index=False))

print("\n【3. WoE转换与信息价值】")
y_col = "Acc"
x_col_continuous = ["Age", "Income", "dist_home_val", "dist_avg_income", "high_avg"]
x_col_discrete = ["gender", "Ownrent", "Selfempl", "edu_class"]
iv_values = {}
for column in x_col_discrete:
    encoder = WoE(v_type="d", t_type="b").fit(train[column], train[y_col])
    train[column] = encoder.transform(train[column])["woe"]
    test[column] = encoder.transform(test[column])["woe"]
    oos_data[column] = encoder.transform(oos_data[column])["woe"]
    iv_values[column] = encoder.iv

for column in x_col_continuous:
    encoder = WoE(v_type="c", t_type="b", qnt_num=20).fit(train[column], train[y_col])
    encoder = encoder.optimize(max_depth=5)
    iv_values[column] = encoder.iv

iv_table = pd.Series(iv_values, name="IV").sort_values(ascending=False).rename_axis("变量").reset_index()
iv_table.to_csv(RESULT_DIR / "变量信息价值IV.csv", index=False, encoding="utf-8-sig")
print(iv_table.to_string(index=False))

print("\n【4. 标准化、递归特征消除与交叉验证】")
x_col_all = x_col_continuous + x_col_discrete
scaler = StandardScaler()
train[x_col_continuous] = scaler.fit_transform(train[x_col_continuous])
test[x_col_continuous] = scaler.transform(test[x_col_continuous])
oos_data[x_col_continuous] = scaler.transform(oos_data[x_col_continuous])

logistic_model = LogisticRegression(max_iter=1000)
logistic_model.fit(train[x_col_all], train[y_col])
rfecv = RFECV(logistic_model, cv=3, scoring="accuracy", n_jobs=-1)
rfecv.fit(train[x_col_all], train[y_col])
selected_cols = np.asarray(x_col_all)[rfecv.support_].tolist()
if not selected_cols:
    raise RuntimeError("RFECV未选择任何变量，无法继续拟合最终模型。")
selection = pd.DataFrame({"变量": x_col_all, "保留": rfecv.support_, "排名": rfecv.ranking_})
selection.to_csv(RESULT_DIR / "递归特征消除结果.csv", index=False, encoding="utf-8-sig")
print("变量排名：", dict(zip(x_col_all, rfecv.ranking_)))
print("入选变量：", selected_cols)

final_model = LogisticRegressionCV(Cs=10, cv=4, n_jobs=-1, max_iter=1000)
final_model.fit(train[selected_cols], train[y_col])
train_prediction = final_model.predict(train[selected_cols])
test_prediction = final_model.predict(test[selected_cols])
train_probability = final_model.predict_proba(train[selected_cols])[:, 1]
test_probability = final_model.predict_proba(test[selected_cols])[:, 1]

print("\n【5. 测试集分类评估与ROC】")
report = classification_report(test[y_col], test_prediction, output_dict=True, zero_division=0)
pd.DataFrame(report).transpose().to_csv(RESULT_DIR / "测试集分类报告.csv", encoding="utf-8-sig")
matrix = confusion_matrix(test[y_col], test_prediction, labels=[0, 1])
pd.DataFrame(matrix, index=["实际未开卡", "实际开卡"], columns=["预测未开卡", "预测开卡"]).to_csv(
    RESULT_DIR / "测试集混淆矩阵.csv", encoding="utf-8-sig"
)
fpr_test, tpr_test, _ = roc_curve(test[y_col], test_probability)
fpr_train, tpr_train, _ = roc_curve(train[y_col], train_probability)
test_auc = roc_auc_score(test[y_col], test_probability)
train_auc = roc_auc_score(train[y_col], train_probability)
fig, ax = plt.subplots(figsize=(6, 6))
ax.plot(fpr_test, tpr_test, color="#176B87", label=f"测试集 AUC={test_auc:.4f}")
ax.plot(fpr_train, tpr_train, color="#D97941", label=f"训练集 AUC={train_auc:.4f}")
ax.plot([0, 1], [0, 1], linestyle="--", color="#888888", linewidth=1)
ax.set(xlabel="FPR", ylabel="TPR", title="ROC曲线")
ax.legend(loc="lower right")
ax.grid(alpha=0.2)
fig.tight_layout()
fig.savefig(RESULT_DIR / "ROC曲线.png", dpi=180)
plt.close(fig)
pd.DataFrame([{"数据集": "训练集", "AUC": train_auc}, {"数据集": "测试集", "AUC": test_auc}]).to_csv(
    RESULT_DIR / "ROC_AUC.csv", index=False, encoding="utf-8-sig"
)
print(classification_report(test[y_col], test_prediction, zero_division=0))
print(f"测试集 AUC：{test_auc:.4f}")

print("\n【6. 样本外预测与模型持久化】")
oos_data["Pred_Acc"] = final_model.predict_proba(oos_data[selected_cols])[:, 1]
prediction_path = PROCESSED_DIR / "creditcard_exp_logistic_regression.csv"
oos_data.to_csv(prediction_path, index=False, encoding="utf-8-sig")
model_path = MODEL_DIR / "creditcard_logisticRegression.model"
joblib.dump(final_model, model_path)
reloaded_model = joblib.load(model_path)
if not np.allclose(
    final_model.predict_proba(oos_data[selected_cols]),
    reloaded_model.predict_proba(oos_data[selected_cols]),
):
    raise RuntimeError("模型重载后的预测与训练模型不一致。")

print("样本外预测前5条：\n", oos_data[["id", "Pred_Acc"]].head().to_string(index=False))
print("预测文件：", prediction_path)
print("模型文件：", model_path)
print("复现完成，结果目录：", RESULT_DIR)