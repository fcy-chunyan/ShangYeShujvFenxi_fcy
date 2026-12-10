# 三级2.2 用户响应预测（逻辑回归）复现

本目录复现《CDA三级认证教材：敏捷数据挖掘》中“2.2 用户响应预测（逻辑回归）”Notebook，保留原始 Notebook 与数据，并提供适配当前 pandas 的可重复运行脚本。

## 文件

- `2.2逻辑回归.ipynb`：教材原始 Notebook。
- `creditcard_exp.csv`：训练及测试数据。
- `creditcard_exp_out_of_sample.csv`：样本外待预测数据。
- `woe.py`：WoE/IV 分箱实现，已将旧版 pandas 的 `DataFrame.append` 更新为 `pandas.concat`。

## 运行

在本目录运行：

```powershell
python .\第2.2章_用户响应预测逻辑回归复现.py
```

依赖：`numpy`、`pandas`、`matplotlib`、`scikit-learn`、`statsmodels`、`joblib`。可通过 `pip install -r requirements.txt` 安装。

## 复现内容与结果

- statsmodels 单变量逻辑回归与不同概率阈值下的分类指标。
- 离散变量 WoE 编码、连续变量最优分箱和信息价值 IV。
- 连续变量标准化、RFECV 特征筛选及 LogisticRegressionCV 调参。
- 测试集分类报告、混淆矩阵、训练/测试 ROC 曲线与 AUC。
- 样本外开卡概率预测及模型保存、重载一致性检查。

表格和 ROC 图写入 `复现结果/`；样本外预测写入 `data_processed/creditcard_exp_logistic_regression.csv`；模型写入 `model/creditcard_logisticRegression.model`。