# 三级2.1 客户价值预测（线性回归）复现

本目录复现《CDA三级认证教材：敏捷数据挖掘》中“2.1客户价值预测（线性回归）”的Notebook内容。

## 原始来源

- `2.1线性回归.ipynb`
- `creditcard_exp.csv`：训练/上一期数据
- `creditcard_exp_out_of_sample.csv`：待预测/本期数据

## 运行

在本目录运行：

```powershell
python .\第2.1章_客户价值预测线性回归复现.py
```

脚本会读取同目录下的两个CSV文件，并把表格和图片写入 `复现结果/`。

## 复现范围

- 数据清洗与主要变量相关性
- 简单线性回归、多元线性回归
- 向前变量选择（AIC）
- 残差分析、QQ图、强影响点分析
- 多重共线性与VIF
- 离散变量及交互项模型
- Ridge、Lasso、ElasticNet及交叉验证
- 待预测客户支出与正则化模型预测结果

## 主要输出

- `线性回归待预测客户支出.csv`：最终线性模型预测支出
- `正则化模型待预测支出.csv`：Ridge、Lasso、ElasticNet预测支出
- `模型指标汇总.csv`：各模型R²与AIC汇总
- `原变量VIF.csv`、`替代变量VIF.csv`
- `收入与信用卡支出散点图.png`
- `残差诊断_*.png`、`残差QQ图.png`
- `岭回归岭迹图.png`、`Lasso系数路径图.png`

依赖：`pandas`、`numpy`、`matplotlib`、`statsmodels`、`scikit-learn`。
