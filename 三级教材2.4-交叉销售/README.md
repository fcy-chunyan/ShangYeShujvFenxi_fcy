# 三级2.4 交叉销售复现

复现教材“2.4 交叉销售（关联规则与序列模式）”中的关联规则、AprioriAll、PrefixSpan 及 mlxtend Apriori 内容。

源资料只读位于：

`D:\商业数据分析\CDA教材资料2025\20260830 CDA教材资料2025\3《CDA 三级认证教材：敏捷数据挖掘》\2.4交叉销售（关联规则与序列模式）`

脚本不会复制或迁移源目录中的数据、notebook 和算法文件，而是使用绝对路径读取并直接导入源目录中的 `myscript` 算法。

## 运行

```powershell
python .\第2.4章_交叉销售复现.py
```

## 依赖

```text
pandas
matplotlib
mlxtend
```

未安装 `mlxtend` 时，自定义 Apriori、AprioriAll 和 PrefixSpan 仍可运行；mlxtend 对照实现会自动跳过。

## 复现内容

- 按 `CSR_ID` 聚合的自定义 Apriori 关联规则。
- 支持度、置信度、提升度筛选结果及散点图。
- 按订单和客户整理的 AprioriAll 序列模式。
- 教材 `myscript/prefixspan.py` 的 PrefixSpan 序列模式。
- 基于 `mlxtend` 的关联规则对照实现、频繁项集和两个练习题筛选结果。

所有输出统一写入本目录的 `复现结果/`。
