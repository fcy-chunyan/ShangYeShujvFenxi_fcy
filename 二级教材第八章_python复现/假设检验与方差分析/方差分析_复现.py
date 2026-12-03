from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from statsmodels.formula.api import ols
from statsmodels.stats.anova import anova_lm

BASE_DIR = Path(__file__).resolve().parent
OUTPUT_DIR = BASE_DIR / "复现结果"
OUTPUT_DIR.mkdir(exist_ok=True)
plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False
data = pd.read_csv(BASE_DIR / "creditcard_exp.csv")
analysis = data[["avg_exp", "edu_class", "gender"]].copy()
analysis["avg_exp"] = pd.to_numeric(analysis["avg_exp"].replace(r"^\s*$", pd.NA, regex=True), errors="coerce")
analysis["edu_class"] = analysis["edu_class"].astype("string")
analysis["gender"] = analysis["gender"].astype("string")
analysis = analysis.dropna(subset=["avg_exp", "edu_class", "gender"])
formulas = {
    "单因素加性模型": "avg_exp ~ C(edu_class) + C(gender)",
    "含交互项模型": "avg_exp ~ C(edu_class) * C(gender)",
}
summary_rows = []
for name, formula in formulas.items():
    fitted = ols(formula, data=analysis).fit()
    (OUTPUT_DIR / f"{name}_模型摘要.txt").write_text(fitted.summary().as_text(), encoding="utf-8")
    table = anova_lm(fitted, typ=2)
    table.to_csv(OUTPUT_DIR / f"{name}_方差分析表.csv", encoding="utf-8-sig")
    for term, row in table.iterrows():
        summary_rows.append({"模型": name, "效应": term, "F值": row.get("F"), "p值": row.get("PR(>F)"), "自由度": row.get("df")})

pd.DataFrame(summary_rows).to_csv(OUTPUT_DIR / "方差分析检验汇总.csv", index=False, encoding="utf-8-sig")
analysis.groupby(["edu_class", "gender"], observed=True)["avg_exp"].agg(["count", "mean", "std"]).to_csv(
    OUTPUT_DIR / "教育程度与性别消费描述统计.csv", encoding="utf-8-sig"
)

fig, ax = plt.subplots(figsize=(9, 5.5))
analysis.boxplot(column="avg_exp", by="edu_class", ax=ax, grid=False, patch_artist=True)
ax.set_title("不同教育程度的平均消费分布")
ax.set_xlabel("教育程度")
ax.set_ylabel("平均消费")
fig.suptitle("")
fig.tight_layout()
fig.savefig(OUTPUT_DIR / "不同教育程度消费箱线图.png", dpi=180)
plt.close(fig)
means = analysis.groupby(["edu_class", "gender"], observed=True)["avg_exp"].mean().unstack()
fig, ax = plt.subplots(figsize=(8, 5))
means.plot(marker="o", ax=ax)
ax.set_title("教育程度与性别的平均消费交互趋势")
ax.set_xlabel("教育程度")
ax.set_ylabel("平均消费")
ax.legend(title="性别")
ax.grid(alpha=0.25)
fig.tight_layout()
fig.savefig(OUTPUT_DIR / "消费均值交互趋势图.png", dpi=180)
plt.close(fig)
print(f"方差分析完成：有效样本 {len(analysis)} 条；结果位于 {OUTPUT_DIR}")