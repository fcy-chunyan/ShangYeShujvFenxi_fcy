from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import chi2_contingency

BASE_DIR = Path(__file__).resolve().parent
OUTPUT_DIR = BASE_DIR / "复现结果"
OUTPUT_DIR.mkdir(exist_ok=True)
plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False
accepts = pd.read_csv(BASE_DIR / "accepts.csv")
observed = pd.crosstab(accepts["bankruptcy_ind"], accepts["bad_ind"])
observed.to_csv(OUTPUT_DIR / "破产标记与坏账标记_频数列联表.csv", encoding="utf-8-sig")
pd.crosstab(accepts["bankruptcy_ind"], accepts["bad_ind"], margins=True).to_csv(
    OUTPUT_DIR / "破产标记与坏账标记_边际频数表.csv", encoding="utf-8-sig"
)
row_percent = observed.div(observed.sum(axis=1), axis=0)
row_percent.to_csv(OUTPUT_DIR / "破产标记与坏账标记_行百分比.csv", encoding="utf-8-sig")
chi2, p_value, degrees_freedom, expected = chi2_contingency(observed, correction=False)
pd.DataFrame(expected, index=observed.index, columns=observed.columns).to_csv(
    OUTPUT_DIR / "卡方检验_期望频数.csv", encoding="utf-8-sig"
)
pd.DataFrame([{
    "卡方统计量": chi2,
    "自由度": degrees_freedom,
    "p值": p_value,
    "样本量": int(observed.to_numpy().sum()),
    "结论(0.05)": "拒绝独立性假设" if p_value < 0.05 else "未拒绝独立性假设",
}]).to_csv(OUTPUT_DIR / "卡方独立性检验结果.csv", index=False, encoding="utf-8-sig")
fig, ax = plt.subplots(figsize=(7, 5))
image = ax.imshow(row_percent.to_numpy(), cmap="YlGnBu", vmin=0, vmax=1, aspect="auto")
ax.set_xticks(np.arange(len(observed.columns)), [str(value) for value in observed.columns])
ax.set_yticks(np.arange(len(observed.index)), [str(value) for value in observed.index])
for row in range(len(observed.index)):
    for column in range(len(observed.columns)):
        ax.text(column, row, f"{row_percent.iloc[row, column]:.1%}\n(n={observed.iloc[row, column]:,})", ha="center", va="center")
ax.set_xlabel("坏账标记 bad_ind")
ax.set_ylabel("破产标记 bankruptcy_ind")
ax.set_title(f"破产标记与坏账标记行比例（卡方 p={p_value:.4g}）")
fig.colorbar(image, ax=ax, label="行比例")
fig.tight_layout()
fig.savefig(OUTPUT_DIR / "破产标记与坏账标记_比例热力图.png", dpi=180)
plt.close(fig)
print(f"列联表卡方检验完成：chi2={chi2:.4f}, df={degrees_freedom}, p={p_value:.6g}")