"""
二级第七章-特征降维方法 Python复现
主成分分析（PCA）与因子分析（FA）
"""
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pathlib import Path
from sklearn.preprocessing import scale
from sklearn.decomposition import PCA
from sklearn import preprocessing

BASE_DIR = Path(__file__).resolve().parent
OUTPUT_DIR = BASE_DIR / "复现结果"
OUTPUT_DIR.mkdir(exist_ok=True)
obsolete_biplot = OUTPUT_DIR / "城市经济PCA双标图.png"
obsolete_biplot.unlink(missing_ok=True)
plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

# ========== 1. 主成分分析（PCA）- 电信客户分群 ==========
print("\n【主成分分析（PCA）- 电信客户分群】")
profile = pd.read_csv(BASE_DIR / "profile_telecom.csv")
data = profile.loc[:, "cnt_call":]
corr = data.corr(method="pearson")
print("数据相关系数矩阵：\n", corr)
fig, ax = plt.subplots(figsize=(7, 6))
image = ax.imshow(corr, cmap="coolwarm", vmin=-1, vmax=1)
ax.set_xticks(range(len(corr.columns)), corr.columns, rotation=35, ha="right")
ax.set_yticks(range(len(corr.index)), corr.index)
for row in range(len(corr.index)):
	for column in range(len(corr.columns)):
		ax.text(column, row, f"{corr.iloc[row, column]:.2f}", ha="center", va="center", fontsize=9)
ax.set_title("电信客户业务指标 Pearson 相关系数")
fig.colorbar(image, ax=ax, label="相关系数")
fig.tight_layout()
fig.savefig(OUTPUT_DIR / "电信客户相关系数热力图.png", dpi=180)
plt.close(fig)
data_scaled = scale(data)
pca = PCA(n_components=2, whiten=True).fit(data_scaled)
print("主成分方差解释比例：", pca.explained_variance_ratio_)
print("主成分载荷：\n", pca.components_)
profile_pca = pca.transform(data_scaled)
pd.DataFrame(profile_pca, columns=["PC1", "PC2"]).to_csv(OUTPUT_DIR / "电信客户主成分得分.csv", index=False)
fig, ax = plt.subplots(figsize=(8, 6))
ax.scatter(profile_pca[:, 0], profile_pca[:, 1], s=12, alpha=0.28, color="#176B87", edgecolors="none")
ax.axhline(0, color="#888888", linewidth=0.8)
ax.axvline(0, color="#888888", linewidth=0.8)
ax.set_xlabel("PC1（白化得分）")
ax.set_ylabel("PC2（白化得分）")
ax.set_title("电信客户 PCA 得分分布")
ax.grid(alpha=0.2)
fig.tight_layout()
fig.savefig(OUTPUT_DIR / "电信客户PCA得分散点图.png", dpi=180)
plt.close(fig)

# ========== 2. 主成分分析（PCA）- 城市经济指标 ==========
print("\n【主成分分析（PCA）- 城市经济指标】")
model_data = pd.read_csv(BASE_DIR / "cities_10.csv", encoding='gbk')
data2 = model_data.loc[:, 'X1':]
data2_scaled = preprocessing.scale(data2)
# 先用较多主成分判断保留数量
pca2 = PCA(n_components=9)
pca2.fit(data2_scaled)
print("各主成分解释的方差：", pca2.explained_variance_)
print("各主成分解释比例：", pca2.explained_variance_ratio_)
variance_ratio = pca2.explained_variance_ratio_
cumulative_ratio = np.cumsum(variance_ratio)
fig, ax = plt.subplots(figsize=(8, 5))
components = np.arange(1, len(variance_ratio) + 1)
ax.bar(components, variance_ratio, color="#36A2A8", alpha=0.85, label="单个主成分")
ax.plot(components, cumulative_ratio, color="#D97941", marker="o", linewidth=2, label="累计解释比例")
ax.axhline(0.85, color="#777777", linestyle="--", linewidth=1, label="85%参考线")
ax.set_xticks(components)
ax.set_xlabel("主成分")
ax.set_ylabel("解释方差比例")
ax.set_ylim(0, 1.05)
ax.set_title("城市经济指标 PCA 解释方差")
ax.legend(frameon=False)
ax.grid(axis="y", alpha=0.2)
fig.tight_layout()
fig.savefig(OUTPUT_DIR / "城市经济PCA解释方差图.png", dpi=180)
plt.close(fig)
# 选取2个主成分
pca2 = PCA(n_components=2).fit(data2_scaled)
print("选取2个主成分的特征值：", pca2.explained_variance_)
city_pca_score = pca2.transform(data2_scaled)
pd.DataFrame(city_pca_score, columns=["PC1", "PC2"]).to_csv(OUTPUT_DIR / "城市经济主成分得分.csv", index=False)
# 城市得分图展示城市间相对位置
fig, ax = plt.subplots(figsize=(9, 7))
ax.scatter(city_pca_score[:, 0], city_pca_score[:, 1], s=55, color="#176B87", zorder=3)
if "AREA" in model_data.columns:
	for x, y, label in zip(city_pca_score[:, 0], city_pca_score[:, 1], model_data["AREA"]):
		ax.annotate(str(label), (x, y), xytext=(5, 5), textcoords="offset points", fontsize=9)
ax.axhline(0, color="#888888", linewidth=0.8)
ax.axvline(0, color="#888888", linewidth=0.8)
ax.set_xlabel(f"PC1（{pca2.explained_variance_ratio_[0]:.1%}）")
ax.set_ylabel(f"PC2（{pca2.explained_variance_ratio_[1]:.1%}）")
ax.set_title("城市经济指标 PCA 得分分布")
ax.grid(alpha=0.2)
fig.tight_layout()
fig.savefig(OUTPUT_DIR / "城市经济PCA城市得分图.png", dpi=180)
plt.close(fig)
loading_names = {
	"X1": "GDP",
	"X2": "人均GDP",
	"X3": "工业增加值",
	"X4": "第三产业增加值",
	"X5": "固定资产投资",
	"X6": "基本建设投资",
	"X7": "社会消费品零售总额",
	"X8": "海关出口总额",
	"X9": "地方财政收入",
}
loadings = pca2.components_.T * np.sqrt(pca2.explained_variance_)
loading_labels = [loading_names.get(column, column) for column in data2.columns]
loading_frame = pd.DataFrame(loadings, index=loading_labels, columns=["PC1", "PC2"])
fig, ax = plt.subplots(figsize=(8, 6))
image = ax.imshow(loading_frame, cmap="coolwarm", aspect="auto")
ax.set_xticks(range(len(loading_frame.columns)), loading_frame.columns)
ax.set_yticks(range(len(loading_frame.index)), loading_frame.index)
for row in range(len(loading_frame.index)):
	for column in range(len(loading_frame.columns)):
		ax.text(column, row, f"{loading_frame.iloc[row, column]:.2f}", ha="center", va="center", fontsize=9)
ax.set_title("城市经济指标 PCA 载荷")
fig.colorbar(image, ax=ax, label="载荷")
fig.tight_layout()
fig.savefig(OUTPUT_DIR / "城市经济PCA载荷热力图.png", dpi=180)
plt.close(fig)

# ========== 3. 因子分析（FA）- 城市经济指标 ==========
print("\n【因子分析（FA）- 城市经济指标】")
try:
	from fa_kit import FactorAnalysis
except ImportError:
	print("未安装fa_kit库，跳过因子分析部分。请先安装fa_kit。")
else:
	fa = FactorAnalysis.load_data_samples(
		data2_scaled,
		preproc_demean=True,
		preproc_scale=True
	)
	fa.extract_components()
	fa.find_comps_to_retain(method='top_n', num_keep=2)
	fa.rotate_components(method='varimax')
	fas = pd.DataFrame(fa.comps["rot"])
	fas.index = [loading_names.get(column, column) for column in data2.columns]
	fas.columns = [f"因子{i + 1}" for i in range(fas.shape[1])]
	fa_score = pd.DataFrame(np.dot(data2_scaled, fas))
	fa_score.columns = ["Gross", "Avg"]
	citi10_fa = model_data.join(fa_score)
	citi10_fa.to_csv(OUTPUT_DIR / "城市经济因子分析得分.csv", index=False)
	fig, ax = plt.subplots(figsize=(8, 6))
	image = ax.imshow(fas, cmap="coolwarm", aspect="auto")
	ax.set_xticks(range(len(fas.columns)), fas.columns)
	ax.set_yticks(range(len(fas.index)), fas.index)
	for row in range(len(fas.index)):
		for column in range(len(fas.columns)):
			ax.text(column, row, f"{fas.iloc[row, column]:.2f}", ha="center", va="center", fontsize=9)
	ax.set_title("城市经济指标旋转因子载荷")
	fig.colorbar(image, ax=ax, label="载荷")
	fig.tight_layout()
	fig.savefig(OUTPUT_DIR / "城市经济因子载荷热力图.png", dpi=180)
	plt.close(fig)
	# 可视化
	fig, ax = plt.subplots(figsize=(8, 6))
	x = citi10_fa['Gross']
	y = citi10_fa['Avg']
	label = citi10_fa['AREA'] if 'AREA' in citi10_fa.columns else None
	ax.scatter(x, y, color="#176B87")
	ax.margins(x=0.08, y=0.16)
	if label is not None:
		for a, b, l in zip(x, y, label):
			ax.annotate(str(l), (a, b), xytext=(0, 5), textcoords="offset points", ha='center', va='bottom', fontsize=10)
	ax.set_xlabel('Gross')
	ax.set_ylabel('Avg')
	ax.set_title('城市经济因子分析得分分布')
	ax.grid(alpha=0.2)
	fig.tight_layout()
	fig.savefig(OUTPUT_DIR / "城市经济因子分析散点图.png", dpi=180)
	plt.close(fig)
print("\n复现完成，结果已保存至复现结果文件夹。")