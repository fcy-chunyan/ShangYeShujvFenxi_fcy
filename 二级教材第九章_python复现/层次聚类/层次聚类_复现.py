"""城市经济指标因子分析与层次聚类复现。"""
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scipy.cluster.hierarchy as sch
from scipy.spatial.distance import pdist
from fa_kit import FactorAnalysis
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

BASE_DIR = Path(__file__).resolve().parent
OUTPUT_DIR = BASE_DIR / "复现结果"
OUTPUT_DIR.mkdir(exist_ok=True)
plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

# 读取城市指标，并检查相关性及 PCA 方差解释比例。
cities = pd.read_csv(BASE_DIR / "cities_10.csv", encoding="gbk")
feature_columns = list(cities.loc[:, "X1":].columns)
features = cities[feature_columns]
correlation = features.corr()
correlation.to_csv(OUTPUT_DIR / "城市指标相关系数.csv", encoding="utf-8-sig")

scaler = StandardScaler()
scaled_features = scaler.fit_transform(features)
pca = PCA(n_components=3).fit(scaled_features)
pca_summary = pd.DataFrame({
    "主成分": [f"PC{i}" for i in range(1, 4)],
    "解释方差": pca.explained_variance_,
    "解释方差比例": pca.explained_variance_ratio_,
    "累计解释方差比例": np.cumsum(pca.explained_variance_ratio_),
})
pca_summary.to_csv(OUTPUT_DIR / "PCA方差解释.csv", index=False, encoding="utf-8-sig")
print("PCA 方差解释比例：", pca.explained_variance_ratio_)

# 按教材流程保留两个因子并进行 Varimax 旋转。
factor_analysis = FactorAnalysis.load_data_samples(
    scaled_features,
    preproc_demean=True,
    preproc_scale=True,
)
factor_analysis.extract_components()
factor_analysis.find_comps_to_retain(method="top_n", num_keep=2)
factor_analysis.rotate_components(method="varimax")
loadings = pd.DataFrame(
    factor_analysis.comps["rot"],
    index=feature_columns,
    columns=["Gross", "Avg"],
)
loadings.to_csv(OUTPUT_DIR / "城市指标旋转因子载荷.csv", encoding="utf-8-sig")

factor_scores = pd.DataFrame(
    factor_analysis.get_component_scores(scaled_features),
    columns=["Gross", "Avg"],
)
city_scores = pd.concat([cities.reset_index(drop=True), factor_scores], axis=1)
city_scores.to_csv(OUTPUT_DIR / "城市因子得分.csv", index=False, encoding="utf-8-sig")

fig, ax = plt.subplots(figsize=(8, 6))
ax.scatter(city_scores["Gross"], city_scores["Avg"], color="#176B87", s=55)
for _, row in city_scores.iterrows():
    ax.annotate(str(row["AREA"]), (row["Gross"], row["Avg"]), xytext=(4, 5), textcoords="offset points", fontsize=9)
ax.set_xlabel("Gross")
ax.set_ylabel("Avg")
ax.set_title("城市因子得分分布")
ax.grid(alpha=0.2)
fig.tight_layout()
fig.savefig(OUTPUT_DIR / "城市因子得分散点图.png", dpi=180)
plt.close(fig)

# 对两个因子得分使用 Ward 距离进行层次聚类。
distance = pdist(factor_scores[["Gross", "Avg"]], metric="euclidean")
linkage_matrix = sch.linkage(distance, method="ward")
dendrogram = sch.dendrogram(linkage_matrix, labels=cities["AREA"].astype(str).tolist(), no_plot=True)
leaf_order = dendrogram["leaves"]
city_scores["树状图叶序"] = np.nan
city_scores.loc[leaf_order, "树状图叶序"] = np.arange(len(leaf_order))

# 以树状图最大合并距离处的三个簇作为城市分群结果。
cluster_labels = sch.fcluster(linkage_matrix, t=3, criterion="maxclust")
city_scores["聚类类别"] = cluster_labels
city_scores.to_csv(OUTPUT_DIR / "城市层次聚类结果.csv", index=False, encoding="utf-8-sig")

fig, ax = plt.subplots(figsize=(10, 6))
sch.dendrogram(linkage_matrix, labels=cities["AREA"].astype(str).tolist(), ax=ax)
ax.set_title("城市因子得分 Ward 层次聚类树状图")
ax.set_ylabel("Ward 合并距离")
fig.tight_layout()
fig.savefig(OUTPUT_DIR / "城市层次聚类树状图.png", dpi=180)
plt.close(fig)

print("层次聚类类别数：", city_scores["聚类类别"].nunique())
print("复现完成，结果目录：", OUTPUT_DIR)