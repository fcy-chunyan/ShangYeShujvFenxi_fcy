"""银行客户交易行为因子分析与 K-means 用户细分复现。"""
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from fa_kit import FactorAnalysis
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans
from sklearn.preprocessing import QuantileTransformer, StandardScaler
from sklearn.tree import DecisionTreeClassifier, plot_tree

BASE_DIR = Path(__file__).resolve().parent
OUTPUT_DIR = BASE_DIR / "复现结果"
OUTPUT_DIR.mkdir(exist_ok=True)
plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

# 读取客户交易次数指标，保留客户 ID 作为结果标识。
customers = pd.read_csv(BASE_DIR / "profile_bank.csv", dtype={"ID": str})
feature_columns = list(customers.loc[:, "CNT_TBM":"CNT_CSC"].columns)
features = customers[feature_columns]
features.corr(method="pearson").to_csv(
    OUTPUT_DIR / "交易指标相关系数.csv", encoding="utf-8-sig"
)

scaler = StandardScaler()
scaled_features = scaler.fit_transform(features)
factor_pca = PCA(n_components=3)
factor_pca.fit(scaled_features)
pca_summary = pd.DataFrame({
    "主成分": [f"PC{i}" for i in range(1, 4)],
    "解释方差": factor_pca.explained_variance_,
    "解释方差比例": factor_pca.explained_variance_ratio_,
    "累计解释方差比例": np.cumsum(factor_pca.explained_variance_ratio_),
})
pca_summary.to_csv(OUTPUT_DIR / "PCA方差解释.csv", index=False, encoding="utf-8-sig")
print("PCA 方差解释比例：", factor_pca.explained_variance_ratio_)

# 提取三个因子并进行 Varimax 旋转。
factor_analysis = FactorAnalysis.load_data_samples(
    scaled_features,
    preproc_demean=True,
    preproc_scale=True,
)
factor_analysis.extract_components()
factor_analysis.find_comps_to_retain(method="top_n", num_keep=3)
factor_analysis.rotate_components(method="varimax")
rotated_loadings = pd.DataFrame(
    factor_analysis.comps["rot"],
    index=feature_columns,
    columns=["ATM_POS", "TBM", "CSC"],
)
rotated_loadings.to_csv(OUTPUT_DIR / "交易指标旋转因子载荷.csv", encoding="utf-8-sig")

factor_scores = pd.DataFrame(
    factor_analysis.get_component_scores(scaled_features),
    columns=["ATM_POS", "TBM", "CSC"],
)
factor_scores.to_csv(OUTPUT_DIR / "客户因子得分.csv", index=False, encoding="utf-8-sig")
raw_skew = factor_scores.skew().abs().sort_values(ascending=False).rename("绝对偏度")
raw_skew.to_csv(OUTPUT_DIR / "原始因子得分偏度.csv", encoding="utf-8-sig")

# 原始因子得分聚类，用于检查异常分布下的初步分群。
raw_model = KMeans(n_clusters=3, random_state=0, n_init=10)
raw_labels = raw_model.fit_predict(factor_scores)

# 通过分位数正态变换降低偏态影响，再进行最终用户细分。
quantile_transformer = QuantileTransformer(
    output_distribution="normal",
    random_state=0,
    n_quantiles=min(1000, len(factor_scores)),
)
transformed_scores = pd.DataFrame(
    quantile_transformer.fit_transform(factor_scores),
    columns=factor_scores.columns,
)
transformed_scores.to_csv(OUTPUT_DIR / "客户正态化因子得分.csv", index=False, encoding="utf-8-sig")
transformed_skew = transformed_scores.skew().abs().sort_values(ascending=False).rename("绝对偏度")
transformed_skew.to_csv(OUTPUT_DIR / "正态化因子得分偏度.csv", encoding="utf-8-sig")

kmeans = KMeans(n_clusters=3, random_state=0, n_init=10)
final_labels = kmeans.fit_predict(transformed_scores)
results = customers.copy()
results["原始得分聚类"] = raw_labels
results["用户细分"] = final_labels
results.to_csv(OUTPUT_DIR / "银行客户K-means分群结果.csv", index=False, encoding="utf-8-sig")

# 汇总各簇规模及交易行为画像。
profile = results.groupby("用户细分")[feature_columns].agg(["count", "mean", "median"])
profile.columns = [f"{feature}_{stat}" for feature, stat in profile.columns]
profile.insert(0, "客户数", results.groupby("用户细分").size())
profile.to_csv(OUTPUT_DIR / "用户细分交易画像.csv", encoding="utf-8-sig")
cluster_counts = results["用户细分"].value_counts().sort_index()
cluster_counts.rename_axis("用户细分").rename("客户数").to_csv(
    OUTPUT_DIR / "用户细分客户数量.csv", encoding="utf-8-sig"
)

fig, ax = plt.subplots(figsize=(7, 5))
cluster_counts.plot(kind="bar", color=["#176B87", "#D97941", "#4E9F72"], ax=ax)
ax.set_xlabel("用户细分")
ax.set_ylabel("客户数")
ax.set_title("银行客户 K-means 分群规模")
ax.grid(axis="y", alpha=0.2)
fig.tight_layout()
fig.savefig(OUTPUT_DIR / "用户细分规模.png", dpi=180)
plt.close(fig)

# 用原始交易次数训练浅层决策树，解释 K-means 分群的判别规则。
decision_tree = DecisionTreeClassifier(
    criterion="gini",
    max_depth=3,
    min_samples_split=100,
    min_samples_leaf=100,
    random_state=12345,
)
decision_tree.fit(features, final_labels)
fig, ax = plt.subplots(figsize=(18, 9))
plot_tree(
    decision_tree,
    feature_names=feature_columns,
    class_names=[str(label) for label in decision_tree.classes_],
    filled=True,
    rounded=True,
    impurity=False,
    proportion=True,
    ax=ax,
    fontsize=9,
)
ax.set_title("用户细分决策树解释")
fig.tight_layout()
fig.savefig(OUTPUT_DIR / "用户细分决策树.png", dpi=180)
plt.close(fig)

print("客户数：", len(results))
print("最终各簇客户数：\n", cluster_counts)
print("复现完成，结果目录：", OUTPUT_DIR)