"""复现教材 2.3 用户画像：PCA、因子分析、变量聚类、层次聚类与 K-means。"""
import importlib.util
from pathlib import Path
import warnings
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scipy.cluster.hierarchy as hierarchy
from scipy.spatial.distance import pdist
from fa_kit import FactorAnalysis
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA, SparsePCA
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import Binarizer, QuantileTransformer, StandardScaler
from sklearn.tree import DecisionTreeClassifier, plot_tree
warnings.filterwarnings("ignore", category=FutureWarning)
SOURCE_DIR = Path(
    r"D:\商业数据分析\CDA教材资料2025\20260830 CDA教材资料2025\3《CDA 三级认证教材：敏捷数据挖掘》\2.3用户画像（主成分、因子分析、变量聚类、层次聚类、kmeans聚类）"
)
OUTPUT_DIR = Path(__file__).resolve().parent / "复现结果"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

def save_scatter(x, y, labels, title, filename, x_label, y_label):
    fig, ax = plt.subplots(figsize=(8, 6))
    ax.scatter(x, y, color="#176B87", s=55, alpha=0.85)
    for x_value, y_value, label in zip(x, y, labels):
        ax.annotate(str(label), (x_value, y_value), xytext=(4, 4), textcoords="offset points", fontsize=9)
    ax.set(xlabel=x_label, ylabel=y_label, title=title)
    ax.grid(alpha=0.2)
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / filename, dpi=180)
    plt.close(fig)

def save_pca_summary(pca, filename):
    summary = pd.DataFrame({
        "主成分": [f"PC{i}" for i in range(1, len(pca.explained_variance_ratio_) + 1)],
        "解释方差": pca.explained_variance_,
        "解释方差比例": pca.explained_variance_ratio_,
        "累计解释方差比例": np.cumsum(pca.explained_variance_ratio_),
    })
    summary.to_csv(OUTPUT_DIR / filename, index=False, encoding="utf-8-sig")
    return summary

def run_loan_pca():
    print("\n【1. 贷款申请数据主成分分析】")
    raw_data = pd.read_csv(SOURCE_DIR / "Loan_aply.csv", encoding="gbk")
    features = raw_data.loc[:, "X1":]
    features.corr(method="pearson").to_csv(OUTPUT_DIR / "贷款指标Pearson相关系数.csv", encoding="utf-8-sig")
    scaled = StandardScaler().fit_transform(features)
    pca = PCA(n_components=min(5, features.shape[1])).fit(scaled)
    save_pca_summary(pca, "贷款数据PCA方差解释.csv")
    pd.DataFrame(pca.components_, columns=features.columns).to_csv(
        OUTPUT_DIR / "贷款数据主成分载荷.csv", index=False, encoding="utf-8-sig"
    )
    all_scores = pca.transform(scaled)
    pd.DataFrame(all_scores, columns=[f"PC{i}" for i in range(1, all_scores.shape[1] + 1)]).assign(
        ID=raw_data["ID"].to_numpy()
    ).to_csv(OUTPUT_DIR / "贷款数据主成分得分.csv", index=False, encoding="utf-8-sig")

    one_component = PCA(n_components=1).fit(scaled)
    score = one_component.transform(scaled).ravel()
    raw_data.assign(PCAScore=score).to_csv(OUTPUT_DIR / "贷款申请综合主成分评分.csv", index=False, encoding="utf-8-sig")
    print("前5个主成分累计解释方差：", round(float(pca.explained_variance_ratio_.sum()), 4))
    print("ID=1 第一主成分得分：", round(float(all_scores[0, 0]), 4))

def run_city_analysis():
    print("\n【2. 城市经济数据降维、变量聚类与层次聚类】")
    cities = pd.read_csv(SOURCE_DIR / "cities_10.csv", encoding="gbk")
    feature_columns = list(cities.loc[:, "X1":].columns)
    features = cities[feature_columns]
    features.corr(method="pearson").to_csv(OUTPUT_DIR / "城市指标Pearson相关系数.csv", encoding="utf-8-sig")
    scaled = StandardScaler().fit_transform(features)

    pca = PCA(n_components=2).fit(scaled)
    pca_scores = pd.DataFrame(pca.transform(scaled), columns=["Gross", "Avg"])
    save_pca_summary(pca, "城市PCA方差解释.csv")
    pd.DataFrame(pca.components_, index=["Gross", "Avg"], columns=feature_columns).to_csv(
        OUTPUT_DIR / "城市PCA主成分载荷.csv", encoding="utf-8-sig"
    )
    pca_result = pd.concat([cities.reset_index(drop=True), pca_scores], axis=1)
    pca_result.to_csv(OUTPUT_DIR / "城市PCA得分.csv", index=False, encoding="utf-8-sig")
    save_scatter(pca_result["Gross"], pca_result["Avg"], cities["AREA"], "城市标准化PCA得分", "城市PCA得分散点图.png", "Gross", "Avg")

    sparse_rows = []
    for alpha in np.arange(0.1, 1.0, 0.05):
        sparse_model = SparsePCA(n_components=2, alpha=float(alpha), random_state=0)
        sparse_model.fit(scaled)
        nonzero_count = int(np.count_nonzero(sparse_model.components_))
        sparse_rows.append({"alpha": round(float(alpha), 2), "非零载荷数": nonzero_count,
                            "超过每变量一个载荷的数量": nonzero_count - len(feature_columns)})
    pd.DataFrame(sparse_rows).to_csv(OUTPUT_DIR / "城市稀疏PCA_alpha选择.csv", index=False, encoding="utf-8-sig")
    sparse_model = SparsePCA(n_components=2, alpha=0.65, random_state=0).fit(scaled)
    sparse_scores = pd.DataFrame(sparse_model.transform(scaled), columns=["Gross", "Avg"])
    pd.DataFrame(sparse_model.components_, index=["Gross", "Avg"], columns=feature_columns).to_csv(
        OUTPUT_DIR / "城市稀疏PCA载荷.csv", encoding="utf-8-sig"
    )
    pd.concat([cities.reset_index(drop=True), sparse_scores], axis=1).to_csv(
        OUTPUT_DIR / "城市稀疏PCA得分.csv", index=False, encoding="utf-8-sig"
    )
    save_scatter(sparse_scores["Gross"], sparse_scores["Avg"], cities["AREA"], "城市稀疏PCA得分", "城市稀疏PCA得分散点图.png", "Gross", "Avg")

    factor_analysis = FactorAnalysis.load_data_samples(scaled, preproc_demean=True, preproc_scale=True)
    factor_analysis.extract_components()
    factor_analysis.find_comps_to_retain(method="top_n", num_keep=2)
    factor_analysis.rotate_components(method="varimax")
    factor_scores = np.asarray(factor_analysis.get_component_scores(scaled))
    factor_names = ["Gross", "Avg"]
    pd.DataFrame(factor_analysis.comps["rot"], index=feature_columns, columns=factor_names).to_csv(
        OUTPUT_DIR / "城市旋转因子载荷.csv", encoding="utf-8-sig"
    )
    city_factors = pd.concat(
        [cities.reset_index(drop=True), pd.DataFrame(factor_scores, columns=factor_names)], axis=1
    )
    city_factors.to_csv(OUTPUT_DIR / "城市因子得分.csv", index=False, encoding="utf-8-sig")
    save_scatter(city_factors["Gross"], city_factors["Avg"], cities["AREA"], "城市因子得分", "城市因子得分散点图.png", "Gross", "Avg")

    variable_selection_path = SOURCE_DIR / "myscript" / "varSelec.py"
    module_spec = importlib.util.spec_from_file_location("教材变量筛选", variable_selection_path)
    if module_spec is None or module_spec.loader is None:
        raise ImportError(f"无法加载教材变量筛选脚本：{variable_selection_path}")
    variable_selection_module = importlib.util.module_from_spec(module_spec)
    module_spec.loader.exec_module(variable_selection_module)
    selected_variables = variable_selection_module.var_select(features, k=2)
    selected_variables.to_csv(OUTPUT_DIR / "城市变量聚类筛选结果.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame({"保留变量": selected_variables.columns}).to_csv(
        OUTPUT_DIR / "城市变量聚类保留变量.csv", index=False, encoding="utf-8-sig"
    )

    distance = pdist(factor_scores, metric="euclidean")
    linkage_matrix = hierarchy.linkage(distance, method="ward")
    dendrogram = hierarchy.dendrogram(
        linkage_matrix, labels=cities["AREA"].astype(str).tolist(), no_plot=True
    )
    city_factors["树状图叶序"] = np.nan
    city_factors.loc[dendrogram["leaves"], "树状图叶序"] = np.arange(len(dendrogram["leaves"]))
    city_factors["聚类类别"] = hierarchy.cut_tree(linkage_matrix, n_clusters=2).ravel() + 1
    city_factors.to_csv(OUTPUT_DIR / "城市层次聚类结果.csv", index=False, encoding="utf-8-sig")
    cluster_centers = city_factors.groupby("聚类类别")[feature_columns].mean().T
    cluster_centers.to_csv(OUTPUT_DIR / "城市层次聚类簇中心.csv", encoding="utf-8-sig")

    fig, ax = plt.subplots(figsize=(9, 6))
    hierarchy.dendrogram(linkage_matrix, labels=cities["AREA"].astype(str).tolist(), ax=ax,
                         leaf_rotation=90, leaf_font_size=10)
    ax.set_title("城市因子得分 Ward 层次聚类")
    ax.set_ylabel("Ward 合并距离")
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "城市层次聚类树状图.png", dpi=180)
    plt.close(fig)
    print("变量聚类保留变量：", selected_variables.columns.tolist())
    print("城市聚类簇大小：\n", city_factors["聚类类别"].value_counts().sort_index().to_string())

def cluster_scores(data, name, chosen_k):
    rows = []
    models = {}
    max_k = min(11, len(data) - 1)
    for k in range(2, max_k + 1):
        model = KMeans(n_clusters=k, n_init=5, random_state=12345)
        labels = model.fit_predict(data)
        score = silhouette_score(data, labels, sample_size=min(2000, len(data)), random_state=12345)
        rows.append({"维度": name, "k": k, "簇内平方和": model.inertia_, "轮廓系数": score})
        models[k] = model
    score_table = pd.DataFrame(rows)
    score_table.to_csv(OUTPUT_DIR / f"{name}维度K值评估.csv", index=False, encoding="utf-8-sig")
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    axes[0].plot(score_table["k"], score_table["簇内平方和"], marker="o", color="#176B87")
    axes[0].set(xlabel="k", ylabel="SSD", title="簇内平方和")
    axes[1].plot(score_table["k"], score_table["轮廓系数"], marker="o", color="#D97941")
    axes[1].set(xlabel="k", ylabel="Silhouette", title="轮廓系数")
    for ax in axes:
        ax.grid(alpha=0.2)
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / f"{name}维度K值评估.png", dpi=180)
    plt.close(fig)
    return models[chosen_k]

def run_customer_segmentation():
    print("\n【3. 客户画像预处理、因子分析与 K-means 细分】")
    customer = pd.read_csv(SOURCE_DIR / "data_clust.csv", skipinitialspace=True)
    fill_columns = ["interested_travel", "computer_owner", "HH_adults_num"]
    fill_values = {column: customer[column].mode(dropna=True).iloc[0] for column in fill_columns}
    customer = customer.fillna(fill_values)
    customer["HH_has_children"] = customer["HH_has_children"].replace({"N": 0, "Y": 1}).fillna(0).astype(int)
    customer["interested_reading"] = customer["interested_reading"].replace({".": "0"}).astype(int)
    customer["interested_reading"] = Binarizer(threshold=1.5).fit_transform(customer[["interested_reading"]]).ravel().astype(int)

    interest_columns = ["interested_travel", "computer_owner", "interested_golf", "interested_gambling", "interested_reading"]
    customer["interest"] = customer[interest_columns].sum(axis=1) / len(interest_columns)
    customer = customer.drop(columns=interest_columns)
    continuous_columns = ["age", "home_value", "risk_score", "interested_sport", "HH_dieting",
                          "auto_member", "HH_grandparent", "HH_head_age", "loan_ratio"]
    categorical_columns = ["marital", "interest", "HH_adults_num"]
    discrete_columns = ["HH_has_children"]
    household_columns = ["age", "marital", "HH_adults_num", "home_value", "risk_score",
                         "HH_grandparent", "HH_head_age", "loan_ratio"]
    hobby_columns = ["HH_dieting", "auto_member", "interest", "interested_sport"]

    quantile = QuantileTransformer(
        n_quantiles=min(100, len(customer)), output_distribution="normal", random_state=12345
    )
    continuous_values = quantile.fit_transform(customer[continuous_columns])
    scaler = StandardScaler()
    categorical_values = scaler.fit_transform(customer[categorical_columns])
    model_data = pd.DataFrame(
        np.column_stack([continuous_values, categorical_values, customer[discrete_columns].to_numpy()]),
        columns=continuous_columns + categorical_columns + discrete_columns,
    )
    model_data.to_csv(OUTPUT_DIR / "客户画像聚类输入特征.csv", index=False, encoding="utf-8-sig")

    pca_hh = PCA().fit(model_data[household_columns])
    pca_hobby = PCA().fit(model_data[hobby_columns])
    save_pca_summary(pca_hh, "家庭属性PCA方差解释.csv")
    save_pca_summary(pca_hobby, "兴趣偏好PCA方差解释.csv")

    fa_household = FactorAnalysis.load_data_samples(
        model_data[household_columns].to_numpy(), preproc_demean=True, preproc_scale=True
    )
    fa_household.extract_components()
    fa_household.find_comps_to_retain(method="top_n", num_keep=4)
    fa_household.rotate_components(method="varimax")
    household_names = ["life_circle", "finance", "HH_size", "risk"]
    household_scores = np.dot(model_data[household_columns], fa_household.comps["rot"])
    pd.DataFrame(fa_household.comps["rot"], index=household_columns, columns=household_names).to_csv(
        OUTPUT_DIR / "家庭属性旋转因子载荷.csv", encoding="utf-8-sig"
    )
    household_scores = pd.DataFrame(household_scores, columns=household_names)
    household_scores.to_csv(OUTPUT_DIR / "家庭属性因子得分.csv", index=False, encoding="utf-8-sig")

    fa_hobby = FactorAnalysis.load_data_samples(
        model_data[hobby_columns].to_numpy(), preproc_demean=True, preproc_scale=True
    )
    fa_hobby.extract_components()
    fa_hobby.find_comps_to_retain(method="top_n", num_keep=3)
    fa_hobby.rotate_components(method="varimax")
    hobby_names = ["sports", "health", "leisure"]
    hobby_scores = np.dot(model_data[hobby_columns], fa_hobby.comps["rot"])
    pd.DataFrame(fa_hobby.comps["rot"], index=hobby_columns, columns=hobby_names).to_csv(
        OUTPUT_DIR / "兴趣偏好旋转因子载荷.csv", encoding="utf-8-sig"
    )
    hobby_scores = pd.DataFrame(hobby_scores, columns=hobby_names)
    hobby_scores.to_csv(OUTPUT_DIR / "兴趣偏好因子得分.csv", index=False, encoding="utf-8-sig")

    household_scaled = StandardScaler().fit_transform(household_scores)
    hobby_scaled = StandardScaler().fit_transform(hobby_scores)
    household_model = cluster_scores(household_scaled, "家庭属性", chosen_k=3)
    hobby_model = cluster_scores(hobby_scaled, "兴趣偏好", chosen_k=2)
    clusters = customer.copy()
    clusters["hh"] = household_model.labels_
    clusters["hb"] = hobby_model.labels_
    clusters.to_csv(OUTPUT_DIR / "客户画像Kmeans分群结果.csv", index=False, encoding="utf-8-sig")

    for group_column, columns, label in [
        ("hh", household_columns, "家庭属性"),
        ("hb", hobby_columns, "兴趣偏好"),
    ]:
        tree_model = DecisionTreeClassifier(random_state=12345, max_depth=3, min_samples_leaf=100)
        tree_model.fit(customer[columns], clusters[group_column])
        importance = pd.Series(tree_model.feature_importances_, index=columns, name="重要性")
        importance.sort_values(ascending=False).to_csv(
            OUTPUT_DIR / f"{label}分群决策树特征重要性.csv", encoding="utf-8-sig"
        )
        fig, ax = plt.subplots(figsize=(15, 8))
        plot_tree(tree_model, feature_names=columns, class_names=[str(c) for c in tree_model.classes_],
                  filled=True, rounded=True, impurity=False, proportion=True, ax=ax, fontsize=8)
        ax.set_title(f"{label} K-means分群决策树解释")
        fig.tight_layout()
        fig.savefig(OUTPUT_DIR / f"{label}分群决策树.png", dpi=180)
        plt.close(fig)

    cluster_counts = clusters.groupby(["hh", "hb"]).size().rename("客户数").reset_index()
    cluster_counts.to_csv(OUTPUT_DIR / "家庭属性与兴趣偏好交叉分群人数.csv", index=False, encoding="utf-8-sig")
    profile_columns = [column for column in customer.columns if column != "HH_has_children"]
    profile = clusters.groupby(["hh", "hb"])[profile_columns].mean()
    profile.to_csv(OUTPUT_DIR / "家庭属性与兴趣偏好交叉分群画像.csv", encoding="utf-8-sig")
    print("客户总数：", len(customer))
    print("家庭属性各簇人数：\n", clusters["hh"].value_counts().sort_index().to_string())
    print("兴趣偏好各簇人数：\n", clusters["hb"].value_counts().sort_index().to_string())

def main():
    if not SOURCE_DIR.is_dir():
        raise FileNotFoundError(f"找不到教材源目录：{SOURCE_DIR}")
    run_loan_pca()
    run_city_analysis()
    run_customer_segmentation()
    print("\n全部复现完成，结果目录：", OUTPUT_DIR)

if __name__ == "__main__":
    main()