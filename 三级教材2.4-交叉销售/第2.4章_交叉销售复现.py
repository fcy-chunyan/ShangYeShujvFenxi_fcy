from pathlib import Path
import importlib.util
import sys
import warnings
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
warnings.filterwarnings("ignore", category=FutureWarning)

SOURCE_DIR = Path(
    r"D:\商业数据分析\CDA教材资料2025\20260830 CDA教材资料2025\3《CDA 三级认证教材：敏捷数据挖掘》\2.4交叉销售（关联规则与序列模式）"
)
SCRIPT_DIR = SOURCE_DIR / "myscript"
OUTPUT_DIR = Path(__file__).resolve().parent / "复现结果"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False
sys.path.insert(0, str(SCRIPT_DIR))

def format_frozenset(value):
    if hasattr(value, "__iter__") and not isinstance(value, str):
        return " → ".join(sorted(str(item) for item in value))
    return str(value)

def format_sequence(value):
    if isinstance(value, tuple):
        parts = []
        for element in value:
            if isinstance(element, (set, frozenset, list, tuple)):
                parts.append("{" + ",".join(sorted(str(item) for item in element)) + "}")
            else:
                parts.append(str(element))
        return " → ".join(parts)
    if isinstance(value, list):
        return " → ".join(
            "{" + ",".join(sorted(str(item) for item in element)) + "}" 
            if isinstance(element, (set, frozenset, list, tuple)) else str(element)
            for element in value
        )
    return str(value)

def import_source_module(module_name, file_path):
    spec = importlib.util.spec_from_file_location(module_name, file_path)
    if spec is None or spec.loader is None:
        raise ImportError(f"无法加载教材脚本：{file_path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module

def run_apriori(data):
    print("\n【1. 自定义 Apriori 关联规则】")
    baskets = data.groupby("CSR_ID", sort=False)["PROD"].apply(list)
    apriori_module = import_source_module("教材_apriori", SCRIPT_DIR / "apriori.py")
    rules = apriori_module.arules(baskets.tolist(), min_support=0.02)
    rules["LHS"] = rules["LHS"].map(format_frozenset)
    rules["RHS"] = rules["RHS"].map(format_frozenset)
    rules = rules.sort_values(["support", "confidence", "lift"], ascending=False)
    rules.to_csv(OUTPUT_DIR / "关联规则_全部.csv", index=False, encoding="utf-8-sig")
    filtered = rules[(rules["confidence"] > 0.1) & (rules["lift"] > 1)].copy()
    filtered = filtered.sort_values("support", ascending=False)
    filtered.to_csv(OUTPUT_DIR / "关联规则_筛选.csv", index=False, encoding="utf-8-sig")
    fig, ax = plt.subplots(figsize=(7, 5))
    scatter = ax.scatter(filtered["lift"], filtered["support"], c=filtered["confidence"], cmap="binary", s=38)
    ax.set_xlabel("Lift")
    ax.set_ylabel("Support")
    ax.set_title("银行产品关联规则：Support / Lift / Confidence")
    fig.colorbar(scatter, ax=ax, label="Confidence")
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "关联规则_支持度提升度散点图.png", dpi=180)
    plt.close(fig)
    print("交易篮子数量：", len(baskets))
    print("全部规则：", len(rules), "；筛选规则：", len(filtered))

def run_apriori_all(data):
    print("\n【2. AprioriAll 序列模式】")
    apriori_all_module = import_source_module("教材_aprioriAll", SCRIPT_DIR / "aprioriAll.py")
    order_baskets = data.groupby(["OrderNumber", "CSR_ID"], sort=False)["PROD"].apply(list)
    customer_sequences = order_baskets.groupby(level=1, sort=False).apply(list)
    patterns = apriori_all_module.aprioriAll(customer_sequences.tolist(), min_support=0.1)
    patterns["sequence_text"] = patterns["sequence"].map(format_sequence)
    patterns = patterns[["sequence_text", "sequence", "support"]]
    patterns.to_csv(OUTPUT_DIR / "AprioriAll序列模式.csv", index=False, encoding="utf-8-sig")
    print("客户序列数量：", len(customer_sequences))
    print("最大频繁序列：", len(patterns))

def run_prefixspan(data):
    print("\n【3. PrefixSpan 序列模式】")
    prefix_module = import_source_module("教材_prefixspan", SCRIPT_DIR / "prefixspan.py")
    order_baskets = data.groupby(["OrderNumber", "CSR_ID"], sort=False)["PROD"].apply(list)
    customer_sequences = order_baskets.groupby(level=1, sort=False).apply(list)
    result = prefix_module.prefixSpan(prefix_module.SquencePattern([], 1e4), customer_sequences.tolist(), threshold=100)
    rows = []
    for pattern in result:
        rows.append({
            "sequence_text": " → ".join(
                "{" + ",".join(str(item) for item in element) + "}" if isinstance(element, list) and len(element) > 1
                else str(element[0]) if isinstance(element, list) and len(element) == 1
                else str(element)
                for element in pattern.squence
            ),
            "sequence": repr(pattern.squence),
            "support_count": pattern.support,
        })
    prefix_patterns = pd.DataFrame(rows)
    if not prefix_patterns.empty:
        prefix_patterns = prefix_patterns.sort_values("support_count", ascending=False).drop_duplicates("sequence")
    prefix_patterns.to_csv(OUTPUT_DIR / "PrefixSpan序列模式.csv", index=False, encoding="utf-8-sig")
    print("PrefixSpan 模式数量：", len(prefix_patterns))

def run_mlxtend(data):
    print("\n【4. mlxtend 现成包实现】")
    try:
        from mlxtend.preprocessing import TransactionEncoder
        from mlxtend.frequent_patterns import apriori, association_rules
    except ImportError:
        print("未安装 mlxtend；已跳过该可选实现。可运行 pip install mlxtend 后再执行。")
        return
    baskets = data.groupby("CSR_ID", sort=False)["PROD"].apply(list)
    encoder = TransactionEncoder()
    matrix = encoder.fit(baskets).transform(baskets)
    basket_frame = pd.DataFrame(matrix, columns=encoder.columns_)
    itemsets = apriori(basket_frame, min_support=0.01, use_colnames=True)
    itemsets.to_csv(OUTPUT_DIR / "mlxtend频繁项集.csv", index=False, encoding="utf-8-sig")
    rules = association_rules(itemsets, metric="lift", min_threshold=1)
    rules["antecedents"] = rules["antecedents"].map(lambda value: " → ".join(sorted(value)))
    rules["consequents"] = rules["consequents"].map(lambda value: " → ".join(sorted(value)))
    rules = rules[(rules["confidence"] > 0.1) & (rules["lift"] > 1)].sort_values("support", ascending=False)
    rules.to_csv(OUTPUT_DIR / "mlxtend关联规则_筛选.csv", index=False, encoding="utf-8-sig")
    caiwutong = rules[rules.apply(lambda row: "财务通" in row["antecedents"] or "财务通" in row["consequents"], axis=1)]
    caiwutong.to_csv(OUTPUT_DIR / "财务通相关mlxtend规则.csv", index=False, encoding="utf-8-sig")
    haoxiangdai = rules[rules["consequents"].str.contains("好享贷", na=False)]
    haoxiangdai.to_csv(OUTPUT_DIR / "推荐好享贷的mlxtend规则.csv", index=False, encoding="utf-8-sig")
    fig, ax = plt.subplots(figsize=(7, 5))
    scatter = ax.scatter(rules["lift"], rules["support"], c=rules["confidence"], cmap="binary", s=38)
    ax.set_xlabel("Lift")
    ax.set_ylabel("Support")
    ax.set_title("mlxtend 银行产品关联规则")
    fig.colorbar(scatter, ax=ax, label="Confidence")
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "mlxtend关联规则_散点图.png", dpi=180)
    plt.close(fig)
    print("频繁项集：", len(itemsets), "；筛选规则：", len(rules))

def main():
    data_path = SOURCE_DIR / "bank_prod_order.csv"
    data = pd.read_csv(data_path, encoding="gbk")
    print("源数据绝对路径：", data_path)
    print("源数据形状：", data.shape)
    run_apriori(data)
    run_apriori_all(data)
    run_prefixspan(data)
    run_mlxtend(data)
    print("\n复现结果目录：", OUTPUT_DIR)

if __name__ == "__main__":
    main()