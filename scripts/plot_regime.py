"""从已导出的无监督结果绘图：uv run --locked --with matplotlib python -m scripts.plot_regime"""

import json

import matplotlib
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from quant.config import REPORTS_DIR

METHODS = {"kmeans": "K-Means", "hierarchical": "层次聚类", "dbscan": "DBSCAN", "gmm": "GMM"}
COLORS = {"低波慢牛": "#147b71", "高波震荡": "#dc962f", "恐慌下跌": "#ab4361"}
OUTPUT = REPORTS_DIR / "regime_figures"


def save(fig, filename):
    fig.savefig(OUTPUT / filename, dpi=220, bbox_inches="tight", pad_inches=0.25)
    plt.close(fig)


def plot_elbow(report):
    # 两个指标的单位不同，分成两个小图，横轴共用相同的 K。
    curve = pd.DataFrame(report["elbow_curve"])
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), layout="constrained")
    for ax, field, title in zip(
        axes, ["sse", "silhouette"], ["簇内平方和 SSE", "轮廓系数"], strict=True
    ):
        ax.plot(curve.k, curve[field], "o-", color="#305992", linewidth=2)
        ax.axvline(3, color="#767e88", linestyle=":", zorder=0)
        ax.set(xticks=curve.k, xlabel="簇数 K", ylabel=title)
    fig.suptitle(f"K-Means 选取簇数  ·  训练期 {report['split']['train_days']} 个交易日")
    save(fig, "01_elbow.png")


def draw_states(ax, days, name, x_limits, y_limits):
    for label, color in COLORS.items():
        group = days[days.regime_label == label]
        ax.scatter(
            group.pca_x,
            group.pca_y,
            s=22,
            color=color,
            alpha=0.76,
            edgecolors="white",
            linewidths=0.3,
            label=label,
        )
    ax.set(
        xlabel="第一主成分（PC1）",
        ylabel="第二主成分（PC2）",
        xlim=x_limits,
        ylim=y_limits,
        aspect="equal",
    )
    ax.set_title(name, loc="left", weight="bold", pad=10)
    ax.axhline(0, linewidth=0.8, color="#909ba4", zorder=0)
    ax.axvline(0, linewidth=0.8, color="#909ba4", zorder=0)


def plot_projection(report):
    tables = {}
    for method in METHODS:
        filename = (
            "regime_daily.parquet" if method == "kmeans" else f"regime_daily_{method}.parquet"
        )
        tables[method] = pd.read_parquet(REPORTS_DIR / filename)

    # 四张单图共用轴范围，切换算法时同一交易日的位置保持一致。
    all_days = pd.concat(tables.values())

    def axis_limits(column):
        low, high = all_days[column].min(), all_days[column].max()
        padding = max((high - low) * 0.06, 0.1)
        return low - padding, high + padding

    x_limits = axis_limits("pca_x")
    y_limits = axis_limits("pca_y")
    split = report["split"]
    period = f"{split['test_start']} 至 {split['test_end']}  ·  {split['test_days']} 个交易日"
    overview, panels = plt.subplots(2, 2, figsize=(12, 9), layout="constrained")
    for panel, (method, name) in zip(panels.flat, METHODS.items(), strict=True):
        days = tables[method]
        fig, ax = plt.subplots(figsize=(8, 6.2), layout="constrained")
        fig.suptitle(f"{name} 市场状态分布", weight="bold")
        draw_states(ax, days, period, x_limits, y_limits)
        fig.legend(
            *ax.get_legend_handles_labels(), loc="outside lower center", ncols=3, frameon=False
        )
        save(fig, f"02_pca_{method}.png")
        draw_states(panel, days, name, x_limits, y_limits)

    overview.suptitle(f"四种算法的样本外市场状态  ·  {period}")
    overview.legend(
        *panels[0, 0].get_legend_handles_labels(),
        loc="outside lower center",
        ncols=3,
        frameon=False,
    )
    save(overview, "02_pca_states.png")


def plot_metrics(report):
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.3), layout="constrained")
    fields = [
        ("silhouette_score", "轮廓系数", ".3f"),
        ("avg_persistence_days", "平均连续交易日数", ".2f"),
        ("noise_ratio", "噪声占比（%）", ".1f"),
    ]
    for ax, (field, title, fmt) in zip(axes, fields, strict=True):
        values = pd.Series({name: report["methods"][key][field] for key, name in METHODS.items()})
        if field == "noise_ratio":
            values *= 100
        bars = ax.bar(values.index, values, color="#426e95", width=0.55)
        ax.bar_label(
            bars, labels=[format(v, fmt) if pd.notna(v) else "无定义" for v in values], padding=4
        )
        ax.set_title(title)
        ax.margins(y=0.2)
    fig.suptitle("样本外聚类比较")
    save(fig, "03_method_metrics.png")


def main():
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": [
                "Heiti TC",
                "PingFang SC",
                "Microsoft YaHei",
                "Noto Sans CJK SC",
                "DejaVu Sans",
            ],
            "axes.unicode_minus": False,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.axisbelow": True,
            "axes.grid": True,
            "grid.alpha": 0.15,
            "figure.titlesize": 17,
            "font.size": 11,
            "axes.labelsize": 12,
        }
    )
    OUTPUT.mkdir(exist_ok=True)
    report = json.loads((REPORTS_DIR / "regime_metrics.json").read_text(encoding="utf-8"))
    plot_elbow(report)
    plot_projection(report)
    plot_metrics(report)
    print(OUTPUT)


if __name__ == "__main__":
    main()
