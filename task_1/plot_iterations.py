"""График к опыту 8. Источники — две таблицы iterations.csv из этой папки."""
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd


ROOT = Path(__file__).resolve().parent


def main():
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.7))
    fig.subplots_adjust(left=.065, right=.97, top=.74, bottom=.18, wspace=.23)
    for folder, model, color, marker in [
        ("resnet18", "ResNet-18", "#12629c", "o"),
        ("vit", "ViT-Tiny", "#ba4c21", "s"),
    ]:
        rows = pd.read_csv(ROOT / folder / "results" / "iterations.csv")
        # Раунд 0 — полная сеть для того же сида.
        base = rows[rows["round"] == 0].set_index("seed")
        rows["delta"] = 100 * (rows.test_accuracy - rows.seed.map(base.test_accuracy))
        rows["cost"] = 100 * rows.macs / rows.seed.map(base.macs)
        means = rows.groupby("round")[["delta", "cost"]].mean()
        for ax, metric in zip(axes, ["delta", "cost"]):
            ax.plot(means.index, means[metric], color=color, marker=marker,
                    lw=2.2, ms=6, label=model)

    for ax, title in zip(axes, ["Изменение точности, п.п.", "Доля исходных MACs, %"]):
        ax.set_title(title, fontsize=12, loc="left", fontweight="bold", pad=12)
        ax.set_xticks(range(6))
        ax.set_xlabel("Раунд", labelpad=6)
        ax.set_axisbelow(True)
        ax.grid(axis="y", color="#dce3eb")
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0, pad=5, colors="#38495a")
    axes[0].set(ylim=(-4.15, .2), yticks=range(-4, 1))
    axes[1].set(ylim=(0, 105), yticks=range(0, 101, 20))
    fig.legend(*axes[0].get_legend_handles_labels(), loc="upper center", ncol=2,
               frameon=False, fontsize=11, bbox_to_anchor=(.5, 1))
    fig.savefig(ROOT / "iterations.png", dpi=170, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    main()
