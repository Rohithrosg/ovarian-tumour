"""Fig. 1 of the paper: pipeline overview. Research prototype. Not a medical diagnosis."""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

from src import config as C

BOXES = [
    ("Clinical data\n349 patients\n48 features", "#dbeafe"),
    ("Split\n279 development\n70 hold-out", "#dbeafe"),
    ("Models\nDNN, RF, SVM,\nXGBoost\n5x5 CV + hold-out", "#e0e7ff"),
    ("Explain\nSHAP + NEU\nmissing-data check", "#fef3c7"),
    ("Uncertainty\n25 bagged XGBoost\np, s, tau, s_max", "#fef3c7"),
    ("Output\nLOW · HIGH ·\nFurther evaluation", "#dcfce7"),
]


def pipeline_figure(path=None):
    fig, ax = plt.subplots(figsize=(11, 2.4))
    ax.set_xlim(0, 11.6)
    ax.set_ylim(0, 2.4)
    ax.axis("off")
    for i, (txt, col) in enumerate(BOXES):
        x = 0.1 + i * 1.92
        ax.add_patch(FancyBboxPatch((x, 0.55), 1.6, 1.3, boxstyle="round,pad=0.03",
                                    fc=col, ec="#334155", lw=1))
        ax.text(x + 0.8, 1.2, txt, ha="center", va="center", fontsize=8)
        if i < len(BOXES) - 1:
            ax.annotate("", xy=(x + 1.9, 1.2), xytext=(x + 1.64, 1.2),
                        arrowprops=dict(arrowstyle="->", color="#334155"))
    ax.text(5.8, 0.18, "Label audit and label-noise test run on the development set. "
            + C.DISCLAIMER, ha="center", fontsize=7.5, color="#475569")
    path = path or C.FIGURES_DIR / "fig1_pipeline.png"
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return path


if __name__ == "__main__":
    print(pipeline_figure())
