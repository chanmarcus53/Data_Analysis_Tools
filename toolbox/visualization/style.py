import os

import matplotlib.pyplot as plt
import seaborn as sns

from toolbox.logger import get_logger

logger = get_logger(__name__)

BASE_PALETTE = [
    "#4C72B0", "#DD8452", "#55A868", "#C44E52", "#8172B3",
    "#937860", "#DA8BC3", "#8C8C8C", "#CCB974", "#64B5CD",
]

VALID_BACKENDS = ("static", "interactive")
EXTENSIONS = {"static": "png", "interactive": "html"}

def check_backend(backend):
    if backend not in VALID_BACKENDS:
        raise ValueError(f"Backend must be one of {VALID_BACKENDS}, got '{backend}'")


def apply_style():
    sns.set_theme(
        context="notebook",
        style="darkgrid",
        palette=BASE_PALETTE,   # use the toolbox palette so charts match
        font="sans-serif",
        font_scale=1,
        color_codes=True,
    )
    plt.rcParams.update({
        "figure.figsize": (8, 5),
        "font.size": 12,
        "axes.grid": True,
    })


def get_palette(n):
    if not isinstance(n, int) or n <= 0:
        raise ValueError("n must be a positive integer")
    return [BASE_PALETTE[i % len(BASE_PALETTE)] for i in range(n)]


def save_figure(fig, backend, output_dir, filename):
    if backend not in VALID_BACKENDS:
        raise ValueError(f"Backend must be one of {VALID_BACKENDS}, got '{backend}'")

    os.makedirs(output_dir, exist_ok=True)
    path = os.path.join(output_dir, f"{filename}.{EXTENSIONS[backend]}")

    if backend == "static":
        fig.savefig(path, bbox_inches="tight")
    else:
        fig.write_html(path)

    logger.info(f"Figure saved to {path}")
    return path


def finish(fig, backend, output_dir, filename, default_name):
    save_figure(fig, backend, output_dir, filename or default_name)
    return fig