"""The shared look of the paper's figures, and where its assets are written.

Every figure is drawn after `apply`, which sets one font scale, and written by `save`, which keeps
one file naming convention. Font sizes are in points and widths in inches, at the manuscript's text
width; they are the values the figures in the submission were drawn at, not fresh choices.
"""

from pathlib import Path

OUTPUT = Path(__file__).resolve().parent / "output"

TEXT_WIDTH = 6.5        # inches, the manuscript's text width

FONT = 8                # axis labels, titles
TICK = 7                # tick labels
LEGEND = 7
ANNOTATION = 6.2        # in-axes notes

# The four nowcasting test cases, in the order the tables and figures show them.
CASE_LABEL = {"jena_summer_summer": "Jena (ss)", "jena_winter_summer": "Jena (ws)",
              "revs": "Revs", "beijing": "Beijing"}
CASE_COLOR = {"jena_summer_summer": "tomato", "jena_winter_summer": "seagreen",
              "revs": "steelblue", "beijing": "darkorange"}

# Where several models share a panel, each keeps one hue across every figure that shows it.
MODEL_COLOR = {"chronos2": "#d95f02", "tsicl": "#66a61e", "tirex2": "#e7298a",
               "tabpfn": "#1b9e77", "moirai1": "#7570b3"}


def apply():
    """Install the shared rcParams. Call before creating a figure."""
    import matplotlib.pyplot as plt

    plt.rcParams.update({"font.size": FONT})


def save(fig, name):
    """Write a figure to the asset directory as both PDF and PNG, and report its size."""
    OUTPUT.mkdir(parents=True, exist_ok=True)
    for extension in ("pdf", "png"):
        fig.savefig(OUTPUT / f"{name}.{extension}", dpi=300, bbox_inches="tight")
    box = fig.get_tightbbox(fig.canvas.get_renderer())
    print(f"{name}.{{pdf,png}}  {box.width:.2f} x {box.height:.2f} in")


def write(name, text):
    """Write a LaTeX fragment to the asset directory."""
    OUTPUT.mkdir(parents=True, exist_ok=True)
    path = OUTPUT / name
    path.write_text(text if text.endswith("\n") else text + "\n")
    print(f"{name}  {len(text.splitlines())} lines")
