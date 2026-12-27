"""Consistent typography and tables for notebook outputs."""

import matplotlib.pyplot as plt
from IPython.display import HTML, display
from tabulate import tabulate

ink, teal, orange = "#18344a", "#087e83", "#d95d28"


def set_style():
    plt.rcParams.update(
        {
            "figure.dpi": 112,
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "font.size": 10,
            "text.color": ink,
            "axes.labelcolor": ink,
            "axes.titleweight": "bold",
            "axes.titlepad": 10,
            "axes.titlesize": 11,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.edgecolor": "#becbd2",
            "xtick.color": "#496273",
            "ytick.color": "#496273",
            "axes.axisbelow": True,
            "grid.color": "#e6eef1",
            "legend.frameon": False,
            "legend.fontsize": 9,
        }
    )


def show_table(headers, rows, precision=3, highlight=None, disable_numparse=False):
    html = tabulate(
        rows,
        headers=headers,
        tablefmt="html",
        floatfmt=f"z.{precision}f",
        intfmt=",",
        disable_numparse=disable_numparse,
    )
    html = html.replace("<table>", '<table style="font-variant-numeric:tabular-nums">')
    html = html.replace('style="text-align:', 'style="padding:7px 16px;text-align:')
    html = html.replace("<thead>", '<thead style="background:#18344a;color:white">')
    if highlight is not None:
        lines = html.splitlines()
        index = [i for i, line in enumerate(lines) if "<td" in line][highlight]
        lines[index] = lines[index].replace(
            "<tr>", '<tr style="background:#d9f3ef;color:#114b50;font-weight:bold">'
        )
        html = "\n".join(lines)
    display(HTML(html))
