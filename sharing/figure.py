"""Build the two panels of Figure 4 from the 48 recorded evaluations.

Use --lang en or --lang zh. Optional --cjk /path/to/a/CJK.otf specifies
a Chinese font. No fonts are distributed with this script.
"""
import argparse
import csv
from pathlib import Path
import tempfile

import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
from matplotlib.lines import Line2D
from matplotlib.font_manager import FontProperties, fontManager

DEFAULT = Path(__file__).resolve().parent / "data" / "paths.csv"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=DEFAULT)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--lang", choices=["en", "zh"], default="en")
    parser.add_argument("--cjk", type=Path)
    parser.add_argument("--check-layout", action="store_true",
                        help="Use an installed audit_panel_alignment module")
    parser.add_argument("--axis-font", default="Times New Roman",
                        help="An installed family. Use Times New Roman for the manuscript.")
    args = parser.parse_args()
    out = args.output / args.lang
    out.mkdir(exist_ok=True, parents=True)
    en = args.lang == "en"
    installed = {f.name for f in fontManager.ttflist}
    sans = "Arial" if "Arial" in installed else "DejaVu Sans"
    serif = args.axis_font
    if serif not in installed:
        raise SystemExit("Missing axis font: " + serif + ". Install it or explicitly pass --axis-font for a preview.")
    if serif not in installed:
        serif = "DejaVu Serif"
    heading = "Comic Sans MS" if "Comic Sans MS" in installed else sans
    mpl.rcParams.update({"pdf.fonttype": 42, "ps.fonttype": 42, "svg.fonttype": "none",
                         "svg.hashsalt": "RWP-sharing", "font.family": sans, "font.size": 7.6,
                         "axes.linewidth": .6, "text.color": "#202432",
                         "axes.labelcolor": "#202432", "xtick.color": "#202432",
                         "ytick.color": "#202432", "xtick.major.size": 2.2,
                         "ytick.major.size": 0, "xtick.major.width": .55,
                         "figure.dpi": 144, "savefig.dpi": 600, "axes.unicode_minus": False})
    with args.input.open(encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    if len(rows) != 48:
        raise ValueError("Expected four 12-point paths")
    with tempfile.TemporaryDirectory() as td:
        def text(a, b):
            return a if en else b

        def font(size, bold=False, title=False):
            if en:
                return FontProperties(family=heading if title else sans, size=size,
                                      weight="bold" if bold else "normal")
            if args.cjk:
                return FontProperties(fname=str(args.cjk), size=size)
            weight = "Medium" if bold else "Light"
            ttc = Path("/System/Library/Fonts") / f"STHeiti {weight}.ttc"
            if not ttc.is_file():
                raise ValueError("Please specify --cjk with a local Chinese font")
            path = Path(td) / f"{weight}.ttf"
            if not path.exists():
                from fontTools.ttLib import TTCollection
                faces = TTCollection(ttc)
                next(f for f in faces.fonts if f["name"].getDebugName(6) ==
                     "STHeitiSC-" + weight).save(path)
            return FontProperties(fname=str(path), size=size)

        def axis_font():
            if en:
                return FontProperties(family=serif, size=8.55)
            original = font(8)
            fontManager.addfont(original.get_file())
            return FontProperties(family=[serif, original.get_name()], size=8)
        width, height = 510, 162
        fig, axes = plt.subplots(1, 2, figsize=(width / 72, height / 72))
        left, gap, right = 34, 51, 10
        pw = (width - left - gap - right) / 2
        fig.subplots_adjust(left=left / width, right=1 - right / width,
                            top=119 / height, bottom=26 / height, wspace=gap / pw)
        titles = text(["A.  Gray replacement", "B.  Image omission"],
                      ["A.  灰图替换", "B.  移除图像"])
        ends = [("#235C9D", "o", "#235C9D", 4.4), ("#994706", "s", "white", 4.35)]
        for j, (ax, ref) in enumerate(zip(axes, ("gray", "noimage"))):
            ax.set_gid("AB"[j])
            ax.set_xlim(0, 40)
            ax.set_xticks(range(0, 41, 5))
            ax.set_ylim((52, 57.5) if j == 0 else (70, 78))
            ax.set_yticks(range(52, 58) if j == 0 else range(70, 79, 2))
            ax.tick_params(axis="y", labelsize=7.6, pad=3.5)
            ax.tick_params(axis="x", labelsize=7.6, pad=2)
            for tick in [*ax.get_xticklabels(), *ax.get_yticklabels()]:
                tick.set_fontproperties(FontProperties(family=serif, size=8.2))
            ax.set_xlabel(text("Restoration error (%)", "恢复误差（%）"),
                          fontproperties=axis_font(), labelpad=2)
            ax.set_ylabel(text("Fit error (%)", "拟合误差（%）"),
                          fontproperties=axis_font(), labelpad=3)
            ax.set_axisbelow(True)
            ax.grid(axis="y", color="#dde4e9", linewidth=.5)
            for edge in ("right", "top"):
                ax.spines[edge].set_visible(False)
            for edge in ("bottom", "left"):
                ax.spines[edge].set_color("#8b9aab")
            start = j * 259
            stripe = FancyBboxPatch(((start + .8) / width, 145.5 / height),
                                    249.6 / width, 15.6 / height,
                                    boxstyle="round,pad=0,rounding_size=0.004",
                                    transform=fig.transFigure, linewidth=0,
                                    facecolor=["#EAF3FF", "#E6F6EE"][j])
            fig.add_artist(stripe)
            fig.text((start + 6.2) / width, 153.5 / height, titles[j],
                     fontproperties=font(9.25, True, True), ha="left", va="center")
            for sel in ("alt", "somp"):
                data = sorted([r for r in rows if r["selection"] == sel and r["ref"] == ref],
                              key=lambda r: int(r["step"]))
                if [int(r["step"]) for r in data] != list(range(12)):
                    raise ValueError(f"Incomplete path for {ref} {sel}")
                x = [float(r["worst"]) for r in data]
                y = [float(r["fit"]) for r in data]
                tone = "#334A61" if sel == "alt" else "#256950"
                line = "-" if sel == "alt" else (0, (3, 1.65))
                ax.plot(x, y, color=tone, linewidth=1.05, ls=line, zorder=2)
                ax.scatter(x[1:-1], y[1:-1], s=6, edgecolors="none",
                           facecolors=tone, zorder=3)
                for pos, (color, marker, fill, size) in zip((0, -1), ends):
                    ax.plot(x[pos], y[pos], marker=marker, markersize=size,
                            markeredgewidth=1, markerfacecolor=fill,
                            markeredgecolor=color, linestyle="none", zorder=4)
                label = text("Alternating OMP", "交替 OMP") if sel == "alt" else "SOMP"
                xy = [(9.5, 54.42), (21, 55.5)] if j == 0 else [(10, 72.88), (22, 75.1)]
                ax.text(*xy[sel == "somp"], label, color=tone, va="center", ha="center",
                        fontproperties=font(7.75, True))
            handles = [Line2D([], [], color=c, marker=m, markersize=s,
                              markerfacecolor=f, markeredgewidth=1, linewidth=0)
                       for c, m, f, s in ends]
            legend = fig.legend(handles, text(["Separate", "Joint"], ["分列拟合", "联合拟合"]),
                                loc="center", bbox_to_anchor=((start + 129) / width, 134 / height),
                                prop=font(8.15, True), ncol=2, handlelength=1,
                                handletextpad=.42, columnspacing=2.8, frameon=False, borderpad=.2)
            for t, (color, *_) in zip(legend.get_texts(), ends):
                t.set_color(color)
        fig.canvas.draw()
        if args.check_layout:
            from audit_panel_alignment import require_matplotlib_panel_alignment
            require_matplotlib_panel_alignment(
                fig, axes=axes, panel_ids=["A", "B"],
                json_out=out / "Sharing.alignment.json", overlay_svg=out / "Sharing.alignment.svg")
        fig.savefig(out / "Sharing.pdf", metadata={"Creator": "RWP-MSA", "CreationDate": None})
        fig.savefig(out / "Sharing.svg", metadata={"Date": None})
        fig.savefig(out / "Sharing.png", dpi=300)
        plt.close(fig)


if __name__ == "__main__":
    main()
