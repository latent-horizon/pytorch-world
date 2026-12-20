import ast
import collections
import csv
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "paper" / "figures"
EXP = ROOT / "experiments"

SET2 = ["#66c2a5", "#fc8d62", "#8da0cb", "#e78ac3", "#a6d854", "#ffd92f", "#e5c494", "#b3b3b3"]
GREEN, ORANGE, BLUE, PINK, LIME, YELLOW, TAN, GRAY = SET2
INK = "#262626"
MUTED = "#6b6b6b"
GRID = "#e6e6e6"
EDGE = "#3a3a3a"
TEXTWIDTH = 5.5

mpl.rcParams.update(
    {
        "font.family": "serif",
        "font.serif": ["Times New Roman", "Times", "Nimbus Roman", "DejaVu Serif"],
        "mathtext.fontset": "stix",
        "font.size": 7.5,
        "axes.titlesize": 8,
        "axes.labelsize": 7.5,
        "xtick.labelsize": 7,
        "ytick.labelsize": 7,
        "legend.fontsize": 7,
        "axes.edgecolor": MUTED,
        "axes.labelcolor": INK,
        "axes.linewidth": 0.6,
        "xtick.color": MUTED,
        "ytick.color": MUTED,
        "xtick.labelcolor": INK,
        "ytick.labelcolor": INK,
        "xtick.major.width": 0.6,
        "ytick.major.width": 0.6,
        "xtick.major.size": 2.5,
        "ytick.major.size": 2.5,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.color": GRID,
        "grid.linewidth": 0.5,
        "axes.axisbelow": True,
        "legend.frameon": False,
        "pdf.fonttype": 42,
        "savefig.bbox": "tight",
        "savefig.pad_inches": 0.02,
    }
)

SEQUENTIAL = LinearSegmentedColormap.from_list("set2_green", ["#ffffff", "#d3eee5", GREEN, "#2f7f68", "#164237"])


def save(fig, name):
    fig.savefig(OUT / f"{name}.pdf")
    plt.close(fig)


def label_panel(ax, letter, title):
    ax.set_title(f"({letter}) {title}", loc="left", fontsize=8, color=INK, pad=6)


def read_csv(path):
    with open(path) as handle:
        return list(csv.DictReader(handle))


def code_lines(path):
    source = path.read_text()
    tree = ast.parse(source)
    docstring_lines = set()
    for node in ast.walk(tree):
        if isinstance(node, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)) and node.body:
            first = node.body[0]
            is_docstring = isinstance(first, ast.Expr) and isinstance(getattr(first, "value", None), ast.Constant)
            if is_docstring and isinstance(first.value.value, str):
                docstring_lines.update(range(first.lineno, first.end_lineno + 1))
    count = 0
    for number, line in enumerate(source.splitlines(), start=1):
        stripped = line.strip()
        if stripped and not stripped.startswith("#") and number not in docstring_lines:
            count += 1
    return count


MODEL_FILES = {
    "LeJEPA": ("jepa", "_lejepa.py"),
    "I-JEPA": ("jepa", "_ijepa.py"),
    "V-JEPA": ("jepa", "_vjepa.py"),
    "LeWM": ("jepa", "_lewm.py"),
    "LpWM": ("jepa", "_lpwm.py"),
    "DINO-WM": ("dino", "_dinowm.py"),
    "LeVJEPA": ("jepa", "_levjepa.py"),
    "Var. JEPA": ("jepa", "_varjepa.py"),
    "H-JEPA": ("jepa", "_hjepa.py"),
    "CF-JEPA": ("jepa", "_cfjepa.py"),
    "VL-JEPA": ("jepa", "_vljepa.py"),
    "PLDM": ("jepa", "_pldm.py"),
    "RegJEPA": ("jepa", "_svreg.py"),
    "Flow-JEPA": ("jepa", "_flowjepa.py"),
    "RoboJEPA": ("jepa", "_robojepa.py"),
    "HWM": ("jepa", "_hwm.py"),
    "V-JEPA 2.1": ("jepa", "_vjepa21.py"),
    "AdaJEPA": ("jepa", "_adajepa.py"),
    "DINOv2": ("dino", "_dinov2.py"),
    "VLA-JEPA": ("jepa", "_vlajepa.py"),
    "Causal-JEPA": ("jepa", "_causaljepa.py"),
    "TD-JEPA": ("jepa", "_tdjepa.py"),
    "TD-MPC2": ("tdmpc", "_tdmpc2.py"),
    "DreamerV3": ("dreamer", "_dreamerv3.py"),
    "LeWAM": ("jepa", "_lewam.py"),
    "DreamZero": ("wam", "_dreamzero.py"),
}
FAMILY_COLORS = {"jepa": GREEN, "dino": ORANGE, "tdmpc": BLUE, "dreamer": PINK, "wam": LIME}
FAMILY_NAMES = {"jepa": "JEPA", "dino": "DINO", "tdmpc": "TD-MPC", "dreamer": "Dreamer", "wam": "WAM"}


def figure_library():
    from torch_world.envs import list_envs

    specs = list_envs()
    backend_names = {
        "robocasa": "RoboCasa",
        "ocbench": "OCBench",
        "torch": "PyTorch (built-in)",
        "mujoco": "MuJoCo",
        "dmcontrol": "DM Control",
        "ogbench": "OGBench",
        "maniskill": "ManiSkill",
        "metaworld": "Meta-World",
        "myosuite": "MyoSuite",
        "isaaclab": "Isaac Lab",
        "newton": "Newton",
    }
    categories = ["manipulation", "control", "navigation", "games", "puzzles"]
    category_colors = dict(zip(categories, [GREEN, ORANGE, BLUE, PINK, LIME]))
    counts = collections.Counter((spec.backend, spec.category) for spec in specs)
    backends = sorted(backend_names, key=lambda b: sum(counts[(b, c)] for c in categories))

    lines = {
        name: code_lines(ROOT / "torch_world" / "models" / fam / file) for name, (fam, file) in MODEL_FILES.items()
    }
    order = sorted(lines, key=lines.get)

    fig, (left, right) = plt.subplots(1, 2, figsize=(TEXTWIDTH, 2.8), gridspec_kw={"width_ratios": [1, 1.05]})

    y = np.arange(len(backends))
    start = np.zeros(len(backends))
    for category in categories:
        widths = np.array([counts[(b, category)] for b in backends])
        left.barh(
            y,
            widths,
            left=start,
            height=0.66,
            color=category_colors[category],
            edgecolor="white",
            linewidth=0.8,
            label=category,
        )
        start += widths
    for index, total in enumerate(start):
        left.text(total + 0.8, index, f"{int(total)}", va="center", fontsize=6.5, color=INK)
    left.set_yticks(y, [backend_names[b] for b in backends])
    left.set_xlabel("registered environments")
    left.set_xlim(0, max(start) * 1.13)
    left.grid(axis="y", visible=False)
    left.tick_params(axis="y", length=0)
    left.legend(loc="lower right", handlelength=0.9, handleheight=0.9, borderaxespad=0.2, title=None)
    label_panel(left, "a", f"{len(specs)} environments over {len(backend_names)} back-ends")

    y = np.arange(len(order))
    colors = [FAMILY_COLORS[MODEL_FILES[name][0]] for name in order]
    right.barh(y, [lines[n] for n in order], height=0.68, color=colors, edgecolor=EDGE, linewidth=0.35)
    for index, name in enumerate(order):
        right.text(lines[name] + 6, index, str(lines[name]), va="center", fontsize=6, color=INK)
    right.set_yticks(y, order, fontsize=6.3)
    right.set_xlabel("lines of code (no blanks, comments or docstrings)")
    right.set_xlim(0, max(lines.values()) * 1.15)
    right.grid(axis="y", visible=False)
    right.tick_params(axis="y", length=0)
    handles = [
        mpl.patches.Patch(facecolor=FAMILY_COLORS[f], edgecolor=EDGE, linewidth=0.35, label=FAMILY_NAMES[f])
        for f in FAMILY_COLORS
    ]
    right.legend(handles=handles, loc="lower right", handlelength=0.9, handleheight=0.9, borderaxespad=0.2)
    median = int(np.median(list(lines.values())))
    right.axvline(median, color=MUTED, linewidth=0.6, linestyle=(0, (2, 2)), zorder=0)
    right.text(median + 6, len(order) - 0.4, f"median {median}", fontsize=6, color=MUTED, va="center")
    label_panel(right, "b", f"{len(order)} model files")
    fig.tight_layout(w_pad=1.5)
    save(fig, "library")
    return {"envs": len(specs), "median_lines": median, "models": len(order)}


TWO_ROOMS = [
    ("PLDM", 1.00, (0.89, 1.00), 0.88, (0.72, 0.95), 23, GREEN, "o"),
    ("DINO-WM", 0.97, (0.84, 0.99), 0.28, (0.16, 0.45), 17300, ORANGE, "s"),
    ("V-JEPA 2-AC", 0.88, (0.72, 0.95), 0.44, (0.28, 0.61), 41800, BLUE, "D"),
    ("LeWM", 0.78, (0.61, 0.89), 0.34, (0.20, 0.52), 1220, PINK, "^"),
    ("TD-MPC2", 0.19, (0.09, 0.35), 0.00, (0.00, 0.11), 14, LIME, "v"),
    ("random", 0.56, (0.39, 0.72), 0.03, (0.01, 0.16), None, GRAY, "X"),
]


def dot_with_interval(ax, x, y, low, high, color, marker, size=5.2):
    ax.plot([low, high], [y, y], color=EDGE, linewidth=0.9, solid_capstyle="round", zorder=2)
    ax.plot(
        [x],
        [y],
        marker=marker,
        markersize=size,
        color=color,
        markeredgecolor=EDGE,
        markeredgewidth=0.6,
        linestyle="none",
        zorder=3,
    )


def figure_two_rooms():
    fig, axes = plt.subplots(1, 3, figsize=(TEXTWIDTH, 1.9), sharey=True, gridspec_kw={"width_ratios": [1, 1, 0.85]})
    y = np.arange(len(TWO_ROOMS))[::-1]
    for ax, column, title, letter in [(axes[0], 1, "same room", "a"), (axes[1], 3, "other room", "b")]:
        floor = TWO_ROOMS[-1][column]
        ax.axvspan(0, floor, color=GRAY, alpha=0.18, linewidth=0, zorder=0)
        for row, yy in zip(TWO_ROOMS, y):
            dot_with_interval(ax, row[column], yy, *row[column + 1], row[6], row[7])
            ax.text(row[column + 1][1] + 0.03, yy, f"{row[column]:.0%}", va="center", fontsize=6.3, color=INK)
        ax.set_xlim(0, 1.18)
        ax.set_xticks([0, 0.25, 0.5, 0.75, 1.0], ["0", "25", "50", "75", "100"])
        ax.set_xlabel(r"success (%) with 95% Wilson interval")
        ax.grid(axis="y", visible=False)
        label_panel(ax, letter, title)
    axes[0].set_yticks(y, [row[0] for row in TWO_ROOMS])
    axes[0].tick_params(axis="y", length=0)
    ax = axes[2]
    for row, yy in zip(TWO_ROOMS, y):
        if row[5] is None:
            continue
        ax.plot([10, row[5]], [yy, yy], color=row[6], linewidth=3.2, solid_capstyle="butt", zorder=2)
        ax.plot(
            [row[5]],
            [yy],
            marker=row[7],
            markersize=5.2,
            color=row[6],
            markeredgecolor=EDGE,
            markeredgewidth=0.6,
            zorder=3,
        )
        ax.text(row[5] * 1.6, yy, f"{row[5]:,}", va="center", fontsize=6.3, color=INK)
    ax.set_xscale("log")
    ax.set_xlim(10, 4e5)
    ax.set_xlabel("planning time per step (ms, log)")
    ax.grid(axis="y", visible=False)
    ax.tick_params(axis="y", length=0)
    label_panel(ax, "c", "planning cost")
    fig.tight_layout(w_pad=0.8)
    save(fig, "two_rooms")


PLANNERS = {
    "CEM": ([0.61, 0.70, 0.62], [(0.49, 0.72), (0.58, 0.80), (0.50, 0.73)], GREEN, "o"),
    "MPPI": ([0.86, 0.98, 0.89], [(0.75, 0.92), (0.92, 1.00), (0.79, 0.95)], ORANGE, "s"),
    "GRASP": ([0.50, 0.50, 0.48], [(0.38, 0.62), (0.38, 0.62), (0.37, 0.60)], BLUE, "D"),
}
STOCHASTIC = [
    ("LeWM", 0.67, (0.55, 0.77), 0.23, (0.15, 0.35), GREEN, "o"),
    ("Flow-JEPA", 0.95, (0.87, 0.98), 0.64, (0.52, 0.75), ORANGE, "s"),
    ("Var. JEPA (mean)", 0.83, (0.72, 0.90), 0.11, (0.05, 0.21), BLUE, "D"),
    ("random", 0.55, (0.43, 0.66), 0.08, (0.03, 0.17), GRAY, "X"),
]
HIERARCHY = [
    ("LeWM, flat CEM", 0.58, (0.46, 0.69), 0.28, (0.19, 0.40), GREEN, "o"),
    ("HWM", 0.41, (0.29, 0.53), 0.09, (0.04, 0.19), ORANGE, "s"),
    ("H-JEPA", 0.78, (0.67, 0.86), 0.67, (0.55, 0.77), BLUE, "D"),
]


def paired_panel(ax, rows, letter, title):
    for index, (name, near, near_ci, far, far_ci, color, marker) in enumerate(rows):
        offset = (index - (len(rows) - 1) / 2) * 0.14
        for x, value, ci in [(0, near, near_ci), (1, far, far_ci)]:
            ax.plot([x + offset] * 2, ci, color=EDGE, linewidth=0.8, zorder=2)
            ax.plot(
                [x + offset],
                [value],
                marker=marker,
                markersize=4.8,
                color=color,
                markeredgecolor=EDGE,
                markeredgewidth=0.55,
                zorder=3,
                linestyle="none",
                label=name if x == 0 else None,
            )
        ax.plot([offset, 1 + offset], [near, far], color=color, linewidth=0.9, alpha=0.9, zorder=1)
    ax.set_xticks([0, 1], ["same room", "other room"])
    ax.set_xlim(-0.45, 1.45)
    ax.set_ylim(0, 1.04)
    ax.set_yticks([0, 0.25, 0.5, 0.75, 1.0], ["0", "25", "50", "75", "100"])
    ax.grid(axis="x", visible=False)
    ax.legend(
        loc="upper center",
        bbox_to_anchor=(0.5, -0.16),
        ncol=2,
        handletextpad=0.2,
        columnspacing=0.8,
        borderaxespad=0,
        labelspacing=0.25,
    )
    label_panel(ax, letter, title)


def figure_comparisons():
    fig, axes = plt.subplots(1, 3, figsize=(TEXTWIDTH, 2.1), gridspec_kw={"width_ratios": [1, 1, 1]})
    ax = axes[0]
    horizons = [3, 8, 16]
    for name, (values, cis, color, marker) in PLANNERS.items():
        low = [c[0] for c in cis]
        high = [c[1] for c in cis]
        ax.fill_between(horizons, low, high, color=color, alpha=0.2, linewidth=0)
        ax.plot(
            horizons,
            values,
            color=color,
            linewidth=1.4,
            marker=marker,
            markersize=4.6,
            markeredgecolor=EDGE,
            markeredgewidth=0.55,
        )
        ax.text(19.5, values[-1], name, va="center", fontsize=6.8, color=INK)
    ax.set_xscale("log", base=2)
    ax.set_xticks(horizons, [str(h) for h in horizons])
    ax.minorticks_off()
    ax.set_xlim(2.6, 34)
    ax.set_ylim(0.3, 1.04)
    ax.set_yticks([0.25, 0.5, 0.75, 1.0], ["25", "50", "75", "100"])
    ax.set_xlabel("planning horizon (steps)")
    ax.set_ylabel(r"success (%)")
    label_panel(ax, "a", "planners on one LeWM")
    paired_panel(axes[1], STOCHASTIC, "b", "point vs. stochastic")
    paired_panel(axes[2], HIERARCHY, "c", "flat vs. hierarchical")
    fig.tight_layout(w_pad=0.9)
    save(fig, "comparisons")


REG_METHODS = [
    ("sigreg", "SIGReg"),
    ("vicreg", "VICReg"),
    ("svreg", "SVReg"),
    ("slow_svreg", "Slow SVReg"),
    ("random", "random"),
]
REG_STYLE = {"sigreg": (GREEN, "o"), "vicreg": (ORANGE, "s"), "svreg": (BLUE, "D"), "slow_svreg": (PINK, "^")}
POINT_TASKS = [("umaze", "U-maze"), ("medium", "Medium"), ("two_rooms", "Two-Rooms")]
PUZZLES = [
    ("maze", "maze"),
    ("key_door", "key-door"),
    ("sokoban", "Sokoban"),
    ("ice", "ice"),
    ("checkpoints", "checkpoints"),
]


def figure_regularizers():
    rows = {(r["task"], r["method"]): r for r in read_csv(EXP / "regularizers" / "results.csv")}
    groups = [
        ("point mazes, hard goals", [(t, label, "success_hard") for t, label in POINT_TASKS]),
        ("puzzles, top view, easy goals", [(f"{t}_top", label, "success_easy") for t, label in PUZZLES]),
        ("puzzles, first person, easy goals", [(f"{t}_first_person", label, "success_easy") for t, label in PUZZLES]),
    ]
    columns = [cell for _, cells in groups for cell in cells]
    matrix = np.array([[float(rows[(task, m)][measure]) for task, _, measure in columns] for m, _ in REG_METHODS])

    fig = plt.figure(figsize=(TEXTWIDTH, 2.05))
    grid = fig.add_gridspec(1, 2, width_ratios=[3.3, 1], wspace=0.22)
    ax = fig.add_subplot(grid[0])
    positions = []
    x = 0.0
    for _, cells in groups:
        positions.extend(x + i for i in range(len(cells)))
        x += len(cells) + 0.35
    for i in range(matrix.shape[0]):
        for j, xpos in enumerate(positions):
            value = matrix[i, j]
            best = matrix[:-1, j].max()
            ax.add_patch(
                mpl.patches.Rectangle(
                    (xpos - 0.5, i - 0.5), 1, 1, facecolor=SEQUENTIAL(value), edgecolor="white", linewidth=1.2
                )
            )
            bold = i < matrix.shape[0] - 1 and value == best and value > 0
            ax.text(
                xpos,
                i,
                f"{round(value * 100):d}",
                ha="center",
                va="center",
                fontsize=6.3,
                weight="bold" if bold else "normal",
                color="white" if value > 0.62 else INK,
            )
    ax.set_xlim(-0.6, positions[-1] + 0.6)
    ax.set_ylim(matrix.shape[0] - 0.5, -0.5)
    ax.set_xticks(positions, [label for _, label, _ in columns], rotation=40, ha="right", rotation_mode="anchor")
    ax.set_yticks(range(len(REG_METHODS)), [label for _, label in REG_METHODS])
    ax.tick_params(length=0)
    ax.grid(False)
    for spine in ax.spines.values():
        spine.set_visible(False)
    start = 0
    for title, cells in groups:
        left, right = positions[start] - 0.45, positions[start + len(cells) - 1] + 0.45
        ax.plot([left, right], [-0.78, -0.78], color=MUTED, linewidth=0.6, clip_on=False)
        ax.text((left + right) / 2, -0.95, title, ha="center", va="bottom", fontsize=6.6, color=INK)
        start += len(cells)
    ax.axhline(len(REG_METHODS) - 1.5, color=INK, linewidth=0.6)
    ax.set_title(
        "(a) planning success (%), 96 episodes per cell; best regularizer in bold",
        loc="left",
        fontsize=8,
        color=INK,
        pad=17,
    )

    ax = fig.add_subplot(grid[1])
    for method, (color, marker) in REG_STYLE.items():
        xs = [float(rows[(t, method)]["distance_rho_mean"]) for t, _ in POINT_TASKS]
        ys = [float(rows[(t, method)]["success_hard"]) for t, _ in POINT_TASKS]
        ax.plot(
            xs,
            ys,
            marker=marker,
            markersize=5.2,
            color=color,
            markeredgecolor=EDGE,
            markeredgewidth=0.55,
            linestyle="none",
            label=dict(REG_METHODS)[method],
            zorder=3,
        )
    ax.set_xlim(0, 1)
    ax.set_ylim(-0.03, 0.62)
    ax.set_xticks([0, 0.5, 1.0], ["0", "0.5", "1"])
    ax.set_yticks([0, 0.2, 0.4, 0.6], ["0", "20", "40", "60"])
    ax.set_xlabel(r"distance fidelity $\rho$")
    ax.set_ylabel(r"hard-goal success (%)", labelpad=1)
    ax.legend(
        loc="upper center",
        bbox_to_anchor=(0.5, -0.32),
        ncol=2,
        handletextpad=0.1,
        columnspacing=0.5,
        borderaxespad=0,
        labelspacing=0.25,
    )
    ax.set_title("(b) point mazes", loc="left", fontsize=8, color=INK, pad=17)
    fig.subplots_adjust(left=0.1, right=0.99, bottom=0.27, top=0.83)
    save(fig, "regularizers")


GOLF_METHODS = [
    ("random", "random", GRAY, "X"),
    ("sigreg", "SIGReg", GREEN, "o"),
    ("slow_svreg", "Slow SVReg", PINK, "^"),
    ("sim_latent", "simulator + latent cost", ORANGE, "s"),
    ("sim_path", "simulator + path cost", BLUE, "D"),
]
GOLF_VARIANTS = [
    ("as run", "as run (2 shots ahead)"),
    ("8 shots", "8-shot budget"),
    ("horizon 1", "1 shot ahead"),
    ("horizon 3", "3 shots ahead"),
    ("4x samples", r"4$\times$ samples"),
    ("final cost", "final-step cost only"),
]


def pooled(path, key_fields):
    totals = collections.defaultdict(lambda: [0.0, 0])
    for row in read_csv(path):
        key = tuple(row[f] for f in key_fields)
        totals[key][0] += float(row["holed"]) * int(row["trials"])
        totals[key][1] += int(row["trials"])
    return {key: value[0] / value[1] for key, value in totals.items()}


def figure_minigolf():
    tiers = {(r["tier"], r["method"]): r for r in read_csv(EXP / "minigolf" / "tiers.csv")}
    easy = pooled(EXP / "minigolf" / "easy.csv", ["method", "variant"])
    fixes = read_csv(EXP / "minigolf" / "fixes.csv")
    tier_of = {r["hole"]: r["tier"] for r in read_csv(EXP / "minigolf" / "results.csv")}

    fig, axes = plt.subplots(1, 3, figsize=(TEXTWIDTH, 1.9), gridspec_kw={"width_ratios": [1.25, 1.0, 1.0]})

    ax = axes[0]
    tier_names = ["easy", "medium", "hard", "all"]
    width = 0.15
    for index, (method, label, color, _) in enumerate(GOLF_METHODS):
        offset = (index - (len(GOLF_METHODS) - 1) / 2) * width
        values = [float(tiers[(t, method)]["success_rate"]) for t in tier_names]
        lows = [values[i] - float(tiers[(t, method)]["low"]) for i, t in enumerate(tier_names)]
        highs = [float(tiers[(t, method)]["high"]) - values[i] for i, t in enumerate(tier_names)]
        x = np.arange(len(tier_names)) + offset
        ax.bar(x, values, width=width * 0.86, color=color, edgecolor=EDGE, linewidth=0.35, label=label)
        ax.errorbar(x, values, yerr=[lows, highs], fmt="none", ecolor=EDGE, elinewidth=0.6, capsize=0)
    ax.set_xticks(range(len(tier_names)), tier_names)
    ax.set_ylim(0, 1.0)
    ax.set_yticks([0, 0.25, 0.5, 0.75, 1.0], ["0", "25", "50", "75", "100"])
    ax.set_ylabel(r"holed within budget (%)")
    ax.grid(axis="x", visible=False)
    ax.tick_params(axis="x", length=0)
    label_panel(ax, "a", "success by tier")

    ax = axes[1]
    y = np.arange(len(GOLF_VARIANTS))[::-1]
    for yy, (variant, label) in zip(y, GOLF_VARIANTS):
        a = easy[("sigreg", variant)]
        b = easy[("slow_svreg", variant)]
        ax.plot([a, b], [yy, yy], color=GRID, linewidth=2.4, zorder=1, solid_capstyle="round")
        ax.plot([a], [yy], "o", markersize=5, color=GREEN, markeredgecolor=EDGE, markeredgewidth=0.55, zorder=3)
        ax.plot([b], [yy], "^", markersize=5.2, color=PINK, markeredgecolor=EDGE, markeredgewidth=0.55, zorder=3)
    ax.axvline(easy[("sigreg", "as run")], color=GREEN, linewidth=0.7, linestyle=(0, (2, 2)), zorder=0)
    ax.set_yticks(y, [label for _, label in GOLF_VARIANTS])
    ax.tick_params(axis="y", length=0)
    ax.set_xlim(0, 1)
    ax.set_xticks([0, 0.25, 0.5, 0.75, 1.0], ["0", "25", "50", "75", "100"])
    ax.set_xlabel(r"easy holes holed (%)")
    ax.grid(axis="y", visible=False)
    label_panel(ax, "b", "one change at a time")

    ax = axes[2]
    baseline = {"sigreg": [0.51, 0.83, 0.98, 0.79], "slow_svreg": [0.74, 0.81, 0.77, 0.77]}
    ensemble = collections.defaultdict(lambda: [0.0, 0])
    for row in fixes:
        if row["variant"] != "ensemble":
            continue
        for tier in (tier_of[row["hole"]], "all"):
            ensemble[(row["method"], tier)][0] += float(row["holed"]) * int(row["trials"])
            ensemble[(row["method"], tier)][1] += int(row["trials"])
    for method, color, marker, shift in [("sigreg", GREEN, "o", -0.15), ("slow_svreg", PINK, "^", 0.15)]:
        after = [ensemble[(method, t)][0] / ensemble[(method, t)][1] for t in tier_names]
        for index, (before, now) in enumerate(zip(baseline[method], after)):
            x = index + shift
            ax.annotate(
                "",
                xy=(x, now),
                xytext=(x, before),
                arrowprops={
                    "arrowstyle": "-|>",
                    "color": color,
                    "lw": 1.1,
                    "mutation_scale": 6,
                    "shrinkA": 0,
                    "shrinkB": 2.2,
                },
            )
            ax.plot(
                [x],
                [before],
                marker=marker,
                markersize=4.2,
                markerfacecolor="white",
                markeredgecolor=EDGE,
                markeredgewidth=0.55,
                zorder=3,
            )
            ax.plot(
                [x],
                [now],
                marker=marker,
                markersize=4.8,
                color=color,
                markeredgecolor=EDGE,
                markeredgewidth=0.55,
                zorder=4,
            )
    ax.set_xticks(range(len(tier_names)), ["easy", "med.", "hard", "all"])
    ax.set_ylim(0.4, 1.02)
    ax.set_yticks([0.5, 0.75, 1.0], ["50", "75", "100"])
    ax.grid(axis="x", visible=False)
    ax.tick_params(axis="x", length=0)
    handles = [
        mpl.lines.Line2D(
            [],
            [],
            marker="o",
            color=GREEN,
            markeredgecolor=EDGE,
            markeredgewidth=0.55,
            linestyle="none",
            markersize=4.8,
            label="SIGReg",
        ),
        mpl.lines.Line2D(
            [],
            [],
            marker="^",
            color=PINK,
            markeredgecolor=EDGE,
            markeredgewidth=0.55,
            linestyle="none",
            markersize=4.8,
            label="Slow SVReg",
        ),
        mpl.lines.Line2D(
            [],
            [],
            marker="o",
            markerfacecolor="white",
            markeredgecolor=EDGE,
            markeredgewidth=0.55,
            linestyle="none",
            markersize=4.2,
            label="one model",
        ),
    ]
    ax.legend(handles=handles, loc="lower right", handletextpad=0.2, borderaxespad=0.1, labelspacing=0.25)
    label_panel(ax, "c", "planning with 3 seeds")

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="lower center",
        ncol=5,
        bbox_to_anchor=(0.5, 0.0),
        handlelength=0.9,
        handleheight=0.9,
        columnspacing=1.2,
    )
    fig.tight_layout(w_pad=0.9, rect=(0, 0.07, 1, 1))
    save(fig, "minigolf")


def figure_holes():
    image = plt.imread(EXP / "minigolf" / "figures" / "holes.png")
    height, width = image.shape[:2]
    fig = plt.figure(figsize=(TEXTWIDTH, TEXTWIDTH * height / width))
    ax = fig.add_axes((0, 0, 1, 1))
    ax.imshow(image, interpolation="nearest")
    ax.axis("off")
    fig.savefig(OUT / "holes.pdf", dpi=300, bbox_inches=None, pad_inches=0)
    plt.close(fig)


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    print(figure_library())
    figure_two_rooms()
    figure_comparisons()
    figure_regularizers()
    figure_minigolf()
    figure_holes()
