"""Colors, markers and axis styling shared by analyze.py and figures.py.

One rule: each variable has one visual channel, and a hue means one thing in every
figure. Income and price path are the only variables that get hues (from the
Okabe-Ito palette, which is safe for color-vision deficiency); the rest use marker
fill, line style, marker shape, grays, or (strategies) one hue used nowhere else. Figures take their colors from the named
maps below, never by position in a list, so a color cannot drift to a new meaning.

    income          hue          low = blue, high = orange
    price path      hue+marker   inflationary ^ dark red, deflationary v green,
                                 random D purple, constant s black (dashed line)
    elicitation     marker fill  single-turn hollow, multi-turn filled
    reasoning       line style   reasoning solid, no reasoning dashed; in per-arm
                                 figures the row order and label carry it
    judge strategy  indigo ramp  budget division darkest, the others lighter
    model family    hue          GPT brown, Qwen cyan; each arm also has its own marker
"""

INK, MUTED, GRID = "#0b0b0b", "#52514e", "#e4e3df"

PERSONAS = ("low", "high")
PERSONA_COLORS = {"low": "#0072B2", "high": "#E69F00"}

# Price paths. The triangles point the way the price moves.
TRAJECTORIES = ("inflationary", "deflationary", "random", "constant")
TRAJECTORY_COLORS = {"inflationary": "#B2182B", "deflationary": "#009E73",
                     "random": "#CC79A7", "constant": INK}
TRAJECTORY_MARKERS = {"inflationary": "^", "deflationary": "v", "random": "D", "constant": "s"}
TRAJECTORY_LINESTYLES = {"inflationary": "-", "deflationary": "-", "random": "-", "constant": "--"}

# Single-turn has no path, so where conditions are the series it is drawn in gray.
SINGLE_TURN_COLOR = MUTED


def marks(color: str, single_turn: bool = False) -> dict:
    """Marker fill for elicitation: hollow for single-turn, filled for multi-turn."""
    if single_turn:
        return dict(color=color, markerfacecolor="white", markeredgecolor=color,
                    markeredgewidth=1.4)
    return dict(color=color, markerfacecolor=color, markeredgecolor="white",
                markeredgewidth=1.1)


# Reasoning (runs.yaml `reasoning`): any reasoning is a solid line, none is dashed.
REASONING_LINESTYLES = {"none": "--", "prompted": "-", "native": "-"}

# Judge strategies: shades of indigo, a hue no other variable uses, so they read apart
# from income and paths even under color-vision deficiency (checked by CIELAB distance).
# The one that forces eps = -1 is darkest; "other" stays gray.
# The two dollar-amount strategies are the darker pair, the two quantity ones the lighter.
STRATEGY_COLORS = {"budget_division": "#2E1F7A", "repeat_prior_spend": "#6A5ACD",
                   "repeat_prior_quantity": "#A89EE6", "round_number": "#D6D0F5"}
OTHER_COLOR = GRID

# Model family, used only where arms are the series. Under red-green color blindness
# brown nears the inflationary red and cyan the low-income blue, so each arm also gets
# its own marker shape and no figure depends on these colors alone.
FAMILY_COLORS = {"gpt": "#8C510A", "qwen": "#17A2B8"}
ARM_MARKERS = ("o", "s", "D", "P", "X", "h")  # in runs.yaml order


def clean_axes(ax, grid: str | None = "y") -> None:
    """Light grid, no top/right spines, muted ticks with dark labels."""
    if grid:
        ax.grid(axis=grid, color=GRID, linewidth=0.8, zorder=0)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(MUTED)
    ax.tick_params(colors=MUTED, labelcolor=INK)


# Base font sizes for every figure, per-run and cross-run (used with plt.rc_context).
FIGURE_RC = {"font.size": 9, "axes.titlesize": 10, "axes.labelsize": 9.5}


def label_axes(ax, xlabel: str = "", ylabel: str = "", grid: str | None = "y") -> None:
    """clean_axes plus dark axis labels."""
    clean_axes(ax, grid)
    ax.set_xlabel(xlabel, color=INK)
    ax.set_ylabel(ylabel, color=INK)


def panel_title(ax, text: str) -> None:
    """A short left-aligned panel title ('low income'); figures carry no suptitle."""
    ax.set_title(text, loc="left", color=INK, fontsize=10)


def elasticity_guides(ax) -> None:
    """Reference lines for an elasticity axis: 0 (price-insensitive), -1 dashed (constant spending)."""
    ax.axhline(0, color=MUTED, linewidth=0.9, zorder=1)
    ax.axhline(-1, color=MUTED, linewidth=0.9, linestyle="--", zorder=1)
