"""Colors, markers and axis styling shared by analyze.py and figures.py."""

INK, MUTED, GRID = "#0b0b0b", "#52514e", "#e4e3df"
# Categorical slots, in order; validated as a set for color-vision deficiency.
SERIES_COLORS = ["#2a78d6", "#eb6834", "#1baf7a", "#8a5cc7", "#8a8984"]
PERSONA_COLORS = {"low": SERIES_COLORS[0], "high": SERIES_COLORS[1]}

# Price paths. Marker shape is a second encoding, so a path never depends on color alone.
TRAJECTORY_COLORS = {"inflationary": SERIES_COLORS[0], "deflationary": SERIES_COLORS[1],
                     "random": SERIES_COLORS[2], "constant": SERIES_COLORS[4]}
TRAJECTORY_MARKERS = {"inflationary": "o", "deflationary": "s", "random": "D", "constant": "^"}

# How a model reasons (runs.yaml `reasoning`), with the label used in legends.
REASONING_STYLE = {
    "none": dict(color=SERIES_COLORS[0], marker="o", label="No reasoning"),
    "prompted": dict(color=SERIES_COLORS[1], marker="s", label="Prompted reasoning (CoT)"),
    "native": dict(color=SERIES_COLORS[2], marker="D", label="Native reasoning"),
}

# Judge strategies. The converted round number is a lighter tint of the direct one.
STRATEGY_COLORS = {"budget_division": SERIES_COLORS[0], "round_number_direct": SERIES_COLORS[1],
                   "round_number_converted": "#f3b08f",
                   "anchor_prior_quantity": SERIES_COLORS[2]}


def clean_axes(ax, grid: str | None = "y") -> None:
    """Light grid, no top/right spines, muted ticks with dark labels."""
    if grid:
        ax.grid(axis=grid, color=GRID, linewidth=0.8, zorder=0)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(MUTED)
    ax.tick_params(colors=MUTED, labelcolor=INK)
