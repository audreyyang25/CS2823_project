"""Colors and axis styling shared by analyze.py and the figure scripts."""

INK, MUTED, GRID = "#0b0b0b", "#52514e", "#e4e3df"
# Categorical slots, in order; validated as a set for color-vision deficiency.
SERIES_COLORS = ["#2a78d6", "#eb6834", "#1baf7a", "#8a5cc7", "#8a8984"]
PERSONA_COLORS = {"low": SERIES_COLORS[0], "high": SERIES_COLORS[1]}


def clean_axes(ax, grid: str | None = "y") -> None:
    """Light grid, no top/right spines, muted ticks with dark labels."""
    if grid:
        ax.grid(axis=grid, color=GRID, linewidth=0.8, zorder=0)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(MUTED)
    ax.tick_params(colors=MUTED, labelcolor=INK)
