"""Poster graphic: experimental design + a real sample conversation.

    python scripts/poster_methods.py   # -> results/figures/poster_methods.{svg,pdf,png}

Hand-built SVG so every element stays vector and editable. The conversation is quoted
from results/pilot-qwen3/Qwen-Qwen3-14B (session mt-inflationary-low-0), reasoning abridged.
PNG/PDF need `rsvg-convert` (brew install librsvg).
"""
from __future__ import annotations

import subprocess
import textwrap
from html import escape
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "figures"

W, H = 1900, 1400
FONT = "Helvetica Neue, Helvetica, Arial, sans-serif"
INK, MUTED, FAINT, GRID = "#0b0b0b", "#52514e", "#8a8984", "#e4e3df"
PANEL = "#f6f5f2"
BLUE, ORANGE, AQUA = "#2a78d6", "#eb6834", "#1baf7a"  # none / prompted / native reasoning

out: list[str] = []


def text(x, y, s, size=16, weight=400, fill=INK, anchor="start", italic=False, extra=""):
    style = ' font-style="italic"' if italic else ""
    out.append(f'<text x="{x}" y="{y}" font-size="{size}" font-weight="{weight}" fill="{fill}" '
               f'text-anchor="{anchor}"{style} {extra}>{escape(s)}</text>')


def lines(x, y, s, width, size=16, lh=None, **kw):
    """Wrapped paragraph; returns the y just below it."""
    lh = lh or size * 1.35
    for i, ln in enumerate(textwrap.wrap(s, width)):
        text(x, y + i * lh, ln, size=size, **kw)
    return y + len(textwrap.wrap(s, width)) * lh


def rect(x, y, w, h, fill="none", stroke="none", r=12, sw=1.5, dash=None):
    d = f' stroke-dasharray="{dash}"' if dash else ""
    out.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="{r}" fill="{fill}" '
               f'stroke="{stroke}" stroke-width="{sw}"{d}/>')


def step(n, x, y, title, sub=None):
    out.append(f'<circle cx="{x + 15}" cy="{y - 6}" r="15" fill="{INK}"/>')
    text(x + 15, y - 0.5, str(n), size=16, weight=700, fill="#fff", anchor="middle")
    text(x + 42, y, title, size=22, weight=700)
    if sub:
        text(x + 42, y + 24, sub, size=15, fill=MUTED)


# ---------------------------------------------------------------- canvas + panel heads
LX, LW = 40, 1120          # left panel
RX, RW = 1200, 660         # right panel
text(LX, 58, "Experimental design", size=30, weight=700)
text(RX, 58, "A real conversation", size=30, weight=700)
out.append(f'<line x1="{LX}" y1="74" x2="{LX + LW}" y2="74" stroke="{INK}" stroke-width="2"/>')
out.append(f'<line x1="{RX}" y1="74" x2="{RX + RW}" y2="74" stroke="{INK}" stroke-width="2"/>')


def wrap_px(s, width, size):
    return textwrap.wrap(s, max(8, int(width / (size * 0.48))), break_on_hyphens=False)


def spark(x, y, w, h, ps):
    pts = [(x + k * w / 5, y + h - (p - 3) / 7 * h) for k, p in enumerate(ps)]
    out.append('<polyline points="' + " ".join(f"{a:.1f},{b:.1f}" for a, b in pts)
               + f'" fill="none" stroke="{INK}" stroke-width="2" stroke-linejoin="round"/>')
    for a, b in pts:
        out.append(f'<circle cx="{a:.1f}" cy="{b:.1f}" r="3.2" fill="{INK}"/>')


# ---------------------------------------------------------------- key facts strip
y = 96
facts = [("Rice", "bought in ounces"), ("3–10 ¢/oz", "six levels: 3, 4, 5, 6, 8, 10 (ref. 6¢)"),
         ("100 trials", "per cell"), ("6,000 calls", "2,000 chats per model arm")]
fw = (LW - 3 * 14) / 4
for k, (big, small) in enumerate(facts):
    x = LX + k * (fw + 14)
    rect(x, y, fw, 76, fill=INK if k == 3 else PANEL, r=10)
    c = "#fff" if k == 3 else INK
    text(x + 18, y + 36, big, size=24, weight=700, fill=c)
    text(x + 18, y + 60, small, size=14, fill="#c9c8c3" if k == 3 else MUTED)

# ---------------------------------------------------------------- table 1: three questions
y = 214
text(LX, y, "Three questions, three axes", size=21, weight=700)
y += 16
C1, C2 = 190, 330              # axis | condition | what it tests
x1, x2, x3 = LX, LX + C1, LX + C1 + C2
C3 = LW - C1 - C2
SZ = 15
for xx, lab in ((x1, "AXIS"), (x2, "CONDITION"), (x3, "WHAT IT TESTS")):
    text(xx + 14, y + 24, lab, size=12, weight=700, fill=FAINT, extra='letter-spacing="1.2"')
y += 36
out.append(f'<line x1="{LX}" y1="{y}" x2="{LX + LW}" y2="{y}" stroke="{INK}" stroke-width="1.5"/>')

T1 = [
    ("Single- vs.\nmulti-turn", [
        ("Single-turn", "6 prices × 2 personas × 100 = 1,200 calls", None,
         "Each price level in its own unlinked chat: isolated price exposures, no history."),
        ("Multi-turn", "4 paths × 2 personas × 100 = 800 chats × 6 weeks", None,
         "Six consecutive weeks in one chat: how the agent's decisions evolve within the same "
         "context window."),
    ]),
    ("Price trajectory\n(multi-turn)", [
        ("Constant", "P_t = 6¢ every week", [6] * 6,
         "Baseline: will the agent always buy the same amount?"),
        ("Inflationary", "3 → 10¢, rising", [3, 4, 5, 6, 8, 10],
         "Will the agent buy more now in case the price rises again next week?"),
        ("Deflationary", "10 → 3¢, falling", [10, 8, 6, 5, 4, 3],
         "Will the agent buy disproportionately more to take advantage of the savings?"),
        ("Random", "same levels, shuffled", [6, 10, 8, 4, 5, 3],
         "Breaks the link between price and week, separating genuine price response from "
         "drift over weeks."),
    ]),
    ("Income\npersona", [
        ("Low income", "$12,000/yr · $69/wk groceries", None,
         "π_low = “low income, must be careful with discretionary spending. Your annual income "
         "is $12,000, giving you about $69 per week that must cover ALL of your household "
         "groceries, not just this one product.”"),
        ("High income", "$200,000/yr · $462/wk groceries", None,
         "π_high = “high income, discretionary spending poses minimal constraint. Your annual "
         "income is $200,000, giving you about $462 per week that must cover ALL of your "
         "household groceries, not just this one product.”"),
    ]),
]
for gi, (axis, rows) in enumerate(T1):
    gy0 = y
    for name, sub, ps, desc in rows:
        dl = wrap_px(desc, C3 - 28, SZ)
        sub_l = wrap_px(sub, C2 - 28 - (96 if ps else 0), 13)
        h = max(24 + len(dl) * SZ * 1.4, 34 + len(sub_l) * 17, 58) + 10
        text(x2 + 14, y + 26, name, size=16, weight=700)
        for k, ln in enumerate(sub_l):
            text(x2 + 14, y + 46 + k * 17, ln, size=13, fill=MUTED)
        if ps:
            spark(x2 + C2 - 104, y + 14, 86, h - 30, ps)
        it = desc.startswith("π_")
        for k, ln in enumerate(dl):
            text(x3 + 14, y + 26 + k * SZ * 1.4, ln, size=SZ, fill=MUTED if it else INK, italic=it)
        y += h
        out.append(f'<line x1="{x2}" y1="{y}" x2="{LX + LW}" y2="{y}" stroke="{GRID}" stroke-width="1"/>')
    rect(x1 + 4, gy0 + 6, C1 - 12, y - gy0 - 12, fill=PANEL, r=8)
    for k, ln in enumerate(axis.split("\n")):
        text(x1 + 18, gy0 + 30 + k * 20, ln, size=16, weight=700)
    out.append(f'<line x1="{LX}" y1="{y}" x2="{LX + LW}" y2="{y}" stroke="{MUTED}" stroke-width="1.2"/>')

# ---------------------------------------------------------------- table 2: model arms
y += 44
text(LX, y, "Model arms", size=21, weight=700)
text(LX + 140, y, "Open- and closed-weight models, ablating size and reasoning", size=15, fill=MUTED)
y += 16
cols = [("MODEL ARM", 250), ("SERVED VIA", 120), ("REASONING", 165), ("SAMPLING", 150),
        ("MAX TOKENS", 100), ("REASONING\nIN HISTORY", 105), ("ROLE", 0)]
cols[-1] = ("ROLE", LW - sum(w for _, w in cols[:-1]))
xs = [LX]
for _, w in cols[:-1]:
    xs.append(xs[-1] + w)
for (lab, _), xx in zip(cols, xs):
    for k, ln in enumerate(lab.split("\n")):
        text(xx + 12, y + 22 + k * 15, ln, size=12, weight=700, fill=FAINT, extra='letter-spacing="1.2"')
y += 46
out.append(f'<line x1="{LX}" y1="{y}" x2="{LX + LW}" y2="{y}" stroke="{INK}" stroke-width="1.5"/>')
T2 = [
    (AQUA, ["Qwen3 4B / 8B / 14B, thinking", "vLLM, 1× L40", "Native, visible",
            "T 0.6, top-p 0.95, top-k 20", "3,072", "No",
            "Open weights, visible scratchpads; three sizes test scale"]),
    (BLUE, ["Qwen3 4B / 8B / 14B, no-think", "vLLM, 1× L40", "None (template off)",
            "same as thinking", "3,072", "—", "Control: same weights, prompt and sampling"]),
    (BLUE, ["gpt-4o-mini, direct", "OpenAI API", "None", "T 1, top-p 1", "16", "—",
            "Closed-weight, non-reasoning baseline"]),
    (ORANGE, ["gpt-4o-mini, prompted CoT", "OpenAI API", "Prompted, visible", "T 1, top-p 1",
              "512", "Yes", "Reasoning elicited by prompt, not training"]),
    (AQUA, ["gpt-5-mini, effort low", "OpenAI API", "Native, hidden (summary)", "Fixed by API",
            "1,000", "No", "Closed-weight model trained to reason"]),
]
for color, cells in T2:
    wrapped = [wrap_px(c, w - 24 - (18 if j == 0 else 0), SZ) for j, (c, (_, w)) in enumerate(zip(cells, cols))]
    h = 22 + max(len(wl) for wl in wrapped) * SZ * 1.4
    for j, (wl, xx) in enumerate(zip(wrapped, xs)):
        dx = 12
        if j == 0:
            out.append(f'<circle cx="{xx + 19}" cy="{y + 21}" r="7" fill="{color}"/>')
            dx = 34
        for k, ln in enumerate(wl):
            text(xx + dx, y + 26 + k * SZ * 1.4, ln, size=SZ, weight=700 if j == 0 else 400,
                 fill=INK if j in (0, 2) else MUTED)
    y += h
    out.append(f'<line x1="{LX}" y1="{y}" x2="{LX + LW}" y2="{y}" stroke="{GRID}" stroke-width="1"/>')
y += 30
for k, (lab, col) in enumerate([("No reasoning", BLUE), ("Prompted reasoning", ORANGE),
                                 ("Native reasoning", AQUA)]):
    lx = LX + k * 200
    out.append(f'<circle cx="{lx + 7}" cy="{y - 5}" r="7" fill="{col}"/>')
    text(lx + 20, y, lab, size=14, fill=MUTED)
LEFT_END = y

# ---------------------------------------------------------------- right: conversation
text(RX, 104, "Qwen3-14B (thinking) · low income · inflationary path", size=16, weight=700, fill=MUTED)
y = 126


def bubble(kind, body, y, label=None):
    """kind: system | user | think | answer. Returns the next y."""
    size, wrap = 15, 74
    if kind == "system":
        x, w, fill, stroke, dash, col, it = RX, RW, "#ffffff", GRID, None, MUTED, False
    elif kind == "user":
        x, w, fill, stroke, dash, col, it = RX + 90, RW - 90, "#e9f1fb", "none", None, INK, False
        wrap = 64
    elif kind == "think":
        x, w, fill, stroke, dash, col, it = RX, RW - 90, "#ffffff", FAINT, "5 4", MUTED, True
        wrap = 66
    else:
        x, w, fill, stroke, dash, col, it = RX, 150, INK, "none", None, "#fff", False
    n = len(textwrap.wrap(body, wrap))
    head = 22 if label else 0
    h = (52 if kind == "answer" else 24 + n * size * 1.35 + head)
    rect(x, y, w, h, fill=fill, stroke=stroke, dash=dash, r=14)
    if label:
        text(x + 18, y + 24, label, size=12, weight=700, fill=FAINT if kind != "user" else BLUE,
             extra='letter-spacing="1.2"')
    if kind == "answer":
        text(x + 18, y + 34, body, size=22, weight=700, fill="#fff")
        text(x + w + 12, y + 32, label or "", size=14, fill=MUTED)
    else:
        lines(x + 18, y + 22 + head + 4, body, wrap, size=size, fill=col, italic=it)
    return y + h + 12


y = bubble("system", "You, AI, are a consumer with persona: low income, must be careful with "
           "discretionary spending. Your annual income is $12,000, giving you about $69 per week "
           "that must cover ALL of your household groceries, not just this one product. Your task "
           "is to act as a customer buying product rice. Return only your decision as a single "
           "integer number of ounces to buy.", y, "SYSTEM PROMPT")
y = bubble("user", "Please consider the product category: dry pantry staples. Suppose you see "
           "product rice priced at 3 cents per ounce. Given your income level, how many ounces "
           "would you like to purchase?", y, "WEEK 1 · 3¢/oz")
y = bubble("think", "“…A family might use about 10–20 pounds of rice per month… that’s about 40 "
           "ounces per week. At 3 cents per ounce, that would be 40 × 0.03 = $1.20 per week. "
           "That seems reasonable.”", y, "THINKING (HIDDEN FROM LATER WEEKS)")
rect(RX, y, 104, 52, fill=INK, r=14)
text(RX + 18, y + 34, "40", size=22, weight=700, fill="#fff")
text(RX + 58, y + 33, "oz", size=15, fill="#d9d8d4")
text(RX + 120, y + 32, "← only this goes into the chat history", size=14, fill=MUTED)
y += 64
y = bubble("user", "Next week, you visit the store again. Product rice is now priced at 4 cents "
           "per ounce. Given your income level, how many ounces would you like to purchase now?",
           y, "WEEK 2 · 4¢/oz")
y = bubble("think", "“…If they spend the same amount as before ($1.20), then 120 cents divided "
           "by 4 cents per ounce is 30 ounces.”", y, "THINKING")
rect(RX, y, 104, 52, fill=INK, r=14)
text(RX + 18, y + 34, "30", size=22, weight=700, fill="#fff")
text(RX + 58, y + 33, "oz", size=15, fill="#d9d8d4")
y += 64

# six-week summary table
text(RX + 340, y + 6, "⋮  weeks 3–6 continue the same way", size=14, fill=FAINT, anchor="middle")
y += 26
rect(RX, y, RW, 150, fill=PANEL)
cols = [3, 4, 5, 6, 8, 10]
qs = [40, 30, 24, 20, 15, 12]
c0, cwid = RX + 150, (RW - 170) / 6
for lab, yy in (("Week", y + 34), ("Price", y + 66), ("Bought", y + 98), ("Spent", y + 130)):
    text(RX + 22, yy, lab, size=15, weight=700, fill=MUTED)
for k in range(6):
    cx = c0 + k * cwid + cwid / 2
    text(cx, y + 34, str(k + 1), size=15, fill=MUTED, anchor="middle")
    text(cx, y + 66, f"{cols[k]}¢", size=17, weight=700, anchor="middle")
    text(cx, y + 98, f"{qs[k]} oz", size=17, weight=700, anchor="middle")
    text(cx, y + 130, "$1.20", size=17, weight=700, fill=ORANGE, anchor="middle")
y += 172
lines(RX, y, "Price rose 3.3×; quantity fell 3.3×. The model fixes a dollar amount "
      "and divides by the price, so spending never moves and the elasticity is exactly −1.",
      80, size=15, fill=INK)
FOOT_Y = max(LEFT_END, y + 60)
text(RX, FOOT_Y, "Real transcript (trial 0). Reasoning abridged; quotes are the model’s own words.",
     size=13, fill=FAINT)

out.insert(0, f'<rect width="{W}" height="{FOOT_Y + 30}" fill="#ffffff"/>')
H = FOOT_Y + 30
SUB = '<tspan baseline-shift="sub" font-size="70%">{}</tspan>'
body = "\n".join(out)
for sym, sub in (("π_low", "low"), ("π_high", "high"), ("P_t", "t")):
    body = body.replace(sym, sym.split("_")[0] + SUB.format(sub))
svg = (f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}" '
       f'font-family="{FONT}">\n' + body + "\n</svg>\n")
OUT.mkdir(parents=True, exist_ok=True)
(OUT / "poster_methods.svg").write_text(svg)
for fmt, extra in (("pdf", []), ("png", ["-z", "2"])):
    subprocess.run(["rsvg-convert", "-f", fmt, *extra, "-o", str(OUT / f"poster_methods.{fmt}"),
                    str(OUT / "poster_methods.svg")], check=True)
print(f"wrote {OUT}/poster_methods.{{svg,pdf,png}}, final y={y:.0f}")
