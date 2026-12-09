# SPDX-License-Identifier: MIT
"""Write docs/pipeline.svg, the README's figure: the round, one receipt, and who uses the receipts.

Everything that stays on a person's device is drawn inside the device, and the one thing that leaves,
the noisy update, crosses its edge. A colour keeps one meaning: blue is the person's and stays where
it is, orange is the model and whatever travels, grey-blue is noise, paper white is a receipt, green
is a check that passed and red is an attack. The receipt's values are those of a real one (p05's third
upload in a demo run, as in docs/how-it-works.md). The movement is SVG animation with no script, so
the figure also plays as an image on GitHub, and without animation it is a complete still.
Run: python scripts/pipeline_diagram.py"""
import colorsys
import math
import random
from pathlib import Path

W, H = 1000, 740
LOOP = 14.0  # seconds of one round of the animation
SANS = "'IBM Plex Sans', 'Segoe UI', 'Helvetica Neue', Helvetica, Arial, sans-serif"
MONO = "'IBM Plex Mono', ui-monospace, 'SF Mono', Menlo, Consolas, 'DejaVu Sans Mono', monospace"
GROUND, SURFACE, RAISED, LINE = "#0b1730", "#14264a", "#1b355e", "#2c4576"
INK, MUTED, DEVICE = "#f2f5fa", "#8fa3c4", "#3d5f9e"
BLUE, PALE, ORANGE, ORANGE_HI = "#07a7d3", "#b4daec", "#f08a24", "#ffc27a"
GREEN, RED, NOISE, PAPER, PRINT = "#37b866", "#e25552", "#6f83a8", "#f4f6f8", "#1b355e"
BIG, NAME, LABEL = 22, 16, 13.5  # the three sizes of type: the sentence, what a thing is called, the rest

back: list[str] = []    # under the objects: the ground, the ways of travel
front: list[str] = []   # the objects and the words
flow: list[str] = []    # what moves, drawn where it rests when nothing is animated
still: list[str] = []   # shown in place of "flow" when the reader asked for no motion


def warm(v):
    """The colour of one weight of the model, v in 0..1."""
    r, g, b = colorsys.hls_to_rgb((29 + 6 * v) / 360, (30 + 34 * v) / 100, 0.88)
    return f"#{round(r * 255):02x}{round(g * 255):02x}{round(b * 255):02x}"


def mix(a, b, p):
    """The colour a share p of the way from a to b."""
    return "#" + "".join(f"{round(int(a[i:i + 2], 16) * (1 - p) + int(b[i:i + 2], 16) * p):02x}" for i in (1, 3, 5))


def text(layer, x, y, s, size=LABEL, fill=MUTED, anchor="start", weight=400, mono=False):
    """Appends one line of text to "layer", with "&" and "<" escaped."""
    extra = (f' font-weight="{weight}"' if weight != 400 else "") + (f' font-family="{MONO}"' if mono else "")
    extra += f' text-anchor="{anchor}"' if anchor != "start" else ""
    s = s.replace("&", "&amp;").replace("<", "&lt;")
    layer.append(f'<text x="{x:g}" y="{y:g}" font-size="{size:g}" fill="{fill}"{extra}>{s}</text>')


def rect(x, y, w, h, r=0, inner="", **attrs):
    """A rectangle as SVG: corner radius "r", "inner" for its animations, "a_b=..." for attribute a-b."""
    a = "".join(f' {k.replace("_", "-")}="{v}"' for k, v in attrs.items())
    body = f'<rect x="{x:g}" y="{y:g}" width="{w:g}" height="{h:g}"' + (f' rx="{r:g}"' if r else "") + a
    return body + (f">{inner}</rect>" if inner else "/>")


def share(t):
    """A second of the loop as a share of it, for keyTimes."""
    return f"{t / LOOP:.4f}".rstrip("0").rstrip(".") or "0"


def anim(attr, frames):
    """An attribute over one loop: [(second, value), ...], held before the first and after the last."""
    frames = [(0, frames[0][1])] * (frames[0][0] > 0) + list(frames) + [(LOOP, frames[-1][1])] * (frames[-1][0] < LOOP)
    assert frames[0][1] == frames[-1][1], "a loop ends where it starts"
    return (f'<animate attributeName="{attr}" dur="{LOOP:g}s" repeatCount="indefinite" calcMode="spline" '
            f'keyTimes="{";".join(share(t) for t, _ in frames)}" keySplines="{";".join([".4 0 .2 1"] * (len(frames) - 1))}" '
            f'values="{";".join(str(v) for _, v in frames)}"/>')


def answer(t, top=1.0, rise=0.25, fall=0.7):
    """Opacity of something that lights once at second t: what receives answers what arrived."""
    return anim("opacity", [(t, 0), (t + rise, top), (t + rise + fall, 0)])


def travel(parts, rest, d, t0, t1, lag=0.0):
    """Each of "parts", drawn around the group's own origin, goes along the path "d" from second t0 to t1 and
    is hidden for the rest of the loop. A part starts "lag" seconds after the one before it, so that a wide
    thing travels as a train of its parts. Without animation everything rests at the point "rest"."""
    for i, part in enumerate(parts):
        a, b = t0 + lag * i, t1 + lag * i
        show = anim("opacity", [(a - 0.2, 0), (a, 1), (b, 1), (b + 0.2, 0)])
        move = (f'<animateMotion dur="{LOOP:g}s" repeatCount="indefinite" calcMode="spline" keyTimes="0;{share(a)};{share(b)};1" '
                f'keyPoints="0;0;1;1" keySplines="0 0 1 1;.6 0 .25 1;0 0 1 1" path="{d}"/>')
        flow.append(f'<g>{show}{move}<g transform="translate({rest[0]:g} {rest[1]:g})">{part}</g></g>')
        still.append(f'<g transform="translate({rest[0]:g} {rest[1]:g})">{part}</g>')


def on_curve(p0, c, p1, u):
    """The point a share u of the way along the quadratic curve from p0 to p1 with control point c."""
    return tuple((1 - u) ** 2 * a + 2 * (1 - u) * u * b + u * u * e for a, b, e in zip(p0, c, p1))


def away(point, origin):
    """A point as the path of a "travel" wants it, counted from where the thing rests."""
    return f"{point[0] - origin[0]:g} {point[1] - origin[1]:g}"


rnd = random.Random(7)
back.append(rect(0, 0, W, H, 18, fill=GROUND))

# ---- a person's device: what is drawn inside it stays on it ----------------------------------------
PX, PY, PW, PH = 40, 36, 250, 432
IX, IR = PX + 22, PX + PW - 22  # the left and right edge of what the screen holds
front.append(rect(PX, PY, PW, PH, 34, fill=SURFACE, stroke=DEVICE, stroke_width=2))
front.append(rect(PX + PW / 2 - 32, PY + 14, 64, 8, 4, fill=LINE))
text(front, PX + PW / 2, PY + PH + 28, "a person's device", NAME, INK, "middle", 500)
text(front, PX + PW / 2, PY + PH + 48, "what is inside stays on it", anchor="middle")

# the model's copy, top right of the screen, where it arrives and trains
TC, TG = 12, 3
TILE = (IR - 3 * TC - 2 * TG, 72)
tile = [rnd.random() for _ in range(9)]
for k, v in enumerate(tile):
    x, y = TILE[0] + (k % 3) * (TC + TG), TILE[1] + (k // 3) * (TC + TG)
    front.append(rect(x, y, TC, TC, 3, fill=warm(v)))
    flow.append(rect(x, y, TC, TC, 3, fill=ORANGE_HI, opacity=0, inner=anim("opacity", [
        (1.95 + 0.05 * k, 0), (2.2 + 0.05 * k, 0.9), (2.7 + 0.05 * k, 0), (3.0 + 0.05 * k, 0), (3.25 + 0.05 * k, 0.9), (3.75 + 0.05 * k, 0)])))
text(front, IX, 90, "the model", NAME, INK, weight=500)
text(front, IX, 110, "trains here")

# the person's records, as the turns of a conversation with a health twin
text(front, IX, 146, "on the person's records")
for k in range(3):
    w, left = 70 + rnd.random() * 44, k % 2 == 0
    x, y = (IX if left else IR - w), 158 + 30 * k
    front.append(rect(x, y, w, 22, 11, fill=BLUE if left else PALE))
    flow.append(rect(x, y, w, 22, 11, fill="#ffffff", opacity=0, inner=answer(2.3 + 0.3 * k, 0.5, 0.2, 0.4)))

# the update: clipped, then the device's own noise among its cells
UY, UC, UG, UN = 305, 12, 2, 10
UW = UN * (UC + UG) - UG
text(front, IX, 272, "the update is clipped and")
text(front, IX, 290, "gets the device's own noise")
noisy = sorted(rnd.sample(range(UN), UN // 2))
update = [NOISE if j in noisy else mix(ORANGE, ORANGE_HI, rnd.random()) for j in range(UN)]
for j in range(UN):
    x, born = IX + j * (UC + UG), (4.8 if j in noisy else 3.8) + 0.06 * j  # the update first, then the noise
    still.append(rect(x, UY, UC, UC, 3, fill=update[j]))
    flow.append(rect(x, UY, UC, UC, 3, fill=update[j], inner=anim("opacity", [(born, 0), (born + 0.3, 1), (6.7, 1), (6.9, 0)])))

# the ledger: this person's receipts, each the same object as the large one
text(front, IX, 342, "a receipt is written first")
SLIP_W, SLIP_H = 150, 26
slips = (("#1", "ε 2.75"), ("#2", "ε 4.09"), ("#3", "ε 5.17"))
for i, (no, eps) in enumerate(slips):
    y, last = 354 + 34 * i, i == len(slips) - 1
    if i:
        front.append(f'<path d="M{IX + 20} {y - 8} L{IX + 20} {y}" stroke="{LINE}" stroke-width="2"/>')
    front.append(rect(IX, y, SLIP_W, SLIP_H, 4, fill=PAPER if last else mix(SURFACE, PAPER, 0.5)))
    text(front, IX + 12, y + 17.5, no, 13, PRINT, weight=500, mono=True)
    text(front, IX + SLIP_W - 12, y + 17.5, eps, 13, PRINT, "end", mono=True)
SLIP_Y = 354 + 34 * (len(slips) - 1)
flow.append(rect(IX - 3, SLIP_Y - 3, SLIP_W + 6, SLIP_H + 6, 6, fill="none", stroke=INK, stroke_width=2, opacity=0, inner=answer(5.6, 1, 0.3, 0.8)))

# ---- the shared model ------------------------------------------------------------------------------
GC, GG = 15, 4
GRID = (850, 44)
GS = 6 * (GC + GG) - GG
ARRIVE = (GRID[0] - 6, GRID[1] + 84)  # where an update comes in
for i in range(6):
    for j in range(6):
        x, y = GRID[0] + j * (GC + GG), GRID[1] + i * (GC + GG)
        far = math.hypot(x - ARRIVE[0], y + GC / 2 - ARRIVE[1]) / 150
        front.append(rect(x, y, GC, GC, 3.5, fill=warm(rnd.random())))
        flow.append(rect(x, y, GC, GC, 3.5, fill=ORANGE_HI, opacity=0, inner=answer(8.2 + 0.5 * far, 0.75, 0.25, 0.6)))
text(front, GRID[0] + GS, GRID[1] + GS + 30, "the shared model", NAME, INK, "end", 500)
text(front, GRID[0] + GS, GRID[1] + GS + 52, "kept by the coordinator,", anchor="end")
text(front, GRID[0] + GS, GRID[1] + GS + 70, "published after every round", anchor="end")

# ---- what travels: the model to the device, the noisy update back --------------------------------
down = ((GRID[0] - 6, GRID[1] + 26), (560, -4), (TILE[0] + 21, TILE[1] + 21))
up0, up1, upc = (IX + UW / 2, UY + UC / 2), (PX + PW + 6, UY + UC / 2), (450, 96)
for a, c, b in (down, (up1, upc, ARRIVE)):
    back.append(f'<path d="M{a[0]:g} {a[1]:g} Q{c[0]:g} {c[1]:g} {b[0]:g} {b[1]:g}" fill="none" stroke="{LINE}" stroke-width="1.5"/>')

rest = on_curve(*down, 0.3)
copy = "".join(rect(-16 + (k % 3) * 11, -16 + (k // 3) * 11, 9, 9, 2, fill=warm(v)) for k, v in enumerate(tile))
travel([copy], rest, f"M{away(down[0], rest)} Q{away(down[1], rest)} {away(down[2], rest)}", 0.5, 1.9)

rest = on_curve(up1, upc, ARRIVE, 0.56)
train = [rect(-UW / 2 + j * (UC + UG), -UC / 2, UC, UC, 3, fill=update[j]) for j in reversed(range(UN))]
tag = f'<text y="{-UC / 2 - 10:g}" font-size="13" fill="{INK}" text-anchor="middle" font-family="{MONO}">#3 0f1b240e…</text>'
travel([tag] + train, rest, f"M{away(up0, rest)} L{away(up1, rest)} Q{away(upc, rest)} {away(ARRIVE, rest)}", 6.7, 8.2, lag=0.004)
text(front, 470, 236, "only the noisy update leaves,", NAME, INK, weight=500)
text(front, 470, 257, "with the receipt's number and hash")

# ---- one receipt, large ----------------------------------------------------------------------------
RX, RY, RW, ROW, HEAD = 322, 290, 338, 32, 44
rows = (("hash of the update", "abed1f09…5e2a26a5"), ("clipped to", "0.5"), ("noise added here", "std 1.5"),
        ("privacy so far", "ε 5.17 of 8.00"), ("hash of the noise seed", "dd37c0f1…618c6e71"), ("hash of receipt #2", "6a01909a…655c6726"))
bottom = RY + HEAD + ROW * len(rows) + 6
front.append(f'<path d="M{IX + SLIP_W} {SLIP_Y} L{RX} {RY + 8} L{RX} {bottom} L{IX + SLIP_W} {SLIP_Y + SLIP_H} Z" fill="{PAPER}" opacity="0.14"/>')
teeth = "".join(f" L{RX + RW - RW / 44 * i:g} {bottom + (6 if i % 2 else 0)}" for i in range(1, 44))
front.append(f'<path d="M{RX} {bottom} L{RX} {RY + 8} Q{RX} {RY} {RX + 8} {RY} L{RX + RW - 8} {RY} Q{RX + RW} {RY} {RX + RW} {RY + 8} '
             f'L{RX + RW} {bottom}{teeth} Z" fill="{PAPER}"/>')
text(front, RX + 18, RY + 28, "Receipt #3", NAME, PRINT, weight=500)
text(front, RX + RW - 18, RY + 28, "p05, round 3", 13, PRINT, "end", mono=True)
for i, (label, value) in enumerate(rows):
    y = RY + HEAD + ROW * i
    front.append(f'<path d="M{RX + 18} {y} L{RX + RW - 18} {y}" stroke="{mix(PAPER, PRINT, 0.3 if i == 0 else 0.14)}" stroke-width="{1.5 if i == 0 else 1}"/>')
    text(front, RX + 18, y + 21, label, LABEL, PRINT)
    text(front, RX + RW - 18, y + 21, value, 13, PRINT, "end", mono=True)
text(front, RX, bottom + 34, "A receipt never holds the records,")
text(front, RX, bottom + 52, "the update or the noise.")

# ---- who uses the receipts -------------------------------------------------------------------------
UX, UWID, PAD = 684, 276, 16
LX, EX = UX + PAD, UX + UWID - PAD  # the left and right edge of what a card holds
text(front, UX, RY - 12, "Three things use the receipts")


def card(y, h, title, words):
    """One of the three cards on the right: its ground, its title and one line under it."""
    front.append(rect(UX, y, UWID, h, 12, fill=SURFACE))
    text(front, LX, y + 27, title, NAME, INK, weight=500)
    text(front, LX, y + 47, words)


# the checker: the coordinator's copy of an update against the receipt, and epsilon against the cap
y = RY
card(y, 126, "Independent checker", "each update has its receipt")
front.append(rect(LX, y + 60, 64, 26, 4, fill=PAPER))
text(front, LX + 32, y + 77.5, "#3", 13, PRINT, "middle", 500, mono=True)
front.append("".join(rect(EX - (UN - j) * 13 + 2, y + 67.5, 11, 11, 3, fill=update[j]) for j in range(UN)))
CX = (LX + 64 + EX - UN * 13 + 2) / 2
front.append(f'<circle cx="{CX:g}" cy="{y + 73}" r="10" fill="{GREEN}"/>')
front.append(f'<path d="M{CX - 5:g} {y + 73.5} l3.6 3.6 l6.4 -7.8" fill="none" stroke="{GROUND}" stroke-width="2.4" stroke-linecap="round" stroke-linejoin="round"/>')
flow.append(f'<circle cx="{CX:g}" cy="{y + 73}" r="14" fill="none" stroke="{GREEN}" stroke-width="2" opacity="0">{answer(9.6, 1, 0.3, 0.7)}</circle>')
front.append(rect(LX, y + 98, EX - LX, 18, 5, fill=RAISED))
front.append(rect(LX, y + 98, (EX - LX) * 5.17 / 8, 18, 5, fill=BLUE))
text(front, LX + (EX - LX) * 5.17 / 8 - 8, y + 111.5, "ε 5.17", 13, GROUND, "end", 500)
text(front, EX - 8, y + 111.5, "cap 8.00", 13, INK, "end")

# the attacks: how often the guess is right, from 50% (chance) to 100%, against the limit the receipts give
y += 126 + 10
card(y, 124, "Attacks", "how often they are right")
B0, B1 = LX + 100, EX
PT = (B1 - B0) / 50  # the width of one percentage point
limit = B0 + 29.3 * PT
for k, (label, right) in enumerate((("canary people", 78), ("real records", 66))):
    by = y + 57 + 22 * k
    text(front, LX, by + 12.5, label, 13, INK)
    front.append(rect(B0, by, B1 - B0, 16, 4, fill=RAISED))
    front.append(rect(B0, by, (right - 50) * PT, 16, 4, fill=RED))
    text(front, B0 + (right - 50) * PT - 5, by + 12.5, f"{right}%", 13, GROUND, "end", 500)
front.append(f'<path d="M{limit:g} {y + 15} L{limit:g} {y + 99}" stroke="{INK}" stroke-width="1.5" stroke-dasharray="4 3"/>')
text(front, limit - 7, y + 27, "limit 79%", 13, INK, "end", 500)
text(front, B0, y + 114, "50%, chance", 13)
text(front, B1, y + 114, "100%", 13, MUTED, "end")

# the withdrawal: the device's own test on the published models, before and after the removal
y += 124 + 10
card(y, 144, "Withdrawal", "the device looks for its uploads")
Z0, ZS = LX + 16, 38  # where z = 0 is, and the width of one unit of z
edge, after, before = Z0 + 2.33 * ZS, Z0 + 0.99 * ZS, Z0 + 4.93 * ZS
front.append(rect(LX, y + 78, edge - LX - 1.5, 20, 5, fill=RAISED))
front.append(rect(edge + 1.5, y + 78, EX - edge - 1.5, 20, 5, fill=mix(SURFACE, ORANGE, 0.36)))
text(front, LX, y + 70, "finds nothing", 13, GREEN, weight=500)
text(front, EX, y + 70, "finds them", 13, ORANGE_HI, "end", 500)
front.append(f'<circle cx="{before:g}" cy="{y + 88}" r="6" fill="{ORANGE}"/>')
front.append(f'<circle cx="{after:g}" cy="{y + 88}" r="6" fill="{GREEN}"/>')
travel(['<circle r="6" fill="#ffffff"/>'], (after, y + 88), f"M{before - after:g} 0 L0 0", 10.8, 11.9)
still.pop()  # at rest the green dot is already there
flow.append(f'<circle cx="{after:g}" cy="{y + 88}" r="10" fill="none" stroke="{GREEN}" stroke-width="2" opacity="0">{answer(11.9, 1, 0.25, 0.7)}</circle>')
text(front, LX, y + 116, "after the removal", 13)
text(front, after, y + 133, "z = 0.99", 13, INK, "middle", mono=True)
text(front, before, y + 116, "before", 13, MUTED, "middle")
text(front, before, y + 133, "z = 4.93", 13, INK, "middle", mono=True)

# ---- the one sentence ------------------------------------------------------------------------------
text(front, PX, y + 144 - 28, "Each device adds its own noise and writes a receipt", BIG, INK, weight=500)
text(front, PX, y + 144, "before anything leaves it.", BIG, INK, weight=500)

desc = ("How Privacy Receipts works. A person's device holds the model's copy, the person's records, the update and the ledger of "
        "receipts, and what is inside stays on it. Every round the shared model comes to the device and trains there on the person's "
        "records. The update is clipped and gets the device's own noise, and a receipt is written first, which stays in the ledger. "
        "Only the noisy update leaves, with the receipt's number and hash, for the shared model, which the coordinator keeps and "
        "publishes after every round. One receipt, with the values of a real one (p05, round 3), holds: a hash of the update, the "
        "clipping norm 0.5, noise of standard deviation 1.5 added on the device, the person's privacy loss so far (epsilon 5.17 of a "
        "cap of 8.00), a hash of the noise seed and the hash of receipt 2. A receipt never holds the records, the update or the "
        "noise. Three things use the receipts. An independent checker finds, for each update the coordinator holds, its receipt, and "
        "computes epsilon again: 5.17 under the cap of 8.00. Attacks guess a yes/no secret about a person from their updates: they "
        "are right 78% of the time for planted canary people and 66% for real records, where 50% is chance and the receipts give a "
        "limit of 79%. After a withdrawal the device looks for its uploads in the published models with its own noise: before the "
        "removal it finds them (z = 4.93), after it it finds nothing (z = 0.99).")
style = ".still { display: none; } @media (prefers-reduced-motion: reduce) { .flow { display: none; } .still { display: inline; } }"
svg = (f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}" font-family="{SANS}" '
       f'role="img" aria-labelledby="title desc">\n<title id="title">Privacy Receipts: how it works</title>\n'
       f'<desc id="desc">{desc}</desc>\n<style>{style}</style>\n' + "\n".join(back + front)
       + '\n<g class="flow">\n' + "\n".join(flow) + '\n</g>\n<g class="still">\n' + "\n".join(still) + "\n</g>\n</svg>\n")
target = Path(__file__).resolve().parents[1] / "docs" / "pipeline.svg"
target.parent.mkdir(exist_ok=True)
target.write_text(svg)
print(f"wrote {target} ({len(svg):,} bytes)")
