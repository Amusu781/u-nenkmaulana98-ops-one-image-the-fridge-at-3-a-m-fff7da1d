#!/usr/bin/env python3
"""One Image: The Fridge at 3 A.M.

A Python program (standard library only) that draws a single image:
the inside of a fridge at 3 a.m., where the food is living its secret
night life. Four pickle spears are playing poker on a cheese-slice
table on the middle shelf -- one of them pushing a stack of pea-chips
into the pot -- while the milk carton stands guard with a torch and
the cake on the bottom shelf pretends its missing slice never
happened. A small clock on the back wall reads 3:00.

The program writes /output/entry.png (1024x1024 PNG, under 1 MiB).
It uses only the standard library: its own scanline rasterizer with
coverage anti-aliasing and its own PNG encoder built on zlib.
Everything is deterministic -- fixed geometry, no clock, no
environment reads, no unseeded randomness.
"""

import math
import os
import struct
import zlib

W = 1024
H = 1024
OUT_DIR = "/output"
OUT_PATH = "/output/entry.png"
MAX_BYTES = 1048576

# Framebuffer: 3 bytes per pixel, row major.
px = bytearray(W * H * 3)


def put(x, y, r, g, b):
    """Set one pixel, clipped."""
    if 0 <= x < W and 0 <= y < H:
        i = (y * W + x) * 3
        px[i] = r
        px[i + 1] = g
        px[i + 2] = b


def blend(x, y, r, g, b, a):
    """Blend a colour over one pixel with alpha a in [0, 1]."""
    if a <= 0.0:
        return
    if not (0 <= x < W and 0 <= y < H):
        return
    i = (y * W + x) * 3
    if a >= 1.0:
        px[i] = r
        px[i + 1] = g
        px[i + 2] = b
        return
    ia = 1.0 - a
    px[i] = int(px[i] * ia + r * a + 0.5)
    px[i + 1] = int(px[i + 1] * ia + g * a + 0.5)
    px[i + 2] = int(px[i + 2] * ia + b * a + 0.5)


def hline(y, x0, x1, r, g, b, a=1.0):
    """Fill a horizontal run of pixels on one scanline."""
    if y < 0 or y >= H:
        return
    x0 = int(math.ceil(x0))
    x1 = int(math.floor(x1))
    if x1 < x0:
        return
    x0 = max(0, x0)
    x1 = min(W - 1, x1)
    if x1 < x0:
        return
    if a >= 1.0:
        row = bytes((r, g, b)) * (x1 - x0 + 1)
        i = (y * W + x0) * 3
        px[i:i + len(row)] = row
    else:
        for x in range(x0, x1 + 1):
            blend(x, y, r, g, b, a)


def hline_aa(y, xl, xr, r, g, b, a=1.0):
    """Fill a fractional horizontal span with edge coverage blending."""
    if y < 0 or y >= H or xr < 0 or xl >= W:
        return
    xl = max(xl, 0.0)
    xr = min(xr, float(W - 1))
    xs = math.ceil(xl)
    xe = math.floor(xr)
    if xe >= xs:
        hline(y, xs, xe, r, g, b, a)
    lp = math.floor(xl)
    if lp < xs and 0 <= lp < W:
        blend(lp, y, r, g, b, a * (lp + 1.0 - xl))
    rp = math.floor(xr)
    if rp > xe and 0 <= rp < W:
        blend(rp, y, r, g, b, a * (xr - rp))


def fill_rect(x0, y0, x1, y1, r, g, b, a=1.0):
    y0 = max(0, int(math.floor(y0)))
    y1 = min(H - 1, int(math.ceil(y1)))
    for y in range(y0, y1 + 1):
        hline(y, x0, x1, r, g, b, a)


def vgrad_rect(x0, y0, x1, y1, top, bot, a=1.0):
    """Vertical gradient rectangle, top colour to bottom colour."""
    y0i = max(0, int(math.floor(y0)))
    y1i = min(H - 1, int(math.ceil(y1)))
    span = max(1.0, float(y1 - y0))
    for y in range(y0i, y1i + 1):
        t = (y - y0) / span
        r = int(top[0] + (bot[0] - top[0]) * t + 0.5)
        g = int(top[1] + (bot[1] - top[1]) * t + 0.5)
        b = int(top[2] + (bot[2] - top[2]) * t + 0.5)
        hline(y, x0, x1, r, g, b, a)


def fill_ellipse(cx, cy, rx, ry, r, g, b, a=1.0):
    """Scanline ellipse fill with anti-aliased edges."""
    if rx <= 0 or ry <= 0:
        return
    y0 = max(0, int(math.floor(cy - ry)))
    y1 = min(H - 1, int(math.ceil(cy + ry)))
    for y in range(y0, y1 + 1):
        dy = (y + 0.5 - cy) / ry
        if abs(dy) >= 1.0:
            continue
        hw = rx * math.sqrt(1.0 - dy * dy)
        hline_aa(y, cx - hw, cx + hw, r, g, b, a)


def fill_poly(pts, r, g, b, a=1.0):
    """Scanline polygon fill (even-odd via sorted intersections)."""
    ys = [p[1] for p in pts]
    y0 = max(0, int(math.floor(min(ys))))
    y1 = min(H - 1, int(math.ceil(max(ys))))
    n = len(pts)
    for y in range(y0, y1 + 1):
        yc = y + 0.5
        xs = []
        for i in range(n):
            x0, yy0 = pts[i]
            x1, yy1 = pts[(i + 1) % n]
            if (yy0 <= yc < yy1) or (yy1 <= yc < yy0):
                t = (yc - yy0) / (yy1 - yy0)
                xs.append(x0 + t * (x1 - x0))
        xs.sort()
        for k in range(0, len(xs) - 1, 2):
            hline_aa(y, xs[k], xs[k + 1], r, g, b, a)


def fill_ring(cx, cy, ro, ri, r, g, b, a=1.0):
    """Filled annulus: outer radius ro, inner radius ri."""
    y0 = max(0, int(math.floor(cy - ro)))
    y1 = min(H - 1, int(math.ceil(cy + ro)))
    for y in range(y0, y1 + 1):
        dy = (y + 0.5 - cy) / ro
        if abs(dy) >= 1.0:
            continue
        hw = ro * math.sqrt(1.0 - dy * dy)
        dyi = (y + 0.5 - cy) / ri
        if abs(dyi) < 1.0:
            hwi = ri * math.sqrt(1.0 - dyi * dyi)
            hline_aa(y, cx - hw, cx - hwi, r, g, b, a)
            hline_aa(y, cx + hwi, cx + hw, r, g, b, a)
        else:
            hline_aa(y, cx - hw, cx + hw, r, g, b, a)


def thick_line(x0, y0, x1, y1, w, r, g, b, a=1.0):
    """A line with round caps, drawn as a quad plus end circles."""
    dx = x1 - x0
    dy = y1 - y0
    length = math.hypot(dx, dy) or 1.0
    nx = -dy / length * w / 2.0
    ny = dx / length * w / 2.0
    fill_poly([(x0 + nx, y0 + ny), (x1 + nx, y1 + ny),
               (x1 - nx, y1 - ny), (x0 - nx, y0 - ny)], r, g, b, a)
    fill_ellipse(x0, y0, w / 2.0, w / 2.0, r, g, b, a)
    fill_ellipse(x1, y1, w / 2.0, w / 2.0, r, g, b, a)


def rounded_rect(x0, y0, x1, y1, rad, r, g, b, a=1.0):
    fill_rect(x0 + rad, y0, x1 - rad, y1, r, g, b, a)
    fill_rect(x0, y0 + rad, x1, y1 - rad, r, g, b, a)
    for cx, cy in ((x0 + rad, y0 + rad), (x1 - rad, y0 + rad),
                   (x0 + rad, y1 - rad), (x1 - rad, y1 - rad)):
        fill_ellipse(cx, cy, rad, rad, r, g, b, a)


def radial_glow(cx, cy, rx, ry, r, g, b, peak):
    """Soft elliptical light falloff blended over the scene."""
    x0 = max(0, int(cx - rx))
    x1 = min(W - 1, int(cx + rx))
    y0 = max(0, int(cy - ry))
    y1 = min(H - 1, int(cy + ry))
    for y in range(y0, y1 + 1):
        ny = (y - cy) / ry
        for x in range(x0, x1 + 1):
            nx = (x - cx) / rx
            d2 = nx * nx + ny * ny
            if d2 >= 1.0:
                continue
            d = math.sqrt(d2)
            alpha = peak * (1.0 - d) * (1.0 - d)
            if alpha > 0.004:
                blend(x, y, r, g, b, alpha)


def soft_shadow(cx, cy, rx, ry, alpha):
    """A blurred-looking dark ellipse built from stacked layers."""
    for k in range(5, 0, -1):
        f = k / 5.0
        fill_ellipse(cx, cy, rx * (1.0 + 0.30 * f), ry * (1.0 + 0.30 * f),
                     10, 14, 22, alpha * 0.30 * f)


# ---------------------------------------------------------------- scene ---

def draw_wall():
    vgrad_rect(0, 70, W, H, (44, 58, 80), (18, 26, 40))
    # Ceiling strip.
    vgrad_rect(0, 0, W, 70, (38, 48, 66), (26, 34, 50))
    # Side walls, slightly slanted in perspective, darker than the back.
    fill_poly([(0, 0), (150, 70), (150, H), (0, H)], 15, 21, 33)
    fill_poly([(W, 0), (874, 70), (874, H), (W, H)], 15, 21, 33)
    thick_line(150, 70, 150, H, 2, 90, 105, 130, 0.35)
    thick_line(874, 70, 874, H, 2, 90, 105, 130, 0.35)


def draw_bulb():
    # Fixture and the warm bulb itself, top centre.
    rounded_rect(468, 12, 556, 46, 8, 58, 62, 72)
    fill_ellipse(512, 56, 25, 13, 255, 232, 175)
    fill_ellipse(512, 54, 14, 8, 255, 246, 214)
    # The bulb's light washing down the back wall.
    radial_glow(512, 60, 470, 350, 255, 205, 140, 0.40)
    radial_glow(512, 60, 220, 170, 255, 220, 160, 0.50)


def draw_condensation():
    # A few faint droplets on the cold back wall (fixed positions).
    for (x, y, r) in ((300, 180, 3), (340, 420, 2), (660, 400, 3),
                      (700, 700, 2), (330, 700, 2), (820, 480, 3),
                      (240, 500, 2), (790, 180, 2), (430, 200, 2),
                      (600, 760, 2), (250, 260, 2), (860, 640, 2)):
        fill_ellipse(x, y, r, r, 220, 230, 240, 0.14)


def draw_clock():
    cx, cy, r = 678, 148, 46
    fill_ring(cx, cy, r, r - 7, 38, 42, 50)
    fill_ellipse(cx, cy, r - 7, r - 7, 240, 242, 235)
    # Twelve tick marks.
    for k in range(12):
        ang = math.radians(k * 30.0)
        x0 = cx + 33 * math.sin(ang)
        y0 = cy - 33 * math.cos(ang)
        x1 = cx + 39 * math.sin(ang)
        y1 = cy - 39 * math.cos(ang)
        thick_line(x0, y0, x1, y1, 3, 40, 44, 52)
    # 3:00 -- hour hand points right, minute hand points up.
    thick_line(cx, cy, cx + 23, cy, 6, 30, 32, 38)
    thick_line(cx, cy, cx, cy - 33, 5, 30, 32, 38)
    fill_ellipse(cx, cy, 4.5, 4.5, 30, 32, 38)


def draw_shelves():
    for sy in (330, 585, 815):
        fill_rect(150, sy, 874, sy + 10, 150, 175, 205, 0.30)
        fill_rect(150, sy + 10, 874, sy + 12, 205, 225, 240)
        fill_rect(150, sy + 12, 874, sy + 18, 10, 14, 22, 0.45)


def draw_jar():
    # A jar of spare pickles on the top shelf, left.
    for (x, top, bot) in ((232, 252, 318), (252, 246, 320), (272, 252, 318)):
        thick_line(x, top, x, bot, 18, 90, 140, 60)
    rounded_rect(205, 215, 295, 330, 12, 185, 205, 195, 0.32)
    fill_rect(205, 215, 295, 238, 148, 62, 62)
    fill_rect(205, 236, 295, 240, 110, 45, 45)


def draw_eggs():
    # A carton of eggs, top shelf, centre-left.
    rounded_rect(375, 292, 525, 330, 8, 150, 165, 180)
    for x in (395, 430, 465, 500):
        fill_ellipse(x, 290, 16, 20, 246, 240, 222)
        fill_ellipse(x + 3, 294, 9, 12, 228, 220, 200)


def draw_milk():
    # The milk carton standing guard on the top shelf, right.
    body = [(745, 330), (825, 330), (825, 235),
            (805, 200), (765, 200), (745, 235)]
    fill_poly(body, 238, 242, 246)
    # Shading on its right side.
    fill_poly([(800, 330), (825, 330), (825, 235), (805, 200),
               (800, 200), (800, 330)], 200, 208, 216, 0.55)
    fill_poly([(745, 275), (825, 275), (825, 300), (745, 300)],
              70, 120, 190)
    fill_poly([(745, 300), (825, 300), (825, 307), (745, 307)],
              200, 70, 70)
    # Gable cap.
    fill_poly([(775, 192), (795, 192), (795, 202), (775, 202)],
              70, 120, 190)
    # Torch beam: a pale cone of light aimed down at the poker table.
    # (The torch itself is the milk carton's; the beam is the tell.)
    fill_poly([(798, 246), (828, 256), (660, 600), (560, 600)],
              255, 240, 180, 0.12)


def draw_cheese_table():
    # The tabletop is a slice of cheese lying on the middle shelf.
    soft_shadow(512, 600, 225, 22, 0.55)
    fill_ellipse(512, 596, 220, 54, 200, 158, 58)
    fill_ellipse(512, 588, 220, 54, 246, 206, 96)
    # Cheese holes.
    for (x, y, rx, ry) in ((440, 580, 12, 6), (590, 596, 10, 5),
                           (520, 606, 8, 4), (650, 580, 7, 4)):
        fill_ellipse(x, y, rx, ry, 196, 152, 52)


def draw_card(cx, cy, ang, pip):
    a = math.radians(ang)
    ca, sa = math.cos(a), math.sin(a)
    hw, hh = 18, 25
    outer = []
    inner = []
    for sx, sy in ((-hw, -hh), (hw, -hh), (hw, hh), (-hw, hh)):
        outer.append((cx + sx * 1.14 * ca - sy * 1.14 * sa,
                      cy + sx * 1.14 * sa + sy * 1.14 * ca))
        inner.append((cx + sx * ca - sy * sa,
                      cy + sx * sa + sy * ca))
    fill_poly(outer, 120, 125, 135)
    fill_poly(inner, 246, 246, 240)
    # A single pip in the middle: red diamond or dark-green club dot.
    if pip == "red":
        fill_poly([(cx, cy - 8), (cx + 6, cy), (cx, cy + 8), (cx - 6, cy)],
                  200, 60, 60)
    else:
        fill_ellipse(cx, cy, 6, 6, 60, 110, 60)


def draw_pea(x, y, r=8):
    fill_ellipse(x, y, r, r, 110, 170, 70)
    fill_ellipse(x - 2.5, y - 2.5, r * 0.38, r * 0.38, 175, 218, 125)


def draw_pickle(bx, by, tx, ty, w):
    """One pickle spear, leaning from base (bx, by) to top (tx, ty)."""
    dx = tx - bx
    dy = ty - by
    length = math.hypot(dx, dy) or 1.0
    nx = -dy / length
    ny = dx / length
    # Body with rounded ends.
    thick_line(bx, by, tx, ty, w, 96, 146, 62)
    # Lighter belly stripe down one side.
    off = w * 0.16
    thick_line(bx + nx * off, by + ny * off,
               tx + nx * off, ty + ny * off,
               w * 0.42, 150, 192, 96)
    # Bumps along both edges.
    for t in (0.28, 0.52, 0.76):
        mx = bx + dx * t
        my = by + dy * t
        fill_ellipse(mx + nx * w * 0.34, my + ny * w * 0.34, 4, 4,
                     64, 104, 42)
        fill_ellipse(mx - nx * w * 0.34, my - ny * w * 0.34, 4, 4,
                     64, 104, 42)
    # Gloss highlight.
    thick_line(bx + nx * w * 0.28, by + ny * w * 0.28,
               tx + nx * w * 0.28, ty + ny * w * 0.28,
               5, 255, 255, 255, 0.35)
    # Two small eyes near the top end, looking at the game.
    ey = ty + 18
    fill_ellipse(tx - 11, ey, 6, 7, 250, 250, 246)
    fill_ellipse(tx + 11, ey, 6, 7, 250, 250, 246)
    fill_ellipse(tx - 10, ey + 1, 3, 3.5, 30, 34, 30)
    fill_ellipse(tx + 12, ey + 1, 3, 3.5, 30, 34, 30)


def draw_poker_game():
    # Back two players first, so the table overlaps their bases.
    draw_pickle(452, 560, 438, 462, 48)
    draw_pickle(572, 560, 586, 462, 48)
    draw_cheese_table()
    # Warm sheen where the bulb light catches the cheese.
    fill_ellipse(512, 572, 180, 38, 255, 225, 150, 0.10)
    # Soft contact shadows where each pickle meets the table.
    for (sx, sy) in ((452, 562), (572, 562), (398, 592), (626, 592)):
        fill_ellipse(sx, sy, 30, 8, 120, 95, 40, 0.35)
    # Cards fanned on the cheese.
    draw_card(468, 566, -18, "red")
    draw_card(545, 572, 12, "green")
    draw_card(606, 560, 28, "red")
    draw_card(420, 580, -32, "green")
    # The pot: a pile of peas in the middle of the table.
    for (x, y, r) in ((512, 566, 9), (496, 574, 8), (528, 574, 8),
                      (504, 558, 8), (520, 558, 8), (512, 578, 7),
                      (488, 564, 7), (536, 564, 7)):
        draw_pea(x, y, r)
    # A stack of pea-chips being pushed in by the front-left pickle.
    for (x, y) in ((452, 552), (462, 552), (457, 544), (452, 560),
                   (462, 560)):
        draw_pea(x, y, 7)
    # Front two players.
    draw_pickle(398, 590, 372, 448, 54)
    draw_pickle(626, 590, 652, 448, 54)
    # Arms reaching for the pot and the cards.
    thick_line(392, 520, 448, 556, 10, 80, 124, 52)
    thick_line(632, 520, 588, 562, 10, 80, 124, 52)


def draw_cake():
    # A cake on the bottom shelf with one slice already gone.
    soft_shadow(300, 820, 100, 12, 0.5)
    fill_ellipse(300, 816, 96, 11, 205, 210, 215, 0.7)
    fill_rect(215, 745, 385, 815, 214, 132, 152)
    fill_ellipse(300, 745, 85, 24, 240, 168, 186)
    # Frosting drips along the top edge.
    for x in (232, 262, 292, 322, 352, 378):
        fill_ellipse(x, 754, 7, 9, 240, 168, 186)
    # The missing wedge: a darker cut running from the centre out.
    fill_poly([(300, 745), (380, 737), (370, 759)], 170, 95, 115)
    # The stolen slice, lying on the shelf to the right, half eaten.
    fill_poly([(425, 812), (472, 812), (448, 784)], 240, 168, 186)
    fill_poly([(425, 812), (472, 812), (448, 800)], 214, 132, 152)
    # Crumbs.
    for (x, y) in ((400, 812), (488, 810), (410, 806)):
        fill_ellipse(x, y, 2.5, 2.5, 200, 140, 150)


def draw_leftovers():
    # Stacked leftover tubs, bottom shelf, right.
    soft_shadow(770, 818, 85, 10, 0.45)
    rounded_rect(690, 760, 850, 815, 10, 198, 212, 222)
    fill_rect(690, 760, 850, 772, 140, 160, 175)
    rounded_rect(705, 712, 835, 760, 10, 210, 222, 230)
    fill_rect(705, 712, 835, 724, 150, 168, 182)


def draw_crisper():
    # The crisper drawer at the very bottom, vegetables peeking out.
    soft_shadow(512, 1000, 330, 14, 0.5)
    rounded_rect(190, 880, 834, 1000, 12, 168, 184, 200, 0.55)
    fill_rect(190, 880, 834, 894, 120, 134, 150, 0.55)
    # Carrots and lettuce poking above the drawer front.
    fill_poly([(300, 884), (330, 884), (315, 836)], 224, 130, 60)
    fill_poly([(360, 884), (392, 884), (376, 842)], 214, 122, 54)
    fill_ellipse(330, 836, 10, 6, 90, 150, 70)
    fill_ellipse(376, 842, 10, 6, 90, 150, 70)
    fill_ellipse(470, 862, 34, 22, 96, 158, 72)
    fill_ellipse(560, 868, 28, 18, 110, 170, 80)
    fill_ellipse(650, 860, 30, 20, 88, 148, 66)
    # Drawer handle.
    rounded_rect(452, 922, 572, 940, 8, 120, 134, 150, 0.8)


def apply_light():
    """Warm wash from the bulb plus a dark vignette at the edges."""
    for y in range(H):
        ny = (y - 512) / 640.0
        ny2 = ny * ny
        base = y * W
        for x in range(W):
            nx = (x - 512) / 640.0
            d2 = nx * nx + ny2
            t = (d2 - 0.35) / 0.9
            if t < 0.0:
                t = 0.0
            elif t > 1.0:
                t = 1.0
            f = 1.0 - 0.38 * t * t
            bx = (x - 512) / 760.0
            by = (y - 40) / 760.0
            bd2 = bx * bx + by * by
            w = 1.0 - bd2 / 1.1
            if w < 0.0:
                w = 0.0
            wk = w * 0.16
            i = (base + x) * 3
            r = px[i]
            g = px[i + 1]
            b = px[i + 2]
            if wk > 0.0:
                r = int(r + (255 - r) * wk + 0.5)
                g = int(g + (214 - g) * wk + 0.5)
                b = int(b + (150 - b) * wk + 0.5)
            px[i] = int(r * f + 0.5)
            px[i + 1] = int(g * f + 0.5)
            px[i + 2] = int(b * f + 0.5)


def draw_scene():
    draw_wall()
    draw_bulb()
    draw_condensation()
    draw_clock()
    draw_shelves()
    draw_jar()
    draw_eggs()
    draw_milk()
    draw_poker_game()
    draw_cake()
    draw_leftovers()
    draw_crisper()


# ------------------------------------------------------------------ PNG ---

def _chunk(tag, data):
    out = struct.pack(">I", len(data)) + tag + data
    out += struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF)
    return out


def _build_png(comp):
    ihdr = struct.pack(">IIBBBBB", W, H, 8, 2, 0, 0, 0)
    return (b"\x89PNG\r\n\x1a\n" + _chunk(b"IHDR", ihdr)
            + _chunk(b"IDAT", comp) + _chunk(b"IEND", b""))


def _encode_filter0():
    raw = bytearray()
    for y in range(H):
        raw.append(0)
        raw += px[y * W * 3:(y + 1) * W * 3]
    return _build_png(zlib.compress(bytes(raw), 9))


def _encode_paeth():
    """Fallback encoder using the Paeth filter (better on smooth art)."""
    raw = bytearray()
    prev = bytes(W * 3)
    for y in range(H):
        row = px[y * W * 3:(y + 1) * W * 3]
        raw.append(4)
        filt = bytearray(W * 3)
        for i in range(W * 3):
            a = row[i - 3] if i >= 3 else 0
            b = prev[i]
            c = prev[i - 3] if i >= 3 else 0
            p = a + b - c
            pa = abs(p - a)
            pb = abs(p - b)
            pc = abs(p - c)
            if pa <= pb and pa <= pc:
                pr = a
            elif pb <= pc:
                pr = b
            else:
                pr = c
            filt[i] = (row[i] - pr) & 0xFF
        raw += filt
        prev = bytes(row)
    return _build_png(zlib.compress(bytes(raw), 9))


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    for name in os.listdir(OUT_DIR):
        path = os.path.join(OUT_DIR, name)
        if os.path.isfile(path):
            os.remove(path)
    draw_scene()
    apply_light()
    data = _encode_filter0()
    if len(data) > MAX_BYTES:
        alt = _encode_paeth()
        if len(alt) < len(data):
            data = alt
    with open(OUT_PATH, "wb") as f:
        f.write(data)
    print("wrote", OUT_PATH, len(data), "bytes")


if __name__ == "__main__":
    main()
