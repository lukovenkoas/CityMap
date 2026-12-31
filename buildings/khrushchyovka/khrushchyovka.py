# Procedural low-poly "khrushchyovka" for Unity (one mesh, one material, one 2048 atlas).
# Run: blender -b --factory-startup --python khrushchyovka.py -- [render]
import bpy, math, random, os, sys
import numpy as np
from mathutils import Vector

OUT = r"C:\Temp\3D\out"
SEED = 7
os.makedirs(os.path.join(OUT, "preview"), exist_ok=True)
random.seed(SEED)
RNG = np.random.default_rng(SEED)
rnd = random.random

# ---------------------------------------------------------------- dimensions (m)
BAY, PL, FH, NF = 3.0, 1.4, 2.8, 5
FRONT = ['w', 'w', 's', 'w', 'b', 'b', 'W', 's', 'w', 'b', 'b', 'w', 's', 'w', 'W']
BACK = ['W', 'b', 'k', 'w', 'b', 'k', 'w', 'W', 'b', 'k', 'w', 'b', 'k', 'w', 'W']
L = BAY * len(FRONT)
D = 12.0
T = PL + NF * FH          # top of last floor
H = T + 0.5               # top of frieze / eave
R = 0.14                  # window recess depth

# ---------------------------------------------------------------- atlas layout (8x8 cells of 256px)
A, ATLAS, CELL = 8, 2048, 256
LAYOUT = {
    'C0': (0, 0, 2, 2), 'C1': (2, 0, 2, 2), 'C2': (0, 2, 2, 2), 'C3': (2, 2, 2, 2),
    'W_pvc': (4, 0, 1, 1), 'W_wood': (5, 0, 1, 1), 'W_pvcc': (6, 0, 1, 1), 'W_woodc': (7, 0, 1, 1),
    'W_gsun': (4, 1, 1, 1), 'W_gsq': (5, 1, 1, 1), 'W_old': (6, 1, 1, 1), 'W_blind': (7, 1, 1, 1),
    'W_stair': (4, 2, 1, 2), 'Door': (5, 2, 1, 2), 'BD_pvc': (6, 2, 1, 2), 'BD_wood': (7, 2, 1, 2),
    'Plinth0': (0, 4, 2, 1), 'Plinth1': (2, 4, 2, 1), 'Frieze': (4, 4, 2, 1), 'B_conc': (6, 4, 2, 1),
    'B_rail': (0, 5, 2, 1), 'B_glz_w': (2, 5, 2, 1), 'B_glz_b': (4, 5, 2, 1), 'B_sheet': (6, 5, 2, 1),
    'Roof': (0, 6, 2, 2), 'Brick': (2, 6, 1, 1), 'Metal': (3, 6, 1, 1), 'AC_f': (4, 6, 1, 1),
    'AC_s': (5, 6, 1, 1), 'Recess': (6, 6, 1, 1), 'Step': (7, 6, 1, 1),
    'Rust': (2, 7, 1, 1), 'Canopy': (3, 7, 1, 1), 'W_gsun2': (4, 7, 1, 1), 'W_pvc2': (5, 7, 1, 1),
    'B_rail2': (6, 7, 1, 1), 'Dark': (7, 7, 1, 1),
}

# ================================================================= TEXTURE PAINTING
def vnoise(h, w, cell, rng):
    gh, gw = int(h / cell) + 2, int(w / cell) + 2
    g = rng.random((gh, gw))
    ys, xs = np.arange(h) / cell, np.arange(w) / cell
    y0, x0 = ys.astype(int), xs.astype(int)
    fy, fx = ys - y0, xs - x0
    fy, fx = (fy * fy * (3 - 2 * fy))[:, None], (fx * fx * (3 - 2 * fx))[None, :]
    a, b = g[np.ix_(y0, x0)], g[np.ix_(y0, x0 + 1)]
    c, d = g[np.ix_(y0 + 1, x0)], g[np.ix_(y0 + 1, x0 + 1)]
    return (a * (1 - fx) + b * fx) * (1 - fy) + (c * (1 - fx) + d * fx) * fy


def fbm(h, w, cell, rng, octv=4):
    s, amp, tot = np.zeros((h, w)), 1.0, 0.0
    for i in range(octv):
        s += amp * vnoise(h, w, max(cell / 2 ** i, 1.0), rng)
        tot += amp
        amp *= 0.5
    return s / tot


def grid(h, w):
    yy, xx = np.mgrid[0:h, 0:w]
    return yy / h, xx / w  # normalized, row 0 = top


CONC_BASES = [(0.72, 0.70, 0.65), (0.69, 0.68, 0.64), (0.74, 0.72, 0.66), (0.68, 0.67, 0.64)]


def concrete(h, w, rng, base=None, dark=1.0):
    base = np.array(base or CONC_BASES[rng.integers(len(CONC_BASES))]) * (0.94 + 0.08 * rng.random()) * dark
    n = fbm(h, w, 48, rng, 5)
    img = np.ones((h, w, 3)) * base * (0.92 + 0.14 * n)[..., None]
    st = fbm(h, w, 90, rng, 4)
    img *= np.where(st > 0.62, 0.90 + 0.05 * n, 1.0)[..., None]
    lp = fbm(h, w, 70, rng, 4)
    img = np.where((lp > 0.70)[..., None], img * 1.04 + 0.02, img)
    img *= (0.95 + 0.07 * rng.random((h, w)))[..., None]
    return img


def streaks(img, rng, count, xr=(0, 1), ys=(0, 0.3), strength=0.22, width=(2, 7), length=(0.3, 1.0)):
    h, w, _ = img.shape
    yy, xx = np.arange(h)[:, None], np.arange(w)[None, :]
    for _ in range(count):
        cx = rng.uniform(*xr) * w + 3 * np.sin(yy / rng.uniform(9, 25) + rng.uniform(0, 6))
        ww = rng.uniform(*width)
        y0, ln = rng.uniform(*ys) * h, rng.uniform(*length) * h
        m = np.exp(-((xx - cx) / ww) ** 2) * np.clip(1 - (yy - y0) / ln, 0, 1) * (yy >= y0)
        img *= (1 - m * strength * rng.uniform(0.5, 1.0))[..., None]


def seams(img, rng, edges='lrtb', th=5, blobs=True):
    h, w, _ = img.shape
    dark = np.array([0.24, 0.24, 0.23])
    m = np.zeros((h, w), bool)
    if 'l' in edges: m[:, :th] = True
    if 'r' in edges: m[:, -th:] = True
    if 't' in edges: m[:th, :] = True
    if 'b' in edges: m[-th:, :] = True
    img[m] = dark * (0.8 + 0.4 * rng.random((int(m.sum()), 1)))
    if not blobs:
        return
    yy, xx = np.mgrid[0:h, 0:w]
    pts = []
    for e in edges:
        n = int((h if e in 'lr' else w) / 24)
        for k in range(n):
            p = (k + rng.uniform(0.2, 0.8)) * (h if e in 'lr' else w) / n
            off = rng.uniform(0, 4)
            pts.append({'l': (p, off), 'r': (p, w - 1 - off), 't': (off, p), 'b': (h - 1 - off, p)}[e])
    for (py, px) in pts:
        r = rng.uniform(2.5, 6.5)
        rx = r * rng.uniform(0.7, 1.5)
        bm = ((yy - py) / r) ** 2 + ((xx - px) / rx) ** 2 < 1
        img[bm] = dark * rng.uniform(0.7, 1.0)


def edge_dirt(img, amount=0.15, bottom=0.15):
    h = img.shape[0]
    g = np.linspace(0, 1, h)[:, None]
    img *= (1 - amount * np.clip((g - (1 - bottom)) / bottom, 0, 1))[..., None]


def seg(h, w, x0, y0, x1, y1, th):
    yy, xx = np.mgrid[0:h, 0:w]
    dx, dy = x1 - x0, y1 - y0
    t = np.clip(((xx - x0) * dx + (yy - y0) * dy) / (dx * dx + dy * dy + 1e-9), 0, 1)
    return np.hypot(xx - x0 - t * dx, yy - y0 - t * dy) < th


def t_panel(rng, win=True):
    S = 512
    img = concrete(S, S, rng)
    streaks(img, rng, int(rng.integers(4, 10)), ys=(0, 0.6), strength=0.16)
    if win:  # grime running down from window sill corners
        for xr in [(0.23, 0.30), (0.70, 0.77), (0.4, 0.6)]:
            streaks(img, rng, 2, xr=xr, ys=(0.69, 0.71), strength=0.33, width=(3, 9), length=(0.15, 0.35))
        streaks(img, rng, 2, xr=(0.25, 0.75), ys=(0.15, 0.2), strength=0.2, width=(2, 5), length=(0.05, 0.12))
    edge_dirt(img, 0.14, 0.12)
    seams(img, rng)
    return img


def t_frieze(rng):
    img = concrete(256, 512, rng, dark=0.93)
    g = np.linspace(0, 1, 256)[:, None]
    img *= (0.7 + 0.3 * np.clip(g * 2, 0, 1))[..., None]
    streaks(img, rng, 14, ys=(0, 0.2), strength=0.3, length=(0.4, 1.0))
    seams(img, rng, 'lrb')
    return img


def t_plinth(rng, vent_x):
    h, w = 256, 512
    img = concrete(h, w, rng, base=(0.60, 0.59, 0.56))
    yy, xx = grid(h, w)
    if vent_x is not None:
        x0, x1, y0, y1 = vent_x - 0.11, vent_x + 0.11, 0.22, 0.48
        fr = (xx > x0 - 0.015) & (xx < x1 + 0.015) & (yy > y0 - 0.04) & (yy < y1 + 0.04)
        img[fr] *= 1.12
        hole = (xx > x0) & (xx < x1) & (yy > y0) & (yy < y1)
        img[hole] = (0.05, 0.05, 0.05)
        bars = hole & (((yy - y0) * h) % 14 < 4)
        img[bars] = (0.35, 0.33, 0.3)
        streaks(img, rng, 4, xr=(x0, x1), ys=(y1 + 0.03, y1 + 0.05), strength=0.4, width=(3, 8), length=(0.3, 0.5))
    moss = fbm(h, w, 30, rng, 4)
    wet = np.clip((yy - 0.55) / 0.45, 0, 1) * (0.5 + moss)
    img = img * (1 - 0.35 * wet[..., None]) + wet[..., None] * np.array([0.02, 0.04, 0.0])
    seams(img, rng, 'lrt')
    return img


GLASS_TOP, GLASS_BOT = np.array([0.50, 0.58, 0.64]), np.array([0.16, 0.20, 0.24])
CURTAINS = [(0.75, 0.68, 0.52), (0.62, 0.40, 0.38), (0.45, 0.55, 0.45), (0.80, 0.78, 0.72), (0.5, 0.45, 0.6)]
FRAMES = {'pvc': (0.90, 0.90, 0.88), 'wood': (0.36, 0.23, 0.15), 'old': (0.70, 0.70, 0.66)}


def glass(h, w, rng, dark=1.0):
    yy, xx = grid(h, w)
    g = GLASS_TOP * (1 - yy[..., None]) + GLASS_BOT * yy[..., None]
    refl = (((xx * w / h) + yy * 0.7 + rng.uniform(0, 1)) % 0.8 < 0.1) * 0.10
    return (g + refl[..., None]) * dark


def t_window(rng, frame='pvc', curt=False, blinds=False, grille=None, old=False):
    S = 256
    yy, xx = grid(S, S)
    img = glass(S, S, rng, 0.55 if old else 1.0)
    if curt:
        cc = np.array(CURTAINS[rng.integers(len(CURTAINS))])
        folds = 0.82 + 0.18 * np.sin(xx * S / 4.0)
        img = img * 0.55 + 0.45 * np.array([0.85, 0.85, 0.82])  # tulle
        wl, wr = rng.uniform(0.12, 0.3), rng.uniform(0.12, 0.3)
        m = (xx < wl) | (xx > 1 - wr)
        img[m] = (cc * folds[..., None])[m]
    if blinds:
        m = (yy * S) % 7 < 5
        img[m] = img[m] * 0.3 + 0.7 * np.array([0.82, 0.80, 0.74])
    fc = np.array(FRAMES[frame]) * (0.92 + 0.08 * rng.random())
    t, mull = 0.06, rng.choice([0.5, 0.42, 0.58])
    fm = (xx < t) | (xx > 1 - t) | (yy < t) | (yy > 1 - t) | (abs(xx - mull) < 0.025)
    fm |= (abs(yy - 0.32) < 0.02) & (xx > mull) if mull <= 0.5 else (abs(yy - 0.32) < 0.02) & (xx < mull)
    img[fm] = fc
    if frame != 'pvc':  # peeling paint
        pe = fbm(S, S, 12, rng, 3) > 0.62
        img[fm & pe] *= 0.6
    img[yy > 0.95] = (0.55, 0.56, 0.57)  # sill
    if grille:
        gc = [np.array((0.88, 0.88, 0.86)), np.array((0.12, 0.2, 0.15)), np.array((0.1, 0.1, 0.1))][rng.integers(3)]
        g = np.zeros((S, S), bool)
        th = 2.2
        g |= (xx < 0.03) | (xx > 0.97) | (yy < 0.03) | (yy > 0.97)
        if grille == 'sun':
            cx, cy = S * 0.5, S * 0.93
            for a in range(15, 170, 15):
                r = math.radians(a)
                g |= seg(S, S, cx + 25 * math.cos(r), cy - 25 * math.sin(r), cx + 400 * math.cos(r), cy - 400 * math.sin(r), th)
            yyp, xxp = np.mgrid[0:S, 0:S]
            rr = np.hypot(xxp - cx, yyp - cy)
            g |= (abs(rr - 25) < th) & (yyp < cy)
            g |= (abs(rr - 110) < th) & (yyp < cy)
        else:
            g |= ((xx * S) % 32 < 4) | (abs(yy - 0.5) < 0.015)
        img[g] = gc
    return img


def t_stair(rng):
    h, w = 512, 256
    yy, xx = grid(h, w)
    img = glass(h, w, rng) * 0.6 + 0.4 * np.array([0.62, 0.66, 0.66])
    dirt = fbm(h, w, 40, rng, 3)
    img *= (0.75 + 0.35 * dirt)[..., None]
    fc = np.array((0.80, 0.80, 0.77))
    fm = (xx < 0.08) | (xx > 0.92) | (yy < 0.03) | (yy > 0.97) | (abs(xx - 0.5) < 0.03)
    for k in range(1, 7):
        fm |= abs(yy - k / 7) < 0.012
    img[fm] = fc
    # one broken/plywood pane
    k = rng.integers(7)
    pm = (yy > k / 7 + 0.015) & (yy < (k + 1) / 7 - 0.015) & (xx > 0.53) & (xx < 0.92)
    img[pm] = (0.45, 0.36, 0.25)
    return img


def t_door(rng):
    h, w = 512, 256
    yy, xx = grid(h, w)
    col = np.array([(0.30, 0.26, 0.22), (0.25, 0.33, 0.30), (0.35, 0.35, 0.36)][rng.integers(3)])
    img = np.ones((h, w, 3)) * col * (0.85 + 0.3 * fbm(h, w, 30, rng, 4))[..., None]
    fr = (xx < 0.05) | (xx > 0.95) | (yy < 0.03)
    img[fr] *= 0.6
    for (y0, y1) in [(0.1, 0.45), (0.55, 0.9)]:
        m = (abs(xx - 0.15) < 0.01) | (abs(xx - 0.85) < 0.01)
        m = (m & (yy > y0) & (yy < y1)) | ((abs(yy - y0) < 0.005) | (abs(yy - y1) < 0.005)) & (xx > 0.15) & (xx < 0.85)
        img[m] *= 0.65
    img[(abs(xx - 0.82) < 0.025) & (abs(yy - 0.5) < 0.04)] = (0.7, 0.7, 0.68)
    img[(abs(xx - 0.5) < 0.12) & (abs(yy - 0.07) < 0.025)] = (0.85, 0.85, 0.8)  # sign
    return img


def t_bdoor(rng, frame):
    h, w = 512, 256
    yy, xx = grid(h, w)
    img = glass(h, w, rng)
    fc = np.array(FRAMES[frame])
    fm = (xx < 0.09) | (xx > 0.91) | (yy < 0.03) | (yy > 0.97) | (yy > 0.58)
    img[fm] = fc * (0.9 + 0.1 * fbm(h, w, 20, rng, 2))[fm][..., None]
    img[(abs(yy - 0.78) < 0.005) & (xx > 0.15) & (xx < 0.85)] *= 0.7
    return img


def t_bconc(rng):
    img = concrete(256, 512, rng, dark=0.97)
    streaks(img, rng, 18, ys=(0, 0.3), strength=0.25, length=(0.3, 0.9))
    edge_dirt(img, 0.3, 0.2)
    seams(img, rng, 'lr', th=2, blobs=False)
    return img


def t_rail(rng, w=512):
    h = 256
    yy, xx = grid(h, w)
    img = np.ones((h, w, 3)) * 0.30 * (0.8 + 0.4 * fbm(h, w, 40, rng, 3))[..., None]
    bc = np.array([(0.25, 0.45, 0.35), (0.85, 0.85, 0.82), (0.25, 0.35, 0.5), (0.2, 0.2, 0.2)][rng.integers(4)])
    m = ((xx * w) % 22 < 4) | (yy < 0.07) | (yy > 0.93) | (abs(yy - 0.5) < 0.015)
    img[m] = bc * (0.85 + 0.3 * rng.random())
    return img


def t_glz(rng, frame):
    h, w = 256, 512
    yy, xx = grid(h, w)
    img = glass(h, w, rng)
    n = 5
    for k in range(n):
        if rng.random() < 0.3:
            cc = np.array(CURTAINS[rng.integers(len(CURTAINS))])
            m = (xx > k / n) & (xx < (k + 1) / n) & (yy > 0.25)
            img[m] = img[m] * 0.3 + 0.7 * cc
        if rng.random() < 0.15:
            m = (xx > k / n) & (xx < (k + 1) / n)
            img[m] *= 0.4
    fc = np.array(FRAMES[frame])
    fm = (xx < 0.015) | (xx > 0.985) | (yy < 0.05) | (yy > 0.93) | (abs(yy - 0.25) < 0.02)
    for k in range(1, n):
        fm |= abs(xx - k / n) < 0.01
    img[fm] = fc
    return img


def t_sheet(rng, w=512):
    h = 256
    yy, xx = grid(h, w)
    col = np.array([(0.45, 0.30, 0.22), (0.30, 0.42, 0.55), (0.70, 0.66, 0.55), (0.55, 0.56, 0.57)][rng.integers(4)])
    img = np.ones((h, w, 3)) * col * (0.8 + 0.2 * np.sin(xx * w / 3.5))[..., None]
    img *= (0.85 + 0.3 * fbm(h, w, 40, rng, 3))[..., None]
    streaks(img, rng, 10, strength=0.3)
    return img


def t_roof(rng):
    S = 512
    yy, xx = grid(S, S)
    img = np.ones((S, S, 3)) * np.array([0.36, 0.38, 0.39]) * (0.85 + 0.3 * fbm(S, S, 50, rng, 4))[..., None]
    rib = (xx * S) % 12
    img[rib < 2] *= 1.25
    img[(rib >= 2) & (rib < 3)] *= 0.7
    img[((yy * S) % 128) < 2] *= 0.7
    rust = fbm(S, S, 40, rng, 4) > 0.70
    img[rust] = img[rust] * 0.7 + np.array([0.30, 0.18, 0.10]) * 0.3
    st = fbm(S, S, 80, rng, 3) > 0.6
    img[st] *= 0.75
    return img


def t_brick(rng):
    S = 256
    yy, xx = np.mgrid[0:S, 0:S]
    img = np.ones((S, S, 3)) * np.array([0.42, 0.20, 0.14])
    row = yy // 16
    off = (row % 2) * 16
    bid = (xx + off) // 32 + row * 37
    v = np.random.default_rng(3).random(4000)[bid % 4000]
    img *= (0.75 + 0.45 * v)[..., None]
    mort = ((yy % 16) < 2) | (((xx + off) % 32) < 2)
    img[mort] = (0.55, 0.53, 0.5)
    img *= (0.6 + 0.4 * np.clip(yy / S * 2, 0, 1))[..., None]  # soot on top
    return img


def t_flat(rng, col, var=0.2, cell=30):
    S = 256
    return np.ones((S, S, 3)) * np.array(col) * (1 - var / 2 + var * fbm(S, S, cell, rng, 4))[..., None]


def t_acf(rng):
    S = 256
    yy, xx = np.mgrid[0:S, 0:S]
    img = t_flat(rng, (0.86, 0.86, 0.84), 0.12)
    cx, cy, r = S * 0.36, S * 0.5, S * 0.34
    rr = np.hypot(xx - cx, yy - cy)
    img[rr < r] *= 0.55
    img[(rr < r) & ((rr % 9) < 2)] = (0.8, 0.8, 0.78)
    img[rr < r * 0.18] = (0.7, 0.7, 0.7)
    img[(xx > S * 0.76) & (xx < S * 0.94) & ((yy % 12) < 3) & (yy > 30) & (yy < S - 30)] *= 0.6
    edge_dirt(img, 0.3, 0.3)
    return img


def build_atlas():
    rng = RNG
    tiles = {
        'C0': t_panel(rng), 'C1': t_panel(rng), 'C2': t_panel(rng), 'C3': t_panel(rng, win=False),
        'W_pvc': t_window(rng, 'pvc'), 'W_wood': t_window(rng, 'wood'),
        'W_pvcc': t_window(rng, 'pvc', curt=True), 'W_woodc': t_window(rng, 'wood', curt=True),
        'W_gsun': t_window(rng, 'pvc', curt=True, grille='sun'), 'W_gsq': t_window(rng, 'old', grille='sq'),
        'W_old': t_window(rng, 'old', old=True), 'W_blind': t_window(rng, 'pvc', blinds=True),
        'W_gsun2': t_window(rng, 'wood', blinds=True, grille='sun'), 'W_pvc2': t_window(rng, 'pvc', curt=True),
        'W_stair': t_stair(rng), 'Door': t_door(rng), 'BD_pvc': t_bdoor(rng, 'pvc'), 'BD_wood': t_bdoor(rng, 'wood'),
        'Plinth0': t_plinth(rng, 0.5), 'Plinth1': t_plinth(rng, 0.3), 'Frieze': t_frieze(rng), 'B_conc': t_bconc(rng),
        'B_rail': t_rail(rng), 'B_rail2': t_rail(rng, 256), 'B_glz_w': t_glz(rng, 'pvc'), 'B_glz_b': t_glz(rng, 'wood'),
        'B_sheet': t_sheet(rng), 'Roof': t_roof(rng), 'Brick': t_brick(rng),
        'Metal': t_flat(rng, (0.70, 0.71, 0.72), 0.25), 'AC_f': t_acf(rng), 'AC_s': t_flat(rng, (0.84, 0.84, 0.82), 0.15),
        'Recess': t_flat(rng, (0.42, 0.41, 0.39), 0.3, 20), 'Step': t_flat(rng, (0.55, 0.54, 0.52), 0.35, 15),
        'Rust': t_flat(rng, (0.35, 0.2, 0.12), 0.4), 'Canopy': t_flat(rng, (0.50, 0.50, 0.49), 0.35, 20),
        'Dark': t_flat(rng, (0.05, 0.05, 0.05), 0.1),
    }
    atlas = np.ones((ATLAS, ATLAS, 3)) * 0.5
    for k, (c, r, w, h) in LAYOUT.items():
        t = tiles[k]
        assert t.shape[:2] == (h * CELL, w * CELL), (k, t.shape)
        atlas[r * CELL:(r + h) * CELL, c * CELL:(c + w) * CELL] = t
    atlas = np.clip(atlas, 0, 1)
    rgba = np.concatenate([atlas, np.ones((ATLAS, ATLAS, 1))], -1)[::-1].astype(np.float32)
    img = bpy.data.images.new("T_Khrushchyovka", ATLAS, ATLAS, alpha=False)
    img.pixels.foreach_set(rgba.ravel())
    img.filepath_raw = os.path.join(OUT, "T_Khrushchyovka.png")
    img.file_format = 'PNG'
    img.save()
    return img

# ================================================================= GEOMETRY
def uvrect(name):
    c, r, w, h = LAYOUT[name]
    e = 2.0 / ATLAS
    return (c / A + e, 1 - (r + h) / A + e, (c + w) / A - e, 1 - r / A - e)


def uvq(name, a0=0, b0=0, a1=1, b1=1, flip=False):
    u0, v0, u1, v1 = uvrect(name)
    if flip:
        a0, a1 = 1 - a0, 1 - a1
    f = lambda a, b: (u0 + a * (u1 - u0), v0 + b * (v1 - v0))
    return [f(a0, b0), f(a1, b0), f(a1, b1), f(a0, b1)]


class MB:
    v, f, uv = [], [], []

    @classmethod
    def face(cls, pts, uvs, want):
        pts = [Vector(p) for p in pts]
        n = Vector((0, 0, 0))
        for i in range(len(pts)):  # Newell normal
            a, b = pts[i], pts[(i + 1) % len(pts)]
            n += Vector(((a.y - b.y) * (a.z + b.z), (a.z - b.z) * (a.x + b.x), (a.x - b.x) * (a.y + b.y)))
        if n.dot(Vector(want)) < 0:
            pts, uvs = pts[::-1], uvs[::-1]
        i = len(cls.v)
        cls.v += [tuple(p) for p in pts]
        cls.f.append(list(range(i, i + len(pts))))
        cls.uv.append(list(uvs))


class Frame:
    """local x = along facade (right), y = up, z = out of wall"""
    def __init__(s, O, U, N):
        s.O, s.U, s.N, s.Z = Vector(O), Vector(U), Vector(N), Vector((0, 0, 1))

    def p(s, x, y, z):
        return s.O + s.U * x + s.Z * y + s.N * z

    def d(s, x, y, z):
        return s.U * x + s.Z * y + s.N * z


def lquad(F, pts, uvs, n):
    MB.face([F.p(*p) for p in pts], uvs, F.d(*n))


def rect(F, x0, y0, x1, y1, z, uvs, n=(0, 0, 1)):
    lquad(F, [(x0, y0, z), (x1, y0, z), (x1, y1, z), (x0, y1, z)], uvs, n)


def lbox(F, x0, x1, y0, y1, z0, z1, tile, skip=('k',), tiles=None):
    tiles = tiles or {}
    faces = {
        'f': ([(x0, y0, z1), (x1, y0, z1), (x1, y1, z1), (x0, y1, z1)], (0, 0, 1)),
        'k': ([(x1, y0, z0), (x0, y0, z0), (x0, y1, z0), (x1, y1, z0)], (0, 0, -1)),
        'l': ([(x0, y0, z0), (x0, y0, z1), (x0, y1, z1), (x0, y1, z0)], (-1, 0, 0)),
        'r': ([(x1, y0, z1), (x1, y0, z0), (x1, y1, z0), (x1, y1, z1)], (1, 0, 0)),
        't': ([(x0, y1, z1), (x1, y1, z1), (x1, y1, z0), (x0, y1, z0)], (0, 1, 0)),
        'b': ([(x0, y0, z0), (x1, y0, z0), (x1, y0, z1), (x0, y0, z1)], (0, -1, 0)),
    }
    for k, (pts, n) in faces.items():
        if k not in skip:
            lquad(F, pts, uvq(tiles.get(k, tile)), n)


FW = Frame((0, 0, 0), (1, 0, 0), (0, 1, 0))  # world: x, y_up->z, z->y


def wbox(x0, x1, y0, y1, z0, z1, tile, skip=('b',), tiles=None):
    m = {'b': 'b', 't': 't', 'k': 'k', 'f': 'f', 'l': 'l', 'r': 'r'}
    lbox(FW, x0, x1, z0, z1, y0, y1, tile, skip=[m[s] for s in skip], tiles=tiles)


def cyl(cx, cy, z0, z1, r, n, tile, top=True, bottom=False):
    for i in range(n):
        a0, a1 = 2 * math.pi * i / n, 2 * math.pi * (i + 1) / n
        p0 = (cx + r * math.cos(a0), cy + r * math.sin(a0))
        p1 = (cx + r * math.cos(a1), cy + r * math.sin(a1))
        am = (a0 + a1) / 2
        MB.face([(p0[0], p0[1], z0), (p1[0], p1[1], z0), (p1[0], p1[1], z1), (p0[0], p0[1], z1)],
                uvq(tile, i / n, 0, (i + 1) / n, 1), (math.cos(am), math.sin(am), 0))
    u0, v0, u1, v1 = uvrect(tile)
    for z, want, on in ((z1, 1, top), (z0, -1, bottom)):
        if not on:
            continue
        pts, uvs = [], []
        for i in range(n):
            a = 2 * math.pi * i / n
            pts.append((cx + r * math.cos(a), cy + r * math.sin(a), z))
            uvs.append((u0 + (0.5 + 0.5 * math.cos(a)) * (u1 - u0), v0 + (0.5 + 0.5 * math.sin(a)) * (v1 - v0)))
        MB.face(pts, uvs, (0, 0, want))

# ---------------------------------------------------------------- building parts
def ctile():
    return random.choice(['C0', 'C1', 'C2'])


def panel(F, x0, y0, x1, y1, tile, hole=None, flip=None, rec=R):
    flip = rnd() < 0.5 if flip is None else flip
    W, Hh = x1 - x0, y1 - y0

    def pr(a0, b0, a1, b1):
        if a1 - a0 > 1e-4 and b1 - b0 > 1e-4:
            rect(F, a0, b0, a1, b1, 0, uvq(tile, (a0 - x0) / W, (b0 - y0) / Hh, (a1 - x0) / W, (b1 - y0) / Hh, flip))

    if not hole:
        pr(x0, y0, x1, y1)
        return
    hx0, hy0, hx1, hy1 = hole
    pr(x0, y0, x1, hy0); pr(x0, hy1, x1, y1); pr(x0, hy0, hx0, hy1); pr(hx1, hy0, x1, hy1)
    u = uvq('Recess')
    lquad(F, [(hx0, hy0, 0), (hx0, hy0, -rec), (hx0, hy1, -rec), (hx0, hy1, 0)], u, (1, 0, 0))
    lquad(F, [(hx1, hy0, 0), (hx1, hy0, -rec), (hx1, hy1, -rec), (hx1, hy1, 0)], u, (-1, 0, 0))
    lquad(F, [(hx0, hy0, 0), (hx1, hy0, 0), (hx1, hy0, -rec), (hx0, hy0, -rec)], u, (0, 1, 0))
    lquad(F, [(hx0, hy1, 0), (hx1, hy1, 0), (hx1, hy1, -rec), (hx0, hy1, -rec)], u, (0, -1, 0))


def pick_window(floor):
    pg = [0.6, 0.25, 0.04, 0.0, 0.0][floor]
    if rnd() < pg:
        return random.choice(['W_gsun', 'W_gsq', 'W_gsun2'])
    return random.choice(['W_pvc', 'W_pvc', 'W_pvc2', 'W_wood', 'W_pvcc', 'W_woodc', 'W_old', 'W_blind'])


def window(F, x0, x1, y, w, floor, h0=0.85, h1=2.3):
    cx = (x0 + x1) / 2
    hole = (cx - w / 2, y + h0, cx + w / 2, y + h1)
    panel(F, x0, y, x1, y + FH, ctile(), hole)
    rect(F, hole[0], hole[1], hole[2], hole[3], -R, uvq(pick_window(floor), flip=rnd() < 0.5))
    # outside sill
    lbox(F, hole[0] - 0.04, hole[2] + 0.04, hole[1] - 0.03, hole[1], -R, 0.06, 'Metal', skip=('k', 'b'))
    if rnd() < 0.15:
        ac(F, hole, y)


def ac(F, hole, y):
    w, hh, d = 0.8, 0.55, 0.28
    if rnd() < 0.3:  # under window
        cx = (hole[0] + hole[2]) / 2
        ax0, ay0 = cx - w / 2, y + 0.15
    else:
        ax0 = hole[0] - 0.1 - w if rnd() < 0.5 else hole[2] + 0.1
        ay0 = y + random.choice([0.9, 1.5])
    lbox(F, ax0, ax0 + w, ay0, ay0 + hh, 0.02, d, 'AC_s', tiles={'f': 'AC_f'})


def balcony(F, x0, x1, y, floor, top):
    hx0 = x0 + 0.45
    hole = (hx0, y + 0.1, hx0 + 2.1, y + 2.3)
    panel(F, x0, y, x1, y + FH, ctile(), hole)
    rect(F, hx0, y + 0.1, hx0 + 0.75, y + 2.3, -R, uvq(random.choice(['BD_pvc', 'BD_wood'])))
    rect(F, hx0 + 0.75, y + 0.85, hole[2], y + 2.3, -R, uvq(pick_window(min(floor + 2, 4))))
    rect(F, hx0 + 0.75, y + 0.1, hole[2], y + 0.85, -R + 0.01, uvq('Recess'))
    bx0, bx1, dep = x0 + 0.08, x1 - 0.08, 1.05
    lbox(F, bx0, bx1, y - 0.15, y, 0, dep, 'B_conc')  # slab
    kind = random.choices(['open_c', 'open_r', 'glz_w', 'glz_b', 'glz_s'], [2, 2, 3, 2, 2])[0]
    par = {'open_c': 'B_conc', 'open_r': 'B_rail', 'glz_w': 'B_conc', 'glz_b': 'B_conc', 'glz_s': 'B_sheet'}[kind]
    side_par = 'B_rail2' if par == 'B_rail' else par
    lbox(F, bx0, bx1, y, y + 1.0, dep - 0.06, dep, par, skip=('b',))
    lbox(F, bx0, bx0 + 0.06, y, y + 1.0, 0, dep - 0.06, side_par, skip=('b', 'k'))
    lbox(F, bx1 - 0.06, bx1, y, y + 1.0, 0, dep - 0.06, side_par, skip=('b', 'k'))
    if kind.startswith('glz'):
        glz = 'B_glz_b' if kind == 'glz_b' else 'B_glz_w'
        gt = y + 2.62 if top else y + FH - 0.15
        lbox(F, bx0, bx1, y + 1.0, gt, dep - 0.05, dep - 0.01, glz, skip=('b', 't', 'k'))
        lbox(F, bx0, bx0 + 0.05, y + 1.0, gt, 0, dep - 0.05, glz, skip=('b', 't', 'k'))
        lbox(F, bx1 - 0.05, bx1, y + 1.0, gt, 0, dep - 0.05, glz, skip=('b', 't', 'k'))
        if top:
            lbox(F, bx0 - 0.05, bx1 + 0.05, gt, gt + 0.08, 0, dep + 0.1, random.choice(['Metal', 'B_sheet']), skip=('k',))
    if rnd() < 0.2:
        lbox(F, bx0 + 0.3, bx0 + 1.1, y + 1.0, y + 1.55, dep, dep + 0.28, 'AC_s', tiles={'f': 'AC_f'})


def entrance(F, cx):
    lbox(F, cx - 1.0, cx + 1.0, 2.85, 3.0, 0, 1.3, 'Canopy')
    for hgt, dep in ((0.15, 1.35), (0.30, 1.0), (0.45, 0.65)):
        lbox(F, cx - 0.85, cx + 0.85, 0, hgt, 0, dep, 'Step', skip=('k', 'b'))


def downpipe(F, x, d=0.16):
    c = F.p(x, 0, d)
    cyl(c.x, c.y, 0.3, H - 0.35, 0.07, 6, 'Metal', top=False)
    lbox(F, x - 0.14, x + 0.14, H - 0.45, H - 0.15, d - 0.13, d + 0.15, 'Metal', skip=('k',))
    lbox(F, x - 0.07, x + 0.07, 0.05, 0.3, d - 0.07, d + 0.35, 'Metal', skip=('k', 'b'))


def ladder(F, x, y0, y1, d=0.2):
    for xr in (x, x + 0.5):
        lbox(F, xr, xr + 0.04, y0, y1, d - 0.04, d, 'Metal', skip=('k', 'b', 't'))
    yy = y0 + 0.2
    while yy < y1 - 0.1:
        lbox(F, x + 0.04, x + 0.5, yy, yy + 0.03, d - 0.03, d - 0.01, 'Metal', skip=('k', 'l', 'r'))
        yy += 0.45
    for yy in (y0 + 0.5, (y0 + y1) / 2, y1 - 1.0):
        for xr in (x, x + 0.5):
            lbox(F, xr, xr + 0.04, yy, yy + 0.04, 0, d - 0.04, 'Metal', skip=('k', 'b'))


def long_side(F, layout, front):
    for i, bt in enumerate(layout):
        x0, x1 = i * BAY, (i + 1) * BAY
        cx = (x0 + x1) / 2
        panel(F, x0, T, x1, H, 'Frieze')
        if bt == 's':
            panel(F, x0, 0, x1, PL + FH, 'C3', hole=(cx - 0.6, 0.45, cx + 0.6, 2.65))
            rect(F, cx - 0.6, 0.45, cx + 0.6, 2.65, -R, uvq('Door'))
            entrance(F, cx)
            for f in range(1, NF):
                y = PL + f * FH
                panel(F, x0, y, x1, y + FH, ctile(), hole=(cx - 0.5, y + 0.25, cx + 0.5, y + 2.55))
                rect(F, cx - 0.5, y + 0.25, cx + 0.5, y + 2.55, -R, uvq('W_stair', flip=rnd() < 0.5))
            continue
        panel(F, x0, 0, x1, PL, random.choice(['Plinth0', 'Plinth1']))
        for f in range(NF):
            y = PL + f * FH
            if bt == 'b':
                balcony(F, x0, x1, y, f, f == NF - 1)
            else:
                window(F, x0, x1, y, {'w': 1.5, 'W': 1.8, 'k': 1.2}[bt], f)


def end_side(F):
    pw = D / 4
    for i in range(4):
        x0, x1 = i * pw, (i + 1) * pw
        panel(F, x0, T, x1, H, 'Frieze')
        panel(F, x0, 0, x1, PL, random.choice(['Plinth0', 'Plinth1']))
        for f in range(NF):
            y = PL + f * FH
            if i in (1, 2):
                window(F, x0, x1, y, 1.0, f)
            else:
                panel(F, x0, y, x1, y + FH, random.choice(['C3', 'C3', 'C2']))
    downpipe(F, 0.3)
    downpipe(F, D - 0.3)


def cellar(F, x):
    lbox(F, x, x + 1.6, 0, 0.6, 0, 2.2, 'Plinth1', skip=('k', 'b'), tiles={'t': 'Canopy'})
    lbox(F, x - 0.08, x + 1.68, 0.6, 0.7, 0, 2.3, 'Rust', skip=('k',))


HW_OV, RISE = 0.45, 1.1


def zroof(x, y):
    hw = D / 2 + HW_OV
    return H + RISE * min(1, (hw - abs(y - D / 2)) / hw, (x + HW_OV) / hw, (L + HW_OV - x) / hw)


def roof():
    ov, z = HW_OV, H
    x0, x1, y0, y1 = -ov, L + ov, -ov, D + ov
    hw = D / 2 + ov
    zr, yc, rx0, rx1 = H + RISE, D / 2, x0 + hw, x1 - hw
    W = x1 - x0
    u = lambda x, y, kind: {
        'f': ((x - x0) / W, (y - y0) / hw), 'k': ((x1 - x) / W, (y1 - y) / hw),
        'l': ((y1 - y) / (y1 - y0), (x - x0) / hw), 'r': ((y - y0) / (y1 - y0), (x1 - x) / hw)}[kind]
    u0, v0, u1, v1 = uvrect('Roof')
    mp = lambda ab: (u0 + ab[0] * (u1 - u0), v0 + ab[1] * (v1 - v0))
    for pts, n, k in (
        ([(x0, y0, z), (x1, y0, z), (rx1, yc, zr), (rx0, yc, zr)], (0, -1, 2), 'f'),
        ([(x1, y1, z), (x0, y1, z), (rx0, yc, zr), (rx1, yc, zr)], (0, 1, 2), 'k'),
        ([(x0, y1, z), (x0, y0, z), (rx0, yc, zr)], (-1, 0, 2), 'l'),
        ([(x1, y0, z), (x1, y1, z), (rx1, yc, zr)], (1, 0, 2), 'r')):
        MB.face(pts, [mp(u(p[0], p[1], k)) for p in pts], n)
    # fascia + soffit
    zb = z - 0.18
    corners = [(x0, y0), (x1, y0), (x1, y1), (x0, y1)]
    inner = [(0, 0), (L, 0), (L, D), (0, D)]
    for i in range(4):
        a, b = corners[i], corners[(i + 1) % 4]
        ia, ib = inner[i], inner[(i + 1) % 4]
        mid = ((a[0] + b[0]) / 2, (a[1] + b[1]) / 2)
        n = (mid[0] - L / 2, mid[1] - D / 2, 0)
        n = (n[0], 0, 0) if abs(a[0] - b[0]) < 1e-6 else (0, n[1], 0)
        MB.face([(a[0], a[1], zb), (b[0], b[1], zb), (b[0], b[1], z), (a[0], a[1], z)], uvq('Canopy'), n)
        MB.face([(a[0], a[1], zb), (b[0], b[1], zb), (ib[0], ib[1], zb), (ia[0], ia[1], zb)], uvq('Recess'), (0, 0, -1))
    # roof furniture
    for x, y in ((5.0, D / 2 - 1.8), (22.5, D / 2 + 1.2), (41.0, D / 2 - 1.0)):
        zb2 = zroof(x, y) - 0.2
        cyl(x, y, zb2, zb2 + 1.7, 0.2, 8, 'Metal', top=False)
        cyl(x, y, zb2 + 1.7, zb2 + 2.0, 0.42, 8, 'Metal', top=True, bottom=True)
    for x, y in ((13.5, D / 2 + 1.0), (28.5, D / 2 - 1.4), (34.5, D / 2 + 0.8)):
        zb2 = zroof(x, y) - 0.3
        wbox(x - 0.45, x + 0.45, y - 0.35, y + 0.35, zb2, zb2 + 1.4, 'Brick')
        wbox(x - 0.55, x + 0.55, y - 0.45, y + 0.45, zb2 + 1.4, zb2 + 1.5, 'Canopy')
    # TV antennas
    for x, y in ((31.0, D / 2 + 0.3), (17.0, D / 2 - 0.5)):
        zb2 = zroof(x, y) - 0.1
        wbox(x - 0.03, x + 0.03, y - 0.03, y + 0.03, zb2, zb2 + 2.6, 'Metal')
        wbox(x - 0.03, x + 0.03, y - 0.9, y + 0.9, zb2 + 2.3, zb2 + 2.34, 'Metal')
        for k in range(5):
            yy = y - 0.8 + k * 0.4
            wbox(x - 0.35, x + 0.35, yy - 0.015, yy + 0.015, zb2 + 2.3, zb2 + 2.33, 'Metal')
    # roof hatch
    x, y = 25.0, D / 2 - 2.5
    zb2 = zroof(x, y) - 0.3
    wbox(x - 0.6, x + 0.6, y - 0.5, y + 0.5, zb2, zb2 + 0.9, 'Canopy', tiles={'t': 'Metal'})


def build():
    front = Frame((0, 0, 0), (1, 0, 0), (0, -1, 0))
    back = Frame((L, D, 0), (-1, 0, 0), (0, 1, 0))
    left = Frame((0, D, 0), (0, -1, 0), (-1, 0, 0))
    right = Frame((L, 0, 0), (0, 1, 0), (1, 0, 0))
    long_side(front, FRONT, True)
    long_side(back, BACK, False)
    end_side(left)
    end_side(right)
    for x in (6.0 - 0.2, 21.0 - 0.2, 36.0 - 0.2):
        downpipe(front, x)
    for x in (9.0, 21.0, 39.0):
        downpipe(back, x)
    ladder(left, D - 1.2, 2.2, H + 0.3)
    cellar(right, 4.0)
    cellar(left, 6.5)
    roof()


def make_object(img):
    MB.v, MB.f, MB.uv = [], [], []
    build()
    off = Vector((L / 2, D / 2, 0))
    me = bpy.data.meshes.new("Khrushchyovka")
    me.from_pydata([tuple(Vector(v) - off) for v in MB.v], [], MB.f)
    uvl = me.uv_layers.new(name="UVMap")
    li = 0
    for poly, uvs in zip(me.polygons, MB.uv):
        for k, li in enumerate(poly.loop_indices):
            uvl.data[li].uv = uvs[k]
    me.validate()
    me.update()
    ob = bpy.data.objects.new("Khrushchyovka", me)
    bpy.context.scene.collection.objects.link(ob)
    mat = bpy.data.materials.new("M_Khrushchyovka")
    mat.use_nodes = True
    nt = mat.node_tree
    bsdf = nt.nodes.get("Principled BSDF")
    bsdf.inputs["Roughness"].default_value = 0.9
    tex = nt.nodes.new("ShaderNodeTexImage")
    tex.image = img
    nt.links.new(tex.outputs["Color"], bsdf.inputs["Base Color"])
    me.materials.append(mat)
    tris = sum(len(p.vertices) - 2 for p in me.polygons)
    print(f"STATS verts={len(me.vertices)} faces={len(me.polygons)} tris={tris}")
    return ob


def setup_preview():
    sc = bpy.context.scene
    for eng in ('BLENDER_EEVEE', 'BLENDER_EEVEE_NEXT', 'CYCLES'):
        try:
            sc.render.engine = eng
            break
        except TypeError:
            pass
    if sc.render.engine == 'CYCLES':
        sc.cycles.samples = 32
    sc.render.resolution_x, sc.render.resolution_y = 960, 540
    sc.view_settings.view_transform = 'Standard'
    w = bpy.data.worlds.new("W"); sc.world = w
    w.use_nodes = True
    w.node_tree.nodes["Background"].inputs[0].default_value = (0.62, 0.70, 0.80, 1)
    w.node_tree.nodes["Background"].inputs[1].default_value = 0.9
    sun = bpy.data.objects.new("Sun", bpy.data.lights.new("Sun", 'SUN'))
    sun.data.energy = 4.0; sun.data.color = (1.0, 0.95, 0.88)
    sun.rotation_euler = (math.radians(50), 0, math.radians(-35))
    sc.collection.objects.link(sun)
    bpy.ops.mesh.primitive_plane_add(size=200, location=(0, 0, -0.01))
    gm = bpy.data.materials.new("G"); gm.use_nodes = True
    gm.node_tree.nodes["Principled BSDF"].inputs["Base Color"].default_value = (0.35, 0.35, 0.35, 1)
    bpy.context.active_object.data.materials.append(gm)
    cam = bpy.data.objects.new("Cam", bpy.data.cameras.new("Cam"))
    sc.collection.objects.link(cam)
    sc.camera = cam
    return cam


def shot(cam, name, loc, target, lens=35, ortho=None):
    cam.location = Vector(loc)
    cam.rotation_euler = (Vector(target) - Vector(loc)).to_track_quat('-Z', 'Y').to_euler()
    cam.data.type = 'ORTHO' if ortho else 'PERSP'
    if ortho:
        cam.data.ortho_scale = ortho
    cam.data.lens = lens
    bpy.context.scene.render.filepath = os.path.join(OUT, "preview", name + ".png")
    bpy.ops.render.render(write_still=True)


def main():
    for o in list(bpy.data.objects):
        bpy.data.objects.remove(o)
    img = build_atlas()
    ob = make_object(img)
    bpy.ops.object.select_all(action='DESELECT')
    ob.select_set(True)
    bpy.context.view_layer.objects.active = ob
    bpy.ops.export_scene.fbx(filepath=os.path.join(OUT, "Khrushchyovka.fbx"), use_selection=True,
                             apply_scale_options='FBX_SCALE_ALL', axis_forward='-Z', axis_up='Y',
                             bake_space_transform=True, mesh_smooth_type='FACE',
                             path_mode='COPY', embed_textures=True)
    if "render" in sys.argv:
        cam = setup_preview()
        shot(cam, "front34", (-30, -42, 6), (2, 0, 8), 30)
        shot(cam, "back34", (36, 44, 10), (-2, 0, 8), 30)
        shot(cam, "iso", (-45, -45, 45), (0, 0, 6), ortho=58)
    img.filepath = os.path.join(OUT, "T_Khrushchyovka.png")
    bpy.ops.wm.save_as_mainfile(filepath=os.path.join(OUT, "Khrushchyovka.blend"))


main()
