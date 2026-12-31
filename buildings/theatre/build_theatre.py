"""
Генератор 3D-моделі: літній театр «Мушля» («Лебідь»), парк ім. Лазаря Глоби, Дніпро
(арх. О. Петров, 1978). Оболонка — сідло (гіперболічний параболоїд) на двох однакових опорах у воді.

Запуск:  python build_theatre.py   ->  theatre.glb (glTF 2.0, метри, Y вгору, текстури всередині)

Система координат при побудові (Z вгору, при експорті переводиться в Y-up: (x, y, z) -> (x, z, -y)):
  початок — рівень води (z=0), середина корпусу між західним краєм (між містками) і східним торцем;
  вісь +Y — від амфітеатру і входів (захід-північний захід) до сцени з «водоскидами»
            (схід-південний схід, азимут ≈113°);
  вісь +X — до південної опори D (азимут ≈203°), −X — до північної опори A.
План корпусу і містків знято зі схеми карти (масштаб ≈0.12 м/px за шириною містка ≈6 м),
висоти — оцінка за фотографіями.
"""
import json
import math
import struct
from pathlib import Path

import numpy as np

import textures as T

OUT = Path(__file__).with_name("theatre.glb")

# ---------------------------------------------------------------- матеріали
# tex: генератор текстури, tile: скільки метрів покриває одна плитка текстури
MATERIALS = {
    "concrete":      dict(tex=lambda: T.concrete(1024, seed=1), tile=8.0, rough=0.92),
    # верх оболонки: одна неповторювана текстура на всю площу (uv 0..1)
    "roof_top":      dict(tex=lambda: T.concrete(2048, base=(0.74, 0.74, 0.72), seed=3, streak=0.12), tile=1.0, rough=0.92),
    "concrete_dark": dict(tex=lambda: T.concrete(512, base=(0.52, 0.52, 0.50), seed=5), tile=6.0, rough=0.95),
    "white_wall":    dict(tex=lambda: T.painted_wall(1024), tile=7.0, rough=0.85),
    "fascia":        dict(tex=lambda: T.concrete(512, base=(0.86, 0.86, 0.84), seed=9, streak=0.15, stains=0.2), tile=6.0, rough=0.8),
    "soffit":        dict(tex=lambda: T.soffit(1024), tile=8.0, rough=0.9),
    "paving":        dict(tex=lambda: T.paving(1024), tile=6.0, rough=0.95),
    "seats":         dict(tex=lambda: T.concrete(512, base=(0.74, 0.74, 0.72), seed=13, formwork=8), tile=4.0, rough=0.9),
    "stage":         dict(tex=lambda: T.planks(512), tile=4.0, rough=0.8),
    "roofing":       dict(tex=lambda: T.corrugated(512), tile=3.0, rough=0.85),
    "steel":         dict(tex=lambda: T.painted_steel(256), tile=2.0, rough=0.45, metal=0.5),
    "water":         dict(tex=lambda: T.water(512), tile=30.0, rough=0.1, alpha=0.88),
    "dark":          dict(color=(0.012, 0.012, 0.014), rough=0.9),
    "relief":        dict(color=(0.85, 0.85, 0.83), rough=0.6),
    "fence":         dict(color=(0.015, 0.015, 0.017), rough=0.5, metal=0.5),
}


# ---------------------------------------------------------------- геометрія
def box_uv(pos, nrm):
    """Кубічна проєкція: координати в метрах; на стінах v = висота (потьоки йдуть вертикально)."""
    pos, a = np.asarray(pos), np.abs(np.asarray(nrm))
    ax = np.argmax(a, axis=1)
    return np.where((ax == 2)[:, None], pos[:, [0, 1]],
                    np.where((ax == 0)[:, None], pos[:, [1, 2]], pos[:, [0, 2]])) * [1, -1]


class Group:
    """Трикутники одного вузла glTF, розкладені за матеріалами."""

    def __init__(self, name):
        self.name = name
        self.prims = {}  # mat -> [pos, nrm, uv, idx]

    def add(self, mat, pos, nrm, idx, uv=None):
        p = self.prims.setdefault(mat, [[], [], [], []])
        pos = np.asarray(pos, np.float64).reshape(-1, 3)
        nrm = np.asarray(nrm, np.float64).reshape(-1, 3)
        uv = box_uv(pos, nrm) if uv is None else np.asarray(uv, np.float64).reshape(-1, 2)
        base = sum(len(a) for a in p[0])
        p[0].append(pos)
        p[1].append(nrm)
        p[2].append(uv)
        p[3].append(np.asarray(idx, np.uint32).reshape(-1) + base)

    def tri_flat(self, mat, tris):
        tris = np.asarray(tris, np.float64).reshape(-1, 3, 3)
        n = np.cross(tris[:, 1] - tris[:, 0], tris[:, 2] - tris[:, 0])
        n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-12)
        self.add(mat, tris.reshape(-1, 3), np.repeat(n, 3, axis=0), np.arange(len(tris) * 3))


def norm(v):
    v = np.asarray(v, np.float64)
    return v / max(np.linalg.norm(v), 1e-12)


def earclip(poly):
    """Тріангуляція простого 2D-полігона -> (трикутники індексів, чи був полігон за годинниковою)."""
    pts = [tuple(p) for p in poly]
    n0 = len(pts)
    area = sum(pts[i][0] * pts[(i + 1) % n0][1] - pts[(i + 1) % n0][0] * pts[i][1] for i in range(n0))
    idx = list(range(n0))
    if area < 0:
        idx.reverse()

    def cross(o, a, b):
        return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])

    def inside(p, a, b, c):
        return cross(a, b, p) >= -1e-12 and cross(b, c, p) >= -1e-12 and cross(c, a, p) >= -1e-12

    tris = []
    while len(idx) > 3:
        n = len(idx)
        for k in range(n):
            i0, i1, i2 = idx[k - 1], idx[k], idx[(k + 1) % n]
            a, b, c = pts[i0], pts[i1], pts[i2]
            if cross(a, b, c) <= 1e-12:
                continue
            if any(inside(pts[j], a, b, c) for j in idx if j not in (i0, i1, i2)):
                continue
            tris.append((i0, i1, i2))
            idx.pop(k)
            break
        else:
            break
    if len(idx) == 3:
        tris.append(tuple(idx))
    return tris, area < 0


def point_in_poly(p, poly):
    x, y = p
    inside = False
    for (x1, y1), (x2, y2) in zip(poly, poly[1:] + poly[:1]):
        if (y1 > y) != (y2 > y) and x < x1 + (y - y1) * (x2 - x1) / (y2 - y1):
            inside = not inside
    return inside


def prism(g, mat, poly, origin, ea, eb, thick, cap_mat=None):
    """Видавлює 2D-полігон (у базисі ea, eb від origin) на thick уздовж ea×eb (від'ємне — в інший бік)."""
    origin, ea, eb = (np.asarray(v, np.float64) for v in (origin, ea, eb))
    en = norm(np.cross(ea, eb)) * abs(thick)
    if thick < 0:
        origin = origin - en
    poly = [tuple(p) for p in poly]
    tris, cw = earclip(poly)
    if cw:
        poly = poly[::-1]
        m = len(poly) - 1
        tris = [(m - a, m - b, m - c) for a, b, c in tris]
    P0 = np.array([origin + a * ea + b * eb for a, b in poly])
    P1 = P0 + en
    cap = []
    for a, b, c in tris:
        cap += [[P1[a], P1[b], P1[c]], [P0[a], P0[c], P0[b]]]
    g.tri_flat(cap_mat or mat, cap)
    side = []
    n = len(poly)
    for i in range(n):
        j = (i + 1) % n
        side += [[P0[i], P0[j], P1[j]], [P0[i], P1[j], P1[i]]]
    g.tri_flat(mat, side)


def box(g, mat, lo, hi, top_mat=None):
    lo, hi = np.asarray(lo, float), np.asarray(hi, float)
    poly = [(lo[0], lo[1]), (hi[0], lo[1]), (hi[0], hi[1]), (lo[0], hi[1])]
    prism(g, mat, poly, (0, 0, lo[2]), (1, 0, 0), (0, 1, 0), hi[2] - lo[2], cap_mat=top_mat)


def wall_along(g, mat, p, q, z0, z1, thick, toward):
    """Стінка вздовж відрізка p-q (у плані), товщина відкладається в бік точки toward."""
    p, q = np.array([*p, 0.0]), np.array([*q, 0.0])
    ea = norm(q - p)
    en = np.cross(ea, [0, 0, 1.0])
    t = thick if en[:2] @ (np.asarray(toward) - p[:2]) > 0 else -thick
    L = np.linalg.norm(q - p)
    prism(g, mat, [(0, z0), (L, z0), (L, z1), (0, z1)], p, ea, (0, 0, 1), t)


def cylinder(g, mat, p0, p1, r, seg=12):
    p0, p1 = np.asarray(p0, float), np.asarray(p1, float)
    ax = norm(p1 - p0)
    u = norm(np.cross(ax, [1, 0, 0] if abs(ax[0]) < 0.9 else [0, 1, 0]))
    v = np.cross(ax, u)
    h = np.linalg.norm(p1 - p0)
    pos, nrm, uv, idx = [], [], [], []
    for k in range(seg + 1):
        t = 2 * math.pi * k / seg
        d = math.cos(t) * u + math.sin(t) * v
        pos += [p0 + r * d, p1 + r * d]
        nrm += [d, d]
        uv += [(t * r, 0), (t * r, -h)]
    for k in range(seg):
        a = 2 * k
        idx += [a, a + 2, a + 3, a, a + 3, a + 1]
    g.add(mat, pos, nrm, idx, uv)


def disc(g, mat, c, n, r, seg=16):
    c, n = np.asarray(c, float), norm(n)
    u = norm(np.cross(n, [0, 0, 1] if abs(n[2]) < 0.9 else [1, 0, 0]))
    v = np.cross(n, u)
    pts = [c + r * (math.cos(2 * math.pi * k / seg) * u + math.sin(2 * math.pi * k / seg) * v)
           for k in range(seg)]
    g.tri_flat(mat, [[c, pts[k], pts[(k + 1) % seg]] for k in range(seg)])


def bezier(p, t):
    p = [np.asarray(x, float) for x in p]
    t = np.asarray(t, float)[..., None]
    return (1 - t) ** 3 * p[0] + 3 * (1 - t) ** 2 * t * p[1] + 3 * (1 - t) * t * t * p[2] + t ** 3 * p[3]


def arclen(P, axis):
    d = np.linalg.norm(np.diff(P, axis=axis), axis=-1)
    z = np.zeros_like(np.take(d, [0], axis=axis))
    return np.cumsum(np.concatenate([z, d], axis=axis), axis=axis)


# ---------------------------------------------------------------- план (зі схеми карти)
# Корпус на воді: західна частина — амфітеатр, середня — сцена з кулісами, східна — сценічна коробка.
BODY = [(-22.3, -34.2), (-16.6, -34.2), (-14.1, -32.5), (10.4, -32.0), (12.8, -32.9), (14.8, -35.3),
        (21.7, -35.3), (17.1, 9.6), (13.3, 9.3), (12.0, 25.0), (9.1, 25.0), (8.7, 32.3), (-5.0, 32.1),
        (-5.8, 25.6), (-8.5, 25.8), (-10.9, 9.8), (-14.7, 9.5)]
# Два вхідні містки до берега обабіч лагуни: [кінець біля берега ×2, примикання до корпусу ×2]
BRIDGES = [[(-25.7, -53.8), (-20.3, -54.2), (-16.6, -34.2), (-22.3, -34.2)],
           [(16.7, -53.8), (23.5, -53.2), (21.7, -35.3), (14.8, -35.3)]]
PLATFORM_TOP = 1.2

# ---------------------------------------------------------------- оболонка
X0 = 1.0                                 # вісь симетрії оболонки
A = np.array([X0 - 25.0, 0.0, 3.2])      # північна опора
D = np.array([X0 + 25.0, 0.0, 3.2])      # південна опора (така сама)
B = np.array([X0, -35.0, 19.0])          # високий край над входами / амфітеатром
C = np.array([X0, 35.0, 21.0])           # високий край над сценою
SAG = 6.0                                # прогин сідла в центрі


def hood(P, Q):
    """Край від високого кута P до опори Q: заокруглений «капюшон», що круто сходить на опору."""
    d = Q - P
    # дотична у високому куті горизонтальна й уздовж X, тож два краї сходяться у вершині без зламу
    return [P, P + np.array([0.5 * d[0], 0.0, 0.0]),
            Q + np.array([0.0625 * d[0], -0.55 * d[1], 9.5]), Q]


E_AB = hood(B, A)[::-1]
E_AC = hood(C, A)[::-1]
E_BD = hood(B, D)
E_CD = hood(C, D)


def coons(u, v):
    u = np.asarray(u, float)
    v = np.asarray(v, float)
    U, V = u[..., None], v[..., None]
    S = ((1 - V) * bezier(E_AB, u) + V * bezier(E_CD, u)
         + (1 - U) * bezier(E_AC, v) + U * bezier(E_BD, v)
         - ((1 - U) * (1 - V) * A + U * (1 - V) * B + (1 - U) * V * C + U * V * D))
    S[..., 2] -= SAG * np.sin(np.pi * u) * np.sin(np.pi * v)
    return S


def roof_height(x, y):
    """Висота низу оболонки над точкою плану (пошук по сітці) — для перевірки зазорів."""
    s = np.linspace(0, 1, 200)
    U, V = np.meshgrid(s, s, indexing="ij")
    P = coons(U, V)
    d = (P[..., 0] - x) ** 2 + (P[..., 1] - y) ** 2
    i = np.unravel_index(np.argmin(d), d.shape)
    return P[i][2] - 0.35 if d[i] < 1.0 else None


def build_roof(g_shell, g_beam, n=64, th=0.35):
    s = np.linspace(0, 1, n)
    U, V = np.meshgrid(s, s, indexing="ij")
    P = coons(U, V)
    du = np.gradient(P, s, axis=0)
    dv = np.gradient(P, s, axis=1)
    N = np.cross(du, dv)
    N /= np.linalg.norm(N, axis=2, keepdims=True)
    flip = N[..., 2].mean() < 0
    if flip:
        N = -N
    uv = np.stack([arclen(P, 0), -arclen(P, 1)], axis=-1)   # метри вздовж ліній сітки

    def grid_idx(rev):
        idx = []
        for i in range(n - 1):
            for j in range(n - 1):
                a, b, c, d = i * n + j, (i + 1) * n + j, (i + 1) * n + j + 1, i * n + j + 1
                idx += [a, c, b, a, d, c] if rev else [a, b, c, a, c, d]
        return idx

    g_shell.add("roof_top", P.reshape(-1, 3), N.reshape(-1, 3), grid_idx(flip), np.stack([U, -V], -1).reshape(-1, 2))
    g_shell.add("soffit", (P - N * th).reshape(-1, 3), -N.reshape(-1, 3), grid_idx(not flip), uv.reshape(-1, 2))
    center = P[n // 2, n // 2]
    for pts, nn in ((P[:, 0], N[:, 0]), (P[:, -1], N[:, -1]), (P[0, :], N[0, :]), (P[-1, :], N[-1, :])):
        sweep_beam(g_beam, pts, nn, center)


def sweep_beam(g, pts, nn, center, s_in=-0.25, s_out=0.75, n_lo=-1.2, n_hi=0.45):
    """Крайова балка прямокутного перерізу вздовж краю оболонки."""
    m = len(pts)
    T_ = np.gradient(pts, axis=0)
    T_ /= np.linalg.norm(T_, axis=1, keepdims=True)
    S = np.cross(T_, nn)
    S /= np.linalg.norm(S, axis=1, keepdims=True)
    out = pts - center
    out[:, 2] = 0
    if (np.einsum("ij,ij->i", S, out) < 0).mean() > 0.5:
        S = -S
    Nn = np.cross(S, T_)
    Nn *= np.sign(np.einsum("ij,ij->i", Nn, nn))[:, None]
    L = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(pts, axis=0), axis=1))])
    corners = [(s_out, n_hi), (s_in, n_hi), (s_in, n_lo), (s_out, n_lo)]
    for a, b, fn in ((0, 1, Nn), (1, 2, -S), (2, 3, -Nn), (3, 0, S)):
        ca, cb = corners[a], corners[b]
        w = abs(ca[0] - cb[0]) + abs(ca[1] - cb[1])
        pos = np.concatenate([pts + S * ca[0] + Nn * ca[1], pts + S * cb[0] + Nn * cb[1]])
        uv = np.concatenate([np.stack([L, np.zeros(m)], 1), np.stack([L, -np.full(m, w)], 1)])
        idx = []
        for i in range(m - 1):
            idx += [i, i + 1, m + i + 1, i, m + i + 1, m + i]
        t = pos[idx[:3]]
        if np.dot(np.cross(t[1] - t[0], t[2] - t[0]), fn[0]) < 0:
            idx = [idx[k + o] for k in range(0, len(idx), 3) for o in (0, 2, 1)]
        g.add("fascia", pos, np.concatenate([fn, fn]), idx, uv)
    for i in (0, m - 1):
        q = [pts[i] + S[i] * c[0] + Nn[i] * c[1] for c in corners]
        g.tri_flat("fascia", [[q[0], q[1], q[2]], [q[0], q[2], q[3]], [q[0], q[2], q[1]], [q[0], q[3], q[2]]])


# ---------------------------------------------------------------- корпус
def build_platform(g):
    prism(g, "white_wall", BODY, (0, 0, -1.0), (1, 0, 0), (0, 1, 0), PLATFORM_TOP + 1.0, cap_mat="paving")
    # круглі світильники по борту
    pts = np.array(BODY + [BODY[0]], float)
    c = np.mean(BODY, axis=0)
    for a, b in zip(pts[:-1], pts[1:]):
        L = np.linalg.norm(b - a)
        if L < 5:
            continue
        d = (b - a) / L
        out = np.array([d[1], -d[0], 0.0])
        if out[:2] @ (a - c) < 0:
            out = -out
        k_n = int(L // 6)
        for k in range(1, k_n + 1):
            p = a + d * (L * k / (k_n + 1))
            disc(g, "dark", (p[0] + out[0] * 0.03, p[1] + out[1] * 0.03, 0.55), out, 0.22, 10)
    # низький парапет уздовж лагуни між містками
    wall_along(g, "white_wall", (-14.1, -32.5), (10.4, -32.0), PLATFORM_TOP, PLATFORM_TOP + 0.6, 0.4, (0, 0))


SEAT_C = np.array([X0, 45.0])            # центр дуг рядів (далеко за сценою — ряди майже прямі)
SEAT_R0, SEAT_ROWS, SEAT_DEPTH, SEAT_RISE = 40.0, 36, 1.0, 0.27
SEAT_HALF = math.radians(9.0)
SEAT_A0, SEAT_A1 = -math.pi / 2 - SEAT_HALF, -math.pi / 2 + SEAT_HALF
SEAT_RB = SEAT_R0 + SEAT_ROWS * SEAT_DEPTH


def sector_poly(c, r0, r1, a0, a1, seg=24):
    outer = [(c[0] + r1 * math.cos(a), c[1] + r1 * math.sin(a)) for a in np.linspace(a0, a1, seg)]
    inner = [(c[0] + r0 * math.cos(a), c[1] + r0 * math.sin(a)) for a in np.linspace(a1, a0, seg)]
    return outer + inner


def build_seating(g):
    a0, a1 = SEAT_A0, SEAT_A1
    top = PLATFORM_TOP
    for i in range(SEAT_ROWS):
        r = SEAT_R0 + i * SEAT_DEPTH
        top = PLATFORM_TOP + (i + 1) * SEAT_RISE
        lo = PLATFORM_TOP if i < 4 else top - 0.6
        prism(g, "seats", sector_poly(SEAT_C, r, r + SEAT_DEPTH, a0, a1), (0, 0, lo), (1, 0, 0), (0, 1, 0), top - lo)
    rb = SEAT_RB
    # задній парапет-стрічка з медальйонами (видно з боку входу, фото 3)
    prism(g, "white_wall", sector_poly(SEAT_C, rb, rb + 0.45, a0 - 0.004, a1 + 0.004),
          (0, 0, top - 1.4), (1, 0, 0), (0, 1, 0), 2.8)
    for k in range(5):
        a = a0 + (a1 - a0) * (k + 0.5) / 5
        d = np.array([math.cos(a), math.sin(a), 0])
        c = np.array([*(SEAT_C + d[:2] * (rb + 0.47)), top + 0.1])
        disc(g, "relief", c, d, 0.75, 20)
        disc(g, "white_wall", c + d * 0.08, d, 0.45, 16)
    # опори під задніми рядами
    for k in range(9):
        a = a0 + (a1 - a0) * k / 8
        d = np.array([math.cos(a), math.sin(a)])
        for rr in (rb - 1.0, rb - 6.0, rb - 11.0):
            p = SEAT_C + d * rr
            ztop = PLATFORM_TOP + ((rr - SEAT_R0) / SEAT_DEPTH) * SEAT_RISE - 0.6
            box(g, "white_wall", (p[0] - 0.25, p[1] - 0.25, PLATFORM_TOP), (p[0] + 0.25, p[1] + 0.25, ztop))
    # бічні похилі стінки
    for a, sgn in ((a0, -1), (a1, 1)):
        ea = np.array([math.cos(a), math.sin(a), 0.0])
        tangent = np.array([-math.sin(a), math.cos(a), 0.0]) * sgn
        prof = [(SEAT_R0, PLATFORM_TOP - 0.01), (rb + 0.45, PLATFORM_TOP - 0.01),
                (rb + 0.45, top + 1.4), (SEAT_R0, PLATFORM_TOP + 1.2)]
        thick = 0.5 if np.cross(ea, [0, 0, 1]) @ tangent > 0 else -0.5
        prism(g, "concrete", prof, (SEAT_C[0], SEAT_C[1], 0.0), ea, (0, 0, 1), thick)


STAGE_HOUSE = (-5.4, 21.0, 8.6, 32.2)    # x0, y0, x1, y1
WINGS = [(-10.4, 10.0, -6.5, 25.4), (8.5, 10.0, 12.6, 24.8)]


def build_stage(g_stage, g_house):
    z = PLATFORM_TOP
    box(g_stage, "stage", (-6.5, 9.0, z), (8.5, 24.0, z + 1.2))
    # куліси обабіч сцени
    for x0, y0, x1, y1 in WINGS:
        box(g_house, "white_wall", (x0, y0, z), (x1, y1, z + 7.0), top_mat="roofing")
    # сценічна коробка: портал + тильний об'єм
    x0, y0, x1, y1 = STAGE_HOUSE
    H = 12.0
    box(g_house, "white_wall", (x0, y0 + 2.0, z), (x1, y1, z + H), top_mat="roofing")
    box(g_house, "white_wall", (x0, y0, z), (x0 + 1.9, y0 + 2.0, z + H), top_mat="roofing")
    box(g_house, "white_wall", (x1 - 1.8, y0, z), (x1, y0 + 2.0, z + H), top_mat="roofing")
    box(g_house, "white_wall", (x0 + 1.9, y0, z + 9.0), (x1 - 1.8, y0 + 2.0, z + H), top_mat="roofing")
    box(g_house, "dark", (x0 + 1.9, y0 + 1.95, z + 1.2), (x1 - 1.8, y0 + 2.05, z + 9.0))

    # «водоскиди»: увігнута спідниця з ребрами на східному торці, сходить у воду
    def curve(y_wall, w, ztop, n=18):
        return [(y_wall + w * (1 - math.cos(t)), 0.3 + (ztop - 0.3) * (1 - math.sin(t)))
                for t in np.linspace(0, math.pi / 2, n)]
    skirt = [(y1, -0.6)] + curve(y1, 8.0, z + 9.6) + [(y1 + 8.0, -0.6)]
    prism(g_house, "white_wall", skirt, (x0, 0, 0), (0, 1, 0), (0, 0, 1), x1 - x0)
    rib = [(y1, -0.6), (y1, z + 10.6)] + curve(y1, 8.8, z + 10.3)[1:] + [(y1 + 8.8, -0.6)]
    for x in np.linspace(x0, x1 - 0.7, 6):
        prism(g_house, "white_wall", rib, (x, 0, 0), (0, 1, 0), (0, 0, 1), -0.7)
    # високі «лопаті» з північного боку, розвернуті по діагоналі
    blade_dir = norm((-0.55, 1.0, 0.0))
    for bx, by, Hb in ((-6.2, 25.0, 10.5), (-8.4, 23.4, 12.0), (-10.6, 21.8, 13.5), (-12.8, 20.2, 15.0)):
        prof = [(0.0, -0.6), (0.0, Hb), (3.0, Hb + 0.8), (4.2, Hb - 0.6)]
        prof += [(4.2 + 6.0 * (1 - math.cos(t)), 0.3 + (Hb - 0.9) * (1 - math.sin(t)))
                 for t in np.linspace(0.05, math.pi / 2, 14)]
        prof += [(10.2, -0.6)]
        prism(g_house, "concrete", prof, (bx, by, 0), blade_dir, (0, 0, 1), 0.8)


def build_supports(g):
    """Дві однакові клиноподібні опори у воді, на які сходять крайові балки."""
    prof = [(-3.0, -1.0), (-1.5, 3.4), (1.5, 3.4), (7.0, 0.4), (7.0, -1.0)]
    for P, sgn in ((A, -1), (D, 1)):
        poly = [(P[0] + sgn * o, z) for o, z in prof]
        prism(g, "concrete", poly, (0, -3.2, 0), (1, 0, 0), (0, 0, 1), -6.4)
        for o in np.arange(1.9, 6.8, 1.0):                    # вертикальні борозни на бічних гранях
            zt = 3.4 - (o - 1.5) / 5.5 * 3.0
            x = P[0] + sgn * o
            for y in (-3.25, 3.25):
                box(g, "concrete_dark", (x - 0.12, y - 0.08, 0.0), (x + 0.12, y + 0.08, zt - 0.25))


def build_columns(g):
    blocked = [sector_poly(SEAT_C, SEAT_R0, SEAT_RB + 0.5, SEAT_A0, SEAT_A1)]
    x0, _, x1, y1 = STAGE_HOUSE
    fins = (x0 - 1.0, y1, x1 + 1.0, y1 + 9.5)                 # «водоскиди» на воді
    blades = (-20.0, 18.0, -5.0, 36.0)                        # діагональні лопаті
    for x0, y0, x1, y1 in [STAGE_HOUSE, fins, blades] + WINGS:
        blocked.append([(x0, y0), (x1, y0), (x1, y1), (x0, y1)])
    spots = []
    for t in (0.3, 0.45, 0.6, 0.75, 0.88):
        spots += [(t, 0.035), (t, 0.965), (1 - t, 0.035), (1 - t, 0.965)]
        spots += [(0.035, t), (0.965, t), (0.035, 1 - t), (0.965, 1 - t)]
    placed = []
    for u, v in sorted(set(spots)):
        p = coons(u, v)
        if p[2] < 5.0 or any(point_in_poly(p[:2], b) for b in blocked):
            continue
        if any(np.hypot(*(p[:2] - q)) < 4.0 for q in placed):
            continue
        placed.append(p[:2])
        on_deck = point_in_poly(p[:2], BODY)
        z0 = PLATFORM_TOP if on_deck else -0.3
        cylinder(g, "steel", (p[0], p[1], z0), (p[0], p[1], p[2] - 0.3), 0.22)
        if not on_deck:
            box(g, "concrete", (p[0] - 0.7, p[1] - 0.7, -0.6), (p[0] + 0.7, p[1] + 0.7, 0.45))


def build_bridges(g):
    z = PLATFORM_TOP
    for tip_o, tip_i, base_i, base_o in BRIDGES:
        quad = [tip_o, tip_i, base_i, base_o]
        c = np.mean(quad, axis=0)
        prism(g, "white_wall", quad, (0, 0, -0.8), (1, 0, 0), (0, 1, 0), z + 0.8, cap_mat="paving")
        wall_along(g, "white_wall", tip_o, base_o, z, z + 1.0, 0.45, c)
        wall_along(g, "white_wall", tip_i, base_i, z, z + 1.0, 0.45, c)
        # ворота з ґраткою біля корпусу
        p, q = np.array(base_o, float), np.array(base_i, float)
        d = norm(np.array(tip_o) - p) * 1.0
        for t in np.linspace(0.03, 0.97, 26):
            m = p + (q - p) * t + d[:2]
            box(g, "fence", (m[0] - 0.035, m[1] - 0.035, z), (m[0] + 0.035, m[1] + 0.035, z + 2.3))
        wall_along(g, "fence", p + d[:2], q + d[:2], z + 2.2, z + 2.35, 0.08, c)
        # ліхтарі біля берега
        for e in (tip_o, tip_i):
            e = np.array(e) + (c - np.array(e)) * 0.12
            cylinder(g, "fence", (e[0], e[1], z + 1.0), (e[0], e[1], z + 4.2), 0.06, 8)
            disc(g, "relief", (e[0], e[1], z + 4.35), (0, 0, 1), 0.25, 10)


def build_dolphins(g):
    """Скульптури дельфінів на парапеті над лагуною (спрощені силуети)."""
    body = [(0, 0), (0.6, 0.35), (1.3, 0.45), (1.9, 0.3), (2.3, 0.05), (1.6, 0.05), (1.2, -0.1), (0.5, -0.05)]
    for x in (-10.0, -5.5, 3.0, 7.5):
        y = -32.5 + (x + 14.1) / 24.5 * 0.5 + 0.2
        prism(g, "relief", body, (x - 1.1, y, PLATFORM_TOP + 0.75), (1, 0, 0), (0, 0, 1), -0.4)


def build_water(g):
    pts = [(75 * math.cos(a), -5 + 70 * math.sin(a)) for a in np.linspace(0, 2 * math.pi, 72, endpoint=False)]
    tris, cw = earclip(pts)
    P = np.array([(x, y, 0.0) for x, y in pts])
    if cw:
        tris = [(a, c, b) for a, b, c in tris]
    g.tri_flat("water", [[P[a], P[b], P[c]] for a, b, c in tris])


# ---------------------------------------------------------------- експорт glTF
def to_yup(a):
    a = np.asarray(a, np.float32)
    return np.stack([a[:, 0], a[:, 2], -a[:, 1]], axis=1)


def write_glb(groups, path):
    bin_data = bytearray()
    views, accessors, meshes, nodes, images, textures_, gl_mats = [], [], [], [], [], [], []

    def push(b, target=None):
        while len(bin_data) % 4:
            bin_data.append(0)
        off = len(bin_data)
        bin_data.extend(b)
        v = {"buffer": 0, "byteOffset": off, "byteLength": len(b)}
        if target:
            v["target"] = target
        views.append(v)
        return len(views) - 1

    used = [m for m in MATERIALS if any(m in g.prims for g in groups)]
    for m in used:
        d = MATERIALS[m]
        pbr = {"metallicFactor": d.get("metal", 0.0), "roughnessFactor": d["rough"]}
        mat = {"name": m, "pbrMetallicRoughness": pbr}
        if "tex" in d:
            images.append({"bufferView": push(T.to_jpeg(d["tex"]())), "mimeType": "image/jpeg", "name": m})
            textures_.append({"sampler": 0, "source": len(images) - 1})
            pbr["baseColorTexture"] = {"index": len(textures_) - 1}
            pbr["baseColorFactor"] = [1, 1, 1, d.get("alpha", 1.0)]
        else:
            pbr["baseColorFactor"] = [*d["color"], 1.0]
        if "alpha" in d:
            mat["alphaMode"] = "BLEND"
        if m in ("fascia", "fence", "relief"):
            mat["doubleSided"] = True
        gl_mats.append(mat)

    for g in groups:
        prims = []
        for m, (pl, nl, ul, il) in g.prims.items():
            pos = to_yup(np.concatenate(pl))
            nrm = to_yup(np.concatenate(nl))
            nrm /= np.maximum(np.linalg.norm(nrm, axis=1, keepdims=True), 1e-12)
            uv = (np.concatenate(ul) / MATERIALS[m].get("tile", 1.0)).astype(np.float32)
            idx = np.concatenate(il).astype(np.uint32)
            acc = {}
            for key, arr, typ in (("POSITION", pos, "VEC3"), ("NORMAL", nrm, "VEC3"), ("TEXCOORD_0", uv, "VEC2")):
                a = {"bufferView": push(arr.astype(np.float32).tobytes(), 34962), "componentType": 5126,
                     "count": len(arr), "type": typ}
                if key == "POSITION":
                    a["min"], a["max"] = arr.min(0).tolist(), arr.max(0).tolist()
                accessors.append(a)
                acc[key] = len(accessors) - 1
            accessors.append({"bufferView": push(idx.tobytes(), 34963), "componentType": 5125,
                              "count": len(idx), "type": "SCALAR"})
            prims.append({"attributes": acc, "indices": len(accessors) - 1, "material": used.index(m)})
        meshes.append({"name": g.name, "primitives": prims})
        nodes.append({"name": g.name, "mesh": len(meshes) - 1})

    nodes.append({"name": "Theatre_Mushlia", "children": list(range(len(nodes))),
                  "extras": {"units": "m", "origin": "water level, middle of the building footprint",
                             "north_bearing_of_minus_Z_deg": 112.7,
                             "note": "Water node is optional (pond surface)"}})
    gltf = {"asset": {"version": "2.0", "generator": "build_theatre.py"},
            "scene": 0, "scenes": [{"nodes": [len(nodes) - 1]}], "nodes": nodes, "meshes": meshes,
            "materials": gl_mats, "textures": textures_, "images": images,
            "samplers": [{"magFilter": 9729, "minFilter": 9987, "wrapS": 10497, "wrapT": 10497}],
            "accessors": accessors, "bufferViews": views, "buffers": [{"byteLength": len(bin_data)}]}
    js = json.dumps(gltf, separators=(",", ":")).encode()
    js += b" " * (-len(js) % 4)
    while len(bin_data) % 4:
        bin_data.append(0)
    total = 12 + 8 + len(js) + 8 + len(bin_data)
    with open(path, "wb") as f:
        f.write(struct.pack("<III", 0x46546C67, 2, total))
        f.write(struct.pack("<II", len(js), 0x4E4F534A) + js)
        f.write(struct.pack("<II", len(bin_data), 0x004E4942) + bytes(bin_data))
    return total


def main():
    g = {k: Group(k) for k in ("Roof", "RoofEdgeBeams", "Columns", "Supports", "Platform", "Seating",
                               "Stage", "StageHouse", "Bridges", "Sculptures", "Water")}
    build_roof(g["Roof"], g["RoofEdgeBeams"])
    build_columns(g["Columns"])
    build_supports(g["Supports"])
    build_platform(g["Platform"])
    build_seating(g["Seating"])
    build_stage(g["Stage"], g["StageHouse"])
    build_bridges(g["Bridges"])
    build_dolphins(g["Sculptures"])
    build_water(g["Water"])
    size = write_glb(list(g.values()), OUT)
    tris = sum(sum(len(i) for i in p[3]) for gr in g.values() for p in gr.prims.values()) // 3
    print(f"{OUT.name}: {size / 1024:.0f} KB, {tris} triangles")
    # контроль зазорів під оболонкою
    x0, y0, x1, y1 = STAGE_HOUSE
    for name, (x, y, top) in {"stage house NW": (x0, y1, 13.2), "stage house SE": (x1, y1, 13.2),
                              "seating back": (X0, SEAT_C[1] - SEAT_RB, PLATFORM_TOP + SEAT_ROWS * SEAT_RISE + 1.4),
                              "seating back corner": (X0 + 76 * math.sin(SEAT_HALF), SEAT_C[1] - 76 * math.cos(SEAT_HALF), 11.6)}.items():
        h = roof_height(x, y)
        print(f"  {name}: roof underside {h if h is None else round(h, 1)} m, object top {top} m")


if __name__ == "__main__":
    main()
