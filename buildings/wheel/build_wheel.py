# -*- coding: utf-8 -*-
"""Генератор модели: колесо обозрения парка им. Лазаря Глоби (Днепр).

Запуск (из корня проекта):  python buildings/wheel/build_wheel.py  ->  buildings/wheel/wheel.glb
Нужен только site.json (вырезка extract_site.py): контур OSM и рельеф участка.

Система координат при построении: метры карты (x восток, y север, z вверх), начало — точка
колеса node/2403137493 (в парке у его границы, на гребне холма) на отметке площадки под ним;
экспорт в glTF делает tools/glb.Mesher ((x, z, -y)). Модель построена в осях карты, поворачивать
при установке не надо (MODEL_LANDMARKS az=0; ориентир — node/2403137493).

Конструкция (оценка по двум фото пользователя и открытым источникам, высота 28 м):
двойной обод R=12.5 м на оси 16.5 м, 18 кабинок на подвесках, две А-образные опоры (синяя сталь),
внутреннее кольцо и перекрёстные раскосы, посадочная платформа, периметральное ограждение,
машинный блок. Отдельным узлом — круглая ротонда way/1176471503 у склона (не часть колеса).
Цвета кабинок условны («конкретный цвет не важен»), раскладка кабинок по кругу равномерная со
сдвигом фазы 10° — как на фото. Вся сталь и кабинки — один материал с цветом в вершинах:
1 примитив на узел модели (бюджет CLAUDE.md).
"""
import json
import math
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..', '..', 'tools'))

import numpy as np  # noqa: E402
from glb import Mesher, write_glb  # noqa: E402

SITE = json.load(open(os.path.join(HERE, 'site.json'), encoding='utf-8'))
OX, OY, OZ = SITE['origin']['x'], SITE['origin']['y'], SITE['origin']['z']

# --- габариты (оценка по фото / источники: высота колеса в парке Глобы 28 м) ---
HUB_Z = 16.5          # ось колеса над площадкой
RIM_R = 12.5          # радиус обода -> верх 29.0 м с учётом толщины обода
RIM2_R = 6.8          # внутреннее кольцо
N_CAB = 18            # кабинки (на фото видно около 18)
PHASE = math.radians(10.0)
HALF_AXLE = 0.95      # полуразнос ободов вдоль оси
# ось колеса — азимут 21° (ССВ—ЮЮЗ), плоскость колеса — 111°: параллельно длинным фасадам
# соседних домов (111°); на втором фото пользователя колесо видно с ребра именно с парковой
# стороны вдоль этой плоскости. Лицом смотрит на ССВ (парк) и ЮЮЗ (аллея/дома).
AZ = math.radians(21.0)                       # азимут оси от севера
A = np.array([math.sin(AZ), math.cos(AZ)])    # (x, y) в карте
U = np.array([-math.cos(AZ), math.sin(AZ)])


def lin(c):
    return tuple((x / 12.92) if x <= 0.04045 else ((x + 0.055) / 1.055) ** 2.4 for x in c)


def P(t, s, z):
    """Точка: t вдоль оси, s в плоскости колеса, z вверх (локально, от origin модели)."""
    return (A[0] * t + U[0] * s, A[1] * t + U[1] * s, z)


STEEL = lin((0.35, 0.55, 0.72))       # синяя сталь опор и обода, как на фото
STEEL_D = lin((0.22, 0.38, 0.52))
RUST = lin((0.55, 0.32, 0.22))
CONC = lin((0.62, 0.62, 0.58))
CONC_D = lin((0.45, 0.45, 0.42))
GLASS = lin((0.10, 0.16, 0.22))
PALE = lin((0.62, 0.70, 0.62))        # машинный блок под осью, как бледный ящик на фото
CAB_COLS = [(0.78, 0.22, 0.18), (0.15, 0.38, 0.72), (0.92, 0.68, 0.16), (0.20, 0.58, 0.32),
            (0.90, 0.45, 0.16), (0.16, 0.58, 0.62), (0.62, 0.28, 0.55), (0.85, 0.80, 0.70)]


def beam(M, p0, p1, half, col, mat='steel'):
    """Квадратная балка p0->p1."""
    p0, p1 = np.asarray(p0, float), np.asarray(p1, float)
    d = p1 - p0
    L = np.linalg.norm(d)
    if L < 1e-6:
        return
    d /= L
    ref = np.array([0.0, 0.0, 1.0]) if abs(d[2]) < 0.9 else np.array([1.0, 0.0, 0.0])
    e1 = np.cross(d, ref); e1 /= np.linalg.norm(e1)
    e2 = np.cross(d, e1)
    c = [p0 + e1 * a + e2 * b for a, b in ((-half, -half), (half, -half), (half, half), (-half, half))]
    c2 = [p1 + e1 * a + e2 * b for a, b in ((-half, -half), (half, -half), (half, half), (-half, half))]
    for i in range(4):
        j = (i + 1) % 4
        M.quad(mat, tuple(c[i]), tuple(c[j]), tuple(c2[j]), tuple(c2[i]),
               (0, 0), (1, 0), (1, 1), (0, 1), col, 0)
    M.quad(mat, tuple(c[3]), tuple(c[2]), tuple(c[1]), tuple(c[0]), (0, 0), (1, 0), (1, 1), (0, 1), col, 0)
    M.quad(mat, tuple(c2[0]), tuple(c2[1]), tuple(c2[2]), tuple(c2[3]), (0, 0), (1, 0), (1, 1), (0, 1), col, 0)


def box(M, t, s, z, ht, hs, hz, col, mat='steel'):
    """Прямоугольный ящик: центр (t вдоль оси, s в плоскости, z), полуразмеры ht/hs/hz."""
    ct = [(P(t + dt * ht, s + ds * hs, z + dz * hz)) for dt, ds, dz in
          ((-1, -1, -1), (1, -1, -1), (1, 1, -1), (-1, 1, -1), (-1, -1, 1), (1, -1, 1), (1, 1, 1), (-1, 1, 1))]
    for f in ((0, 1, 2, 3), (4, 7, 6, 5), (0, 4, 5, 1), (1, 5, 6, 2), (2, 6, 7, 3), (3, 7, 4, 0)):
        p = [ct[i] for i in f]
        M.quad(mat, *p, (0, 0), (1, 0), (1, 1), (0, 1), col, 0)


def cyl(M, p0, p1, r, col, n=10, mat='steel'):
    """Призма вдоль оси p0->p1 (ось колеса, подвески)."""
    p0, p1 = np.asarray(p0, float), np.asarray(p1, float)
    d = p1 - p0
    d = d / max(np.linalg.norm(d), 1e-9)
    ref = np.array([0.0, 0.0, 1.0]) if abs(d[2]) < 0.9 else np.array([1.0, 0.0, 0.0])
    e1 = np.cross(d, ref); e1 /= np.linalg.norm(e1)
    e2 = np.cross(d, e1)
    ring0 = [p0 + r * (math.cos(a) * e1 + math.sin(a) * e2) for a in np.linspace(0, 2 * math.pi, n, endpoint=False)]
    ring1 = [p1 + r * (math.cos(a) * e1 + math.sin(a) * e2) for a in np.linspace(0, 2 * math.pi, n, endpoint=False)]
    for i in range(n):
        j = (i + 1) % n
        M.quad(mat, tuple(ring0[i]), tuple(ring0[j]), tuple(ring1[j]), tuple(ring1[i]),
               (0, 0), (1, 0), (1, 1), (0, 1), col, 0)


def rim_pt(t, ang, r):
    return P(t, r * math.cos(ang), HUB_Z + r * math.sin(ang))


def build_wheel():
    M = Mesher()
    nseg = 40
    # обод: два кольца + соединители, внутреннее кольцо
    for t in (-HALF_AXLE, HALF_AXLE):
        for r, half in ((RIM_R, 0.11), (RIM2_R, 0.07)):
            for i in range(nseg):
                a0 = 2 * math.pi * i / nseg
                a1 = 2 * math.pi * (i + 1) / nseg
                beam(M, rim_pt(t, a0, r), rim_pt(t, a1, r), half, STEEL)
    for i in range(0, nseg, 2):
        a = 2 * math.pi * i / nseg
        beam(M, rim_pt(-HALF_AXLE, a, RIM_R), rim_pt(HALF_AXLE, a, RIM_R), 0.06, STEEL_D)
    # спицы и перекрёстные раскосы обод <-> внутреннее кольцо (как кружево на фото)
    for k in range(N_CAB):
        a = PHASE + 2 * math.pi * k / N_CAB
        for t in (-HALF_AXLE, HALF_AXLE):
            beam(M, rim_pt(t, 0, 0), rim_pt(t, a, RIM_R), 0.045, STEEL_D)
            beam(M, rim_pt(t, a, RIM2_R), rim_pt(t, a + 2 * math.pi / N_CAB, RIM_R), 0.04, RUST)
            beam(M, rim_pt(t, a, RIM2_R), rim_pt(t, a - 2 * math.pi / N_CAB, RIM_R), 0.04, STEEL_D)
    # ступица
    cyl(M, P(-2.1, 0, HUB_Z), P(2.1, 0, HUB_Z), 0.55, STEEL_D, n=12)
    cyl(M, P(-2.5, 0, HUB_Z), P(-2.1, 0, HUB_Z), 0.30, RUST, n=8)
    cyl(M, P(2.1, 0, HUB_Z), P(2.5, 0, HUB_Z), 0.30, RUST, n=8)

    # опоры: две А-рамы снаружи ободов
    for t in (-1.55, 1.55):
        top = P(t, 0, HUB_Z)
        for sgn in (-1, 1):
            foot = P(t, sgn * 5.6, 0.4)
            beam(M, foot, top, 0.20, STEEL)
            box(M, t, sgn * 5.6, 0.25, 0.9, 0.9, 0.35, CONC)
        # распорка между ногами и перекрёстные тяги
        beam(M, P(t, -3.4, 6.4), P(t, 3.4, 6.4), 0.09, STEEL_D)
        beam(M, P(t, -5.3, 1.1), P(t, 2.6, 9.4), 0.06, RUST)
        beam(M, P(t, 5.3, 1.1), P(t, -2.6, 9.4), 0.06, RUST)
    beam(M, P(-1.55, -5.6, 0.5), P(1.55, -5.6, 0.5), 0.10, STEEL_D)
    beam(M, P(-1.55, 5.6, 0.5), P(1.55, 5.6, 0.5), 0.10, STEEL_D)

    # посадочная платформа под нижней кабинкой и машинный блок сбоку от оси
    box(M, 0, 0, 0.20, 2.6, 5.2, 0.20, CONC)
    box(M, 3.1, -3.8, 1.15, 1.1, 1.7, 1.15, PALE)
    box(M, 3.1, -3.8, 2.45, 1.2, 1.8, 0.15, CONC_D)

    # Ограждение всего участка: подход только по концам плоскости колеса (s=±17, разрыв
    # t∈[-2.4, 2.4]) с грунтовых троп от парковых дорожек (сами картовые дорожки OSM рядом
    # ведут не к колесу); со стороны домов/аллеи и вдоль лицевых сторон (t=±6) — глухо.
    # Стойки и верхний ярус — синяя сталь, средний — жёлтый, как перила на фото.
    YEL = lin((0.85, 0.65, 0.18))

    def fence_run(t0, s0, t1, s1):
        ln = math.hypot(t1 - t0, s1 - s0)
        n = max(1, int(ln / 2.1))
        for i in range(n + 1):
            k = i / n
            beam(M, P(t0 + (t1 - t0) * k, s0 + (s1 - s0) * k, 0), P(t0 + (t1 - t0) * k, s0 + (s1 - s0) * k, 1.1),
                 0.035, STEEL)
        beam(M, P(t0, s0, 1.08), P(t1, s1, 1.08), 0.045, STEEL)
        beam(M, P(t0, s0, 0.58), P(t1, s1, 0.58), 0.035, YEL)
        beam(M, P(t0, s0, 0.12), P(t1, s1, 0.12), 0.03, STEEL_D)

    FT, FS, GAP = 6.0, 17.0, 2.4
    fence_run(-FT, -FS, -FT, FS)
    fence_run(FT, -FS, FT, FS)
    for sgn in (-1, 1):
        fence_run(-FT, sgn * FS, -GAP, sgn * FS)
        fence_run(GAP, sgn * FS, FT, sgn * FS)
        for t in (-GAP, GAP):   # стойки ворот потолще
            beam(M, P(t, sgn * FS, 0), P(t, sgn * FS, 1.25), 0.07, STEEL)

    # кабинки: подвеска от обода вертикальна, кабинка всегда горизонтальна
    for k in range(N_CAB):
        a = PHASE + 2 * math.pi * k / N_CAB
        col = lin(CAB_COLS[k % len(CAB_COLS)])
        piv_s = RIM_R * math.cos(a)
        piv_z = HUB_Z + RIM_R * math.sin(a)
        hang = 1.9
        cab_top = piv_z - hang
        for t in (-HALF_AXLE, HALF_AXLE):
            beam(M, P(t, piv_s, piv_z), P(t * 1.15, piv_s, cab_top + 0.15), 0.05, STEEL_D)
        cyl(M, P(-HALF_AXLE - 0.2, piv_s, cab_top + 0.15), P(HALF_AXLE + 0.2, piv_s, cab_top + 0.15), 0.07, RUST, n=6)
        # кузов: цветной низ, тёмная остеклённая полоса, крыша; ширина вдоль оси 2.2 м
        box(M, 0, piv_s, cab_top - 0.85, 1.05, 0.72, 0.45, col)
        box(M, 0, piv_s, cab_top - 0.18, 1.10, 0.76, 0.28, GLASS)
        box(M, 0, piv_s, cab_top + 0.16, 1.18, 0.84, 0.09, col)
    return M


def build_ground():
    """Подложка участка (на карте скрыта узлом Ground): сетка рельефа site.json вокруг origin."""
    M = Mesher()
    tr = SITE['terrain']
    xs = tr['x0'] + np.arange(len(tr['h'][0])) * tr['step']
    ys = tr['y0'] + np.arange(len(tr['h'])) * tr['step']
    H = np.asarray(tr['h'], float)
    col = lin((0.42, 0.52, 0.28))
    for j in range(len(ys) - 1):
        for i in range(len(xs) - 1):
            pts = [(xs[i] - OX, ys[j] - OY, H[j, i] - OZ), (xs[i + 1] - OX, ys[j] - OY, H[j, i + 1] - OZ),
                   (xs[i + 1] - OX, ys[j + 1] - OY, H[j + 1, i + 1] - OZ), (xs[i] - OX, ys[j + 1] - OY, H[j + 1, i] - OZ)]
            # нормаль вверх — обход в плоскости (x, y) повёрнут Mesher'ом в glTF автоматически
            M.quad('ground', *pts, (0, 0), (1, 0), (1, 1), (0, 1), col, 0, normal=(0, 0, 1))
    # площадка под колесом — серый бетон поверх травы
    box(M, 0, 0, 0.06, 4.6, 7.2, 0.06, lin((0.55, 0.55, 0.52)), mat='ground')
    return M


def terrain_h(x, y):
    """Отметка рельефа site.json (абсолютная, метры от e0) в точке карты (x, y)."""
    tr = SITE['terrain']
    H = np.asarray(tr['h'], float)
    fc = (x - tr['x0']) / tr['step']
    fr = (y - tr['y0']) / tr['step']
    i0, j0 = int(np.clip(math.floor(fc), 0, len(tr['h'][0]) - 2)), int(np.clip(math.floor(fr), 0, len(tr['h']) - 2))
    tx, ty = float(np.clip(fc - i0, 0, 1)), float(np.clip(fr - j0, 0, 1))
    return float(H[j0, i0] * (1 - tx) * (1 - ty) + H[j0, i0 + 1] * tx * (1 - ty) +
                 H[j0 + 1, i0] * (1 - tx) * ty + H[j0 + 1, i0 + 1] * tx * ty)


def build_rotunda():
    """Круглая ротонда way/1176471503 — отдельный объект у склона к юго-западу от колеса
    (по второй фотографии пользователя: колонны по кругу, кольцевая балка, коническая крыша).
    Отдельный узел модели: клик по ней на карте показывает карточку контура OSM (parts в MODEL_LANDMARKS).
    Габариты — оценка по контуру (Ø~7.5 м) и фото."""
    M = Mesher()
    rcx, rcy = SITE['rotunda_centre_xy']
    cx, cy = rcx - OX, rcy - OY
    zb = terrain_h(rcx, rcy) - OZ
    stone = lin((0.80, 0.76, 0.68))
    white = lin((0.88, 0.86, 0.80))
    roof = lin((0.48, 0.53, 0.55))
    cyl(M, (cx, cy, zb - 0.15), (cx, cy, zb + 0.30), 3.7, CONC_D, n=18)
    cyl(M, (cx, cy, zb + 0.30), (cx, cy, zb + 0.55), 3.35, stone, n=18)
    n = 10
    tops = []
    for i in range(n):
        a = 2 * math.pi * i / n
        px, py = cx + 3.05 * math.cos(a), cy + 3.05 * math.sin(a)
        cyl(M, (px, py, zb + 0.55), (px, py, zb + 3.35), 0.17, white, n=8)
        tops.append((px, py, zb + 3.35))
    for i in range(n):
        beam(M, tops[i], tops[(i + 1) % n], 0.16, stone)
    apex = (cx, cy, zb + 5.0)
    for i in range(n):
        a0, a1 = 2 * math.pi * i / n, 2 * math.pi * (i + 1) / n
        p0 = (cx + 3.65 * math.cos(a0), cy + 3.65 * math.sin(a0), zb + 3.55)
        p1 = (cx + 3.65 * math.cos(a1), cy + 3.65 * math.sin(a1), zb + 3.55)
        mid = ((p0[0] + p1[0]) / 2 - cx, (p0[1] + p1[1]) / 2 - cy, 0.7)
        M.tri('steel', (p0, p1, apex), ((0, 0), (1, 0), (0.5, 1)), roof, 0, normal=mid)
    cyl(M, apex, (apex[0], apex[1], apex[2] + 0.45), 0.14, stone, n=8)
    return M


def main():
    out = os.path.join(HERE, 'wheel.glb')
    write_glb(out, [('Wheel_Globy', build_wheel()), ('Rotunda', build_rotunda()), ('Ground', build_ground())],
              mat_colors={'steel': (1.0, 1.0, 1.0), 'ground': (1.0, 1.0, 1.0)})
    print(out)


if __name__ == '__main__':
    main()
