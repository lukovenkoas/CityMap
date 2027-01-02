"""
Генератор 3D-модели бизнес-центра «Арена-Тауер» (вул. Костомарівська, 4, Дніпро) и соседнего стадиона
«Дніпро-Арена» (упрощённо, для узнаваемости).

Запуск:  python build_arena.py   ->  arena.glb (glTF 2.0, метры, Y вверх, текстуры внутри)
         --textures  дополнительно сохраняет атласы в preview/
Нужны: numpy, pillow, shapely, mapbox_earcut. Данные карты — только site.json (см. extract_site.py).

Координаты при построении — как у карты: x восток, y север, z вверх; начало — центр контура башни OSM
(way/90224171), z = 0 — минимальная отметка рельефа под ним. Экспорт (x, y, z) -> (x, z, -y).

Башня строится в своих осях u, v: u — вдоль длинной стороны от юго-восточного торца к северо-западному
(азимут ~308°), v — от юго-западного фасада (к стадиону) к северо-восточному (на ул. Костомарівську).
Контур OSM — прямоугольник ~40.9 × 16.7 м.

Что по фото (buildings/arena/*; стадион к западу от башни, фото 1297 снято с севера, 1301 — с востока):
  * башня из трёх пластин по глубине, ступенями вверх от улицы к стадиону: передняя (северо-восточная) ниже
    всех, задняя (юго-западная) выше всех, на ней тёмная надстройка; на кровлях передней и средней пластин
    террасы с зонтами (фото «top view» — проектный рендер, там же видны террасы);
  * фасады — тёмное сине-серое зеркальное стекло со светлыми межэтажными поясами; торцы пластин закрыты
    серебристыми алюминиевыми «лопатками», между ними тёмные стеклянные щели (фото 1, 1301);
  * на северо-восточном фасаде в средней части ~10 вертикальных серебристых рёбер с подсветкой (вечером —
    голубые линии, фото 1), вверху общая балка, внизу рёбра расходятся дугами к земле (фото 1, 1297);
  * стадион: белая кровля-кольцо, у проёма серая стеклянная полоса (в OSM — отдельное relation/18271474), синий фриз под кромкой, снаружи белая решётчатая
    ферма с V-образными опорами; внутри однородная чаша синих трибун, на восточной трибуне — белые буквы
    «FC DNIPRO» (фото 3, «арена с недостроенной башней»); западный белый корпус трибуны с рядами окон и
    стеклянным входом посередине; у северной трибуны — низкий корпус-терраса с лестницей «Північний вхід».
Оценки (нет в OSM и чертежей): высоты пластин (69.9 / 76.5 / 83.1 м) и этажность по пластинам — по отношению
высот на фото 1297 и 1301 при общей высоте 86 м и 24 этажах из OSM; число и шаг рёбер; раскладка витражей;
террасы и надстройка. Стадион: отметка поля (по рельефу карты в чаше), высота кровли (~24.5 м над полем),
число рядов и уклон трибун, шаг фермы и опор, этажность корпусов — по фото, без документации.
"""
import io
import json
import math
import struct
import sys
from pathlib import Path

import mapbox_earcut as earcut
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from shapely.geometry import LineString, Point, Polygon
from shapely.geometry.polygon import orient

HERE = Path(__file__).parent
OUT = HERE / 'arena.glb'
SITE = json.loads((HERE / 'site.json').read_text(encoding='utf-8'))

ROOT = 'Arena_Tower'
OX, OY, OZ = SITE['origin']['x'], SITE['origin']['y'], SITE['origin']['z']
_O = np.array([OX, OY])

# ---- башня (оценки по фото, см. README)
LB = 6.0                     # лобби — двойной этаж
FH = 3.3                     # типовой этаж
PAR = 1.2                    # стеклянный парапет над кровлей
N_F, N_M, N_B = 18, 20, 22   # этажей над лобби: передняя, средняя, задняя пластины (задняя: 2 + 22 = 24 эт.)
V_B, V_M = 6.0, 11.2         # границы пластин по v: задняя [0, 6.0], средняя [6.0, 11.2], передняя [11.2, D]
H_OSM = 86.0                 # height из OSM — верх надстройки над z0
N_FIN_TOP = 16               # рёбра до верха 16-го типового этажа (~59 м), фото 1297/1301
FIN_U = (0.17, 0.83)         # рёбра — в средней части северо-восточного фасада (доли длины от ЮВ торца)
N_FIN = 10
FIN_W = 0.22                 # полуширина ребра
PT = 80                      # пикселей на метр в атласе башни

# ---- стадион (оценки)
ROOF_O, ROOF_I, ROOF_G = 24.5, 23.3, 22.8   # кровля над полем: внешняя кромка, край профлиста, край проёма
FASCIA = 3.8                 # синий фриз под кромкой
STEP_D, STEP_R = 1.6, 0.84   # ступень трибуны = два ряда кресел (глубина, подъём)
K_MAX = 18                   # ступеней (36 рядов); дальше — верхняя галерея до задней стены
STAND0 = 1.1                 # первый ряд над полем (борт)
FRONT_OFF = 5.5              # от линии поля до первого ряда
BACK_IN = 2.5                # задняя стена трибун внутри внешней кромки кровли
WLV = 3.6                    # этаж западного корпуса


def unit(v):
    v = np.asarray(v, float)
    return v / max(np.linalg.norm(v), 1e-12)


def lin(c):
    """sRGB 0..255 -> линейный 0..1."""
    c = np.asarray(c, float) / 255.0
    return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)


def loc(pts):
    return np.array(pts, float) - _O


# ============================================================================ рельеф
_T = SITE['terrain']
_TH = np.array(_T['h'])


def ground(x, y):
    """Рельеф карты в точке модели (x, y), м от z0 модели (билинейно по сетке site.json)."""
    fx = (np.asarray(x, float) + OX - _T['x0']) / _T['step']
    fy = (np.asarray(y, float) + OY - _T['y0']) / _T['step']
    i = np.clip(np.floor(fx).astype(int), 0, _TH.shape[1] - 2)
    j = np.clip(np.floor(fy).astype(int), 0, _TH.shape[0] - 2)
    tx, ty = np.clip(fx - i, 0, 1), np.clip(fy - j, 0, 1)
    h = (_TH[j, i] * (1 - tx) * (1 - ty) + _TH[j, i + 1] * tx * (1 - ty) + _TH[j + 1, i] * (1 - tx) * ty
         + _TH[j + 1, i + 1] * tx * ty)
    return h - OZ


def gmin(pts):
    p = np.asarray(pts, float)
    return float(ground(p[:, 0], p[:, 1]).min())


def gmax(pts):
    p = np.asarray(pts, float)
    return float(ground(p[:, 0], p[:, 1]).max())


def poly_pts(poly, step=3.0):
    """Точки контура и внутренности многоугольника (для проверки рельефа)."""
    x0, y0, x1, y1 = poly.bounds
    X, Y = np.meshgrid(np.arange(x0, x1 + step, step), np.arange(y0, y1 + step, step))
    pts = [p for p in zip(X.ravel(), Y.ravel()) if poly.contains(Point(p))]
    pts += list(poly.exterior.coords)
    return np.array(pts)


# ============================================================================ оси башни
_FP = loc(SITE['footprint'])[:-1]
_iB = int(np.argmin(_FP[:, 1]))                  # южный угол
_nb = sorted([_FP[(_iB - 1) % 4], _FP[(_iB + 1) % 4]], key=lambda p: np.linalg.norm(p - _FP[_iB]))
TB, TA, TC, TD = _FP[_iB], _nb[0], _nb[1], _FP[(_iB + 2) % 4]
EU = unit(TC - TB)                               # u — к северо-западному торцу
EV = unit((TA - TB) - EU * np.dot(TA - TB, EU))  # v — на северо-восток (к улице)
L_T = float((np.linalg.norm(TC - TB) + np.linalg.norm(TD - TA)) / 2)
D_T = float((np.linalg.norm(TA - TB) + np.linalg.norm(TD - TC)) / 2)


def TP(u, v):
    return TB + EU * u + EV * v


F0 = gmax([TP(0, 0), TP(L_T, 0), TP(0, D_T), TP(L_T, D_T)])   # пол лобби — у верхнего угла, цоколь ниже
Z_FMIN = gmin([TP(0, 0), TP(L_T, 0), TP(0, D_T), TP(L_T, D_T)])


def deck(n):
    return F0 + LB + n * FH


def top(n):
    return deck(n) + PAR


LAYERS = [('back', 0.0, V_B, N_B), ('mid', V_B, V_M, N_M), ('front', V_M, D_T, N_F)]


# ============================================================================ текстуры
def hash2(i, j, k=0):
    i = np.atleast_1d(np.asarray(i)).astype(np.uint64)
    j = np.atleast_1d(np.asarray(j)).astype(np.uint64)
    h = (i * np.uint64(73856093)) ^ (j * np.uint64(19349663)) ^ np.uint64(k * 83492791 + 12345)
    h = (h * np.uint64(2654435761)) & np.uint64(0xffffffff)
    h ^= h >> np.uint64(13)
    h = (h * np.uint64(1274126177)) & np.uint64(0xffffffff)
    r = (h % np.uint64(100003)).astype(np.float64) / 100003.0
    return r if r.size > 1 else float(r[0])


def value_noise(w, h, cells, seed):
    rng = np.random.default_rng(seed)
    cw, ch = max(2, int(round(w / cells))), max(2, int(round(h / cells)))
    a = rng.random((ch, cw)).astype(np.float32)
    a = np.pad(a, 1, mode='wrap')
    im = Image.fromarray((a * 255).astype(np.uint8)).resize((w + 2 * w // cw, h + 2 * h // ch), Image.BICUBIC)
    a = np.asarray(im, np.float32)[h // ch:h // ch + h, w // cw:w // cw + w] / 255.0
    return a - a.mean()


def to_img(a):
    return Image.fromarray(np.clip(a, 0, 255).astype(np.uint8))


def canvas(wm, hm, ppm, col):
    W_, H_ = int(round(wm * ppm)), int(round(hm * ppm))
    return np.ones((H_, W_, 3), np.float32) * np.array(col, np.float32)


def rect(a, ppm, x0, y0, x1, y1, col, alpha=1.0):
    """Прямоугольник в метрах (y — от верха клетки вниз)."""
    X0, Y0 = int(round(x0 * ppm)), int(round(y0 * ppm))
    X1, Y1 = max(X0 + 1, int(round(x1 * ppm))), max(Y0 + 1, int(round(y1 * ppm)))
    a[Y0:Y1, X0:X1] = a[Y0:Y1, X0:X1] * (1 - alpha) + np.array(col, np.float32) * alpha


def mirror(h, w, top_c, bot_c, rng, streak=0.12, var=0.1):
    """Зеркальное стекло: вертикальный градиент (отражение неба) и мягкие блики."""
    t = np.linspace(0, 1, h)[:, None, None]
    g = np.array(top_c, np.float32) * (1 - t) + np.array(bot_c, np.float32) * t
    g = np.broadcast_to(g, (h, w, 3)).copy()
    yy = np.arange(h)[:, None]
    g *= (1 + streak * np.sin(yy / max(h, 1) * rng.uniform(2, 5) + rng.random() * 6))[..., None]
    return g * rng.uniform(1 - var, 1 + var)


MULL = (112, 120, 130)       # стойки витража
SPAND = (66, 74, 88)         # межэтажный пояс (непрозрачное стекло)
SILVER = (178, 184, 192)


def t_glass(seed, kind):
    """Витраж башни 1.5 м × этаж: зеркальное стекло, внизу межэтажный пояс 0.84 м, стойка слева."""
    rng = np.random.default_rng(seed)
    a = canvas(1.5, FH, PT, SPAND)
    H_, W_ = a.shape[:2]
    ys, yb = int(0.06 * PT), int((FH - 0.84) * PT)
    g = mirror(yb - ys, W_, (74, 88, 108), (34, 42, 56), rng, 0.06, 0.03)
    if kind == 'blind':                      # шторы едва видны сквозь зеркальное стекло
        hb = int((yb - ys) * rng.uniform(0.25, 0.6))
        g[:hb] = g[:hb] * 0.82 + np.array([130, 132, 134]) * 0.18
    elif kind == 'lit':
        g = g * 0.88 + np.array([150, 138, 112]) * 0.12
    elif kind == 'dark':
        g *= 0.88
    a[ys:yb] = g
    a[yb:] *= (1 + 0.04 * value_noise(W_, H_ - yb, 6, seed))[..., None]
    rect(a, PT, 0, 0, 1.5, 0.06, MULL)
    rect(a, PT, 0, FH - 0.84, 1.5, FH - 0.80, MULL)
    rect(a, PT, 0, 0, 0.06, FH, MULL)
    return to_img(a)


def t_lobby(seed, door=False):
    """Витраж лобби 1.5 × 6.0 м: освещённый холл внизу, ригель на 3.2 м."""
    rng = np.random.default_rng(seed)
    a = canvas(1.5, LB, PT, MULL)
    W_ = a.shape[1]
    y1, y2 = int(0.08 * PT), int((LB - 3.2) * PT)
    a[y1:y2] = mirror(y2 - y1, W_, (80, 96, 120), (40, 50, 64), rng)
    low = mirror(int((3.2 - 0.1) * PT), W_, (70, 80, 92), (44, 48, 54), rng, 0.05)
    low = low * 0.45 + np.array([196, 176, 140]) * 0.55
    a[y2 + 4:y2 + 4 + low.shape[0]] = low
    rect(a, PT, 0, LB - 0.12, 1.5, LB, (60, 62, 66))
    if door:
        rect(a, PT, 0.2, LB - 2.5, 1.3, LB - 2.44, MULL)
        rect(a, PT, 0.72, LB - 2.5, 0.78, LB, MULL)
    rect(a, PT, 0, 0, 0.07, LB, MULL)
    return to_img(a)


def t_spandrel(seed):
    rng = np.random.default_rng(seed)
    a = canvas(1.5, FH, PT, SPAND)
    a *= rng.uniform(0.98, 1.02)
    rect(a, PT, 0, 0, 0.05, FH, MULL)
    return to_img(a)


def t_silver(seed):
    """Алюминиевые кассеты лопаток 1.5 м × этаж: светлый металл, шов по этажу и посередине."""
    rng = np.random.default_rng(seed)
    a = canvas(1.5, FH, PT, SILVER)
    H_, W_ = a.shape[:2]
    t = np.linspace(0, 1, H_)[:, None, None]
    a *= (1.06 - 0.1 * t) * rng.uniform(0.95, 1.04)
    a *= (1 + 0.025 * np.sin(np.arange(W_) * 1.7)[None, :, None] + 0.03 * value_noise(W_, H_, 10, seed)[..., None])
    rect(a, PT, 0, 0, 1.5, 0.02, (146, 150, 156))
    rect(a, PT, 0, 0, 0.015, FH, (156, 160, 166))
    return to_img(a)


# ---- матовый атлас: стадион и западный корпус
PP = 10          # поле
PR = 16          # кровля
PB = 30          # фриз, задняя стена
PW = 48          # западный корпус


def t_pitch():
    W_, H_ = int(105 * PP), int(68 * PP)
    x = (np.arange(W_) + 0.5) / PP
    stripe = ((x // 5.25) % 2).astype(np.float32)
    a = np.ones((H_, W_, 3), np.float32) * np.array([62, 118, 52], np.float32)
    a *= (1 + 0.08 * stripe)[None, :, None]
    a *= (1 + 0.05 * value_noise(W_, H_, 30, 5))[..., None]
    im = to_img(a)
    d = ImageDraw.Draw(im)
    wcol, lw = (232, 236, 232), max(1, int(0.12 * PP))

    def X(m):
        return int(round(m * PP))
    d.rectangle([X(0.3), X(0.3), X(104.7), X(67.7)], outline=wcol, width=lw)
    d.line([X(52.5), X(0.3), X(52.5), X(67.7)], fill=wcol, width=lw)
    r = 9.15
    d.ellipse([X(52.5 - r), X(34 - r), X(52.5 + r), X(34 + r)], outline=wcol, width=lw)
    for x0, sgn in ((0.3, 1), (104.7, -1)):
        for dep, half in ((16.5, 20.16), (5.5, 9.16)):
            xa, xb = sorted([x0, x0 + sgn * dep])
            d.rectangle([X(xa), X(34 - half), X(xb), X(34 + half)], outline=wcol, width=lw)
        px_ = x0 + sgn * 11
        d.ellipse([X(px_) - 2, X(34) - 2, X(px_) + 2, X(34) + 2], fill=wcol)
        bb = [X(px_ - r), X(34 - r), X(px_ + r), X(34 + r)]
        d.arc(bb, -53, 53, fill=wcol, width=lw) if sgn > 0 else d.arc(bb, 127, 233, fill=wcol, width=lw)
    d.ellipse([X(52.5) - 2, X(34) - 2, X(52.5) + 2, X(34) + 2], fill=wcol)
    return im


def t_roof(wm, hm, base, rib, seed):
    """Профлист кровли: рёбра поперёк кромки (по радиусу кольца), пятна."""
    a = canvas(wm, hm, PR, base)
    H_, W_ = a.shape[:2]
    x = (np.arange(W_) + 0.5) / PR
    rb = ((x % 0.5) < 0.07).astype(np.float32)
    a = a * (1 - rb[None, :, None]) + np.array(rib, np.float32) * rb[None, :, None]
    a *= (1 + 0.04 * value_noise(W_, H_, 8, seed) + 0.02 * value_noise(W_, H_, 40, seed + 1))[..., None]
    return to_img(a)


def t_fascia():
    """Синий фриз под кромкой кровли: панели 1.5 м, белые полосы по верху и низу."""
    a = canvas(6.0, FASCIA - 0.4, PB, (28, 80, 170))
    H_, W_ = a.shape[:2]
    a *= (1 + 0.04 * value_noise(W_, H_, 12, 31))[..., None]
    hm = FASCIA - 0.4
    for x in np.arange(0, 6.0, 1.5):
        rect(a, PB, x, 0, x + 0.03, hm, (20, 58, 130))
    rect(a, PB, 0, 0.35, 6.0, 0.45, (232, 236, 240))
    rect(a, PB, 0, hm - 0.45, 6.0, hm - 0.35, (232, 236, 240))
    return to_img(a)


def t_back(slot, seed):
    """Задняя сторона трибун 6 × 4 м: бетон; slot — открытая галерея (тёмный проём между стойками)."""
    a = canvas(6.0, 4.0, PB, (176, 176, 172))
    H_, W_ = a.shape[:2]
    a *= (1 + 0.05 * value_noise(W_, H_, 10, seed))[..., None]
    rect(a, PB, 0, 0, 6.0, 0.05, (140, 140, 136))
    rect(a, PB, 0, 0, 0.04, 4.0, (150, 150, 146))
    if slot:
        rect(a, PB, 0.35, 0.5, 5.65, 3.4, (46, 48, 54))
        rect(a, PB, 0.35, 2.6, 5.65, 3.4, (70, 72, 78))
    return to_img(a)


WB_WALL = (232, 232, 228)
WB_BLUE = (36, 92, 180)


def wb_glass(a, x0, y0, x1, y1, seed, warm=False):
    rng = np.random.default_rng(seed)
    X0, Y0, X1, Y1 = (int(round(v * PW)) for v in (x0, y0, x1, y1))
    g = mirror(Y1 - Y0, X1 - X0, (112, 128, 150), (48, 58, 72), rng)
    if warm:
        g = g * 0.6 + np.array([190, 176, 146]) * 0.4
    a[Y0:Y1, X0:X1] = g


def t_wb(kind, seed):
    """Западный корпус: клетка 3.0 × 3.6 м. kind: win / ground / entr / par / plinth / blank."""
    a = canvas(3.0, WLV, PW, WB_WALL)
    H_, W_ = a.shape[:2]
    a *= (1 + 0.02 * value_noise(W_, H_, 10, seed))[..., None]
    if kind == 'win':
        rect(a, PW, 0.66, 0.66, 2.34, 2.44, (248, 248, 246))
        wb_glass(a, 0.72, 0.72, 2.28, 2.38, seed)
        rect(a, PW, 1.47, 0.72, 1.53, 2.38, (240, 240, 238))
        rect(a, PW, 0.6, 2.44, 2.4, 2.52, (206, 206, 202))
    elif kind == 'ground':
        rect(a, PW, 0.3, 0.9, 2.7, 3.6, (70, 74, 80))
        wb_glass(a, 0.36, 0.96, 2.64, 3.6, seed, warm=True)
        rect(a, PW, 0, 0.5, 3.0, 0.62, WB_BLUE)
    elif kind == 'entr':
        a[:] = (60, 66, 76)
        wb_glass(a, 0.05, 0.05, 2.95, 3.45, seed, warm=seed % 2 == 0)
        rect(a, PW, 0, 3.45, 3.0, 3.6, WB_BLUE)
        rect(a, PW, 1.48, 0, 1.52, 3.6, (60, 66, 76))
    elif kind == 'par':
        rect(a, PW, 0, WLV - 0.9, 3.0, WLV - 0.72, WB_BLUE)
    elif kind == 'plinth':
        a[:] = (150, 150, 146)
        a *= (1 + 0.05 * value_noise(W_, H_, 8, seed))[..., None]
    return to_img(a)


class Atlas:
    def __init__(self, name, W_, H_, pad=8):
        self.name, self.W, self.H, self.pad = name, W_, H_, pad
        self.cells = {}
        self.order = []

    def add(self, key, img, wm, hm):
        self.order.append((key, img, wm, hm))

    def pack(self):
        items = sorted(self.order, key=lambda t: -t[1].size[1])
        cnv = np.zeros((self.H, self.W, 3), np.uint8)
        x = y = shelf = 0
        p = self.pad
        for key, img, wm, hm in items:
            w, h = img.size
            if x + w + 2 * p > self.W:
                x, y = 0, y + shelf
                shelf = 0
            assert y + h + 2 * p <= self.H, 'атлас %s мал: %s' % (self.name, key)
            arr = np.pad(np.asarray(img.convert('RGB')), ((p, p), (p, p), (0, 0)), mode='edge')
            cnv[y:y + h + 2 * p, x:x + w + 2 * p] = arr
            self.cells[key] = dict(rect=(x + p, y + p, w, h), w=wm, h=hm, atlas=self.name)
            x += w + 2 * p
            shelf = max(shelf, h + 2 * p)
        self.used = y + shelf
        self.H = -(-self.used // 16) * 16
        self.img = Image.fromarray(cnv[:self.H])

    def uv(self, key, fu, fv):
        x, y, w, h = self.cells[key]['rect']
        return ((x + fu * w) / self.W, (y + fv * h) / self.H)


FACADE = Atlas('facade', 2048, 2048)     # стекло и алюминий башни (блестящий материал)
MATTE = Atlas('matte', 2048, 2048)       # стадион, западный корпус
CELLS = {}
ATLAS = {'facade': FACADE, 'matte': MATTE}
NV = 4
GKINDS = ['sky', 'sky', 'blind', 'sky', 'dark', 'sky', 'lit', 'sky']


def build_atlases():
    for v in range(len(GKINDS)):
        FACADE.add('g%d' % v, t_glass(100 + v, GKINDS[v]), 1.5, FH)
    for v in range(3):
        FACADE.add('lob%d' % v, t_lobby(200 + v), 1.5, LB)
        FACADE.add('sil%d' % v, t_silver(300 + v), 1.5, FH)
    FACADE.add('door', t_lobby(210, door=True), 1.5, LB)
    FACADE.add('spd', t_spandrel(400), 1.5, FH)
    MATTE.add('pitch', t_pitch(), 105.0, 68.0)
    MATTE.add('roof', t_roof(6.0, 20.0, (226, 228, 228), (196, 200, 204), 41), 6.0, 20.0)
    MATTE.add('roofg', t_roof(6.0, 11.0, (146, 154, 160), (120, 126, 132), 42), 6.0, 11.0)
    MATTE.add('fascia', t_fascia(), 6.0, FASCIA - 0.4)
    MATTE.add('bw0', t_back(False, 51), 6.0, 4.0)
    MATTE.add('bw1', t_back(False, 52), 6.0, 4.0)
    MATTE.add('bws', t_back(True, 53), 6.0, 4.0)
    for v in range(NV):
        MATTE.add('wbw%d' % v, t_wb('win', 600 + v), 3.0, WLV)
    for k in ('ground', 'par', 'plinth', 'blank'):
        MATTE.add('wb_' + k, t_wb(k, 700 + len(k)), 3.0, WLV)
    for v in range(2):
        MATTE.add('wbe%d' % v, t_wb('entr', 710 + v), 3.0, WLV)
    for A in (FACADE, MATTE):
        A.pack()
        CELLS.update(A.cells)


# ============================================================================ геометрия
class Group:
    """Треугольники одного узла glTF по материалам (координаты Z-up)."""

    def __init__(self, name):
        self.name = name
        self.prims = {}

    def tri(self, m, Pt, uv, col, nref=None, seed=0.0):
        Pt = np.asarray(Pt, float)
        n = np.cross(Pt[1] - Pt[0], Pt[2] - Pt[0])
        ln = np.linalg.norm(n)
        if ln < 1e-10:
            return
        if nref is not None and np.dot(n, nref) < 0:
            Pt = Pt[[0, 2, 1]]
            uv = [uv[0], uv[2], uv[1]]
            n = -n
        e = self.prims.setdefault(m, [[], [], [], [], []])
        e[0].append(Pt)
        e[1].append(np.repeat((n / ln)[None], 3, 0))
        e[2].append(np.asarray(uv, float))
        e[3].append(np.repeat(np.asarray(col, float)[None], 3, 0))
        e[4].append([seed] * 3)

    def quad(self, m, Pt, uv, col=(1, 1, 1), nref=None, seed=0.0):
        self.tri(m, [Pt[0], Pt[1], Pt[2]], [uv[0], uv[1], uv[2]], col, nref, seed)
        self.tri(m, [Pt[0], Pt[2], Pt[3]], [uv[0], uv[2], uv[3]], col, nref, seed)

    def ntris(self):
        return sum(len(v[0]) for v in self.prims.values())


NOUV = [(0, 0)] * 4
UP, DOWN = np.array([0, 0, 1.0]), np.array([0, 0, -1.0])


def v3(p2, z):
    return np.array([p2[0], p2[1], z], float)


WIN_SEQ = [0]   # номер стены: вместе с клеткой даёт номер окна (_WINSEED) для ночного режима просмотрщика


def win_seed(i, j):
    """Номер клетки фасада (столбец i, ряд j текущей стены) — целое, точно представимое во float32."""
    return float((WIN_SEQ[0] * 1009 + i * 37 + j * 3) % 999983)


def wall(g, p0, p1, zb, zt, pick, ch, zref, n=None, cw=None):
    """Стена от p0 (слева, если смотреть снаружи) до p1, от zb до zt. Клетки по высоте — ряды ch от zref;
    по длине — n равных или ширины cw (от p0). pick(i, j, full, ncol) — имя клетки; full — ряд целиком ниже
    верха."""
    p0, p1 = np.asarray(p0, float), np.asarray(p1, float)
    Lw = float(np.linalg.norm(p1 - p0))
    if Lw < 0.02 or zt - zb < 0.02:
        return
    u = (p1 - p0) / Lw
    nrm = np.array([u[1], -u[0], 0.0])
    WIN_SEQ[0] += 1
    if n:
        cols = [(Lw * i / n, Lw * (i + 1) / n, Lw * i / n, Lw / n) for i in range(n)]
    else:
        nc = int(math.ceil(Lw / cw - 1e-6))
        cols = [(i * cw, min(Lw, (i + 1) * cw), i * cw, cw) for i in range(nc)]
    j0 = int(math.floor((zb - zref) / ch + 1e-6))
    j1 = int(math.ceil((zt - zref) / ch - 1e-6))
    for i, (sa, sb, so, sw) in enumerate(cols):
        if sb - sa < 1e-4:
            continue
        for j in range(j0, j1):
            za, zz = zref + j * ch, zref + (j + 1) * ch
            lo, hi = max(za, zb), min(zz, zt)
            if hi - lo < 1e-3:
                continue
            name = pick(i, j, zt >= zz - 1e-3, len(cols))
            if name is None:
                continue
            A = ATLAS[CELLS[name]['atlas']]
            fa, fb = (sa - so) / sw, (sb - so) / sw
            va, vb = (zz - lo) / ch, (zz - hi) / ch
            g.quad(A.name, [v3(p0 + u * sa, lo), v3(p0 + u * sb, lo), v3(p0 + u * sb, hi), v3(p0 + u * sa, hi)],
                   [A.uv(name, fa, va), A.uv(name, fb, va), A.uv(name, fb, vb), A.uv(name, fa, vb)], nref=nrm,
                   seed=win_seed(i, j))


def tface(g, col, p0, p1, z0, z1, m='trim', toward=None):
    """Однотонная вертикальная полоса p0-p1: лицом наружу при обходе против часовой или к точке toward."""
    p0, p1 = np.asarray(p0, float), np.asarray(p1, float)
    d = unit(p1 - p0)
    nr = np.array([d[1], -d[0], 0]) if toward is None else np.array([*(np.asarray(toward) - (p0 + p1) / 2), 0])
    g.quad(m, [v3(p0, z0), v3(p1, z0), v3(p1, z1), v3(p0, z1)], NOUV, lin(col), nref=nr)


def flat(g, m, poly, zf, up=True, col=(255, 255, 255)):
    """Плоская грань по многоугольнику shapely (zf — число или функция (x, y))."""
    polys = [poly] if poly.geom_type == 'Polygon' else [q for q in getattr(poly, 'geoms', []) if q.geom_type == 'Polygon']
    for Pp in polys:
        if Pp.area < 1e-3:
            continue
        Pp = orient(Pp, 1.0)
        rings = [np.array(Pp.exterior.coords)[:-1]] + [np.array(r.coords)[:-1] for r in Pp.interiors]
        verts = np.vstack(rings)
        ends = np.cumsum([len(r) for r in rings]).astype(np.uint32)
        idx = np.asarray(earcut.triangulate_float64(verts, ends)).reshape(-1, 3)
        for a, b, c in idx:
            tri = [verts[a], verts[b], verts[c]]
            zz = [zf(*p) if callable(zf) else zf for p in tri]
            g.tri(m, [v3(p, z) for p, z in zip(tri, zz)], [(0, 0)] * 3, lin(col), nref=UP if up else DOWN)


def ring_of(poly):
    return np.array(orient(poly, 1.0).exterior.coords)[:-1]


def prism(g, plan, z0, z1, col, top_=True, m='trim', top_col=None):
    Pp = orient(Polygon(plan), 1.0)
    r = ring_of(Pp)
    for i in range(len(r)):
        tface(g, col, r[i], r[(i + 1) % len(r)], z0, z1, m)
    if top_:
        flat(g, m, Pp, z1, True, top_col or col)


def box_uv(g, u0, u1, v0, v1, z0, z1, col, m='trim', top_=True):
    prism(g, [TP(u0, v0), TP(u1, v0), TP(u1, v1), TP(u0, v1)], z0, z1, col, top_, m)


def tube(g, a, b, w, col, m='trim'):
    """Брус квадратного сечения w между точками a и b (3D), без торцов."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    d = b - a
    if np.linalg.norm(d) < 1e-3:
        return
    d = unit(d)
    ref = np.array([0, 0, 1.0]) if abs(d[2]) < 0.9 else np.array([1.0, 0, 0])
    e1 = unit(np.cross(d, ref)) * w / 2
    e2 = unit(np.cross(e1, d)) * w / 2
    cs = [e1 + e2, -e1 + e2, -e1 - e2, e1 - e2]
    c = lin(col)
    for k in range(4):
        o0, o1 = cs[k], cs[(k + 1) % 4]
        g.quad(m, [a + o0, a + o1, b + o1, b + o0], NOUV, c, nref=o0 + o1)


# ---- цвета однотонных деталей (sRGB)
C_GRANITE = (58, 58, 62)
C_PARIN = (62, 66, 72)
C_DECK = (132, 100, 74)
C_MEMBR = (118, 120, 122)
C_PLANT = (70, 104, 56)
C_UMBR = (236, 232, 222)
C_MACH = (64, 68, 74)
C_FIN = (184, 190, 198)
C_FIN_LED = (226, 236, 242)
C_SIL = (186, 192, 200)
C_SEAT = (30, 72, 168)
C_SEAT2 = (26, 62, 150)
C_SEAT_W = (74, 136, 206)        # светло-синие секторы нижнего яруса западной трибуны (фото изнутри)
C_RISER = (22, 38, 84)
C_AISLE = (168, 172, 178)
C_LETTER = (238, 240, 242)
C_BOX = (44, 52, 64)             # остеклённые ложи западной трибуны
C_BOARD = (222, 226, 230)
C_APRON = (54, 104, 48)
C_TRUSS = (232, 236, 240)
C_ROOF_EDGE = (236, 238, 240)
C_SOFFIT = (172, 176, 180)
C_BACK_IN = (150, 152, 156)
C_CONC = (170, 168, 162)
C_PAVE = (186, 182, 174)
C_WB_ROOF = (150, 150, 148)
C_WB_ROOF3 = (146, 96, 72)
C_GROUND = (128, 126, 122)


# ============================================================================ башня
def face_of(p0, p1):
    d = unit(np.asarray(p1) - np.asarray(p0))
    n = np.array([d[1], -d[0]])
    if np.dot(n, EV) > 0.9:
        return 'NE'
    if np.dot(n, EV) < -0.9:
        return 'SW'
    return 'NW' if np.dot(n, EU) > 0 else 'SE'


def glass_pick(seed):
    def f(i, j, full, nc):
        if not full:
            return 'spd'
        return 'g%d' % int(hash2(seed + i, j, 7) * len(GKINDS))
    return f


def lobby_pick(face):
    def f(i, j, full, nc):
        if face == 'NE' and abs(i - (nc - 1) / 2) < 1.6:
            return 'door'
        return 'lob%d' % ((i * 7 + j) % 3)
    return f


def sil_pick(i, j, full, nc):
    return 'sil%d' % int(hash2(i, j, 11) * 3)


def build_tower(g):
    zb0 = Z_FMIN - 0.4
    # цоколь (гранит) под лобби — виден там, где рельеф ниже пола
    ring = [TP(0, 0), TP(L_T, 0), TP(L_T, D_T), TP(0, D_T)]
    prism(g, ring, zb0, F0, C_GRANITE, top_=False)
    hi = {'back': N_B, 'mid': N_M, 'front': N_F}
    for name, v0, v1, n in LAYERS:
        r = ring_of(Polygon([TP(0, v0), TP(L_T, v0), TP(L_T, v1), TP(0, v1)]))
        zt = top(n)
        for k in range(4):
            p0, p1 = r[k], r[(k + 1) % 4]
            f = face_of(p0, p1)
            if f == 'NE':
                zb = F0 if name == 'front' else deck(hi['front' if name == 'mid' else 'mid'])
            elif f == 'SW':
                if name != 'back':
                    continue
                zb = F0
            else:
                zb = F0
            ncol = max(1, int(round(np.linalg.norm(p1 - p0) / 1.5)))
            if zb < F0 + LB:
                wall(g, p0, p1, zb, F0 + LB, lobby_pick(f), LB, F0, n=ncol)
            wall(g, p0, p1, max(zb, F0 + LB), zt, glass_pick({'back': 11, 'mid': 37, 'front': 71}[name] + k * 13), FH, F0 + LB, n=ncol)
            if f == 'NE':   # световая полоса по верху пластины (вечером голубая, фото 1)
                o = EV * 0.06
                tface(g, C_FIN_LED, p0 + o, p1 + o, zt - 0.5, zt - 0.15, 'led')
        # кровля: стеклянный парапет изнутри, отлив, покрытие
        dz = deck(n)
        vin0 = v0 + (0.3 if name == 'back' else 0.0)
        flat(g, 'trim', Polygon([TP(0.3, vin0), TP(L_T - 0.3, vin0), TP(L_T - 0.3, v1 - 0.3), TP(0.3, v1 - 0.3)]),
             dz, True, C_MEMBR if name == 'back' else C_DECK)
        inner = [TP(0.3, vin0), TP(0.3, v1 - 0.3), TP(L_T - 0.3, v1 - 0.3), TP(L_T - 0.3, vin0)]
        segs = [(inner[0], inner[1]), (inner[1], inner[2]), (inner[2], inner[3])]
        if name == 'back':
            segs.append((inner[3], inner[0]))
        outer = [TP(0, v0), TP(0, v1), TP(L_T, v1), TP(L_T, v0)]
        for (a, b), k in zip(segs, range(4)):
            tface(g, C_PARIN, a, b, dz, zt, toward=TP(L_T / 2, (v0 + v1) / 2))   # лицом к кровле
            oa, ob = outer[k], outer[(k + 1) % 4]
            g.quad('shiny', [v3(oa, zt), v3(ob, zt), v3(b, zt), v3(a, zt)], NOUV, lin(C_SIL), nref=UP)
        # алюминиевые лопатки на торцах пластины
        for u0, u1 in ((-0.45, 0.0), (L_T, L_T + 0.45)):
            br = ring_of(Polygon([TP(u0, v0 + 0.7), TP(u1, v0 + 0.7), TP(u1, v1 - 0.7), TP(u0, v1 - 0.7)]))
            for k in range(4):
                a, b = br[k], br[(k + 1) % 4]
                if np.linalg.norm(b - a) < 0.5:
                    tface(g, C_SIL, a, b, zb0, zt + 0.3, 'shiny')
                else:
                    wall(g, a, b, zb0, zt + 0.3, sil_pick, FH, F0 + LB, cw=1.5)
            flat(g, 'shiny', Polygon(br), zt + 0.3, True, C_SIL)
    build_fins(g)
    build_terraces(g)
    # надстройка и оборудование на задней пластине (фото 1297: тёмный объём у северо-западного торца)
    dz = deck(N_B)
    box_uv(g, L_T - 15.0, L_T - 3.5, 1.0, 5.0, dz, H_OSM, C_MACH)
    for u in (L_T - 13.5, L_T - 9.0, L_T - 5.5):
        box_uv(g, u, u + 2.0, 0.6, 0.9, H_OSM - 2.2, H_OSM - 0.4, (90, 94, 100), top_=False)
    for u0, u1 in ((4.0, 8.5), (10.0, 13.0), (15.0, 17.5)):
        box_uv(g, u0, u1, 1.4, 4.4, dz, dz + 1.6, (150, 152, 156))


def build_fins(g):
    """Рёбра на северо-восточном фасаде передней пластины: профиль в плоскости (w — вынос, z)."""
    zt = F0 + LB + N_FIN_TOP * FH
    zk = F0 + LB + 1.5
    curve = []
    for t in np.linspace(0, 1, 9):
        w = 0.8 + 0.9 * (1 - math.cos(t * math.pi / 2))
        z = F0 + (zk - F0) * (1 - math.sin(t * math.pi / 2))
        curve.append((w, z))
    prof = [(0.0, F0), (curve[-1][0], F0)] + curve[::-1][1:] + [(0.8, zt), (0.0, zt)]
    pr = np.array(prof)
    ends = np.array([len(pr)], np.uint32)
    tri = np.asarray(earcut.triangulate_float64(pr, ends)).reshape(-1, 3)
    outer = [(0.8, zt)] + curve
    ua, ub = FIN_U[0] * L_T, FIN_U[1] * L_T
    for i in range(N_FIN):
        uc = ua + (ub - ua) * i / (N_FIN - 1)
        for side, du in ((-1, -FIN_W), (1, FIN_W)):
            def P3(w, z):
                return v3(TP(uc + du, D_T + w), z)
            for a, b, c in tri:
                g.tri('shiny', [P3(*pr[a]), P3(*pr[b]), P3(*pr[c])], [(0, 0)] * 3, lin(C_FIN),
                      nref=np.array([*(EU * side), 0.0]))
        for (w0, z0), (w1, z1) in zip(outer[:-1], outer[1:]):
            a0, a1 = v3(TP(uc - FIN_W, D_T + w0), z0), v3(TP(uc + FIN_W, D_T + w0), z0)
            b0, b1 = v3(TP(uc - FIN_W, D_T + w1), z1), v3(TP(uc + FIN_W, D_T + w1), z1)
            nz = np.array([*(EV * (z0 - z1)), (w1 - w0)])
            g.quad('led', [a0, a1, b1, b0], NOUV, lin(C_FIN_LED), nref=nz)   # лицевая грань ребра — подсветка
    # общая балка по верху рёбер
    box_uv(g, ua - 0.5, ub + 0.5, D_T, D_T + 0.95, zt - 0.6, zt + 0.35, C_FIN, 'shiny')


def build_terraces(g):
    """Террасы на передней и средней пластинах: зонты, кадки с зеленью вдоль парапета (рендер, фото 1301)."""
    for n, v0, v1 in ((N_F, V_M, D_T), (N_M, V_B, V_M)):
        dz = deck(n)
        vc = (v0 + v1) / 2 - 0.3
        box_uv(g, 0.6, L_T - 0.6, v1 - 1.2, v1 - 0.4, dz, dz + 0.7, C_PLANT)
        for u in np.arange(3.5, L_T - 2.0, 4.6):
            box_uv(g, u - 0.05, u + 0.05, vc - 0.05, vc + 0.05, dz, dz + 2.3, (90, 90, 90), top_=False)
            box_uv(g, u - 0.5, u + 0.5, vc - 0.5, vc + 0.5, dz, dz + 0.75, (96, 70, 50))
            c = v3(TP(u, vc), dz + 2.7)
            rim = [v3(TP(u + 1.4 * math.cos(a), vc + 1.4 * math.sin(a)), dz + 2.2)
                   for a in np.linspace(0, 2 * math.pi, 9)]
            for a, b in zip(rim[:-1], rim[1:]):
                g.tri('trim', [c, a, b], [(0, 0)] * 3, lin(C_UMBR), nref=UP)
                g.tri('trim', [c, a, b], [(0, 0)] * 3, lin((200, 196, 188)), nref=DOWN)


# ============================================================================ стадион
PITCH = orient(Polygon(loc(SITE['pitch'])), 1.0)
R_O = loc(SITE['rings']['roof_outer'])[:-1]
R_I = loc(SITE['rings']['roof_inner'])[:-1]
R_G = loc(SITE['rings']['roof_glass'])[:-1]
if Polygon(R_O).exterior.is_ccw is False:        # обход против часовой, соответствие точек сохраняется
    R_O, R_I, R_G = R_O[::-1], R_I[::-1], R_G[::-1]
assert len(R_O) == len(R_I) == len(R_G)
ROOFP = Polygon(R_O)
FRONT = orient(PITCH.buffer(FRONT_OFF, join_style='mitre').buffer(-9.0, join_style='mitre')
               .buffer(9.0, quad_segs=4), 1.0)
BACK = orient(ROOFP.buffer(-BACK_IN, join_style='mitre'), 1.0)
_pc = np.array(PITCH.exterior.coords)[:-1]
AX_L = unit(_pc[1] - _pc[0]) if np.linalg.norm(_pc[1] - _pc[0]) > np.linalg.norm(_pc[2] - _pc[1]) else unit(_pc[2] - _pc[1])
AX_E = np.array([-AX_L[1], AX_L[0]]) if np.dot([-AX_L[1], AX_L[0]], [1, 0]) > 0 else np.array([AX_L[1], -AX_L[0]])
ZP = gmax(poly_pts(FRONT, 2.0)) + 0.15           # отметка поля: выше рельефа карты во всей чаше
Z_RO, Z_RI, Z_RG = ZP + ROOF_O, ZP + ROOF_I, ZP + ROOF_G
WEST = orient(Polygon(loc(SITE['parts']['west'])), 1.0)
WEST4 = orient(Polygon(loc(SITE['parts']['west_part'])), 1.0)
NORTH = orient(Polygon(loc(SITE['parts']['north'])), 1.0)
Z_WF = ZP                                        # пол западного корпуса — на уровне поля (главная трибуна)
Z_W4, Z_W3 = Z_WF + 4 * WLV, Z_WF + 3 * WLV
Z_NT = ZP                                        # терраса у северной трибуны — на уровне поля


def stations():
    """Точки по линии первого ряда (обход против часовой) с нормалями наружу и длиной дуги."""
    r = ring_of(FRONT)
    n_e = []
    for i in range(len(r)):
        d = unit(r[(i + 1) % len(r)] - r[i])
        n_e.append(np.array([d[1], -d[0]]))
    out = []
    s = 0.0
    for i in range(len(r)):
        a, b = r[i], r[(i + 1) % len(r)]
        Le = float(np.linalg.norm(b - a))
        nv = unit(n_e[i - 1] + n_e[i])
        east = np.dot(n_e[i], AX_E) > 0.95
        m = max(1, int(round(Le / (0.8 if east else 2.0)))) if Le > 4.0 else 1
        for k in range(m):
            t = k / m
            out.append((a + (b - a) * t, nv if k == 0 else n_e[i], s + Le * t))
        s += Le
    return out, s


def build_stands(g):
    st, perim = stations()
    P = np.array([p for p, _, _ in st])
    N = np.array([n for _, n, _ in st])
    S = np.array([s for _, _, s in st])
    bring = BACK.exterior
    dm = []
    for p, n in zip(P, N):
        x = LineString([p, p + n * 90]).intersection(bring)
        pts = [np.array(q.coords[0]) for q in getattr(x, 'geoms', [x])] if not x.is_empty else []
        dm.append(min((np.linalg.norm(q - p) for q in pts), default=0.0))
    dm = np.array(dm)
    ns = len(P)
    K = min(K_MAX, int(math.ceil(dm.max() / STEP_D)))
    # буквы «FC DNIPRO» на восточной трибуне (фото 3): маска текста по (дуга, ступень)
    east = np.array([np.dot(n, AX_E) > 0.95 for n in N])
    se = S[east]
    s_lo, s_hi = se.min(), se.max()
    k_east = int(np.floor(dm[east].min() / STEP_D))
    z_lo, z_hi = 2, k_east - 2
    fnt = None
    for fn in ('arialbd.ttf', 'DejaVuSans-Bold.ttf'):
        try:
            fnt = ImageFont.truetype(fn, 120)
            break
        except OSError:
            pass
    fnt = fnt or ImageFont.load_default(120)
    mask = Image.new('L', (900, 130), 0)
    ImageDraw.Draw(mask).text((450, 65), 'FC DNIPRO', fill=255, font=fnt, anchor='mm')
    bb = mask.getbbox()
    mask = np.asarray(mask.crop(bb), np.float32) / 255.0
    span = (s_hi - s_lo) * 0.84

    def letter(s, k):
        fx = ((s_lo + s_hi) / 2 + span / 2 - s) / span       # зритель с поля смотрит на восток: слева север
        fy = (z_hi + 0.5 - k) / (z_hi - z_lo + 1)
        if not (0 <= fx < 1 and 0 <= fy < 1):
            return False
        return mask[int(fy * mask.shape[0]), int(fx * mask.shape[1])] > 0.45

    def z_of(k):
        return ZP + STAND0 + k * STEP_R

    def Q(j, d, z):
        return v3(P[j] + N[j] * d, z)
    side_w = [np.dot(n, AX_E) < -0.95 for n in N]
    for j in range(ns):
        j1 = (j + 1) % ns
        sc = (S[j] + (S[j1] if j1 else perim)) / 2
        aisle = ((sc + 4.0) % 15.0) < 1.1
        is_e, is_w = east[j] and east[j1], side_w[j] and side_w[j1]
        nmid = unit(N[j] + N[j1])
        for k in range(K):
            d0, d1 = k * STEP_D, (k + 1) * STEP_D
            a0, a1 = min(d0, dm[j]), min(d0, dm[j1])
            b0, b1 = min(d1, dm[j]), min(d1, dm[j1])
            if b0 - a0 < 1e-3 and b1 - a1 < 1e-3:
                continue
            if is_e and z_lo <= k <= z_hi and letter(sc, k):
                ct, cr = C_LETTER, C_LETTER
            elif aisle:
                ct, cr = C_AISLE, C_AISLE
            elif is_w and k in (9, 10):
                ct, cr = C_BOX, C_BOX
            elif is_w and k < 9:
                ct, cr = C_SEAT_W, C_RISER
            else:
                ct, cr = (C_SEAT if k % 2 == 0 else C_SEAT2), C_RISER
            z = z_of(k)
            g.quad('trim', [Q(j, a0, z), Q(j1, a1, z), Q(j1, b1, z), Q(j, b0, z)], NOUV, lin(ct), nref=UP)
            if a0 < dm[j] - 1e-3 or a1 < dm[j1] - 1e-3:
                zl = ZP if k == 0 else z_of(k - 1)
                g.quad('trim', [Q(j, a0, zl), Q(j1, a1, zl), Q(j1, a1, z), Q(j, a0, z)], NOUV,
                       lin(C_BOARD if k == 0 else cr), nref=np.array([*(-nmid), 0.0]))
        if dm[j] > K * STEP_D + 1e-3 and dm[j1] > K * STEP_D + 1e-3:     # верхняя галерея
            d0, zc = K * STEP_D, z_of(K - 1) + 1.0
            g.quad('trim', [Q(j, d0, z_of(K - 1)), Q(j1, d0, z_of(K - 1)), Q(j1, d0, zc), Q(j, d0, zc)], NOUV,
                   lin(C_BACK_IN), nref=np.array([*(-nmid), 0.0]))
            g.quad('trim', [Q(j, d0, zc), Q(j1, d0, zc), Q(j1, dm[j1], zc), Q(j, dm[j], zc)], NOUV,
                   lin((128, 130, 134)), nref=UP)
    # контроль: трибуны выше рельефа карты (иначе земля карты проступит сквозь ряды)
    worst = -1e9
    for j in range(0, ns, 2):
        for k in range(K):
            d = min(k * STEP_D + 0.8, dm[j])
            q = P[j] + N[j] * d
            worst = max(worst, float(ground(q[0], q[1])) - z_of(k))
    return K, dm, worst


def build_stadium(g):
    # поле и бровка
    flat(g, 'trim', FRONT.difference(PITCH), ZP, True, C_APRON)
    pc = np.array(PITCH.exterior.coords)[:-1]
    i0 = 0 if np.linalg.norm(pc[1] - pc[0]) > np.linalg.norm(pc[2] - pc[1]) else 1
    q = [pc[(i0 + k) % 4] for k in range(4)]
    A = MATTE
    g.quad('matte', [v3(q[0], ZP + 0.03), v3(q[1], ZP + 0.03), v3(q[2], ZP + 0.03), v3(q[3], ZP + 0.03)],
           [A.uv('pitch', 0, 0), A.uv('pitch', 1, 0), A.uv('pitch', 1, 1), A.uv('pitch', 0, 1)], nref=UP)
    K, dm, worst = build_stands(g)
    # кровля-кольцо: четырёхугольники между соответствующими точками колец OSM — профлист (relation/18271473,
    # от внешнего края до way/1332594889) и стеклянная полоса у проёма (relation/18271474, до way/1332572868)
    nR = len(R_O)
    cin = np.array(PITCH.centroid.coords[0])
    for i in range(nR):
        k1 = (i + 1) % nR
        m = max(1, int(round(np.linalg.norm(R_O[k1] - R_O[i]) / 6.0)))
        for ra, rb, za, zb, cell in ((R_O, R_I, Z_RO, Z_RI, 'roof'), (R_I, R_G, Z_RI, Z_RG, 'roofg')):
            for k in range(m):
                ta, tb_ = k / m, (k + 1) / m
                pa0, pb0 = ra[i] + (ra[k1] - ra[i]) * ta, ra[i] + (ra[k1] - ra[i]) * tb_
                pa1, pb1 = rb[i] + (rb[k1] - rb[i]) * ta, rb[i] + (rb[k1] - rb[i]) * tb_
                pts = [v3(pa0, za), v3(pb0, za), v3(pb1, zb), v3(pa1, zb)]
                g.quad('matte', pts, [A.uv(cell, 0, 0), A.uv(cell, 1, 0), A.uv(cell, 1, 1), A.uv(cell, 0, 1)],
                       nref=UP)
                g.quad('trim', [p - np.array([0, 0, 0.35]) for p in pts], NOUV,
                       lin(C_SOFFIT if cell == 'roof' else (150, 158, 164)), nref=DOWN)
        # кромка проёма и внешняя кромка
        g0, g1 = R_G[i], R_G[k1]
        nin = unit(cin - (g0 + g1) / 2)
        for sgn in (1, -1):
            g.quad('trim', [v3(g0, Z_RG - 1.3), v3(g1, Z_RG - 1.3), v3(g1, Z_RG), v3(g0, Z_RG)], NOUV,
                   lin(C_ROOF_EDGE), nref=np.array([*(nin * sgn), 0]))
        o0, o1 = R_O[i], R_O[k1]
        tface(g, C_ROOF_EDGE, o0, o1, Z_RO - 0.4, Z_RO)
        wall(g, o0, o1, Z_RO - FASCIA, Z_RO - 0.4, lambda *_: 'fascia', FASCIA - 0.4, Z_RO - FASCIA, cw=6.0)
    # потолок под фризом и задняя стена трибун
    flat(g, 'trim', ROOFP.difference(BACK), Z_RO - FASCIA, False, C_SOFFIT)
    br = ring_of(BACK)
    z_bt = Z_RO - FASCIA
    for i in range(len(br)):
        a, b = br[i], br[(i + 1) % len(br)]
        mid = (a + b) / 2
        zb = min(gmin([a, b, mid]), ZP) - 0.5

        def pick(i_, j_, full, nc, _a=a):
            if j_ == -1:
                return 'bws'
            return 'bw%d' % int(hash2(int(_a[0] * 10) + i_, j_, 3) * 2)
        wall(g, a, b, zb, z_bt, pick, 4.0, z_bt, cw=6.0)
        tface(g, C_BACK_IN, b, a, ZP, z_bt)
    build_truss(g)
    return K, dm, worst


def roof_of_parts(x, y):
    """Отметка опоры фермы: земля или кровля корпуса, на котором стоит опора."""
    p = Point(x, y)
    if WEST4.contains(p):
        return Z_W4
    if WEST.contains(p):
        return Z_W3
    if NORTH.contains(p):
        return Z_NT
    return float(ground(x, y))


def build_truss(g):
    """Белая решётчатая ферма снаружи кромки кровли: верхний и нижний пояса, раскосы зигзагом,
    V-образные опоры до земли (фото 3, «вход»)."""
    ring = LineString(list(R_O) + [R_O[0]])
    Lr = ring.length
    nst = int(round(Lr / 7.5))
    step = Lr / nst

    def at(s):
        s %= Lr
        p = np.array(ring.interpolate(s).coords[0])
        t = unit(np.array(ring.interpolate((s + 0.6) % Lr).coords[0]) - np.array(ring.interpolate((s - 0.6) % Lr).coords[0]))
        return p, np.array([t[1], -t[0]])
    zT, zM = Z_RO - 0.25, Z_RO - 6.5
    Tp, Mp, Fp = [], [], []
    for i in range(nst):
        p, n = at(i * step)
        Tp.append(v3(p + n * 0.6, zT))
        p, n = at((i + 0.5) * step)
        Mp.append(v3(p + n * 3.0, zM))
        f = p + n * 3.6
        Fp.append(v3(f, roof_of_parts(*f)))
    for i in range(nst):
        i1 = (i + 1) % nst
        tube(g, Tp[i], Tp[i1], 0.55, C_TRUSS)
        tube(g, Mp[i], Mp[i1], 0.5, C_TRUSS)
        tube(g, Tp[i], Mp[i], 0.38, C_TRUSS)
        tube(g, Mp[i], Tp[i1], 0.38, C_TRUSS)
        if i % 2 == 0:
            tube(g, Fp[i], Mp[i], 0.6, C_TRUSS)
            tube(g, Fp[i], Mp[(i - 1) % nst], 0.42, C_TRUSS)
            tube(g, Fp[i], Mp[i1], 0.42, C_TRUSS)
    return nst


# ============================================================================ западный корпус и терраса
def wb_pick(nc, entrance, nlev):
    def f(i, j, full, ncol):
        if j < 0:
            return 'wb_plinth'
        if not full or j >= nlev:
            return 'wb_par'
        if entrance and abs(i - (ncol - 1) / 2) < 1.1:
            return 'wbe%d' % (j % 2)
        if j == 0:
            return 'wb_ground'
        return 'wbw%d' % int(hash2(i, j, 21) * NV)
    return f


def build_west(g):
    p3 = WEST.difference(WEST4)
    p3 = [q for q in getattr(p3, 'geoms', [p3]) if q.area > 5.0]
    zb = gmin(poly_pts(WEST, 3.0)) - 0.5
    entr = None
    for poly, nlev, ztop, rc in [(WEST4, 4, Z_W4, C_WB_ROOF)] + [(q, 3, Z_W3, C_WB_ROOF3) for q in p3]:
        r = ring_of(poly)
        n = len(r)
        lens = [float(np.linalg.norm(r[(i + 1) % n] - r[i])) for i in range(n)]
        outs = [np.array([unit(r[(i + 1) % n] - r[i])[1], -unit(r[(i + 1) % n] - r[i])[0]]) for i in range(n)]
        # вход — посередине длинного наружного (западного) фасада трёхэтажной части (фото 3)
        ent = -1
        if nlev == 3:
            cand = [i for i in range(n) if np.dot(outs[i], AX_E) < -0.5]
            ent = max(cand, key=lambda i: lens[i]) if cand else -1
            if ent >= 0 and entr is None:
                entr = (r[ent], r[(ent + 1) % n])
        for i in range(n):
            a, b = r[i], r[(i + 1) % n]
            if nlev == 3 and np.dot(outs[i], AX_E) > 0.5:
                continue                              # сторона к четырёхэтажной части — внутри
            ncol = max(1, int(round(lens[i] / 3.0)))
            wall(g, a, b, zb, ztop + 0.9, wb_pick(ncol, i == ent, nlev), WLV, Z_WF, n=ncol)
            tface(g, (214, 214, 210), b, a, ztop, ztop + 0.9)      # парапет изнутри
        flat(g, 'trim', poly, ztop, True, rc)
    if entr:                                          # синий козырёк над входом
        a, b = entr
        d = unit(b - a)
        nout = np.array([d[1], -d[0]])
        c = (a + b) / 2
        prism(g, [c - d * 4, c + d * 4, c + d * 4 + nout * 2.2, c - d * 4 + nout * 2.2], Z_WF + 3.3, Z_WF + 3.6,
              WB_BLUE)


def build_north(g):
    """Низкий корпус-терраса у северной трибуны и широкая лестница «Північний вхід» (фото «arena entance»)."""
    zb = gmin(poly_pts(NORTH, 3.0)) - 0.5
    prism(g, ring_of(NORTH), zb, Z_NT, C_CONC, top_col=C_PAVE)
    # лестница — на северной стороне, на оси между павильонами входа (x ~730 м карты)
    x_c = 731.0 - OX
    r = ring_of(NORTH)
    best = None
    for i in range(len(r)):
        a, b = r[i], r[(i + 1) % len(r)]
        d = unit(b - a)
        nout = np.array([d[1], -d[0]])
        if nout[1] < 0.8 or not (min(a[0], b[0]) <= x_c <= max(a[0], b[0])):
            continue
        t = (x_c - a[0]) / (b[0] - a[0])
        p = a + (b - a) * t
        if best is None or p[1] > best[0][1]:
            best = (p, d, nout)
    if best is None:
        return 0
    p, d, nout = best
    zg = float(ground(*(p + nout * 10)))
    rise = Z_NT - zg
    ns = max(1, int(math.ceil(rise / 0.16)))
    hr, run = rise / ns, 0.34
    for k in range(ns):
        z1 = Z_NT - k * hr
        w0, w1 = k * run, (k + 1) * run
        plan = [p - d * 9 + nout * w0, p + d * 9 + nout * w0, p + d * 9 + nout * w1, p - d * 9 + nout * w1]
        prism(g, plan, zb, z1, (176, 174, 168), top_col=(196, 192, 184))
    return ns


def build_ground(g):
    """Рельеф вокруг (для отдельного просмотра; на карте узел Ground скрывается)."""
    st = 2
    xs = _T['x0'] + np.arange(0, _TH.shape[1], st) * _T['step'] - OX
    ys = _T['y0'] + np.arange(0, _TH.shape[0], st) * _T['step'] - OY
    Z = _TH[::st, ::st] - OZ - 0.03
    col = lin(C_GROUND)
    for j in range(len(ys) - 1):
        for i in range(len(xs) - 1):
            Pq = [(xs[i], ys[j], Z[j, i]), (xs[i + 1], ys[j], Z[j, i + 1]), (xs[i + 1], ys[j + 1], Z[j + 1, i + 1]),
                  (xs[i], ys[j + 1], Z[j + 1, i])]
            g.quad('trim', Pq, NOUV, col, nref=UP)


# ============================================================================ экспорт glTF
MATS = {
    'facade': dict(atlas=FACADE, rough=0.3, metal=0.45),
    'matte': dict(atlas=MATTE, rough=0.86, metal=0.0),
    'trim': dict(color=(255, 255, 255), rough=0.72, metal=0.0, vcol=True),
    'shiny': dict(color=(255, 255, 255), rough=0.34, metal=0.6, vcol=True),
    # подсветка рёбер и полос по верху пластин: днём серебристый металл, ночью просмотрщик зажигает её голубым
    'led': dict(color=(255, 255, 255), rough=0.34, metal=0.6, vcol=True),
}


def to_yup(a):
    a = np.asarray(a, np.float32)
    return np.stack([a[:, 0], a[:, 2], -a[:, 1]], axis=1)


def write_glb(groups, path, extras):
    bin_data = bytearray()
    views, accessors, meshes, nodes, images, textures, gl_mats = [], [], [], [], [], [], []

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

    used = [m for m in MATS if any(m in g.prims for g in groups)]
    for m in used:
        d = MATS[m]
        pbr = {"metallicFactor": d['metal'], "roughnessFactor": d['rough']}
        if 'atlas' in d:
            buf = io.BytesIO()
            d['atlas'].img.save(buf, 'JPEG', quality=90, optimize=True)
            images.append({"bufferView": push(buf.getvalue()), "mimeType": "image/jpeg", "name": m})
            textures.append({"sampler": 0, "source": len(images) - 1})
            pbr["baseColorTexture"] = {"index": len(textures) - 1}
        else:
            pbr["baseColorFactor"] = [*lin(d['color']).tolist(), 1.0]
        gl_mats.append({"name": m, "pbrMetallicRoughness": pbr})

    children = []
    for g in groups:
        prims = []
        for m in used:
            if m not in g.prims:
                continue
            pl, nl, ul, cl, sl = g.prims[m]
            pos = to_yup(np.concatenate(pl).reshape(-1, 3))
            nrm = to_yup(np.concatenate(nl).reshape(-1, 3))
            uv = np.concatenate(ul).reshape(-1, 2).astype(np.float32)
            attrs = [("POSITION", pos, "VEC3"), ("NORMAL", nrm, "VEC3"), ("TEXCOORD_0", uv, "VEC2")]
            if MATS[m].get('vcol'):
                attrs.append(("COLOR_0", np.concatenate(cl).reshape(-1, 3).astype(np.float32), "VEC3"))
            if 'atlas' in MATS[m]:   # номер клетки фасада: ночью окно горит целиком (viewer/night.js)
                attrs.append(("_WINSEED", np.asarray(sl, np.float32).reshape(-1), "SCALAR"))
            acc = {}
            for key, arr, typ in attrs:
                a = {"bufferView": push(arr.astype(np.float32).tobytes(), 34962), "componentType": 5126,
                     "count": len(arr), "type": typ}
                if key == "POSITION":
                    a["min"], a["max"] = arr.min(0).tolist(), arr.max(0).tolist()
                accessors.append(a)
                acc[key] = len(accessors) - 1
            prims.append({"attributes": acc, "material": used.index(m)})
        if not prims:
            continue
        meshes.append({"name": g.name, "primitives": prims})
        nodes.append({"name": g.name, "mesh": len(meshes) - 1})
        children.append(len(nodes) - 1)
    nodes.append({"name": ROOT, "children": children, "extras": extras})
    gltf = {"asset": {"version": "2.0", "generator": "build_arena.py"},
            "scene": 0, "scenes": [{"nodes": [len(nodes) - 1]}], "nodes": nodes, "meshes": meshes,
            "materials": gl_mats, "textures": textures, "images": images,
            "samplers": [{"magFilter": 9729, "minFilter": 9987, "wrapS": 33071, "wrapT": 33071}],
            "accessors": accessors, "bufferViews": views, "buffers": [{"byteLength": len(bin_data)}]}
    js = json.dumps(gltf, separators=(",", ":"), ensure_ascii=False).encode()
    js += b" " * (-len(js) % 4)
    while len(bin_data) % 4:
        bin_data.append(0)
    total = 12 + 8 + len(js) + 8 + len(bin_data)
    with open(path, "wb") as f:
        f.write(struct.pack("<III", 0x46546C67, 2, total))
        f.write(struct.pack("<II", len(js), 0x4E4F534A) + js)
        f.write(struct.pack("<II", len(bin_data), 0x004E4942) + bytes(bin_data))
    return total


# ============================================================================ main
def main():
    build_atlases()
    order = ['AT_Tower', 'Arena_Stadium', 'Arena_West', 'Arena_North', 'Ground']
    groups = {k: Group(k) for k in order}
    build_tower(groups['AT_Tower'])
    K, dm, worst = build_stadium(groups['Arena_Stadium'])
    build_west(groups['Arena_West'])
    nsteps = build_north(groups['Arena_North'])
    build_ground(groups['Ground'])
    size = write_glb([groups[k] for k in order], OUT, {
        "units": "m", "up": "Y", "north": "-Z",
        "origin": "центр контура OSM way/90224171 (Арена-Тауер) и минимальная отметка рельефа под ним (см. site.json)",
        "site_origin_scene_m": SITE['origin'],
        "parts": {"Arena_Stadium": "relation/9080596 + relation/18271473 + relation/18271474", "Arena_West": "way/1332602769",
                  "Arena_North": "way/1332628949"},
        "optional": "Ground — рельеф участка из site.json, для отдельного просмотра; на карте скрыт",
        # ночной режим просмотрщика: стеклянные ячейки атласа facade (окна) и цвет подсветки материала led (фото 1)
        "night": {"window_uv": {"facade": [[round(FACADE.uv(k, 0, 0)[0], 5), round(FACADE.uv(k, 0, 0)[1], 5),
                                 round(FACADE.uv(k, 1, 1)[0], 5), round(FACADE.uv(k, 1, 1)[1], 5), 0]
                                for k in ('g%d' % v for v in range(len(GKINDS)))]},
                  "window_kind": "office", "window_attr": True, "led": [0.05, 0.55, 1.0]},
    })
    tris = {k: groups[k].ntris() for k in order}
    print('%s: %.0f KB; треугольников: %s (без Ground %d); атласы: facade %dx%d, matte %dx%d' % (
        OUT.name, size / 1024, tris, sum(v for k, v in tris.items() if k != 'Ground'),
        FACADE.W, FACADE.H, MATTE.W, MATTE.H))
    print('башня L=%.2f D=%.2f, пол лобби %.2f (рельеф %.2f..%.2f); кровли: передняя %.1f, средняя %.1f, '
          'задняя %.1f, надстройка %.1f м над z0' % (L_T, D_T, F0, Z_FMIN, F0, top(N_F), top(N_M), top(N_B), H_OSM))
    print('стадион: поле %.2f м (%.2f над e0 карты), кровля %.2f..%.2f..%.2f; ступеней %d (рядов %d), глубина трибун '
          '%.1f..%.1f м; рельеф над рядами не более %.2f м%s' % (
              ZP, ZP + OZ, Z_RO, Z_RI, Z_RG, K, 2 * K, dm.min(), dm.max(), worst,
              ' — ВНИМАНИЕ: земля карты проступит' if worst > 0 else ''))
    print('западный корпус: пол %.2f, рельеф %.2f..%.2f; терраса: верх %.2f, рельеф %.2f..%.2f, ступеней %d' % (
        Z_WF, gmin(poly_pts(WEST)), gmax(poly_pts(WEST)), Z_NT, gmin(poly_pts(NORTH)), gmax(poly_pts(NORTH)),
        nsteps))
    if '--textures' in sys.argv:
        (HERE / 'preview').mkdir(exist_ok=True)
        FACADE.img.save(HERE / 'preview' / 'atlas_facade.jpg', quality=90)
        MATTE.img.save(HERE / 'preview' / 'atlas_matte.jpg', quality=90)


if __name__ == '__main__':
    main()
