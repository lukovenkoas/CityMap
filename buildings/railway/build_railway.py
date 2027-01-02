"""
Генератор 3D-модели вокзала Дніпро-Головний (OSM way/32202196) и его окрестностей: платформы с навесами
и пешеходный мост над путями.

Запуск:  python build_railway.py   ->  railway.glb (glTF 2.0, метры, Y вверх, текстуры внутри)
         --textures  дополнительно сохраняет атласы и тайл в preview/
Нужны: numpy, pillow, shapely, mapbox_earcut. Данные карты — только site.json (см. extract_site.py).

Координаты при построении — оси здания: u вдоль главного фасада на восток-северо-восток (азимут 75.8°),
v — от привокзальной площади к путям (азимут 345.8°), z вверх; начало — центр контура OSM way/32202196,
z = 0 — минимальная отметка рельефа под его вершинами (перед главным фасадом). При экспорте (u, v) поворачиваются
в оси карты (x восток, y север), затем (x, y, z) -> (x, z, -y): на карте модель ставится без поворота.

Объёмы и высоты — из 80 building:part OSM (site.json 'parts'): башни 26 м, центральный зал 20 м и аттик 22 м,
колоннады на стилобате 1.5 м (колонны 1.5–10 м, антаблемент 10–12 м), крылья 15 м, переходы 12 м (+2 м кровля),
торцевые павильоны 13 м, центральная и восточная лестницы. Колонны стоят по точкам OSM.

Что по фото (buildings/railway/):
  * 0.jpg — главный фасад с площади (с юга-юго-востока): две башни с поясом-карнизом и верхним ярусом с угловыми
    пилястрами и вертикальными рёбрами; между ними — огромная арка с рустованным архивольтом (клинчатые камни),
    уступом и полукруглым витражом с часами-«розой ветров»; под витражом портик из 6 столбов и двери, перед ним
    широкая лестница; над аркой — золотой тризуб, повышенный аттик с пологим фронтоном и флагом. По сторонам —
    колоннады с коринфскими капителями, за колоннами стена с арочными окнами внизу и прямоугольными вверху;
    над антаблементом — аттик с двумя полукруглыми окнами и буквами «ВОКЗАЛ»;
  * 1.jpg — колоннада вблизи: капители, стена за колоннами;
  * 2.jpg — с высоты с юго-запада: за аттиками крыльев — тёмные вальмовые кровли; дальше — двухэтажные
    переходы и торцевые павильоны с большим арочным окном, угловыми выступами и вальмовой кровлей, к
    восточному — лестница; за вокзалом — платформы с навесами и синий ферменный пешеходный мост над путями;
    на тыльной стороне — буквы «ДНІПРО»;
  * dnipro-holovnyi.webp — со стороны путей (с севера): тыльная арка с витражом и аттиком с тризубом, крыло
    с высокими окнами внизу и двумя полукруглыми окнами в аттике, переход с тёмной кровлей, навесы над
    платформами — сводчатые, на одном ряду колонн.
Всё, чего нет в OSM, — оценка по фото (см. README).
"""
import io
import json
import math
import struct
import sys
from pathlib import Path

import mapbox_earcut as earcut
import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont
from shapely.geometry import LineString, Point, Polygon, box as sbox
from shapely.geometry.polygon import orient
from shapely.ops import unary_union

HERE = Path(__file__).parent
OUT = HERE / 'railway.glb'
SITE = json.loads((HERE / 'site.json').read_text(encoding='utf-8'))

ROOT = 'Railway_Station'
NODE = 'Station'
NODE_PL = 'Platforms'
NODE_BR = 'Footbridge'
OX, OY, OZ = SITE['origin']['x'], SITE['origin']['y'], SITE['origin']['z']

# оси здания: рёбра контура OSM идут по азимутам 75.4–76.1° и 345.3–346.3° (см. extract_site.py)
TH = math.radians(14.2)
CT, ST = math.cos(TH), math.sin(TH)


def uv2xy(u, v):
    return u * CT - v * ST, u * ST + v * CT


def xy2uv(x, y):
    return x * CT + y * ST, -x * ST + y * CT


def loc_uv(pts):
    """Точки сцены (x, y) -> оси здания (u, v) от центра контура."""
    p = np.asarray(pts, float) - [OX, OY]
    return np.column_stack(xy2uv(p[:, 0], p[:, 1]))


# ---- размеры и отметки (OSM building:part; что не из OSM — оценка по фото 0.jpg, масштаб по колоннам)
FL = 1.5                 # пол вокзала = верх стилобата и площадки перед входом (OSM, высота частей 1.5)
Z_COL = 10.0             # верх колонн = низ антаблемента (OSM min_height 10)
Z_ENT = 12.0             # верх антаблемента колоннад (OSM height 12)
Z_WING = 15.0            # аттик крыльев (OSM 15)
Z_HALL = 20.0            # зал (OSM 20)
Z_ATT = 21.3             # повышенный аттик над аркой (фото: карниз на 1.3 м выше боковых)
Z_PED = 22.0             # конёк фронтона (OSM 22)
Z_TWR = 26.0             # башни (OSM 26)
Z_TWC = 20.7             # пояс-карниз башен (фото)
Z_CONN = 12.0            # переходы (OSM 12, кровля +2)
Z_PAV = 13.0             # торцевые павильоны (OSM 13)
Z_PAVG = 14.5            # аттик над арочным окном павильона (OSM 14.5)
UA = -0.45               # ось симметрии: середина между внутренними гранями башен (OSM)
ZC = 8.3                 # центр арки (пята витража, фото)
R_OUT, R1, R2 = 9.6, 7.8, 6.7   # радиусы: архивольт снаружи, клинчатые камни изнутри, проём (фото)
ND = 1.6                 # глубина ниши арки до плоскости витража и дверей
Z_TR = 7.0               # низ перемычки портика (фото)
WING_ROOF = 3.6          # подъём вальмовых кровель крыльев над аттиком (фото 2, оценка)
PAV_ROOF = 3.4           # подъём вальмовых кровель павильонов (OSM roof:height 2, по фото 2 выше)
HALL_ROOF = 1.6          # подъём кровли зала (за фронтоном её не видно — фото 0)
PL_H = 0.30              # высота платформ над рельефом (низкие платформы, оценка)
CAN_H = 4.3              # низ навеса над платформой у края (оценка по фото со стороны путей)
DECK = 7.5               # пол моста над наивысшей отметкой рельефа по его оси (габарит контактной сети)
PPM = 64                 # пикселей на метр в атласе фасадов
TS = 4.8                 # тайл каменной облицовки, м (8 рядов по 0.6 м)

# стороны (по OSM-частям): крылья, переходы, павильоны
W_WING = dict(u0=-50.0, u1=-22.4, vf=-11.3, vr=15.3, col0=-50.0, col1=-22.6, vcf=-15.8)
E_WING = dict(u0=21.6, u1=47.9, vf=-10.7, vr=15.9, col0=21.6, col1=47.9, vcf=-15.7)
W_CONN = (-67.9, -49.9, -5.6, 10.6)
E_CONN = (47.8, 65.2, -6.0, 10.9)
W_PAV = dict(u0=-85.3, u1=-67.8, v0=-15.3, v1=15.5, ris=[(-85.2, -82.0, -16.6, -15.3), (-71.0, -67.8, -16.6, -15.3),
                                                          (-85.3, -82.4, 15.5, 16.7), (-71.0, -67.9, 15.5, 16.7)],
             gab=(-80.6, -72.2), door=False)
E_PAV = dict(u0=65.1, u1=83.0, v0=-15.4, v1=15.7, ris=[(65.2, 69.5, -16.8, -15.4), (79.0, 83.0, -16.8, -15.4),
                                                        (65.1, 68.6, 15.7, 16.9), (79.5, 82.9, 15.7, 17.0)],
             gab=(70.6, 78.0), door=True)
W_TWR = (-22.6, -15.5, -15.8, -0.7)
E_TWR = (14.6, 21.6, -15.7, -0.7)
HALL = (-22.4, 21.6, -8.5, 13.3)
PYL = [(-22.4, -15.6, 13.3, 17.1), (13.9, 21.6, 13.3, 17.4)]   # пилоны по сторонам тыльной арки
PORCH = [(-15.5, -11.3), (10.2, 14.6)]                          # портики между башнями и аркой (колонны 2 × 3)


def unit(v):
    v = np.asarray(v, float)
    return v / max(np.linalg.norm(v), 1e-12)


def lin(c):
    """sRGB 0..255 -> линейный 0..1."""
    c = np.asarray(c, float) / 255.0
    return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)


# ============================================================================ рельеф
_T = SITE['terrain']
_TH = np.array(_T['h'])


def ground(u, v):
    """Рельеф карты в точке (u, v) оси здания, м от z0 модели (билинейно по сетке site.json)."""
    u, v = np.asarray(u, float), np.asarray(v, float)
    x, y = uv2xy(u, v)
    fx = (x + OX - _T['x0']) / _T['step']
    fy = (y + OY - _T['y0']) / _T['step']
    i = np.clip(np.floor(fx).astype(int), 0, _TH.shape[1] - 2)
    j = np.clip(np.floor(fy).astype(int), 0, _TH.shape[0] - 2)
    tx, ty = np.clip(fx - i, 0, 1), np.clip(fy - j, 0, 1)
    h = (_TH[j, i] * (1 - tx) * (1 - ty) + _TH[j, i + 1] * tx * (1 - ty) + _TH[j + 1, i] * (1 - tx) * ty
         + _TH[j + 1, i + 1] * tx * ty)
    return h - OZ


def gmin(pts):
    p = np.asarray(pts, float)
    if len(p) == 2 and p.ndim == 2:
        p = np.array([p[0] + (p[1] - p[0]) * t for t in np.linspace(0, 1, 12)])
    return float(ground(p[:, 0], p[:, 1]).min())


def rect_pts(u0, u1, v0, v1):
    return np.array([[u0, v0], [u1, v0], [u1, v1], [u0, v1]], float)


def gmin_rect(u0, u1, v0, v1):
    us, vs = np.meshgrid(np.linspace(u0, u1, 8), np.linspace(v0, v1, 8))
    return float(ground(us, vs).min())


# ============================================================================ текстуры
C_STONE = (200, 194, 182)     # светлая облицовка известняком (фото 0, с поправкой на солнце)
C_JOINT = (181, 175, 163)
C_LIGHT = (214, 209, 198)     # колонны, карнизы
C_PLINTH = (170, 165, 155)    # стилобат, ступени
C_FRAME = (150, 152, 150)     # рамы витражей и окон (светло-серые)
C_DFRAME = (70, 72, 74)       # тёмные рамы дверей
C_ROOF = (74, 76, 80)         # тёмные вальмовые кровли (фото 2)
C_LEDGE = (150, 148, 142)     # плоские кровли карнизов и антаблементов
C_GOLD = (212, 166, 62)
C_LETTER = (206, 209, 214)    # буквы «ВОКЗАЛ» (светлый металл)
C_BLUE = (46, 92, 160)        # ферма моста (фото 2)
C_CAN = (128, 132, 136)       # навесы платформ
C_CANU = (168, 170, 170)      # подшивка навесов
C_POST = (86, 90, 96)         # колонны навесов
C_PLAT = (148, 146, 138)      # покрытие платформ
C_EDGE = (178, 174, 164)      # край платформы


def canvas(wm, hm, col, ppm=PPM):
    W_, H_ = int(round(wm * ppm)), int(round(hm * ppm))
    return np.ones((H_, W_, 3), np.float32) * np.array(col, np.float32)


def rect(a, x0, y0, x1, y1, col, alpha=1.0, ppm=PPM):
    """Прямоугольник в метрах (y — от верха клетки вниз)."""
    X0, Y0 = int(round(x0 * ppm)), int(round(y0 * ppm))
    X1, Y1 = max(X0 + 1, int(round(x1 * ppm))), max(Y0 + 1, int(round(y1 * ppm)))
    X0, Y0 = max(0, X0), max(0, Y0)
    a[Y0:Y1, X0:X1] = a[Y0:Y1, X0:X1] * (1 - alpha) + np.array(col, np.float32) * alpha


def to_img(a):
    return Image.fromarray(np.clip(a, 0, 255).astype(np.uint8))


def ashlar(wm, hm, seed, ppm=PPM, periodic=False, base=C_STONE, course=0.6):
    """Облицовка камнем: ряды по 0.6 м (от низа клетки), блоки 0.9–1.8 м, тонкие швы, оттенок на блок."""
    rng = np.random.default_rng(seed)
    H_, W_ = int(round(hm * ppm)), int(round(wm * ppm))
    yy = (H_ - 0.5 - np.arange(H_)) / ppm
    xx = (np.arange(W_) + 0.5) / ppm
    a = np.ones((H_, W_, 3), np.float32) * np.array(base, np.float32)
    row = np.floor(yy / course).astype(int)
    jw = 1.3 / ppm if ppm < 100 else 1.6 / ppm
    for r in np.unique(row):
        m = row == r
        n = int(2 * wm / 0.9) + 3
        L = rng.uniform(0.9, 1.8, n)
        if periodic:
            k = max(1, int(round(wm / 1.3)))
            L = rng.uniform(0.9, 1.8, k)
            L *= wm / L.sum()
        b = np.cumsum(L)
        off = rng.uniform(0, wm)
        xs = (xx + off) % (wm if periodic else 1e9)
        bid = np.searchsorted(b, xs)
        tint = rng.uniform(0.975, 1.025, len(b) + 1)
        lo = np.concatenate([[0], b])[np.clip(bid, 0, len(b))]
        joint = (np.abs(xs - lo) < jw) | (np.abs(xs - b[np.clip(bid, 0, len(b) - 1)]) < jw)
        sub = a[m] * tint[np.clip(bid, 0, len(b))][None, :, None]
        sub[:, joint] = np.array(C_JOINT, np.float32)
        a[m] = sub
    hj = (yy % course) < jw
    a[hj] = np.array(C_JOINT, np.float32)
    a *= rng.normal(1.0, 0.012, (H_, W_, 1)).astype(np.float32)
    return a


def glass(a, x0, y0, x1, y1, rng, kind=None, ppm=PPM):
    """Стекло: отражение неба сверху вниз или тёмный зал."""
    X0, Y0, X1, Y1 = [int(round(t * ppm)) for t in (x0, y0, x1, y1)]
    X0, Y0 = max(0, X0), max(0, Y0)
    h, w = Y1 - Y0, X1 - X0
    if h <= 0 or w <= 0:
        return
    kind = kind or rng.choice(['sky', 'sky', 'dark', 'sky', 'dark', 'warm'])
    top, bot = {'sky': ((150, 170, 190), (82, 98, 118)), 'dark': ((96, 106, 118), (48, 54, 64)),
                'warm': ((122, 118, 110), (66, 62, 58))}[kind]
    t = np.linspace(0, 1, h)[:, None, None]
    g = np.array(top, np.float32) * (1 - t) + np.array(bot, np.float32) * t
    a[Y0:Y1, X0:X1] = np.broadcast_to(g, (h, w, 3)) * rng.uniform(0.9, 1.08)


# стёкла клеток для ночного режима: имя клетки -> [(x0, y0, x1, y1) м внутри клетки]
GLASS = {}


def window(a, x0, y0, x1, y1, rng, key, nx=2, ny=2, frame=C_FRAME, fw=0.08, sill=True, kind=None, ppm=PPM):
    """Окно: тень откоса, рама, стекло, переплёт nx × ny, отлив."""
    rect(a, x0 - 0.08, y0 - 0.08, x1 + 0.08, y1 + 0.03, (120, 116, 108), 0.5, ppm)
    rect(a, x0, y0, x1, y1, frame, 1.0, ppm)
    glass(a, x0 + fw, y0 + fw, x1 - fw, y1 - fw, rng, kind, ppm)
    for i in range(1, nx):
        x = x0 + (x1 - x0) * i / nx
        rect(a, x - 0.03, y0, x + 0.03, y1, frame, 1.0, ppm)
    for j in range(1, ny):
        y = y0 + (y1 - y0) * (0.3 if ny == 2 else j / ny)
        rect(a, x0, y - 0.03, x1, y + 0.03, frame, 1.0, ppm)
    if sill:
        rect(a, x0 - 0.1, y1, x1 + 0.1, y1 + 0.08, C_LIGHT, 1.0, ppm)
    GLASS.setdefault(key, []).append((x0 + fw, y0 + fw, x1 - fw, y1 - fw))


def arch_window(a, cx, ys, r, yb, rng, key, fan=7, rows=2, frame=C_FRAME, band=0.0, ppm=PPM, kind=None):
    """Арочное окно: полукруг радиуса r с пятой на ys (от верха клетки), прямая часть до yb (если yb > ys);
    веерный переплёт в полукруге, band — обрамление из светлого камня вокруг арки."""
    H_, W_ = a.shape[:2]
    yy = (np.arange(H_)[:, None] + 0.5) / ppm
    xx = (np.arange(W_)[None, :] + 0.5) / ppm
    d = np.hypot(xx - cx, yy - ys)

    def inside(rr):
        m = (d <= rr) & (yy <= ys)
        if yb > ys:
            m |= (np.abs(xx - cx) <= rr) & (yy > ys) & (yy <= yb)
        return m
    if band > 0:
        a[inside(r + band)] = np.array(C_LIGHT, np.float32)
    a[inside(r + 0.06)] = a[inside(r + 0.06)] * 0.55 + np.array((110, 106, 98), np.float32) * 0.45
    a[inside(r)] = np.array(frame, np.float32)
    g = np.zeros_like(a)
    glass(g, 0, 0, W_ / ppm, H_ / ppm, rng, kind, ppm)
    gi = inside(r - 0.08)
    a[gi] = g[gi]
    # переплёт: лучи веера в полукруге, горизонталь по пяте и в прямой части
    ang = np.arctan2(ys - yy, xx - cx)
    for k in range(1, fan):
        t = math.pi * k / fan
        m = gi & (yy <= ys) & (np.abs(ang - t) * d < 0.03) & (d > 0.35 * r)
        a[m] = np.array(frame, np.float32)
    a[gi & (np.abs(d - 0.35 * r) < 0.03) & (yy <= ys)] = np.array(frame, np.float32)
    a[gi & (np.abs(yy - ys) < 0.035)] = np.array(frame, np.float32)
    if yb > ys:
        for k in range(1, rows):
            y = ys + (yb - ys) * k / rows
            a[gi & (np.abs(yy - y) < 0.03)] = np.array(frame, np.float32)
        a[gi & (np.abs(xx - cx) < 0.03) & (yy > ys)] = np.array(frame, np.float32)
    GLASS.setdefault(key, []).append((cx - r * 0.8, ys - r * 0.55, cx + r * 0.8, max(ys, yb) - 0.05))


def t_bay(key, seed):
    """Стена за колоннадой (3.5 × 8.5 м, z 1.5–10): внизу арочное окно-дверь с веером, вверху прямоугольное
    окно с переплётом (фото 0, 1)."""
    rng = np.random.default_rng(seed)
    W_, H_ = 3.5, Z_COL - FL
    a = ashlar(W_, H_, seed)
    rect(a, 0, 0, 0.5, H_, C_LIGHT, 0.35)                 # пилястры за колоннами (светлее)
    rect(a, W_ - 0.5, 0, W_, H_, C_LIGHT, 0.35)
    arch_window(a, W_ / 2, H_ - 4.4, 0.95, H_ - 0.05, rng, key, fan=9, rows=3, band=0.16)
    window(a, W_ / 2 - 0.8, H_ - 8.0, W_ / 2 + 0.8, H_ - 5.3, rng, key, nx=2, ny=3)
    return to_img(a)


def t_alun(key, seed):
    """Полукруглое окно аттика крыла (4.2 × 3.0 м, z 12–15): окно-люнет с веером и каменным обрамлением."""
    rng = np.random.default_rng(seed)
    a = ashlar(4.2, 3.0, seed)
    arch_window(a, 2.1, 2.55, 1.55, 2.55, rng, key, fan=6, band=0.22)
    rect(a, 0.3, 2.55, 3.9, 2.7, C_LIGHT)
    return to_img(a)


def t_sq(key, seed, w=1.0, h=1.0):
    """Небольшое окно (клетка w × h м)."""
    rng = np.random.default_rng(seed)
    a = ashlar(w, h, seed)
    window(a, 0.15, 0.15, w - 0.15, h - 0.25, rng, key, nx=2, ny=1 if h < 1.5 else 2)
    return to_img(a)


def t_rbay(key, seed):
    """Тыльная стена крыла (4.6 × 10.5 м, z 1.5–12): высокое окно зала (фото со стороны путей)."""
    rng = np.random.default_rng(seed)
    W_, H_ = 4.6, 10.5
    a = ashlar(W_, H_, seed)
    window(a, W_ / 2 - 1.0, H_ - 5.9, W_ / 2 + 1.0, H_ - 1.1, rng, key, nx=3, ny=4)
    return to_img(a)


def t_gbay(key, seed, h=3.8):
    """Окно переходов и павильонов (2.8 × h м)."""
    rng = np.random.default_rng(seed)
    a = ashlar(2.8, h, seed)
    window(a, 0.7, h - 3.0, 2.1, h - 0.9, rng, key, nx=2, ny=2)
    rect(a, 0.62, h - 3.15, 2.18, h - 3.0, C_LIGHT)          # сандрик
    return to_img(a)


def t_twup(key, seed, wm):
    """Верхний ярус башни (wm × 4.0 м): угловые пилястры, между ними утопленные панели с вертикальными рёбрами
    (фото 0)."""
    rng = np.random.default_rng(seed)
    H_ = 4.0
    a = ashlar(wm, H_, seed)
    npan = 1 if wm < 10 else 2
    pil = 0.95
    rect(a, 0, 0, pil, H_, C_LIGHT, 0.5)
    rect(a, wm - pil, 0, wm, H_, C_LIGHT, 0.5)
    x0 = pil + 0.35
    span = (wm - 2 * x0 - (npan - 1) * (pil + 0.7)) / npan
    for k in range(npan):
        px = x0 + k * (span + pil + 0.7)
        if k:
            rect(a, px - pil - 0.35, 0, px - 0.35, H_, C_LIGHT, 0.5)
        rect(a, px, 0.35, px + span, H_ - 0.2, (132, 128, 120))
        nr = int(span / 0.32)
        for i in range(nr):
            x = px + (i + 0.5) * span / nr
            rect(a, x - 0.08, 0.35, x + 0.08, H_ - 0.2, (190, 184, 172))
            rect(a, x + 0.08, 0.35, x + 0.12, H_ - 0.2, (104, 100, 94))
        rect(a, px - 0.06, 0.3, px + span + 0.06, 0.4, C_LIGHT)
    _ = rng
    return to_img(a)


def t_portal(key, seed, rear=False):
    """Плоскость дверей под витражом арки (2·R2 × (Z_TR − FL)): 5 проёмов между столбами — стеклянные двери
    с фрамугами (фото 0); с тыла — остеклено выше."""
    rng = np.random.default_rng(seed)
    W_, H_ = 2 * R2, Z_TR - FL
    a = ashlar(W_, H_, seed, base=(186, 180, 168))
    pitch = W_ / 5
    for k in range(5):
        cx = pitch * (k + 0.5)
        x0, x1 = cx - pitch / 2 + 0.55, cx + pitch / 2 - 0.55
        rect(a, x0 - 0.06, H_ - 5.2, x1 + 0.06, H_, (88, 90, 92))
        glass(a, x0, H_ - 5.1, x1, H_ - 2.75, rng, 'dark')
        window(a, x0, H_ - 2.7, x1, H_, rng, key, nx=2, ny=1, frame=C_DFRAME, fw=0.07, sill=False, kind='dark')
        GLASS[key].append((x0, H_ - 5.1, x1, H_ - 2.75))
        rect(a, (x0 + x1) / 2 - 0.02, H_ - 2.7, (x0 + x1) / 2 + 0.02, H_, (150, 150, 146))
        if rear:
            window(a, x0, 0.25, x1, H_ - 5.4, rng, key, nx=2, ny=2, frame=C_DFRAME, sill=False, kind='warm')
        else:
            rect(a, x0, H_ - 5.6, x1, H_ - 5.25, (40, 70, 140))    # указатели над дверями
            rect(a, x0 + 0.1, H_ - 5.52, x1 - 0.1, H_ - 5.33, (210, 214, 220), 0.6)
    return to_img(a)


def t_tryzub(key, seed):
    """Золотой тризуб над аркой (1.8 × 2.4 м) — по фото 0, рисунок упрощённый."""
    W_, H_ = 1.8, 2.4
    a = ashlar(W_, H_, seed)
    S = 8
    im = Image.new('L', (int(W_ * PPM * S), int(H_ * PPM * S)), 0)
    dr = ImageDraw.Draw(im)
    sx, sy = W_ * PPM * S, H_ * PPM * S

    def P(x, y):           # x 0..1 по ширине знака, y 0..1.4 снизу вверх; знак 1.4 × 2.0 м по центру клетки
        return ((0.2 / W_ + x * 1.4 / W_) * sx, (1 - (0.2 + y * 1.43) / H_) * sy)
    w = int(0.075 * 1.4 / W_ * sx)
    dr.polygon([P(0.44, 0.12), P(0.56, 0.12), P(0.56, 1.12), P(0.5, 1.38), P(0.44, 1.12)], fill=255)   # средний зубец
    for s in (0, 1):
        xo = (lambda x: x) if s == 0 else (lambda x: 1 - x)
        dr.polygon([P(xo(0.0), 0.4), P(xo(0.11), 0.4), P(xo(0.11), 1.08), P(xo(0.03), 1.3), P(xo(0.0), 1.1)], fill=255)
        dr.line([P(xo(0.05), 0.42), P(xo(0.5), 0.02)], fill=255, width=w)
        dr.line([P(xo(0.2), 0.42), P(xo(0.44), 0.88)], fill=255, width=w)
        dr.line([P(xo(0.0), 0.42), P(xo(0.44), 0.42)], fill=255, width=w)
    dr.ellipse([P(0.44, 0.08)[0], P(0.44, 0.08)[1] - w, P(0.56, 0.08)[0], P(0.56, 0.08)[1] + w], fill=255)
    m = np.asarray(im.resize((a.shape[1], a.shape[0]), Image.LANCZOS), np.float32)[..., None] / 255.0
    edge = np.asarray(im.filter(ImageFilter.MaxFilter(2 * S + 1))
                      .resize((a.shape[1], a.shape[0]), Image.LANCZOS), np.float32)[..., None] / 255.0
    a = a * (1 - edge * 0.5) + np.array((96, 72, 30), np.float32) * edge * 0.5
    a = a * (1 - m) + np.array(C_GOLD, np.float32) * m
    return to_img(a)


def t_pv_arch(key, seed):
    """Большое арочное окно торцевого павильона (6.2 × 8.0 м, z 5.0–13.0): веерный переплёт (фото 2)."""
    rng = np.random.default_rng(seed)
    a = ashlar(6.2, 8.0, seed)
    arch_window(a, 3.1, 3.2, 2.7, 7.6, rng, key, fan=9, rows=3, band=0.3)
    return to_img(a)


def t_pv_door(key, seed):
    """Вход в восточный павильон (3.2 × 4.6 м): двустворчатые стеклянные двери и фрамуга."""
    rng = np.random.default_rng(seed)
    a = ashlar(3.2, 4.6, seed)
    rect(a, 0.35, 0.5, 2.85, 4.6, C_LIGHT, 0.7)
    window(a, 0.55, 0.7, 2.65, 1.9, rng, key, nx=3, ny=1, frame=C_DFRAME, sill=False)
    window(a, 0.55, 2.0, 2.65, 4.6, rng, key, nx=2, ny=1, frame=C_DFRAME, sill=False, kind='dark')
    return to_img(a)


def t_lunette(key, seed, clock):
    """Витраж арки (2·R2 × R2): квадратная сетка переплёта, в центре — круглые часы-«роза ветров» (фото 0)."""
    rng = np.random.default_rng(seed)
    ppm = 48
    W_, H_ = 2 * R2, R2
    a = canvas(W_, H_, C_FRAME, ppm)
    g = np.zeros_like(a)
    glass(g, 0, 0, W_, H_, rng, 'sky', ppm)
    yy = (np.arange(a.shape[0])[:, None] + 0.5) / ppm
    xx = (np.arange(a.shape[1])[None, :] + 0.5) / ppm
    d = np.hypot(xx - W_ / 2, yy - H_)
    inside = d < R2 - 0.18
    sub = g * (1 - 0.12 * (xx / W_))[..., None]
    a[inside] = sub[inside]
    cw = W_ / 16
    grid = ((xx % cw) < 0.07) | (((H_ - yy) % cw) < 0.07)
    a[inside & grid] = np.array(C_FRAME, np.float32)
    a[inside & (np.abs(xx - W_ / 2) < 0.06)] = np.array(C_FRAME, np.float32)
    if clock:
        cy = H_ - R2 * 0.52
        dc = np.hypot(xx - W_ / 2, yy - cy)
        a[dc < 1.25] = np.array((222, 224, 226), np.float32)
        a[(dc < 1.25) & (dc > 1.1)] = np.array((110, 112, 116), np.float32)
        ang = np.arctan2(yy - cy, xx - W_ / 2)
        for k in range(12):
            t = k * math.pi / 6
            m = (dc > 0.85) & (dc < 1.08) & (np.abs(np.sin(ang - t)) * dc < 0.05) & (np.cos(ang - t) > 0)
            a[m] = np.array((60, 62, 66), np.float32)
        for t, L in ((-math.pi / 2 + 0.3, 0.95), (math.pi * 0.2, 0.7)):
            m = (dc < L) & (np.abs(np.sin(ang - t)) * dc < 0.05) & (np.cos(ang - t) > 0)
            a[m] = np.array((40, 42, 46), np.float32)
        for t in (0.0, math.pi / 2, math.pi, -math.pi / 2):    # «роза ветров» — лучи за кругом
            m = (dc > 1.25) & (dc < 1.9) & (np.abs(np.sin(ang - t)) * dc < 0.07 * (1.9 - dc) / 0.65) & (np.cos(ang - t) > 0)
            a[m] = np.array((214, 216, 218), np.float32)
    GLASS.setdefault(key, []).append((W_ / 2 - R2 * 0.75, H_ - R2 * 0.6, W_ / 2 + R2 * 0.75, H_ - 0.2))
    GLASS[key].append((W_ / 2 - R2 * 0.42, 0.9, W_ / 2 + R2 * 0.42, H_ - R2 * 0.6))
    return to_img(a)


class Atlas:
    def __init__(self, name, W_, H_, pad=6):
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


FACADE = Atlas('facade', 4096, 4096)
GLASSY = Atlas('glassy', 1024, 1024)
CELLS = {}
ATLAS = {'facade': FACADE, 'glassy': GLASSY}
TILES = {}


def build_atlases():
    for v in range(2):
        FACADE.add('bay%d' % v, t_bay('bay%d' % v, 100 + v), 3.5, Z_COL - FL)
        FACADE.add('rbay%d' % v, t_rbay('rbay%d' % v, 110 + v), 4.6, 10.5)
        FACADE.add('gbay%d' % v, t_gbay('gbay%d' % v, 120 + v), 2.8, 3.8)
    FACADE.add('alun', t_alun('alun', 130), 4.2, 3.0)
    FACADE.add('sq', t_sq('sq', 140), 1.0, 1.0)
    FACADE.add('twin', t_sq('twin', 141, 1.1, 1.7), 1.1, 1.7)
    FACADE.add('twf', t_twup('twf', 150, 7.0), 7.0, 4.0)
    FACADE.add('tws', t_twup('tws', 151, 15.0), 15.0, 4.0)
    FACADE.add('portal', t_portal('portal', 160), 2 * R2, Z_TR - FL)
    FACADE.add('portal_r', t_portal('portal_r', 161, rear=True), 2 * R2, Z_TR - FL)
    FACADE.add('tryzub', t_tryzub('tryzub', 170), 1.8, 2.4)
    FACADE.add('pv_arch', t_pv_arch('pv_arch', 180), 6.2, 8.0)
    FACADE.add('pv_door', t_pv_door('pv_door', 181), 3.2, 4.6)
    GLASSY.add('lun_f', t_lunette('lun_f', 300, True), 2 * R2, R2)
    GLASSY.add('lun_r', t_lunette('lun_r', 301, False), 2 * R2, R2)
    for A in (FACADE, GLASSY):
        A.pack()
        CELLS.update(A.cells)
    TILES['stone'] = to_img(ashlar(TS, TS, 7, ppm=512 / TS, periodic=True))


# ============================================================================ геометрия
class Group:
    """Треугольники одного узла glTF по материалам (оси здания u, v, z); seed — номер окна (_WINSEED)."""

    def __init__(self, name):
        self.name = name
        self.prims = {}

    def tri(self, m, Pt, uv, col, seed=0.0, nref=None):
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

    def quad(self, m, Pt, uv, col=(1, 1, 1), seed=0.0, nref=None):
        self.tri(m, [Pt[0], Pt[1], Pt[2]], [uv[0], uv[1], uv[2]], col, seed, nref)
        self.tri(m, [Pt[0], Pt[2], Pt[3]], [uv[0], uv[2], uv[3]], col, seed, nref)

    def ntris(self):
        return sum(len(v[0]) for v in self.prims.values())


NOUV = [(0, 0)] * 4
UP, DOWN = np.array([0, 0, 1.0]), np.array([0, 0, -1.0])
WHITE = (1.0, 1.0, 1.0)
WIN_SEQ = [0]


def v3(p2, z):
    return np.array([p2[0], p2[1], z], float)


def n3(n):
    return np.array([n[0], n[1], 0.0])


def lr(a, b, n):
    """(левая, правая) точки стены с наружной нормалью n — как их видит смотрящий снаружи."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    r = np.array([-n[1], n[0]])
    return (a, b) if np.dot(b - a, r) >= 0 else (b, a)


def stone_quad(g, a, b, n, z0, z1, s0=0.0):
    """Облицованная стена a-b (слева направо снаружи) от z0 до z1; s0 — смещение раскладки по длине."""
    if z1 - z0 < 1e-3:
        return
    L = float(np.linalg.norm(np.asarray(b) - np.asarray(a)))
    g.quad('stone', [v3(a, z0), v3(b, z0), v3(b, z1), v3(a, z1)],
           [(s0 / TS, -z0 / TS), ((s0 + L) / TS, -z0 / TS), ((s0 + L) / TS, -z1 / TS), (s0 / TS, -z1 / TS)], WHITE,
           nref=n3(n))


def cell_quad(g, name, pa, pb, n, z0, z1, seed, off=0.0, fu=(0.0, 1.0), fv=(0.0, 1.0)):
    """Клетка атласа на стене pa-pb (слева направо снаружи) от z0 до z1; fu, fv — доля клетки (fv от низа)."""
    A = ATLAS[CELLS[name]['atlas']]
    o = np.asarray(n, float) * off
    pa, pb = np.asarray(pa) + o, np.asarray(pb) + o
    g.quad(A.name, [v3(pa, z0), v3(pb, z0), v3(pb, z1), v3(pa, z1)],
           [A.uv(name, fu[0], 1 - fv[0]), A.uv(name, fu[1], 1 - fv[0]), A.uv(name, fu[1], 1 - fv[1]),
            A.uv(name, fu[0], 1 - fv[1])], seed=seed, nref=n3(n))


def wall(g, A, B, n, z0, z1, items=()):
    """Стена A-B с наружной нормалью n от z0 до z1. items — клетки атласа [(s0, s1, zz0, zz1, имя)], s — от A
    вдоль стены; остальное — каменная облицовка. Сетка по границам клеток, без наложений."""
    A, B = np.asarray(A, float), np.asarray(B, float)
    L = float(np.linalg.norm(B - A))
    if L < 1e-3 or z1 - z0 < 1e-3:
        return
    a, b = lr(A, B, n)
    flip = not np.allclose(a, A)
    it = []
    for s0, s1, zz0, zz1, name in items:
        if flip:
            s0, s1 = L - s1, L - s0
        c0, c1, y0, y1 = max(0.0, s0), min(L, s1), max(z0, zz0), min(z1, zz1)
        if c1 - c0 > 1e-3 and y1 - y0 > 1e-3:
            it.append((c0, c1, y0, y1, name, s0, s1, zz0, zz1))
    d = (b - a) / L
    ss = sorted({0.0, L} | {t for i in it for t in i[:2]})
    zs = sorted({z0, z1} | {t for i in it for t in i[2:4]})
    WIN_SEQ[0] += 1
    seeds = {}
    for j in range(len(zs) - 1):
        run = None
        for i in range(len(ss) - 1):
            sc, zc = (ss[i] + ss[i + 1]) / 2, (zs[j] + zs[j + 1]) / 2
            hit = next((k for k, t in enumerate(it) if t[0] <= sc <= t[1] and t[2] <= zc <= t[3]), None)
            if hit is None:
                run = ss[i] if run is None else run
                if i == len(ss) - 2 or next((k for k, t in enumerate(it)
                                             if t[0] <= (ss[i + 1] + ss[i + 2]) / 2 <= t[1] and t[2] <= zc <= t[3]),
                                            None) is not None:
                    stone_quad(g, a + d * run, a + d * ss[i + 1], n, zs[j], zs[j + 1], s0=run)
                    run = None
                continue
            name, s0, s1, zz0, zz1 = it[hit][4:]
            sd = seeds.setdefault(hit, float((WIN_SEQ[0] * 1009 + hit * 37) % 999983))
            cell_quad(g, name, a + d * ss[i], a + d * ss[i + 1], n, zs[j], zs[j + 1], sd,
                      fu=((ss[i] - s0) / (s1 - s0), (ss[i + 1] - s0) / (s1 - s0)),
                      fv=((zs[j] - zz0) / (zz1 - zz0), (zs[j + 1] - zz0) / (zz1 - zz0)))


def decal(g, name, c, n, w, z0, z1, off=0.04):
    """Клетка атласа поверх стены (тризуб): центр c (u, v) на стене, нормаль n."""
    n = np.asarray(n, float)
    r = np.array([-n[1], n[0]])
    c = np.asarray(c, float)
    WIN_SEQ[0] += 1
    cell_quad(g, name, c - r * w / 2, c + r * w / 2, n, z0, z1, float(WIN_SEQ[0] * 1009 % 999983), off=off)


def row_items(s0, s1, k, cw, z0, z1, name, skip=()):
    """k клеток шириной cw равномерно на отрезке [s0, s1] стены."""
    out = []
    step = (s1 - s0) / k
    for i in range(k):
        if i in skip:
            continue
        c = s0 + step * (i + 0.5)
        out.append((c - cw / 2, c + cw / 2, z0, z1, name if isinstance(name, str) else name[i % len(name)]))
    return out


def flat(g, m, poly, zf_, up=True, col=(255, 255, 255)):
    """Плоская грань по многоугольнику shapely (в осях u, v)."""
    polys = [poly] if poly.geom_type == 'Polygon' else [p for p in getattr(poly, 'geoms', []) if p.geom_type == 'Polygon']
    for Pp in polys:
        if Pp.area < 1e-3:
            continue
        Pp = orient(Pp, 1.0)
        rings = [np.array(Pp.exterior.coords)[:-1]] + [np.array(r.coords)[:-1] for r in Pp.interiors]
        verts = np.vstack(rings)
        ends = np.cumsum([len(r) for r in rings]).astype(np.uint32)
        idx = np.asarray(earcut.triangulate_float64(verts, ends)).reshape(-1, 3)
        for a, b, c in idx:
            g.tri(m, [v3(verts[a], zf_), v3(verts[b], zf_), v3(verts[c], zf_)], [(0, 0)] * 3, lin(col),
                  nref=UP if up else DOWN)


def slab(g, poly, z0, z1, col, top_col=None, bot_col=None, m='trim', stone=False):
    """Плита или объём по многоугольнику: бока (камень при stone=True), верх и низ."""
    polys = [poly] if poly.geom_type == 'Polygon' else list(poly.geoms)
    for Pp in polys:
        if Pp.area < 1e-3:
            continue
        Pp = orient(Pp, 1.0)
        for ring in [Pp.exterior] + list(Pp.interiors):
            r = np.array(ring.coords)[:-1]
            s = 0.0
            for i in range(len(r)):
                p0, p1 = r[i], r[(i + 1) % len(r)]
                d = unit(p1 - p0)
                nn = np.array([d[1], -d[0]])
                if stone:
                    stone_quad(g, p0, p1, nn, z0, z1, s)
                else:
                    g.quad(m, [v3(p0, z0), v3(p1, z0), v3(p1, z1), v3(p0, z1)], NOUV, lin(col), nref=n3(nn))
                s += float(np.linalg.norm(p1 - p0))
        flat(g, m if m != 'stone' else 'trim', Pp, z1, True, top_col or col)
        if bot_col is not False:
            flat(g, m if m != 'stone' else 'trim', Pp, z0, False, bot_col or col)


def rbox(g, u0, u1, v0, v1, z0, z1, col, top_col=None, bot=False, stone=False):
    slab(g, sbox(u0, v0, u1, v1), z0, z1, col, top_col, None if bot else False, stone=stone)


def tube(g, a, b, w, col, m='trim', h=None):
    """Брус прямоугольного сечения w × h между точками a и b (3D), без торцов."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    d = b - a
    if np.linalg.norm(d) < 1e-3:
        return
    d = unit(d)
    ref = np.array([0, 0, 1.0]) if abs(d[2]) < 0.9 else np.array([1.0, 0, 0])
    e1 = unit(np.cross(d, ref)) * w / 2
    e2 = unit(np.cross(e1, d)) * (h if h else w) / 2
    cs = [e1 + e2, -e1 + e2, -e1 - e2, e1 - e2]
    c = lin(col)
    for k in range(4):
        o0, o1 = cs[k], cs[(k + 1) % 4]
        g.quad(m, [a + o0, a + o1, b + o1, b + o0], NOUV, c, nref=o0 + o1)


def cyl(g, c, z0, z1, r0, r1, col, n=16, m='trim'):
    """Усечённый конус (ствол колонны) без торцов."""
    c = np.asarray(c, float)
    cl = lin(col)
    for k in range(n):
        a0, a1 = 2 * math.pi * k / n, 2 * math.pi * (k + 1) / n
        e0, e1 = np.array([math.cos(a0), math.sin(a0)]), np.array([math.cos(a1), math.sin(a1)])
        em = unit(e0 + e1)
        g.quad(m, [v3(c + e0 * r0, z0), v3(c + e1 * r0, z0), v3(c + e1 * r1, z1), v3(c + e0 * r1, z1)], NOUV, cl,
               nref=n3(em))


def railing(g, pts, z, h=1.1, col=C_BLUE):
    """Ограждение по ломаной (3D точки или 2D + z): сетка (материал rail) и поручень."""
    P = [np.asarray(p, float) if len(p) == 3 else v3(p, z) for p in pts]
    for i in range(len(P) - 1):
        a, b = P[i], P[i + 1]
        g.quad('rail', [a, b, b + [0, 0, h], a + [0, 0, h]], NOUV, lin((60, 66, 74)))
        tube(g, a + [0, 0, h], b + [0, 0, h], 0.06, col, m='steel')


def hip_roof(g, u0, u1, v0, v1, z, rise, col=C_ROOF):
    """Вальмовая кровля над прямоугольником (скаты одного уклона), подшивка снизу."""
    W_, D_ = u1 - u0, v1 - v0
    c = lin(col)
    zt = z + rise
    if W_ >= D_:
        h = D_ / 2
        vm = (v0 + v1) / 2
        r0, r1 = np.array([u0 + h, vm]), np.array([u1 - h, vm])
        C = [np.array(p) for p in ((u0, v0), (u1, v0), (u1, v1), (u0, v1))]
        faces = [(C[0], C[1], r1, r0), (C[2], C[3], r0, r1), (C[1], C[2], r1), (C[3], C[0], r0)]
    else:
        h = W_ / 2
        um = (u0 + u1) / 2
        r0, r1 = np.array([um, v0 + h]), np.array([um, v1 - h])
        C = [np.array(p) for p in ((u0, v0), (u1, v0), (u1, v1), (u0, v1))]
        faces = [(C[1], C[2], r1, r0), (C[3], C[0], r0, r1), (C[0], C[1], r0), (C[2], C[3], r1)]
    for f in faces:
        P = [v3(p, z if i < 2 else zt) for i, p in enumerate(f)]
        if len(P) == 4:
            g.quad('trim', P, NOUV, c, nref=UP)
        else:
            g.tri('trim', P, [(0, 0)] * 3, c, nref=UP)
    flat(g, 'trim', sbox(u0, v0, u1, v1), z, False, (120, 118, 112))


def gable_roof_u(g, u0, u1, v0, v1, z, rise, col=C_ROOF, ov=0.35):
    """Двускатная кровля с коньком вдоль u, фронтоны — камень."""
    vm = (v0 + v1) / 2
    c = lin(col)
    for va, vb in ((v0 - ov, vm), (v1 + ov, vm)):
        za = z - ov * rise / ((v1 - v0) / 2)
        g.quad('trim', [v3((u0, va), za), v3((u1, va), za), v3((u1, vb), z + rise), v3((u0, vb), z + rise)], NOUV, c,
               nref=UP)
    flat(g, 'trim', sbox(u0, v0 - ov, u1, v1 + ov), z - ov * rise / ((v1 - v0) / 2) - 0.02, False, (120, 118, 112))
    for uu, nn in ((u0, (-1, 0)), (u1, (1, 0))):
        g.tri('stone', [v3((uu, v0), z), v3((uu, v1), z), v3((uu, vm), z + rise)],
              [(v0 / TS, -z / TS), (v1 / TS, -z / TS), (vm / TS, -(z + rise) / TS)], WHITE, nref=n3(nn))


def cornice(g, u0, u1, v0, v1, z0, z1, out=0.4, sides='SNWE', col=C_LIGHT):
    """Карниз: брус над прямоугольником, вынесенный на out по указанным сторонам."""
    rbox(g, u0 - (out if 'W' in sides else 0), u1 + (out if 'E' in sides else 0),
         v0 - (out if 'S' in sides else 0), v1 + (out if 'N' in sides else 0), z0, z1, col, C_LEDGE, bot=True)


# ============================================================================ буквы
FONT = None


def font(px):
    for fn in ('arialbd.ttf', 'C:/Windows/Fonts/arialbd.ttf', 'DejaVuSans-Bold.ttf',
               '/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf'):
        try:
            return ImageFont.truetype(fn, px)
        except OSError:
            continue
    raise SystemExit('нет жирного шрифта с кириллицей (arialbd.ttf / DejaVuSans-Bold.ttf)')


def letters(g, text, cu, vpl, facing, z0, hgt, pitch, depth=0.2, col=C_LETTER):
    """Объёмные буквы на крыше: каждая растрируется (40 px на высоту) и собирается из брусков по строкам
    растра (одинаковые соседние строки сливаются). facing = -1 — читаются спереди (с юга), +1 — с тыла."""
    px = 48
    fnt = font(px * 4 // 3)
    n = len(text)
    c = lin(col)
    for k, ch in enumerate(text):
        bb = fnt.getbbox(ch)
        im = Image.new('L', (bb[2] - bb[0] + 4, bb[3] - bb[1] + 4), 0)
        ImageDraw.Draw(im).text((2 - bb[0], 2 - bb[1]), ch, font=fnt, fill=255)
        m = np.asarray(im) > 110
        ys = np.where(m.any(1))[0]
        m = m[ys[0]:ys[-1] + 1]
        xs = np.where(m.any(0))[0]
        m = m[:, xs[0]:xs[-1] + 1]
        sc = hgt / m.shape[0]
        wch = m.shape[1] * sc
        off = (k - (n - 1) / 2) * pitch            # центр буквы вдоль фасада (слева направо для смотрящего)
        runs = {}
        for r in range(m.shape[0]):
            row = m[r]
            dif = np.diff(np.concatenate([[0], row.astype(int), [0]]))
            st, en = np.where(dif == 1)[0], np.where(dif == -1)[0]
            for a0, a1 in zip(st, en):
                runs.setdefault((a0, a1), []).append(r)
        for (a0, a1), rs in runs.items():
            rs = sorted(rs)
            blocks, s = [], rs[0]
            for i in range(1, len(rs) + 1):
                if i == len(rs) or rs[i] != rs[i - 1] + 1:
                    blocks.append((s, rs[i - 1]))
                    if i < len(rs):
                        s = rs[i]
            for r0, r1 in blocks:
                x0 = off - wch / 2 + a0 * sc
                x1 = off - wch / 2 + a1 * sc
                za, zb = z0 + (m.shape[0] - 1 - r1) * sc, z0 + (m.shape[0] - r0) * sc
                ua, ub = (cu + x0, cu + x1) if facing < 0 else (cu - x1, cu - x0)
                slab(g, sbox(ua, vpl - depth / 2, ub, vpl + depth / 2), za, zb, col, col, False)
        # ножки-кронштейны
        for t in (-0.3, 0.3):
            uu = cu + (off + t * wch) * (1 if facing < 0 else -1)
            tube(g, v3((uu, vpl), z0 - 0.15), v3((uu, vpl), z0 + 0.2), 0.06, (90, 92, 96), m='steel')
    _ = c


# ============================================================================ вокзал
COLUMNS = []


def read_columns():
    """Колонны — точки OSM (building:part min_height 1.5, height 10, площадь ~1 м²)."""
    for k, p in SITE['parts'].items():
        t = p['tags']
        if t.get('min_height') == '1.5' and t.get('height') == '10':
            q = Polygon(loc_uv(p['pts']))
            if q.area < 3:
                COLUMNS.append((q.centroid.x, q.centroid.y, math.sqrt(q.area / math.pi)))
    COLUMNS.sort()


def column(g, u, v, r):
    """Коринфская колонна (фото 0, 1): плинт, база, ствол с утонением, колокол капители, абака."""
    c = np.array([u, v])
    rbox(g, u - r * 1.3, u + r * 1.3, v - r * 1.3, v + r * 1.3, FL - 0.02, FL + 0.22, C_LIGHT)
    cyl(g, c, FL + 0.22, FL + 0.42, r * 1.16, r * 1.08, C_LIGHT)
    flat(g, 'trim', Point(u, v).buffer(r * 1.08, 8), FL + 0.42, True, C_LIGHT)
    cyl(g, c, FL + 0.42, Z_COL - 0.95, r, r * 0.86, C_LIGHT)
    cyl(g, c, Z_COL - 0.95, Z_COL - 0.9, r * 0.92, r * 0.92, (186, 180, 168))
    cyl(g, c, Z_COL - 0.9, Z_COL - 0.22, r * 0.88, r * 1.32, (206, 200, 188), n=12)
    cyl(g, c, Z_COL - 0.62, Z_COL - 0.3, r * 1.12, r * 1.42, (192, 186, 174), n=8)
    rbox(g, u - r * 1.45, u + r * 1.45, v - r * 1.45, v + r * 1.45, Z_COL - 0.22, Z_COL, C_LIGHT, bot=True)


def entablature(g, u0, u1, v0, v1, sides):
    """Антаблемент Z_COL–Z_ENT: архитрав и фриз, карниз с выносом по сторонам sides."""
    rbox(g, u0, u1, v0, v1, Z_COL, Z_COL + 0.9, (196, 190, 178), bot=True)
    rbox(g, u0 + (0.12 if 'W' in sides else 0), u1 - (0.12 if 'E' in sides else 0),
         v0 + (0.12 if 'S' in sides else 0), v1, Z_COL + 0.9, Z_ENT - 0.55, C_LIGHT)
    cornice(g, u0, u1, v0, v1, Z_ENT - 0.55, Z_ENT, 0.45, sides)


def stairs(g, p0, d, w, L, z0, z1, col=C_PLINTH, n=None, zb=None, side=True, tread_col=None, stringer=None):
    """Лестница: низ по оси в p0 (u, v), подъём по направлению d на длине L от z0 до z1, ширина w;
    zb — низ боковых щёк (по умолчанию z0 − 0.2)."""
    p0, d = np.asarray(p0, float), unit(d)
    r = np.array([-d[1], d[0]]) * w / 2
    n = n or max(2, int(round((z1 - z0) / 0.16)))
    c, ct = lin(col), lin(tread_col or col)
    zb = z0 - 0.2 if zb is None else zb
    for k in range(n):
        s0, s1 = L * k / n, L * (k + 1) / n
        za, zz = z0 + (z1 - z0) * k / n, z0 + (z1 - z0) * (k + 1) / n
        a, b = p0 + d * s0, p0 + d * s1
        g.quad('trim', [v3(a - r, za), v3(a + r, za), v3(a + r, zz), v3(a - r, zz)], NOUV, c, nref=n3(-d))
        g.quad('trim', [v3(a - r, zz), v3(a + r, zz), v3(b + r, zz), v3(b - r, zz)], NOUV, ct, nref=UP)
        if side:
            za_, zb_ = (za - stringer, zz - stringer) if stringer else (zb, zb)
            for sg in (-1, 1):
                g.quad('trim', [v3(a + sg * r, za_), v3(b + sg * r, zb_), v3(b + sg * r, zz), v3(a + sg * r, zz)],
                       NOUV, c, nref=n3(sg * r))
            if stringer:
                g.quad('trim', [v3(a - r, za_), v3(b - r, zb_), v3(b + r, zb_), v3(a + r, za_)], NOUV, c, nref=DOWN)


def build_arch(g, vw, s, rear=False, zbot=FL - 0.3):
    """Арка в стене зала (плоскость v = vw, наружу — s·v): рустованный архивольт из клинчатых камней, уступ,
    ниша глубиной ND: витраж-люнет с часами, перемычка и 6 столбов портика, двери (фото 0)."""
    nrm = np.array([0.0, s])
    fl = FL

    def P(a, d, z):        # a — вдоль u, d — наружу от плоскости стены
        return np.array([a, vw + s * d, z])
    cl = lin(C_LIGHT)
    # клинчатые камни архивольта (27 шт., замковый крупнее), выступают на 0.3 м
    nv = 27
    for k in range(nv):
        t0, t1 = math.pi * k / nv + 0.006, math.pi * (k + 1) / nv - 0.006
        ro = R_OUT + (0.45 if k == nv // 2 else 0.0)
        cs = lambda t, r: (UA + r * math.cos(t), ZC + r * math.sin(t))
        col = lin(np.array(C_LIGHT) * (0.96 + 0.06 * ((k * 7) % 5) / 4))
        a0, a1, b0, b1 = cs(t0, R1), cs(t1, R1), cs(t0, ro), cs(t1, ro)
        dd = 0.3
        g.quad('trim', [P(a0[0], dd, a0[1]), P(a1[0], dd, a1[1]), P(b1[0], dd, b1[1]), P(b0[0], dd, b0[1])], NOUV,
               col, nref=n3(nrm))
        g.quad('trim', [P(b0[0], 0, b0[1]), P(b1[0], 0, b1[1]), P(b1[0], dd, b1[1]), P(b0[0], dd, b0[1])], NOUV,
               col, nref=np.array([math.cos((t0 + t1) / 2), 0, math.sin((t0 + t1) / 2)]))
        g.quad('trim', [P(a0[0], 0, a0[1]), P(a1[0], 0, a1[1]), P(a1[0], dd, a1[1]), P(a0[0], dd, a0[1])], NOUV,
               col, nref=-np.array([math.cos((t0 + t1) / 2), 0, math.sin((t0 + t1) / 2)]))
        for t, a_, b_ in ((t0, a0, b0), (t1, a1, b1)):
            tn = np.array([-math.sin(t), 0, math.cos(t)]) * (1 if t == t0 else -1)
            g.quad('trim', [P(a_[0], 0, a_[1]), P(b_[0], 0, b_[1]), P(b_[0], dd, b_[1]), P(a_[0], dd, a_[1])],
                   NOUV, col, nref=-tn)
    # уступ (кольцо R2..R1) утоплен на 0.35 м; его наружная кромка — цилиндр R1 от стены до уступа
    nseg = 36
    dr = -0.35
    for k in range(nseg):
        t0, t1 = math.pi * k / nseg, math.pi * (k + 1) / nseg
        c0, c1 = (math.cos(t0), math.sin(t0)), (math.cos(t1), math.sin(t1))
        tm = (t0 + t1) / 2
        rn = np.array([math.cos(tm), 0, math.sin(tm)])
        q = lambda c_, r_, d_: P(UA + r_ * c_[0], d_, ZC + r_ * c_[1])
        g.quad('trim', [q(c0, R2, dr), q(c1, R2, dr), q(c1, R1, dr), q(c0, R1, dr)], NOUV, cl, nref=n3(nrm))
        g.quad('trim', [q(c0, R1, dr), q(c1, R1, dr), q(c1, R1, 0), q(c0, R1, 0)], NOUV, lin((176, 170, 158)),
               nref=-rn)
        g.quad('trim', [q(c0, R2, -ND), q(c1, R2, -ND), q(c1, R2, dr), q(c0, R2, dr)], NOUV, lin((170, 164, 152)),
               nref=-rn)
    # полочки у пят уступа и откосы проёма ниже пяты
    for sg in (-1, 1):
        a0, a1 = UA + sg * R2, UA + sg * R1
        g.quad('trim', [P(a0, dr, ZC), P(a1, dr, ZC), P(a1, 0, ZC), P(a0, 0, ZC)], NOUV, cl, nref=UP)
        g.quad('trim', [P(a0, 0, fl), P(a0, -ND, fl), P(a0, -ND, ZC), P(a0, 0, ZC)], NOUV, lin((170, 164, 152)),
               nref=np.array([-sg, 0, 0.0]))
    # витраж (полукруг R2 в плоскости ниши)
    A = GLASSY
    key = 'lun_r' if rear else 'lun_f'
    WIN_SEQ[0] += 1
    sd = float(WIN_SEQ[0] * 1009 % 999983)
    for k in range(nseg):
        t0, t1 = math.pi * k / nseg, math.pi * (k + 1) / nseg
        pts = [(0.0, 0.0), (R2 * math.cos(t0), R2 * math.sin(t0)), (R2 * math.cos(t1), R2 * math.sin(t1))]
        g.tri('glassy', [P(UA + x, -ND, ZC + z) for x, z in pts],
              [A.uv(key, (x + R2) / (2 * R2), 1 - z / R2) for x, z in pts], WHITE, seed=sd, nref=n3(nrm))
    # двери под витражом, перемычка, 6 столбов портика
    cell_quad(g, 'portal_r' if rear else 'portal', (UA + s * R2, vw - s * ND), (UA - s * R2, vw - s * ND), nrm,
              fl, Z_TR, sd + 1)
    rbox(g, UA - R2, UA + R2, *sorted((vw - s * ND, vw - s * (ND - 0.75))), Z_TR, ZC + 0.05, C_LIGHT, bot=True)
    rbox(g, UA - R2, UA + R2, *sorted((vw - s * ND, vw - s * (ND - 0.95))), ZC - 0.35, ZC + 0.05, C_LIGHT)
    for k in range(6):
        pu = UA - R2 + 0.45 + k * (2 * R2 - 0.9) / 5
        rbox(g, pu - 0.45, pu + 0.45, *sorted((vw - s * ND, vw - s * (ND - 0.85))), fl, Z_TR, C_LIGHT)
    rbox(g, UA - R2, UA + R2, *sorted((vw, vw - s * ND)), zbot, fl, C_PLINTH)   # пол ниши
    # стена с проёмом (каменная, earcut в плоскости стены)
    return nrm


def hall_wall(g, vw, s, u0, u1, ztop, rear=False):
    """Стена зала с аркой: от земли до ztop, проём — прямоугольник |u−UA| < R2 ниже пяты и полукруг R1 выше."""
    zbot = min(FL - 0.3, gmin_rect(u0, u1, vw - 0.5, vw + 0.5) - 0.3)
    nrm = build_arch(g, vw, s, rear, zbot)
    outer = [(u0, zbot), (u1, zbot), (u1, ztop), (u0, ztop)]
    hole = [(UA + R2, FL), (UA + R2, ZC)]
    for k in range(1, 48):
        t = math.pi * k / 48
        hole.append((UA + R1 * math.cos(t), ZC + R1 * math.sin(t)))
    hole += [(UA - R1, ZC), (UA - R2, ZC), (UA - R2, FL)]
    # отверстие касается низа стены: режем стену на две части слева и справа от проёма под пятой
    poly = Polygon(outer).difference(Polygon(hole))
    for Pp in ([poly] if poly.geom_type == 'Polygon' else list(poly.geoms)):
        Pp = orient(Pp, 1.0)
        rings = [np.array(Pp.exterior.coords)[:-1]] + [np.array(r.coords)[:-1] for r in Pp.interiors]
        verts = np.vstack(rings)
        ends = np.cumsum([len(r) for r in rings]).astype(np.uint32)
        idx = np.asarray(earcut.triangulate_float64(verts, ends)).reshape(-1, 3)
        for tri in idx:
            P3 = [np.array([verts[i][0], vw, verts[i][1]]) for i in tri]
            uvs = [((verts[i][0] * (-s)) / TS, -verts[i][1] / TS) for i in tri]
            g.tri('stone', P3, uvs, WHITE, nref=np.array([0, s, 0.0]))
    return nrm


def build_station(g):
    read_columns()
    # ---- стилобат колоннад и портиков, ступени в разрывах (OSM), центральная лестница и площадка
    for W in (W_WING, E_WING):
        u0, u1 = W['col0'], W['col1']
        vf = W['vcf']
        gaps = [(-36.0, -34.1), (-32.4, -30.5)] if u0 < 0 else [(30.2, 31.9), (33.6, 35.4)]
        zb = gmin_rect(u0, u1, vf, W['vf']) - 0.3
        rbox(g, u0, u1, -13.9, W['vf'], zb, FL, C_PLINTH, (170, 166, 158))
        xs = [u0] + [t for gp in gaps for t in gp] + [u1]
        for i in range(0, len(xs), 2):
            rbox(g, xs[i], xs[i + 1], vf, -13.9, zb, FL, C_PLINTH, (170, 166, 158))
        for a, b in gaps:
            stairs(g, ((a + b) / 2, vf), (0, 1), b - a, -13.9 - vf, ground((a + b) / 2, vf), FL, side=False)
    for a, b in PORCH:
        rbox(g, a, b, -15.7, -8.5, gmin_rect(a, b, -15.7, -8.5) - 0.3, FL, C_PLINTH, (170, 166, 158))
    u0, u1 = PORCH[0][1], PORCH[1][0]
    z_st = ground(UA, -15.7)
    stairs(g, ((u0 + u1) / 2, -15.7), (0, 1), u1 - u0, 3.0, float(z_st), FL, n=9, side=False)
    rbox(g, u0, u1, -12.7, -8.5, gmin_rect(u0, u1, -15.7, -8.5) - 0.3, FL, C_PLINTH, (176, 172, 164))
    # ---- колонны и антаблементы
    for u, v, r in COLUMNS:
        column(g, u, v, r)
    entablature(g, W_WING['col0'], W_WING['col1'], W_WING['vcf'], W_WING['vf'], 'SW')
    entablature(g, E_WING['col0'], E_WING['col1'], E_WING['vcf'], E_WING['vf'], 'SE')
    entablature(g, PORCH[0][0], PORCH[0][1], -15.7, -8.5, 'SE')
    entablature(g, PORCH[1][0], PORCH[1][1], -15.7, -8.5, 'SW')
    # торцевые пилоны колоннад (OSM, высота 10)
    rbox(g, -50.0, -48.4, -15.7, W_WING['vf'], FL, Z_COL, C_STONE, stone=True)
    rbox(g, 46.4, 47.9, -15.5, E_WING['vf'], FL, Z_COL, C_STONE, stone=True)

    # ---- крылья: стена за колоннадой, аттик с полукруглыми окнами, тыльная стена, кровля, буквы
    for W, sgn in ((W_WING, -1), (E_WING, 1)):
        u0, u1, vf, vr = W['u0'], W['u1'], W['vf'], W['vr']
        uc = (u0 + u1) / 2
        cols = sorted(c[0] for c in COLUMNS if abs(c[1] - (-14.8)) < 0.8 and u0 - 1 < c[0] < u1 + 1)
        items = [(cols[i] - u0, cols[i + 1] - u0, FL, Z_COL, 'bay%d' % (i % 2)) for i in range(len(cols) - 1)]
        wall(g, (u0, vf), (u1, vf), (0, -1), FL, Z_COL, items)
        att = [(uc + t - 2.1 - u0, uc + t + 2.1 - u0, Z_ENT, Z_ENT + 3.0, 'alun') for t in (-4.8, 4.8)]
        att += [(uc + t - 0.5 - u0, uc + t + 0.5 - u0, Z_ENT + 0.8, Z_ENT + 1.8, 'sq') for t in (-9.6, 0.0, 9.6)]
        wall(g, (u0, vf), (u1, vf), (0, -1), Z_ENT, Z_WING, att)
        zr = gmin_rect(u0, u1, vr - 1, vr + 1) - 0.3
        rb = row_items(0, u1 - u0, 6, 4.6, FL, FL + 10.5, ['rbay0', 'rbay1'])
        wall(g, (u0, vr), (u1, vr), (0, 1), zr, Z_ENT - 0.5, rb)
        cornice(g, u0, u1, vr - 0.6, vr, Z_ENT - 0.5, Z_ENT + 0.05, 0.35, 'N')
        wall(g, (u0, vr), (u1, vr), (0, 1), Z_ENT + 0.05, Z_WING, [
            (uc + t - 2.1 - u0, uc + t + 2.1 - u0, Z_ENT + 0.05, Z_ENT + 3.05, 'alun') for t in (-4.8, 4.8)])
        # торец крыла (наружный): видны полосы перед и за переходом и верх над ним
        ue = u0 if sgn < 0 else u1
        cv0, cv1 = (W_CONN if sgn < 0 else E_CONN)[2:]
        ze = gmin_rect(ue - 1, ue + 1, vf, vr) - 0.3
        side_items = [(0.6, 3.4, 4.2, 8.0, 'gbay0'), (vr - vf - 3.4, vr - vf - 0.6, 4.2, 8.0, 'gbay1')]
        wall(g, (ue, vf), (ue, vr), (sgn, 0), ze, Z_WING, side_items + [
            ((vr - vf) / 2 - 2.1, (vr - vf) / 2 + 2.1, Z_ENT + 0.05, Z_ENT + 3.05, 'alun')])
        _ = (cv0, cv1)
        cornice(g, u0, u1, vf, vr, Z_WING - 0.35, Z_WING, 0.4, 'SN' + ('W' if sgn < 0 else 'E'))
        hip_roof(g, u0 + 0.5, u1 - 0.5, vf + 0.5, vr - 0.5, Z_WING - 0.1, WING_ROOF)
        letters(g, 'ВОКЗАЛ', uc, vf - 0.05, -1, Z_WING + 0.12, 1.75, 2.75)
        letters(g, 'ДНІПРО', uc, vr + 0.05, 1, Z_WING + 0.12, 1.75, 2.75)

    # ---- башни: облицованный ствол, пояс-карниз, верхний ярус с пилястрами и рёбрами, венчающий карниз
    for (u0, u1, v0, v1), inner in ((W_TWR, 'E'), (E_TWR, 'W')):
        zb = gmin_rect(u0, u1, v0, v1) - 0.3
        uc = (u0 + u1) / 2
        wins = [((v1 - v0) / 2 - 0.55 + dv, (v1 - v0) / 2 + 0.55 + dv, z, z + 1.7, 'twin')
                for dv in (-4.5, 0, 4.5) for z in (15.6, 18.0)]
        wall(g, (u0, v0), (u1, v0), (0, -1), zb, Z_TWC)
        wall(g, (u0, v1), (u1, v1), (0, 1), zb, Z_TWC)
        wall(g, (u0, v0), (u0, v1), (-1, 0), zb, Z_TWC, wins)
        wall(g, (u1, v0), (u1, v1), (1, 0), zb, Z_TWC, wins)
        cornice(g, u0, u1, v0, v1, Z_TWC - 0.15, Z_TWC + 0.45, 0.45)
        i0, i1, j0, j1 = u0 + 0.12, u1 - 0.12, v0 + 0.12, v1 - 0.12
        zt0, zt1 = Z_TWC + 0.45, Z_TWR - 0.75
        for A_, B_, n_, nm in (((i0, j0), (i1, j0), (0, -1), 'twf'), ((i0, j1), (i1, j1), (0, 1), 'twf'),
                               ((i0, j0), (i0, j1), (-1, 0), 'tws'), ((i1, j0), (i1, j1), (1, 0), 'tws')):
            a_, b_ = lr(A_, B_, n_)
            WIN_SEQ[0] += 1
            cell_quad(g, nm, a_, b_, n_, zt0, zt1, 0.0)
        cornice(g, u0, u1, v0, v1, zt1, zt1 + 0.5, 0.4)
        ring = sbox(u0 - 0.1, v0 - 0.1, u1 + 0.1, v1 + 0.1).difference(sbox(u0 + 0.5, v0 + 0.5, u1 - 0.5, v1 - 0.5))
        slab(g, ring, zt1 + 0.5, Z_TWR, C_LIGHT, C_LEDGE, False)
        flat(g, 'trim', sbox(u0 + 0.5, v0 + 0.5, u1 - 0.5, v1 - 0.5), zt1 + 0.2, True, (112, 110, 106))
        _ = uc

    # ---- зал: передняя стена с аркой, повышенный аттик с фронтоном, тризуб, флаг; тыльная — так же
    hu0, hu1, hv0, hv1 = HALL
    tu0, tu1 = W_TWR[1], E_TWR[0]
    hall_wall(g, hv0, -1, tu0, tu1, Z_HALL)
    pu0, pu1 = PYL[0][1], PYL[1][0]
    hall_wall(g, hv1, 1, pu0, pu1, Z_HALL, rear=True)
    for vw, s in ((hv0, -1), (hv1, 1)):
        va, vb = sorted((vw, vw - s * 0.6))
        rbox(g, -10.4, 9.5, va, vb, Z_HALL, Z_ATT, C_STONE, C_LEDGE, stone=True)
        cornice(g, -10.4, 9.5, va, vb, Z_ATT - 0.3, Z_ATT + 0.05, 0.4, 'WE' + ('S' if s < 0 else 'N'))
        a0, a1 = -10.4, 9.5
        pv = vw + s * 0.4
        for vv, nn in ((pv, s), (vw - s * 0.6, -s)):
            g.tri('stone', [v3((a0, vv), Z_ATT + 0.05), v3((a1, vv), Z_ATT + 0.05), v3((UA, vv), Z_PED + 0.2)],
                  [(a0 / TS, -Z_ATT / TS), (a1 / TS, -Z_ATT / TS), (UA / TS, -Z_PED / TS)], WHITE,
                  nref=np.array([0, nn, 0.0]))
        for aa in (a0, a1):
            p0, p1 = v3((aa - np.sign(aa - UA) * 0.35, 0), Z_ATT + 0.05), v3((UA, 0), Z_PED + 0.45)
            for pp in ((p0, p1),):
                A3, B3 = pp
                A3[1] = B3[1] = (pv + vw - s * 0.6) / 2
                tube(g, A3, B3, abs(pv - (vw - s * 0.6)) + 0.5, C_LIGHT, h=0.35)
        # карнизы боковых частей стены (между башнями/пилонами и аттиком) на 20 м
        lo, hi = (tu0, tu1) if s < 0 else (pu0, pu1)
        for a, b in ((lo, a0), (a1, hi)):
            cornice(g, a, b, va, vb, Z_HALL - 0.45, Z_HALL + 0.05, 0.45, 'S' if s < 0 else 'N')
        decal(g, 'tryzub', (UA, vw), (0, s), 1.8, R_OUT + ZC + 0.55, R_OUT + ZC + 2.95)
        # малые окна у башен (фото 0)
        for uu in ((lo + a0) / 2, (a1 + hi) / 2):
            for z in (13.3, 16.6):
                decal(g, 'twin', (uu, vw), (0, s), 1.1, z, z + 1.7, off=0.02)
    # флаг над фронтоном
    fp = np.array([UA, hv0 - 0.3])
    tube(g, v3(fp, Z_PED + 0.2), v3(fp, Z_PED + 5.2), 0.09, (190, 192, 196), m='steel')
    for zz, col in ((Z_PED + 4.55, (20, 90, 190)), (Z_PED + 3.95, (250, 210, 30))):
        for sg in (1, -1):
            P4 = [v3(fp, zz), v3(fp + [1.9, 0], zz), v3(fp + [1.9, 0], zz + 0.6), v3(fp, zz + 0.6)]
            g.quad('trim', P4, NOUV, lin(col), nref=np.array([0, sg, 0.0]))
    # боковые стены зала выше крыльев и за башнями; тыльные пилоны
    for uu, nn in ((hu0, -1), (hu1, 1)):
        wall(g, (uu, W_TWR[3]), (uu, hv1), (nn, 0), Z_WING - 0.2, Z_HALL)
        cornice(g, uu - (0.0 if nn < 0 else 0.6), uu + (0.6 if nn < 0 else 0.0), W_TWR[3], hv1,
                Z_HALL - 0.45, Z_HALL + 0.05, 0.45, 'W' if nn < 0 else 'E')
    for (a, b, c, d) in PYL:
        zb = gmin_rect(a, b, c, d) - 0.3
        for A_, B_, n_ in (((a, d), (b, d), (0, 1)), ((a, c), (a, d), (-1, 0)), ((b, c), (b, d), (1, 0))):
            wall(g, A_, B_, n_, zb, Z_HALL + 0.6)
        cornice(g, a, b, c, d, Z_HALL + 0.3, Z_HALL + 0.9, 0.35)
    hip_roof(g, hu0 + 0.3, hu1 - 0.3, hv0 + 0.7, hv1 - 0.3, Z_HALL, HALL_ROOF, (96, 98, 100))

    # ---- переходы: двухэтажные корпуса с окнами, двускатная кровля вдоль фасада
    for (u0, u1, v0, v1) in (W_CONN, E_CONN):
        zb = gmin_rect(u0, u1, v0, v1) - 0.3
        L = u1 - u0
        rows = []
        for z in (0.6, 4.4, 8.2):
            rows += row_items(0, L, 6, 2.8, z, z + 3.8, ['gbay0', 'gbay1'])
        wall(g, (u0, v0), (u1, v0), (0, -1), zb, Z_CONN, rows)
        wall(g, (u0, v1), (u1, v1), (0, 1), zb, Z_CONN, rows)
        cornice(g, u0, u1, v0, v1, Z_CONN - 0.35, Z_CONN, 0.35, 'SN')
        gable_roof_u(g, u0, u1, v0, v1, Z_CONN, 2.0)

    # ---- торцевые павильоны: большое арочное окно, угловые выступы, аттик, вальмовая кровля; у восточного вход
    for P_ in (W_PAV, E_PAV):
        u0, u1, v0, v1 = P_['u0'], P_['u1'], P_['v0'], P_['v1']
        zb = gmin_rect(u0, u1, v0, v1) - 0.3
        gc = sum(P_['gab']) / 2
        fr = [(gc - 3.1 - u0, gc + 3.1 - u0, 5.0, 13.0, 'pv_arch')]
        if P_['door']:
            fr += [(gc - 1.6 - u0, gc + 1.6 - u0, FL - 0.1, FL + 3.4, 'pv_door')]
        else:
            fr += [(gc - 1.4 - u0, gc + 1.4 - u0, 1.0, 4.8, 'gbay0')]
        fr += [(gc + t - 1.4 - u0, gc + t + 1.4 - u0, 1.0, 4.8, 'gbay1') for t in (-3.5, 3.5)]
        wall(g, (u0, v0), (u1, v0), (0, -1), zb, Z_PAV, fr)
        rear = []
        for z in (1.2, 5.6, 9.2):
            rear += row_items(3.5, u1 - u0 - 3.5, 4, 2.8, z, z + 3.6, ['gbay1', 'gbay0'])
        wall(g, (u0, v1), (u1, v1), (0, 1), zb, Z_PAV, rear)
        outer = u0 if u0 < 0 else u1
        inner = u1 if u0 < 0 else u0
        sd = []
        for z in (1.2, 5.6, 9.2):
            sd += row_items(0, v1 - v0, 9, 2.8, z, z + 3.6, ['gbay0', 'gbay1'])
        wall(g, (outer, v0), (outer, v1), (-1 if u0 < 0 else 1, 0), zb, Z_PAV, sd)
        cv0, cv1 = (W_CONN if u0 < 0 else E_CONN)[2:]
        ni = (1 if u0 < 0 else -1, 0)
        wall(g, (inner, v0), (inner, cv0), ni, zb, Z_PAV, [(0.8, 3.6, 5.6, 9.2, 'gbay1')])
        wall(g, (inner, cv1), (inner, v1), ni, zb, Z_PAV)
        wall(g, (inner, cv0), (inner, cv1), ni, Z_CONN - 0.3, Z_PAV)
        cornice(g, u0, u1, v0, v1, Z_PAV - 0.45, Z_PAV, 0.45)
        for (a, b, c, d) in P_['ris']:
            rbox(g, a, b, c, d, zb, Z_PAV + 0.6, C_STONE, stone=True)
            cornice(g, a, b, c, d, Z_PAV + 0.6, Z_PAV + 0.95, 0.15)
        ga, gb = P_['gab']
        rbox(g, ga, gb, v0 - 0.02, v0 + 0.6, Z_PAV - 0.02, Z_PAVG - 0.6, C_STONE, C_LEDGE, stone=True)
        cornice(g, ga, gb, v0 - 0.02, v0 + 0.6, Z_PAVG - 0.6, Z_PAVG - 0.3, 0.3, 'SWE')
        for vv, nn in ((v0 - 0.02, -1), (v0 + 0.6, 1)):
            g.tri('stone', [v3((ga, vv), Z_PAVG - 0.3), v3((gb, vv), Z_PAVG - 0.3), v3((gc, vv), Z_PAVG + 0.5)],
                  [(ga / TS, 0), (gb / TS, 0), (gc / TS, -0.8 / TS)], WHITE, nref=np.array([0, nn, 0.0]))
        hip_roof(g, u0 + 0.2, u1 - 0.2, v0 + 0.2, v1 - 0.2, Z_PAV - 0.05, PAV_ROOF)
    # лестница восточного павильона (OSM: 9 ступеней по 0.16 м и площадка 1.5 м)
    stairs(g, (74.3, -19.6), (0, 1), 9.6, 2.8, float(ground(74.3, -19.6)), FL, n=9, side=True)
    rbox(g, 69.5, 79.1, -16.8, -15.4, gmin_rect(69.5, 79.1, -16.8, -15.4) - 0.3, FL, C_PLINTH, (176, 172, 164))


# ============================================================================ платформы и навесы
def platform_pieces(pg, cell=16.0):
    x0, y0, x1, y1 = pg.bounds
    out = []
    for i in range(int(math.floor(x0 / cell)), int(math.ceil(x1 / cell))):
        for j in range(int(math.floor(y0 / cell)), int(math.ceil(y1 / cell))):
            q = pg.intersection(sbox(i * cell, j * cell, (i + 1) * cell, (j + 1) * cell))
            if not q.is_empty:
                out += [p for p in getattr(q, 'geoms', [q]) if p.geom_type == 'Polygon' and p.area > 0.01]
    return out


def build_platforms(g):
    plats = []
    top = lin(C_PLAT)
    edge = lin(C_EDGE)
    for k, p in SITE['platforms'].items():
        pg = Polygon(loc_uv(p['pts'])).buffer(0)
        plats.append(pg)
        for piece in platform_pieces(pg):
            piece = orient(piece, 1.0)
            verts = np.array(piece.exterior.coords)[:-1]
            rings = [verts] + [np.array(r.coords)[:-1] for r in piece.interiors]
            vv = np.vstack(rings)
            ends = np.cumsum([len(r) for r in rings]).astype(np.uint32)
            idx = np.asarray(earcut.triangulate_float64(vv, ends)).reshape(-1, 3)
            zz = ground(vv[:, 0], vv[:, 1]) + PL_H
            for a, b, c in idx:
                g.tri('trim', [v3(vv[a], zz[a]), v3(vv[b], zz[b]), v3(vv[c], zz[c])], [(0, 0)] * 3, top, nref=UP)
        ring = np.array(orient(pg, 1.0).exterior.coords)
        dense = [ring[0]]
        for i in range(1, len(ring)):
            a, b = ring[i - 1], ring[i]
            n = max(1, int(np.linalg.norm(b - a) / 6.0))
            dense += [a + (b - a) * t for t in np.linspace(0, 1, n + 1)[1:]]
        dense = np.array(dense)
        zt = ground(dense[:, 0], dense[:, 1]) + PL_H
        for i in range(len(dense) - 1):
            a, b = dense[i], dense[i + 1]
            d = unit(b - a)
            nn = n3((d[1], -d[0]))
            g.quad('trim', [v3(a, zt[i] - PL_H - 0.2), v3(b, zt[i + 1] - PL_H - 0.2), v3(b, zt[i + 1]), v3(a, zt[i])],
                   NOUV, edge, nref=nn)
    return unary_union(plats)


def grid_pieces(pg, cu, cv):
    """Многоугольник, нарезанный сеткой cu × cv (оси u, v): кусочки для триангуляции с отметками по вершинам."""
    x0, y0, x1, y1 = pg.bounds
    out = []
    for i in range(int(math.floor(x0 / cu)), int(math.ceil(x1 / cu))):
        for j in range(int(math.floor(y0 / cv)), int(math.ceil(y1 / cv))):
            q = pg.intersection(sbox(i * cu, j * cv, (i + 1) * cu, (j + 1) * cv))
            if not q.is_empty:
                out += [p for p in getattr(q, 'geoms', [q]) if p.geom_type == 'Polygon' and p.area > 1e-3]
    return out


def tri_pieces(g, m, pieces, zf, col, up=True):
    """Триангуляция кусочков с отметкой zf(u, v) в каждой вершине."""
    c = lin(col)
    for piece in pieces:
        piece = orient(piece, 1.0)
        rings = [np.array(piece.exterior.coords)[:-1]] + [np.array(r.coords)[:-1] for r in piece.interiors]
        vv = np.vstack(rings)
        ends = np.cumsum([len(r) for r in rings]).astype(np.uint32)
        idx = np.asarray(earcut.triangulate_float64(vv, ends)).reshape(-1, 3)
        zz = zf(vv)
        for a, b, cc in idx:
            g.tri(m, [v3(vv[a], zz[a]), v3(vv[b], zz[b]), v3(vv[cc], zz[cc])], [(0, 0)] * 3, c,
                  nref=UP if up else DOWN)


def build_canopies(g, plats):
    """Навесы над платформами — по контурам OSM building=roof (45 шт.): посередине стеклянный свод
    (roof:material=glass, roof:shape=round, roof:height 1–2 м), по бокам плоские полосы (серые, на 3-й
    платформе — коричневые, roof:colour=brown). Колонны — одним рядом по оси сводов через ~12 м, с поперечной
    балкой на всю ширину навеса (фото со стороны путей). Высота навеса — оценка."""
    roofs = []
    for k, r in SITE['roofs'].items():
        q = Polygon(loc_uv(r['pts'])).buffer(0)
        t = r['tags']
        roofs.append((k, q, t))
    U = unary_union([q.buffer(0.15) for _, q, _ in roofs]).buffer(-0.15)
    plat_u = plats.buffer(0.3)

    def base(pts):
        pts = np.asarray(pts, float)
        z = ground(pts[:, 0], pts[:, 1])
        on = np.array([plat_u.contains(Point(p)) for p in pts])
        return z + np.where(on, PL_H, 0.0) + CAN_H
    medial = []
    for k, q, t in roofs:
        glass = t.get('roof:material') == 'glass'
        if glass:
            rh = float(t.get('roof:height', 1))
            w = q.area / (q.length / 2)                  # ширина ленты: площадь / полупериметр
            bd = q.boundary

            def zf(vv, q=q, w=w, rh=rh, bd=bd):
                d = np.array([bd.distance(Point(p)) for p in vv])
                x = np.clip(1 - 2 * d / w, 0, 1)
                return base(vv) + rh * (1 - x ** 2) + 0.05
            tri_pieces(g, 'rail', grid_pieces(q, 3.0, 0.6), zf, (170, 190, 204))
            # оси сводов — точки сетки 1 м вблизи середины ленты (для колонн)
            x0, y0, x1, y1 = q.bounds
            for uu in np.arange(x0 + 0.5, x1, 1.0):
                for vv_ in np.arange(y0 + 0.25, y1, 0.5):
                    p = Point(uu, vv_)
                    if q.contains(p) and bd.distance(p) > w / 2 - 0.3:
                        medial.append((uu, vv_))
            # рёбра-арки свода через ~3 м (металлические дуги)
        else:
            col = (122, 74, 56) if t.get('roof:colour') == 'brown' else C_CAN
            pieces = grid_pieces(q, 12.0, 12.0)
            tri_pieces(g, 'steel', pieces, lambda vv: base(vv), col)
            tri_pieces(g, 'trim', pieces, lambda vv: base(vv) - 0.18, C_CANU, up=False)
    # кромки навесов (по контуру объединения): желоб-фасция 0.3 м
    for Pp in ([U] if U.geom_type == 'Polygon' else list(U.geoms)):
        ring = np.array(orient(Pp, 1.0).exterior.coords)
        dense = [ring[0]]
        for i in range(1, len(ring)):
            a, b = ring[i - 1], ring[i]
            n = max(1, int(np.linalg.norm(b - a) / 8.0))
            dense += [a + (b - a) * t for t in np.linspace(0, 1, n + 1)[1:]]
        dense = np.array(dense)
        zt = base(dense)
        for i in range(len(dense) - 1):
            a, b = dense[i], dense[i + 1]
            d = unit(b - a)
            g.quad('steel', [v3(a, zt[i] - 0.32), v3(b, zt[i + 1] - 0.32), v3(b, zt[i + 1] + 0.04), v3(a, zt[i] + 0.04)],
                   NOUV, lin((100, 104, 108)), nref=n3((d[1], -d[0])))
    # колонны: по оси сводов через ~12 м (жадно, как «диск Пуассона»), балка поперёк на всю ширину навеса
    med = np.array(medial)
    taken = []
    order = np.lexsort((med[:, 1], med[:, 0]))
    for i in order:
        p = med[i]
        if taken and min(np.hypot(*(p - np.array(t))) for t in taken) < 11.5:
            continue
        taken.append(tuple(p))
    for p in taken:
        p = np.array(p)
        near = med[np.hypot(med[:, 0] - p[0], med[:, 1] - p[1]) < 6]
        if len(near) >= 3:
            cv_ = np.cov((near - near.mean(0)).T)
            d = unit(np.linalg.eigh(cv_)[1][:, -1])
        else:
            d = np.array([1.0, 0.0])
        r = np.array([-d[1], d[0]])
        cut = LineString([p - r * 15, p + r * 15]).intersection(U)
        segs = [sg for sg in getattr(cut, 'geoms', [cut]) if sg.geom_type == 'LineString' and sg.distance(Point(p)) < 0.3]
        zt = float(base([p])[0])
        on = plat_u.contains(Point(p))
        z0 = float(ground(*p)) + (PL_H if on else 0.0)
        cyl(g, p, z0, zt - 0.42, 0.24, 0.2, C_POST, n=10, m='steel')
        if segs:
            e0, e1 = np.array(segs[0].coords[0]), np.array(segs[0].coords[-1])
            tube(g, v3(e0 + (p - e0) * 0.03, zt - 0.3), v3(e1 + (p - e1) * 0.03, zt - 0.3), 0.2, C_POST, m='steel', h=0.3)
    return len(taken)


# ============================================================================ пешеходный мост
BR_W = 3.4           # ширина в осях ферм
BR_H = 2.7           # высота ферм
PANEL = 3.2          # панель фермы


def build_footbridge(g):
    """Пешеходный мост над путями (OSM way/64580256, bridge=yes, layer=1): синие фермы с верхними связями
    (фото 2), настил, сетчатое ограждение; опоры — между путями; лестницы — по OSM highway=steps.
    Строится только часть в границах карты (site.json 'boundary'): дальше карта не продолжается."""
    L_full = LineString(loc_uv(SITE['bridge']['pts']))
    # отметка настила — по всей оси OSM (мост один, обрезка его не меняет)
    dense = np.array([L_full.interpolate(s).coords[0] for s in np.linspace(0, L_full.length, 400)])
    zd = float(ground(dense[:, 0], dense[:, 1]).max()) + DECK
    inside = unary_union([Polygon(loc_uv(r)).buffer(0) for r in SITE['boundary']])
    cut = L_full.intersection(inside)
    # кусок у вокзала (начало координат)
    L_raw = min(getattr(cut, 'geoms', [cut]), key=lambda q: q.distance(Point(0, 0)))
    L_ = L_raw.simplify(1.5)
    co = np.array(L_.coords)
    rails = [LineString(loc_uv(r)) for r in SITE['rails'] if len(r) >= 2]
    rails_u = unary_union(rails)
    blue = C_BLUE
    # ферма по сегментам ломаной
    for i in range(len(co) - 1):
        a, b = co[i], co[i + 1]
        Ls = float(np.linalg.norm(b - a))
        d = unit(b - a)
        r = np.array([-d[1], d[0]]) * BR_W / 2
        # продлеваем сегменты на полширины, чтобы изломы не зияли
        a_ = a - d * (BR_W / 2 if i > 0 else 0)
        b_ = b + d * (BR_W / 2 if i < len(co) - 2 else 0)
        slab(g, Polygon([a_ - r, b_ - r, b_ + r, a_ + r]), zd - 0.45, zd, (120, 122, 124), (132, 130, 126),
             (70, 98, 140))
        npan = max(1, int(round(Ls / PANEL)))
        for sg in (-1, 1):
            base = [v3(a + sg * r + d * Ls * k / npan, zd) for k in range(npan + 1)]
            topp = [p + [0, 0, BR_H] for p in base]
            tube(g, v3(a_ + sg * r, zd + 0.1), v3(b_ + sg * r, zd + 0.1), 0.28, blue, 'steel', h=0.36)
            tube(g, v3(a_ + sg * r, zd + BR_H), v3(b_ + sg * r, zd + BR_H), 0.26, blue, 'steel', h=0.3)
            for k in range(npan + 1):
                tube(g, base[k], topp[k], 0.2, blue, 'steel')
                if k < npan:
                    if k % 2 == 0:
                        tube(g, base[k], topp[k + 1], 0.14, blue, 'steel')
                    else:
                        tube(g, topp[k], base[k + 1], 0.14, blue, 'steel')
            railing(g, [v3(a_ + sg * r * 0.94, zd), v3(b_ + sg * r * 0.94, zd)], zd, 1.2)
        for k in range(npan + 1):
            p = a + d * Ls * k / npan
            tube(g, v3(p - r, zd + BR_H), v3(p + r, zd + BR_H), 0.18, blue, 'steel')
            if k < npan:
                q = a + d * Ls * (k + 1) / npan
                tube(g, v3(p - r, zd + BR_H), v3(q + r, zd + BR_H), 0.1, blue, 'steel')
    # опоры: не дальше ~30 м друг от друга, в местах с наибольшим зазором до осей путей
    tot = L_.length
    cand = np.arange(2.0, tot - 2.0, 1.0)
    clear = np.array([rails_u.distance(Point(L_.interpolate(s).coords[0])) if not rails_u.is_empty else 9 for s in cand])
    piers = [cand[int(np.argmax(clear[:6]))]]
    while piers[-1] < tot - 26:
        w = (cand > piers[-1] + 16) & (cand < piers[-1] + 30)
        if not w.any():
            break
        idx = np.where(w)[0]
        piers.append(cand[idx[int(np.argmax(clear[idx] + 0.02 * (cand[idx] - piers[-1])))]])
    piers.append(cand[-1 - int(np.argmax(clear[-6:][::-1]))])
    for s in piers:
        p = np.array(L_.interpolate(s).coords[0])
        p1 = np.array(L_.interpolate(max(0, s - 0.5)).coords[0])
        p2 = np.array(L_.interpolate(min(tot, s + 0.5)).coords[0])
        d = unit(p2 - p1)
        r = np.array([-d[1], d[0]]) * (BR_W / 2 - 0.1)
        for sg in (-1, 1):
            q = p + sg * r
            z0 = float(ground(*q)) - 0.3
            tube(g, v3(q, z0), v3(q, zd - 0.45), 0.45, blue, 'steel')
            rbox(g, q[0] - 0.45, q[0] + 0.45, q[1] - 0.45, q[1] + 0.45, z0, z0 + 0.6, (150, 148, 142))
        tube(g, v3(p - r, zd - 0.7), v3(p + r, zd - 0.7), 0.4, blue, 'steel', h=0.5)
    # лестницы
    nst = 0
    plat_u = unary_union([Polygon(loc_uv(p['pts'])).buffer(0) for p in SITE['platforms'].values()])
    for k, st in SITE['steps'].items():
        P = loc_uv(st['pts'])
        dist = [L_raw.distance(Point(p)) for p in P]
        tops = [i for i, dd in enumerate(dist) if dd < 0.8]
        if not tops:
            continue
        ti = tops[0]
        if not inside.contains(Point(P[ti])):
            continue
        for part in (P[ti::-1], P[ti:]):
            if len(part) < 2:
                continue
            pl = LineString(part)
            if pl.length < 5:
                continue
            # начало — у края моста (полширины от оси)
            pl = LineString([pl.interpolate(BR_W / 2 + 0.2).coords[0]] +
                            [c for c in pl.coords if pl.project(Point(c)) > BR_W / 2 + 0.2])
            if not inside.buffer(0.5).contains(pl):
                continue
            end = np.array(pl.coords[-1])
            zg = float(ground(*end)) + (PL_H if plat_u.buffer(0.5).contains(Point(end)) else 0.0)
            Lt = pl.length
            pc = np.array(pl.coords)
            s_acc = 0.0
            for i in range(len(pc) - 1):
                a, b = pc[i], pc[i + 1]
                ls = float(np.linalg.norm(b - a))
                za = zd - (zd - zg) * s_acc / Lt
                zb_ = zd - (zd - zg) * (s_acc + ls) / Lt
                # лестница идёт вниз от моста: строим снизу вверх
                stairs(g, b, a - b, 2.2, ls, zb_, za, col=C_BLUE, tread_col=(128, 126, 122),
                       n=max(2, int(round((za - zb_) / 0.17))), stringer=0.45)
                w2 = 1.1
                d = unit(a - b)
                r = np.array([-d[1], d[0]]) * w2
                for sg in (-1, 1):
                    railing(g, [v3(b + sg * r, zb_), v3(a + sg * r, za)], 0, 1.1)
                if i == len(pc) - 2 or True:
                    mid = (a + b) / 2
                    zm = (za + zb_) / 2
                    if zm - 0.5 > float(ground(*mid)) + 1.0:
                        for sg in (-1, 1):
                            q = mid + sg * r * 0.9
                            tube(g, v3(q, float(ground(*q)) - 0.2), v3(q, zm - 0.5), 0.3, C_BLUE, 'steel')
                s_acc += ls
            nst += 1
    return zd, len(piers), nst


# ============================================================================ рельеф
def build_ground(g):
    """Рельеф вокруг (для отдельного просмотра; на карте узел Ground скрывается). Шаг 8 м."""
    xs = _T['x0'] + np.arange(_TH.shape[1]) * _T['step'] - OX
    ys = _T['y0'] + np.arange(_TH.shape[0]) * _T['step'] - OY
    Z = _TH - OZ - 0.03
    col = lin((124, 124, 118))
    st = 2
    for j in range(0, len(ys) - st, st):
        for i in range(0, len(xs) - st, st):
            Q = [(xs[i], ys[j], Z[j, i]), (xs[i + st], ys[j], Z[j, i + st]), (xs[i + st], ys[j + st], Z[j + st, i + st]),
                 (xs[i], ys[j + st], Z[j + st, i])]
            Q = [np.array([*xy2uv(x, y), z]) for x, y, z in Q]
            g.quad('trim', Q, NOUV, col, nref=UP)


# ============================================================================ ночь
def night_rects():
    """Стёкла окон в атласах для ночного режима просмотрщика: [u0, v0, u1, v1, 0] по материалам."""
    out = {}
    for A in (FACADE, GLASSY):
        lst = []
        for key in A.cells:
            if key not in GLASS:
                continue
            c = A.cells[key]
            for x0, y0, x1, y1 in GLASS[key]:
                (u0, v0), (u1, v1) = A.uv(key, x0 / c['w'], y0 / c['h']), A.uv(key, x1 / c['w'], y1 / c['h'])
                lst.append([round(u0, 5), round(v0, 5), round(u1, 5), round(v1, 5), 0])
        out[A.name] = lst
    return out


# ============================================================================ экспорт glTF
MATS = {
    'facade': dict(atlas=FACADE, rough=0.88, metal=0.0),
    'glassy': dict(atlas=GLASSY, rough=0.2, metal=0.45),
    'stone': dict(tile='stone', rough=0.9, metal=0.0),
    'trim': dict(color=(255, 255, 255), rough=0.8, metal=0.0, vcol=True),
    'steel': dict(color=(255, 255, 255), rough=0.5, metal=0.5, vcol=True),
    'rail': dict(color=(255, 255, 255), rough=0.5, metal=0.5, vcol=True, alpha=0.45),
}


def to_yup(a, normal=False):
    a = np.asarray(a, np.float64)
    x = a[:, 0] * CT - a[:, 1] * ST
    y = a[:, 0] * ST + a[:, 1] * CT
    return np.stack([x, a[:, 2], -y], axis=1).astype(np.float32)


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
        gm = {"name": m, "pbrMetallicRoughness": pbr}
        if 'atlas' in d or 'tile' in d:
            img = d['atlas'].img if 'atlas' in d else TILES[d['tile']]
            buf = io.BytesIO()
            img.save(buf, 'JPEG', quality=88, optimize=True)
            images.append({"bufferView": push(buf.getvalue()), "mimeType": "image/jpeg", "name": m})
            textures.append({"sampler": 1 if 'tile' in d else 0, "source": len(images) - 1})
            pbr["baseColorTexture"] = {"index": len(textures) - 1}
        else:
            pbr["baseColorFactor"] = [*lin(d['color']).tolist(), d.get('alpha', 1.0)]
        if 'alpha' in d:
            gm["alphaMode"] = "BLEND"
            gm["doubleSided"] = True
        gl_mats.append(gm)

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
            attrs = [("POSITION", pos, "VEC3"), ("NORMAL", nrm, "VEC3")]
            if 'atlas' in MATS[m] or 'tile' in MATS[m]:
                attrs.append(("TEXCOORD_0", uv, "VEC2"))
            if 'atlas' in MATS[m]:
                attrs.append(("_WINSEED", np.asarray(sl, np.float32).reshape(-1), "SCALAR"))
            if MATS[m].get('vcol'):
                attrs.append(("COLOR_0", np.concatenate(cl).reshape(-1, 3).astype(np.float32), "VEC3"))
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
    gltf = {"asset": {"version": "2.0", "generator": "build_railway.py"},
            "scene": 0, "scenes": [{"nodes": [len(nodes) - 1]}], "nodes": nodes, "meshes": meshes,
            "materials": gl_mats, "textures": textures, "images": images,
            "samplers": [{"magFilter": 9729, "minFilter": 9987, "wrapS": 33071, "wrapT": 33071},
                         {"magFilter": 9729, "minFilter": 9987, "wrapS": 10497, "wrapT": 10497}],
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
def zmax(g):
    return max(np.concatenate(g.prims[m][0]).reshape(-1, 3)[:, 2].max() for m in g.prims)


def main():
    fp = loc_uv(SITE['footprint'])
    angs = []
    for i in range(len(fp) - 1):
        d = fp[i + 1] - fp[i]
        if np.linalg.norm(d) > 5:
            angs.append((math.degrees(math.atan2(d[1], d[0])) + 45) % 90 - 45)
    print('оси здания: отклонение рёбер контура от осей %.2f° (среднее), %.2f° (макс.)' % (
        np.mean(angs), np.max(np.abs(angs))))
    build_atlases()
    order = [NODE, NODE_PL, NODE_BR, 'Ground']
    groups = {k: Group(k) for k in order}
    build_station(groups[NODE])
    plats = build_platforms(groups[NODE_PL])
    ncan = build_canopies(groups[NODE_PL], plats)
    zd, npier, nst = build_footbridge(groups[NODE_BR])
    build_ground(groups['Ground'])
    size = write_glb([groups[k] for k in order], OUT, {
        "units": "m", "up": "Y", "north": "-Z",
        "origin": "центр контура OSM way/32202196 и минимальная отметка рельефа под его вершинами (см. site.json)",
        "site_origin_scene_m": SITE['origin'],
        "optional": "Ground — рельеф участка из site.json, для отдельного просмотра; на карте скрыт",
        "night": {"window_uv": night_rects(), "window_kind": "stair", "window_attr": True},
    })
    print('%s: %.0f KB; треугольников: %s; атласы: facade %dx%d, glassy %dx%d; окон в атласах: %s' % (
        OUT.name, size / 1024, {k: groups[k].ntris() for k in order}, FACADE.W, FACADE.H, GLASSY.W, GLASSY.H,
        {k: len(v) for k, v in night_rects().items()}))
    print('вокзал: колонн %d, верх %.1f м над z0; навесы: колонн %d; мост: настил %.2f над z0, опор %d, лестниц %d' % (
        len(COLUMNS), zmax(groups[NODE]), ncan, zd, npier, nst))
    if '--textures' in sys.argv:
        (HERE / 'preview').mkdir(exist_ok=True)
        FACADE.img.save(HERE / 'preview' / 'atlas_facade.jpg', quality=90)
        GLASSY.img.save(HERE / 'preview' / 'atlas_glassy.jpg', quality=90)
        for k, im in TILES.items():
            im.save(HERE / 'preview' / ('tile_%s.jpg' % k), quality=90)


if __name__ == '__main__':
    main()
