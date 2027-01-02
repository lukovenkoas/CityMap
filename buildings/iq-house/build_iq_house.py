"""
Генератор 3D-модели ЖК «iQ-House» (вул. Володимира Моссаковського, 7, Дніпро; OSM way/1221527240).

Запуск:  python build_iq_house.py   ->  iq_house.glb (glTF 2.0, метры, Y вверх, текстуры внутри)
         --textures  дополнительно сохраняет атласы в preview/
Нужны: numpy, pillow, shapely, mapbox_earcut. Данные карты — только site.json (см. extract_site.py).

Координаты при построении — как у карты: x восток, y север, z вверх; начало — центр контура OSM, z = 0 —
минимальная отметка рельефа под его вершинами. Экспорт (x, y, z) -> (x, z, -y).

Контур OSM — буква «Г»: длинное крыло 81.2 × 18.6 м на северо-восток (азимут 40°) и короткое 50.0 × 21.8 м
на северо-запад (азимут 310°), наружный угол — на юге. Модель строится в осях s (от южного угла вдоль
длинного крыла) и t (от него же вдоль короткого).
К торцу короткого крыла примыкает дом 5 (way/1290954329, вдоль вул. Моссаковського) — третье крыло «П»
(по словам пользователя дом — «П»); он в модели отдельным узлом IQ_House5. Раскраска по словам пользователя:
снаружи горизонтальные синие и оранжевые пояса, во дворе высокие вертикальные цветные полосы.

Что по фото (buildings/iq-house/*):
  * zhk_iq_house.jpg — с дрона с юга, на север (на горизонте Днепр, справа вдали башни «Маяк» и
    «Новодворянський» — азимут ~33° от дома): ближний южный угол, слева фасад на юго-запад, справа на юго-восток.
    Впереди угловой блок ~11 этажей: внизу витрины в оранжевой раме, синий пояс-козырёк вдоль всего
    юго-западного фасада, синие вставки, на кровле терраса с белыми рамами-перголами. Левее — серый корпус
    ~9 этажей с террасами, за ним уступ ~11 этажей с оранжевым поясом. За угловым блоком — башня ~20 этажей:
    оранжевый верх фасада на юго-запад с колонкой балконов, слева колонка балконов, на юго-восточном фасаде
    синяя вертикаль «лесенкой»; на крыше синий объём (крышная котельная, большое окно) и трубы. Дальше по
    длинному крылу — корпус ниже башни;
  * 1-4-5-sektsiii-09-2018.webp — тот же дом сверху с юго-востока (секции 1, 4, 5, сентябрь 2018);
  * 10141.jpg — рендер застройщика (ЛУН): раскладка цветовых вставок на рендере и на фото различается,
    использован только как подтверждение общего приёма (белая облицовка, синие/оранжевые/серые вставки);
  * 14534v004b4728.jpg — двор с детской горкой: корпуса с синими и красными фасадами; чьи это корпуса,
    по фото не установить — для модели не использовано.
Из открытых источников (ЛУН): 1 дом, 5 секций, этажность «9-11, 15, 20», потолки 3–3.3 м, монолитный каркас,
вентфасады, крышная котельная. Какая секция какой высоты — оценка по фото (см. README).
"""
import io
import json
import math
import struct
import sys
from pathlib import Path

import mapbox_earcut as earcut
import numpy as np
from PIL import Image
from shapely.geometry import Polygon
from shapely.geometry.polygon import orient

HERE = Path(__file__).parent
OUT = HERE / 'iq_house.glb'
SITE = json.loads((HERE / 'site.json').read_text(encoding='utf-8'))

ROOT = 'ZhK_iQ_House'
NODE = 'IQ_Building'
OX, OY, OZ = SITE['origin']['x'], SITE['origin']['y'], SITE['origin']['z']
_O = np.array([OX, OY])

# ---- этажи (оценка: потолки 3–3.3 м по ЛУН, первый этаж — витрины и вестибюли)
LG = 4.2                 # первый этаж
FH = 3.3                 # типовой этаж
BW = 3.1                 # номинальная ширина колонки фасада
PPM = 80                 # пикселей на метр в атласах
BD = 1.3                 # вынос балконов
HP = 1.0                 # парапет кровли
HP_T = 0.5               # парапет террас (выше — стеклянное ограждение)
PERG_H = 3.0             # рамы-перголы на террасах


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


def seg_pts(a, b, step=1.0):
    n = max(2, int(np.linalg.norm(np.asarray(b) - np.asarray(a)) / step) + 1)
    return np.array([np.asarray(a) + (np.asarray(b) - np.asarray(a)) * t for t in np.linspace(0, 1, n)])


def gmin(pts):
    p = np.asarray(pts, float)
    return float(ground(p[:, 0], p[:, 1]).min())


def gmax(pts):
    p = np.asarray(pts, float)
    return float(ground(p[:, 0], p[:, 1]).max())


# ============================================================================ оси участка
_FP = loc(SITE['footprint'])[:-1]
_NV = len(_FP)
_iC = int(np.argmin(_FP[:, 1]))                  # наружный (южный) угол «Г»
P_C = _FP[_iC]
_nb = [_FP[(_iC - 1) % _NV], _FP[(_iC + 1) % _NV]]
_B = max(_nb, key=lambda p: np.linalg.norm(p - P_C))   # конец длинного крыла (восток)
_D = min(_nb, key=lambda p: np.linalg.norm(p - P_C))   # конец короткого крыла (запад)
EA = unit(_B - P_C)                              # s — вдоль длинного крыла на северо-восток
EB = np.array([-EA[1], EA[0]])                   # t — вдоль короткого крыла на северо-запад
assert np.dot(EB, _D - P_C) > 0
_ST = np.array([[np.dot(p - P_C, EA), np.dot(p - P_C, EB)] for p in _FP])
SL = float(np.dot(_B - P_C, EA))                 # длина длинного крыла (~81.2)
TL = float(np.dot(_D - P_C, EB))                 # длина короткого крыла (~50.0)
_inner = [st for st in _ST if 5 < st[0] < SL - 5 and 5 < st[1] < TL - 5]
assert len(_inner) == 1, _ST
WL = float(np.mean([_inner[0][1]] + [st[1] for st in _ST if st[0] > SL - 5 and st[1] > 5]))   # ширина длинного (~18.6)
WS = float(np.mean([_inner[0][0]] + [st[0] for st in _ST if st[1] > TL - 5 and st[0] > 5]))   # ширина короткого (~21.8)


def XY(st):
    st = np.asarray(st, float)
    return P_C + EA * st[0] + EB * st[1]


def poly_st(s0, s1, t0, t1):
    return Polygon([XY((s0, t0)), XY((s1, t0)), XY((s1, t1)), XY((s0, t1))])


# ---- объёмы (оценка по фото, см. README): прямоугольник в (s, t) и этажность
SF = 12.0     # глубина углового блока по s (за ним — башня)
ST1 = 36.0    # конец башни по s
TF = 25.0     # ширина углового блока по t (вдоль юго-западного фасада)
SO = 10.0     # глубина серого корпуса (юго-западная половина короткого крыла)
VOLS = [
    dict(key='FB', r=(0.0, SF, 0.0, TF), n=11, terrace=True),      # угловой блок
    dict(key='T', r=(SF, ST1, 0.0, WL), n=20),                     # башня
    dict(key='NS', r=(ST1, SL, 0.0, WL), n=15),                    # северо-восточная секция
    dict(key='SO', r=(0.0, SO, TF, TL), n=9, terrace=True),        # серый корпус короткого крыла
    dict(key='SIa', r=(SO, WS, TF, TL), n=11, terrace=True),       # уступ короткого крыла со стороны двора
    dict(key='SIb', r=(SF, WS, WL, TF), n=11, terrace=True),       # вставка между башней и коротким крылом
]

# ---- дом 5 (way/1290954329): третье крыло «П» вдоль вул. Моссаковського. В OSM — отдельный контур без этажности,
# примыкает к торцу короткого крыла (зазор ~1 м — неточность контуров) и почти параллелен длинному крылу (~1°).
# Строится прямоугольником в тех же осях: от линии юго-западного фасада до северо-восточного конца контура.
_H5 = np.array([[np.dot(np.array(p) - _O - P_C, EA), np.dot(np.array(p) - _O - P_C, EB)]
                for p in SITE['near']['way/1290954329']['pts'][:-1]])
S5 = float(np.mean([st[0] for st in _H5 if st[0] > SL / 2]))                  # ~63.2
W5 = float(np.mean([np.ptp(_H5[:, 1][_H5[:, 0] > SL / 2]), np.ptp(_H5[:, 1][_H5[:, 0] < 0])]))   # ~15.2
NODE5 = 'IQ_House5'
VOLS.append(dict(key='H5', r=(0.0, S5, TL, TL + W5), n=11, terrace=True, node=NODE5))

F0 = gmax(seg_pts(XY((0, 0)), XY((0, TL)))) + 0.1   # пол первого этажа — у верхней отметки вдоль юго-западного фасада
Z_GMIN = gmin(np.vstack([seg_pts(XY(_ST[i]), XY(_ST[(i + 1) % _NV])) for i in range(_NV)]))


def zf(k):
    """Отметка пола этажа k (1..n; n+1 — кровля)."""
    return F0 if k <= 1 else F0 + LG + (k - 2) * FH


def vol_at(st):
    s, t = st
    for V in VOLS:
        s0, s1, t0, t1 = V['r']
        if s0 - 1e-6 <= s <= s1 + 1e-6 and t0 - 1e-6 <= t <= t1 + 1e-6:
            return V
    return None


def n_at(st):
    V = vol_at(st)
    return V['n'] if V else 0


# ============================================================================ текстуры
def canvas(wm, hm, col):
    W_, H_ = int(round(wm * PPM)), int(round(hm * PPM))
    return np.ones((H_, W_, 3), np.float32) * np.array(col, np.float32)


def rect(a, x0, y0, x1, y1, col, alpha=1.0):
    """Прямоугольник в метрах (y — от верха клетки вниз)."""
    X0, Y0 = int(round(x0 * PPM)), int(round(y0 * PPM))
    X1, Y1 = max(X0 + 1, int(round(x1 * PPM))), max(Y0 + 1, int(round(y1 * PPM)))
    X0, Y0 = max(0, X0), max(0, Y0)
    a[Y0:Y1, X0:X1] = a[Y0:Y1, X0:X1] * (1 - alpha) + np.array(col, np.float32) * alpha


def noise(a, rng, amp=3.0):
    a += rng.normal(0, amp, a.shape[:2])[..., None]
    return a


def to_img(a):
    return Image.fromarray(np.clip(a, 0, 255).astype(np.uint8))


# цвета облицовки (sRGB, по фото 1 с поправкой на тёплый свет)
CLAD = {'W': (232, 232, 227), 'B': (88, 110, 204), 'O': (236, 130, 78), 'G': (140, 134, 134),
        'R': (210, 90, 68), 'D': (96, 96, 102)}        # R, D — красные и тёмно-серые пластины во дворе (фото с горкой)
C_PVC = (242, 242, 240)      # белые рамы окон
C_CROWN = (54, 94, 204)      # синяя надстройка (котельная)
C_FRAME = (58, 60, 64)       # тёмные рамы витрин
C_STONE = (172, 170, 166)    # облицовка первого этажа


def glass(a, x0, y0, x1, y1, rng, kind=None):
    """Стекло: отражение неба сверху вниз, иногда шторы."""
    X0, Y0, X1, Y1 = [int(round(t * PPM)) for t in (x0, y0, x1, y1)]
    X0, Y0 = max(0, X0), max(0, Y0)
    h, w = Y1 - Y0, X1 - X0
    if h <= 0 or w <= 0:
        return
    kind = kind or rng.choice(['sky', 'sky', 'sky', 'dark', 'curt', 'sky', 'dark'])
    t = np.linspace(0, 1, h)[:, None, None]
    top, bot = {'sky': ((152, 170, 190), (88, 104, 124)), 'dark': ((96, 108, 122), (56, 64, 76)),
                'curt': ((176, 174, 168), (144, 142, 136))}[kind]
    g = np.array(top, np.float32) * (1 - t) + np.array(bot, np.float32) * t
    g = np.broadcast_to(g, (h, w, 3)).copy() * rng.uniform(0.9, 1.08)
    if kind == 'curt':
        xx = np.arange(w)[None, :, None]
        g *= 1 + 0.05 * np.sin(xx / max(2.0, 0.12 * PPM) * 6.28)
    a[Y0:Y1, X0:X1] = g


def window(a, x0, y0, x1, y1, rng, mull=None, transom=None, fw=0.07, col=C_PVC, reveal=True):
    """Окно: тень откоса, белая рама fw, стекло, импосты через mull м, фрамуга на transom м от верха."""
    if reveal:
        rect(a, x0 - 0.05, y0 - 0.05, x1 + 0.05, y1 + 0.02, (120, 120, 122), 0.35)
    rect(a, x0, y0, x1, y1, col)
    glass(a, x0 + fw, y0 + fw, x1 - fw, y1 - fw, rng)
    if mull:
        n = max(1, int(round((x1 - x0) / mull)))
        for i in range(1, n):
            x = x0 + (x1 - x0) * i / n
            rect(a, x - fw / 2, y0, x + fw / 2, y1, col)
    if transom:
        rect(a, x0, y0 + transom - fw / 2, x1, y0 + transom + fw / 2, col)


def clad(c, wm, hm, rng):
    """Облицовка вентфасада: плиты ~1 × 0.55 м со швами."""
    a = canvas(wm, hm, CLAD[c])
    noise(a, rng, 2.0)
    for y in np.arange(hm / 6, hm - 0.01, hm / 6):
        rect(a, 0, y, wm, y + 0.015, (0, 0, 0), 0.07)
    for x in np.arange(wm / 3, wm - 0.01, wm / 3):
        rect(a, x, 0, x + 0.015, hm, (0, 0, 0), 0.07)
    return a


# стёкла клеток для ночного режима: имя клетки -> [(x0, y0, x1, y1) м внутри клетки]
GLASS = {}


def surround(a, c, x0, y0, x1, y1):
    """Серая облицовка: окна в белом обрамлении (фото 1, серый корпус)."""
    if c == 'G':
        rect(a, x0 - 0.16, y0 - 0.16, x1 + 0.16, y1 + 0.16, (226, 224, 220))


def t_win(key, c, v, seed):
    """Колонка окон: v0 — окно 1.55 м, v1 — два узких, v2 — окно в пол с французским ограждением."""
    rng = np.random.default_rng(seed)
    a = clad(c, BW, FH, rng)
    if v == 0:
        w = [(0.78, 2.33)]
        yy = (0.72, 2.45)
    elif v == 1:
        w = [(0.42, 1.27), (1.83, 2.68)]
        yy = (0.72, 2.45)
    else:
        w = [(0.9, 2.2)]
        yy = (0.36, FH - 0.08)
    for x0, x1 in w:
        surround(a, c, x0, yy[0], x1, yy[1])
    for x0, x1 in w:
        window(a, x0, yy[0], x1, yy[1], rng, mull=0.75, transom=0.5)
        if v == 2:
            rect(a, x0 + 0.05, yy[1] - 1.0, x1 - 0.05, yy[1] - 0.05, (176, 192, 196), 0.35)
            rect(a, x0 + 0.05, yy[1] - 1.05, x1 - 0.05, yy[1] - 0.98, (150, 150, 152))
        else:
            rect(a, x0 - 0.05, yy[1], x1 + 0.05, yy[1] + 0.06, (200, 200, 198))   # отлив
    GLASS[key] = [(x0 + 0.07, yy[0] + 0.07, x1 - 0.07, yy[1] - 0.07) for x0, x1 in w]
    return to_img(a)


def t_bal(key, c, v, seed):
    """Стена за балконом: дверь в пол и окно (ограждение — геометрия)."""
    rng = np.random.default_rng(seed)
    a = clad(c, BW, FH, rng)
    d = (0.32, 1.22) if v == 0 else (BW - 1.22, BW - 0.32)
    w = (1.55, 2.8) if v == 0 else (0.3, 1.55)
    surround(a, c, d[0], 0.4, d[1], FH)
    surround(a, c, w[0], 0.72, w[1], 2.35)
    window(a, d[0], 0.4, d[1], FH - 0.02, rng, transom=0.5)
    window(a, w[0], 0.72, w[1], 2.35, rng, mull=0.65, transom=0.5)
    GLASS[key] = [(d[0] + 0.07, 0.47, d[1] - 0.07, FH - 0.09), (w[0] + 0.07, 0.79, w[1] - 0.07, 2.28)]
    return to_img(a)


def t_blank(c, seed):
    return to_img(clad(c, BW, FH, np.random.default_rng(seed)))


def t_lobby(key, seed, door=False):
    """Первый этаж вне витрин: светло-серый камень, высокое окно или остеклённый вход."""
    rng = np.random.default_rng(seed)
    a = canvas(BW, LG, C_STONE)
    noise(a, rng, 3)
    for y in np.arange(0.6, LG, 0.6):
        rect(a, 0, y, BW, y + 0.014, (0, 0, 0), 0.1)
    if door:
        rect(a, 0.35, 0.9, BW - 0.35, LG, C_FRAME)
        glass(a, 0.43, 0.98, BW - 0.43, LG, rng, 'dark')
        rect(a, BW / 2 - 0.04, 1.7, BW / 2 + 0.04, LG, C_FRAME)
        rect(a, 0.35, 1.65, BW - 0.35, 1.72, C_FRAME)
        GLASS[key] = [(0.43, 0.98, BW - 0.43, LG)]
    else:
        window(a, 0.55, 0.9, BW - 0.55, 3.35, rng, mull=0.7, transom=0.55, col=(92, 94, 98))
        GLASS[key] = [(0.62, 0.97, BW - 0.62, 3.28)]
    return to_img(a)


def t_shop(key, seed, door=False):
    """Витрина первого этажа углового блока: тёмные рамы, стекло, свет внутри."""
    rng = np.random.default_rng(seed)
    a = canvas(BW, LG, C_FRAME)
    t = np.linspace(0, 1, int(round((LG - 1.2) * PPM)))[:, None, None]
    Y0 = int(round(1.15 * PPM))
    warm = np.array((200, 176, 136), np.float32) * (1 - t) + np.array((118, 100, 82), np.float32) * t
    reflect = np.array((140, 152, 164), np.float32)
    g = np.broadcast_to(warm * 0.5 + reflect * 0.5, (len(t), a.shape[1], 3)).copy() * rng.uniform(0.85, 1.1)
    a[Y0:Y0 + len(t)] = g[:a.shape[0] - Y0]
    glass(a, 0.06, 0.12, BW - 0.06, 1.08, rng, 'dark')
    for _ in range(8):
        px, py = rng.uniform(0.2, BW - 0.6), rng.uniform(1.9, LG - 0.6)
        rect(a, px, py, px + rng.uniform(0.15, 0.5), py + rng.uniform(0.2, 0.6), tuple(rng.integers(60, 200, 3)), 0.3)
    for x in (0.0, BW / 2, BW):
        rect(a, x - 0.04, 0, x + 0.04, LG, C_FRAME)
    rect(a, 0, 1.08, BW, 1.16, C_FRAME)
    if door:
        rect(a, BW / 2 - 0.85, LG - 2.4, BW / 2 + 0.85, LG, (50, 50, 54))
        glass(a, BW / 2 - 0.78, LG - 2.33, BW / 2 - 0.04, LG, rng, 'dark')
        glass(a, BW / 2 + 0.04, LG - 2.33, BW / 2 + 0.78, LG, rng, 'dark')
    GLASS[key] = [(0.05, 0.12, BW - 0.05, LG)]
    return to_img(a)


def t_colon(key, seed):
    """Первый этаж серого корпуса: тёмная глубокая галерея за колоннами (фото 1, под синим поясом)."""
    rng = np.random.default_rng(seed)
    a = canvas(BW, LG, (70, 70, 74))
    noise(a, rng, 2)
    rect(a, 0, 0, 0.5, LG, (150, 148, 146))
    rect(a, 0.5, 0, 0.62, LG, (40, 40, 42))
    glass(a, 0.85, 0.5, BW - 0.2, LG - 0.05, rng, 'dark')
    rect(a, 0.85, 1.2, BW - 0.2, 1.26, (44, 44, 48))
    GLASS[key] = [(0.85, 0.5, BW - 0.2, LG - 0.05)]
    return to_img(a)


def t_crown(key, seed):
    """Большое окно синей надстройки: частая сетка белых импостов (фото 1)."""
    rng = np.random.default_rng(seed)
    a = canvas(BW, FH, C_CROWN)
    noise(a, rng, 2)
    rect(a, 0.15, 0.3, BW - 0.15, FH - 0.3, (226, 228, 230))
    glass(a, 0.22, 0.37, BW - 0.22, FH - 0.37, rng, 'dark')
    for x in np.linspace(0.22, BW - 0.22, 7)[1:-1]:
        rect(a, x - 0.03, 0.37, x + 0.03, FH - 0.37, (226, 228, 230))
    rect(a, 0.22, 1.3, BW - 0.22, 1.36, (226, 228, 230))
    GLASS[key] = [(0.22, 0.37, BW - 0.22, FH - 0.37)]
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


FACADE = Atlas('facade', 2048, 2048)     # облицовка с окнами, первый этаж (матовый)
GLASSY = Atlas('glassy', 1024, 1024)     # витрины, галерея, окно надстройки (блестящий)
CELLS = {}
ATLAS = {'facade': FACADE, 'glassy': GLASSY}
NWV = 3                                  # вариантов колонки окон


def build_atlases():
    for ci, c in enumerate('WBOGRD'):
        for v in range(NWV):
            FACADE.add('w%s%d' % (c, v), t_win('w%s%d' % (c, v), c, v, 100 + ci * 10 + v), BW, FH)
        for v in range(2):
            FACADE.add('b%s%d' % (c, v), t_bal('b%s%d' % (c, v), c, v, 200 + ci * 10 + v), BW, FH)
        FACADE.add('x%s' % c, t_blank(c, 300 + ci), BW, FH)
    for v in range(2):
        FACADE.add('lob%d' % v, t_lobby('lob%d' % v, 400 + v), BW, LG)
        GLASSY.add('shop%d' % v, t_shop('shop%d' % v, 500 + v), BW, LG)
        GLASSY.add('colon%d' % v, t_colon('colon%d' % v, 520 + v), BW, LG)
    FACADE.add('lobd', t_lobby('lobd', 410, door=True), BW, LG)
    GLASSY.add('shopd', t_shop('shopd', 510, door=True), BW, LG)
    GLASSY.add('crown', t_crown('crown', 600), BW, FH)
    img = Image.new('RGB', (int(BW * PPM), int(FH * PPM)), C_CROWN)
    FACADE.add('xC', img, BW, FH)
    for A in (FACADE, GLASSY):
        A.pack()
        CELLS.update(A.cells)


# ============================================================================ геометрия
class Group:
    """Треугольники одного узла glTF по материалам (координаты Z-up); seed — номер окна (_WINSEED)."""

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


def v3(p2, z):
    return np.array([p2[0], p2[1], z], float)


def tface(g, col, p0, p1, z0, z1, m='trim', toward=None):
    """Однотонная вертикальная полоса p0-p1: лицом наружу при обходе против часовой или к точке toward."""
    p0, p1 = np.asarray(p0, float), np.asarray(p1, float)
    d = unit(p1 - p0)
    nr = np.array([d[1], -d[0], 0]) if toward is None else np.array([*(np.asarray(toward) - (p0 + p1) / 2), 0])
    g.quad(m, [v3(p0, z0), v3(p1, z0), v3(p1, z1), v3(p0, z1)], NOUV, lin(col), nref=nr)


def flat(g, m, poly, zf_, up=True, col=(255, 255, 255)):
    """Плоская грань по многоугольнику shapely."""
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
            g.tri(m, [v3(verts[a], zf_), v3(verts[b], zf_), v3(verts[c], zf_)], [(0, 0)] * 3, lin(col),
                  nref=UP if up else DOWN)


def slab(g, poly, z0, z1, col, top_col=None, bot_col=None, m='trim'):
    """Плита по многоугольнику (shapely): бока, верх и низ."""
    polys = [poly] if poly.geom_type == 'Polygon' else list(poly.geoms)
    for Pp in polys:
        if Pp.area < 1e-3:
            continue
        Pp = orient(Pp, 1.0)
        for ring in [Pp.exterior] + list(Pp.interiors):
            r = np.array(ring.coords)[:-1]
            for i in range(len(r)):
                tface(g, col, r[i], r[(i + 1) % len(r)], z0, z1, m)
        flat(g, m, Pp, z1, True, top_col or col)
        flat(g, m, Pp, z0, False, bot_col or col)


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


def cylinder(g, p, r, z0, z1, col, seg=10):
    c = lin(col)
    ang = np.linspace(0, 2 * np.pi, seg + 1)
    pts = [np.asarray(p) + r * np.array([math.cos(a), math.sin(a)]) for a in ang]
    for i in range(seg):
        a, b = pts[i], pts[i + 1]
        g.quad('trim', [v3(a, z0), v3(b, z0), v3(b, z1), v3(a, z1)], NOUV, c,
               nref=np.array([*((a + b) / 2 - p), 0]))
    flat(g, 'trim', Polygon(pts[:-1]), z1, True, col)


def glass_panel(g, a, b, z0, z1):
    g.quad('rail', [v3(a, z0), v3(b, z0), v3(b, z1), v3(a, z1)], NOUV, lin(C_RAIL))


def rail(g, pts, z, h=1.05):
    """Ограждение по ломаной: стекло и поручень."""
    pts = [np.asarray(p, float) for p in pts]
    for i in range(len(pts) - 1):
        a, b = pts[i], pts[i + 1]
        glass_panel(g, a, b, z, z + h)
        tube(g, v3(a, z + h), v3(b, z + h), 0.06, C_HAND)


# ---- цвета однотонных деталей (sRGB)
C_SLAB = (236, 236, 232)     # белые плиты балконов, рамы-перголы
C_RAIL = (196, 208, 212)     # стекло ограждений
C_HAND = (170, 172, 174)     # поручни (светлый металл)
C_ROOF = (116, 116, 114)
C_DECK = (178, 174, 168)     # плитка террас
C_PLINTH = (110, 108, 106)
C_STEEL = (198, 200, 204)    # трубы котельной
C_GROUND = (128, 126, 122)
C_CANOPY = (74, 98, 196)     # синий пояс-козырёк


# ============================================================================ раскладка фасадов
# Раскладка цвета (по словам пользователя и фото): снаружи — горизонтальные синие и оранжевые пояса и вставки
# (фото 1 и 2018: оранжевый пояс над витринами, синие вставки углового блока, синий пояс башни, оранжевый верх
# башни), во дворе — высокие вертикальные полосы: синие рамы колонок лоджий, красные и тёмно-серые пластины
# (фото с горкой). Где пояс и полоса на невидимых фасадах — оценка.
COURT = {('T', 'NW'), ('NS', 'NW'), ('SIa', 'NE'), ('SIb', 'NE'), ('H5', 'SE')}
# дворовые вертикали: фасад -> {колонка: цвет}; синие колонки — лоджии с синими плитами («рамы»)
STRIPES = {
    ('T', 'NW'): {0: 'R', 1: 'R', 2: 'B', 5: 'D', 6: 'B'},
    ('NS', 'NW'): {1: 'B', 4: 'D', 5: 'D', 7: 'B', 8: 'R', 9: 'R', 11: 'B', 14: 'D'},
    ('SIa', 'NE'): {1: 'B', 4: 'R', 5: 'R', 6: 'B'},
    ('SIb', 'NE'): {1: 'B'},
    ('H5', 'SE'): {8: 'B', 10: 'R', 11: 'R', 13: 'B', 15: 'D', 16: 'D', 18: 'B'},
    ('H5', 'SW'): {0: 'R', 2: 'B', 3: 'B'},          # торец дома 5 к общежитию: так на фото 2018
}
# наружные горизонтальные пояса: фасад -> [(колонки i0..i1, этажи k0..k1, цвет)], позже — поверх
BANDS = {
    ('FB', 'SW'): [(2, 7, 2, 2, 'O'), (2, 6, 5, 6, 'B'), (0, 3, 10, 11, 'O')],
    ('FB', 'SE'): [(0, 3, 2, 2, 'O'), (0, 1, 5, 6, 'B')],
    ('T', 'SW'): [(2, 4, 13, 20, 'O')],
    ('T', 'SE'): [(0, 7, 9, 10, 'B'), (0, 4, 13, 14, 'B'), (2, 7, 17, 18, 'O')],
    ('T', 'NE'): [(0, 5, 17, 18, 'O')],
    ('NS', 'SE'): [(0, 7, 9, 10, 'B'), (3, 12, 5, 6, 'B'), (6, 14, 12, 13, 'O')],
    ('NS', 'NE'): [(0, 5, 5, 6, 'B'), (0, 5, 12, 13, 'O')],
    ('SIa', 'SW'): [(1, 5, 10, 11, 'O')],
    ('H5', 'NW'): [(0, 19, 2, 2, 'O'), (2, 8, 5, 6, 'B'), (12, 17, 8, 9, 'B'), (0, 5, 10, 11, 'O')],
    ('H5', 'NE'): [(0, 4, 5, 6, 'B'), (0, 4, 9, 10, 'O')],
}
BALC = {                                              # наружные колонки балконов (фото 1; остальное — оценка)
    ('T', 'SW'): (0, 3), ('T', 'SE'): (2,), ('FB', 'SW'): (7,), ('FB', 'SE'): (2,), ('SO', 'SW'): (2, 5),
    ('NS', 'SE'): (1, 9, 13), ('H5', 'NW'): (4, 10, 15),
}


def style(key, side, i, N, k):
    """Клетка типового этажа: (цвет, тип). Цвет W/B/O/G/R/D, тип w — окна, b — балкон с выносной плитой.
    Колонки i считаются слева направо при взгляде снаружи."""
    c = 'G' if key == 'SO' else 'W'
    t = 'b' if i in BALC.get((key, side), ()) and k >= 3 else 'w'
    for i0, i1, k0, k1, col in BANDS.get((key, side), ()):
        if i0 <= i <= i1 and k0 <= k <= k1:
            c = col
    col = STRIPES.get((key, side), {}).get(i)
    if col:
        c = col
        if col == 'B' and (key, side) in COURT:
            t = 'b'                                   # синие рамы — колонки лоджий
    return c, t


def ground_cell(key, side, i, N):
    if key == 'FB':
        return 'shopd' if (side == 'SW' and i == 3) or (side == 'SE' and i == 1) else 'shop%d' % (i % 2)
    if key == 'SO' and side == 'SW':
        return 'colon%d' % (i % 2)
    return 'lobd' if i % 5 == 2 else 'lob%d' % (i % 2)


def cell_name(key, side, i, N, k):
    if k == 1:
        return ground_cell(key, side, i, N)
    c, t = style(key, side, i, N, k)
    if t == 'b':
        return 'b%s%d' % (c, (i + k) % 2 if i not in (0, N - 1) else (0 if i == 0 else 1))
    h = int((k * 7 + i * 3 + len(key) * 5) % 10)       # окно 1.55 м чаще, два узких — редко (фото 1)
    return 'w%s%d' % (c, 0 if h < 6 else (2 if h < 9 else 1))
# ============================================================================ стены
WIN_SEQ = [0]


def win_seed(i, j):
    """Номер клетки фасада (столбец i, ряд j текущей стены) — целое, точно представимое во float32."""
    return float((WIN_SEQ[0] * 1009 + i * 37 + j * 3) % 999983)


def side_list(V):
    s0, s1, t0, t1 = V['r']
    cs = [(s0, t0), (s1, t0), (s1, t1), (s0, t1)]
    for q, nm in enumerate(('SE', 'NE', 'NW', 'SW')):
        yield nm, np.array(cs[q], float), np.array(cs[(q + 1) % 4], float)


def cells_wall(g, a, b, ua, ub, N, rows, pick, balc=None):
    """Стена стороны a-b (в (s, t); a слева снаружи), участок ua..ub; N равных колонок на всю сторону.
    rows — [(k, z0, z1)]; pick(i, k) -> имя клетки. Клетки типа «балкон» записываются в balc."""
    L = float(np.linalg.norm(b - a))
    d = (b - a) / L
    nst = np.array([d[1], -d[0]])
    nxy = EA * nst[0] + EB * nst[1]
    nref = np.array([nxy[0], nxy[1], 0.0])
    cw = L / N
    WIN_SEQ[0] += 1
    for i in range(N):
        sa, sb = max(ua, i * cw), min(ub, (i + 1) * cw)
        if sb - sa < 1e-3:
            continue
        fu0, fu1 = (sa - i * cw) / cw, (sb - i * cw) / cw
        pa, pb = XY(a + d * sa), XY(a + d * sb)
        for k, z0, z1 in rows:
            name = pick(i, k)
            if not name:
                continue
            A = ATLAS[CELLS[name]['atlas']]
            g.quad(A.name, [v3(pa, z0), v3(pb, z0), v3(pb, z1), v3(pa, z1)],
                   [A.uv(name, fu0, 1), A.uv(name, fu1, 1), A.uv(name, fu1, 0), A.uv(name, fu0, 0)],
                   seed=win_seed(i, k), nref=nref)
            if balc is not None and name[0] == 'b' and fu0 < 1e-6 and fu1 > 1 - 1e-6:
                balc.append((g, pa, pb, nxy, k, name[1]))


def build_volumes(groups):
    """Стены объёмов: только там, где сосед ниже (сверху над соседом) или снаружи (до земли)."""
    balc, tops = [], []
    for V in VOLS:
        n = V['n']
        g = groups[V.get('node', NODE)]
        for side, a, b in side_list(V):
            L = float(np.linalg.norm(b - a))
            d = (b - a) / L
            nst = np.array([d[1], -d[0]])
            N = max(1, int(round(L / BW)))
            cuts = {0.0, L}
            for W in VOLS:
                s0, s1, t0, t1 = W['r']
                for st in ((s0, t0), (s1, t0), (s1, t1), (s0, t1)):
                    u = float(np.dot(np.array(st) - a, d))
                    if 1e-3 < u < L - 1e-3 and abs(float(np.dot(np.array(st) - a, nst))) < 1e-3:
                        cuts.add(u)
            cuts = sorted(cuts)
            for ua, ub in zip(cuts[:-1], cuts[1:]):
                mid = a + d * (ua + ub) / 2
                m = n_at(mid + nst * 0.3)
                if m >= n:
                    continue
                rows = [(k, zf(k), zf(k + 1)) for k in range(m + 1, n + 1)]
                key = V['key']
                cells_wall(g, a, b, ua, ub, N, rows,
                           lambda i, k, key=key, side=side, N=N: cell_name(key, side, i, N, k), balc)
                pa, pb = XY(a + d * ua), XY(a + d * ub)
                if m == 0:                                  # цоколь, где рельеф ниже пола
                    zb = gmin(seg_pts(pa, pb, 0.5)) - 0.4
                    if zb < F0:
                        tface(g, C_PLINTH, pa, pb, zb, F0)
                tops.append(dict(g=g, V=V, side=side, pa=pa, pb=pb, n=nst, a=a, d=d, ua=ua, ub=ub, N=N, L=L))
    return balc, tops


def build_balconies(balc):
    """Выносные плиты с белой кромкой и стеклянные ограждения; над верхним балконом колонки — козырёк."""
    have = {(round(pa[0], 2), round(pa[1], 2), k) for g, pa, pb, nxy, k, c in balc}
    for g, pa, pb, nxy, k, c in balc:
        if k < 2:
            continue
        d = unit(pb - pa)
        a0, b0 = pa + d * 0.1, pb - d * 0.1
        a1, b1 = a0 + nxy * BD, b0 + nxy * BD
        z = zf(k)
        pg = Polygon([a0, b0, b1, a1])
        col = C_SLAB if c == 'W' else CLAD[c]          # плиты цветных колонок — в цвет («рамы» во дворе)
        slab(g, pg, z - 0.18, z + 0.04, col, top_col=(188, 186, 182))
        rail(g, [a0 + nxy * 0.02, a1, b1, b0 + nxy * 0.02], z + 0.04)
        if (round(pa[0], 2), round(pa[1], 2), k + 1) not in have:
            slab(g, pg, zf(k + 1) - 0.18, zf(k + 1) + 0.04, col, top_col=(188, 186, 182))


def parapet_col(key):
    return CLAD['G'] if key == 'SO' else CLAD['W']


def build_roofs(groups, tops):
    """Кровли: плоские у башни и секции 15 эт., террасы с перголами у остальных; парапеты по открытым краям."""
    for V in VOLS:
        g = groups[V.get('node', NODE)]
        zr = zf(V['n'] + 1)
        s0, s1, t0, t1 = V['r']
        flat(g, 'trim', poly_st(s0, s1, t0, t1), zr, True, C_DECK if V.get('terrace') else C_ROOF)
    for e in tops:
        g, V, pa, pb = e['g'], e['V'], e['pa'], e['pb']
        zr = zf(V['n'] + 1)
        nxy = EA * e['n'][0] + EB * e['n'][1]
        ia, ib = pa - nxy * 0.3, pb - nxy * 0.3
        hp = HP_T if V.get('terrace') else HP
        col = parapet_col(V['key'])
        tface(g, col, pa, pb, zr, zr + hp)
        tface(g, col, ia, ib, zr, zr + hp, toward=(ia + ib) / 2 - nxy)
        g.quad('trim', [v3(pa, zr + hp), v3(pb, zr + hp), v3(ib, zr + hp), v3(ia, zr + hp)], NOUV, lin(col), nref=UP)
        if V.get('terrace'):
            rail(g, [ia + nxy * 0.15, ib + nxy * 0.15], zr + hp, 1.0)
            build_pergola(g, e, zr)


def build_pergola(g, e, zr):
    """Белые рамы-перголы по краю террасы (фото 1: угловой блок и уступы короткого крыла)."""
    a, d, nst = e['a'], e['d'], e['n']
    cw = e['L'] / e['N']
    us = sorted({e['ua'], e['ub']} | {i * cw for i in range(e['N'] + 1) if e['ua'] + 0.5 < i * cw < e['ub'] - 0.5})
    zt = zr + PERG_H
    o_out, o_in = -0.55, -3.0
    pts_o = [XY(a + d * u + nst * o_out) for u in us]
    pts_i = [XY(a + d * u + nst * o_in) for u in us]
    for po, pi in zip(pts_o, pts_i):
        tube(g, v3(po, zr), v3(po, zt), 0.28, C_SLAB)
        tube(g, v3(pi, zr), v3(pi, zt), 0.28, C_SLAB)
        tube(g, v3(po, zt - 0.2), v3(pi, zt - 0.2), 0.4, C_SLAB)
    tube(g, v3(pts_o[0], zt - 0.2), v3(pts_o[-1], zt - 0.2), 0.4, C_SLAB)
    tube(g, v3(pts_i[0], zt - 0.2), v3(pts_i[-1], zt - 0.2), 0.4, C_SLAB)


def box_cells(g, s0, s1, t0, t1, z0, rows, pick, cap_col, cap=0.4):
    """Надстройка на кровле: стены из клеток (rows рядов по FH) и плоская крыша с бортиком."""
    V = dict(r=(s0, s1, t0, t1))
    for side, a, b in side_list(V):
        L = float(np.linalg.norm(b - a))
        N = max(1, int(round(L / BW)))
        cells_wall(g, a, b, 0.0, L, N, [(j, z0 + j * FH, z0 + (j + 1) * FH) for j in range(rows)],
                   lambda i, j, side=side, N=N: pick(side, i, N, j))
    zt = z0 + rows * FH
    pg = poly_st(s0, s1, t0, t1)
    slab(g, pg.buffer(0.15, join_style=2).difference(pg.buffer(-0.25, join_style=2)), zt, zt + cap, cap_col)
    flat(g, 'trim', pg, zt, True, C_ROOF)


def build_tower_roof(g):
    """Синяя надстройка (крышная котельная, большое окно на юго-запад), белый выход на крышу, трубы."""
    zr = zf(20 + 1)

    def crown(side, i, N, j):
        return 'crown' if (side == 'SW' and j == 1 and 2 <= i <= 3) else 'xC'
    box_cells(g, SF + 3.0, ST1 - 3.0, 0.9, WL - 5.5, zr, 2, crown, C_CROWN)

    def lift(side, i, N, j):
        return 'wW%d' % (i % NWV) if side in ('SW', 'NW') else 'xW'
    box_cells(g, SF + 0.9, SF + 7.5, WL - 5.5, WL - 0.9, zr, 1, lift, CLAD['W'])
    for s, t in ((SF + 1.2, 2.0), (SF + 1.2, 3.6), (SF + 1.2, 5.2), (SF + 2.4, 7.5), (SF + 2.4, 9.0),
                 (SF + 9.0, WL - 4.5), (SF + 10.2, WL - 4.5)):
        cylinder(g, XY((s, t)), 0.32, zr, zr + 3.2, C_STEEL)
        cylinder(g, XY((s, t)), 0.4, zr + 3.2, zr + 3.5, (150, 152, 156))


def build_ns_roof(g):
    zr = zf(15 + 1)
    for s0, s1, t0, t1, h in ((55.0, 60.0, 6.0, 11.0, 3.0), (66.0, 69.0, 4.0, 7.0, 1.6), (44.0, 46.5, 11.0, 14.0, 1.6)):
        slab(g, poly_st(s0, s1, t0, t1), zr, zr + h, (150, 150, 148), top_col=C_ROOF)


def build_street(g):
    """Синий пояс-козырёк над первым этажом вдоль юго-западного фасада и угла, оранжевая стойка на углу."""
    z0, z1 = zf(2) - 0.55, zf(2) + 0.25
    runs = [((0.0, TL - 0.3), (0.0, 0.0)), ((0.0, 0.0), (SF, 0.0))]
    for a, b in runs:
        a, b = np.array(a), np.array(b)
        d = unit(b - a)
        nst = np.array([d[1], -d[0]])
        pg = Polygon([XY(a), XY(b), XY(b + nst * 1.5), XY(a + nst * 1.5)])
        slab(g, pg, z0, z1, C_CANOPY, bot_col=(214, 214, 210))
    corner = Polygon([XY((-0.9, -0.9)), XY((0.9, -0.9)), XY((0.9, 0.9)), XY((-0.9, 0.9))])
    slab(g, corner, F0 - 0.3, zf(3), CLAD['O'])


# ============================================================================ рельеф
def build_ground(g):
    """Рельеф вокруг (для отдельного просмотра; на карте узел Ground скрывается)."""
    xs = _T['x0'] + np.arange(_TH.shape[1]) * _T['step'] - OX
    ys = _T['y0'] + np.arange(_TH.shape[0]) * _T['step'] - OY
    Z = _TH - OZ - 0.03
    col = lin(C_GROUND)
    for j in range(len(ys) - 1):
        for i in range(len(xs) - 1):
            Pq = [(xs[i], ys[j], Z[j, i]), (xs[i + 1], ys[j], Z[j, i + 1]), (xs[i + 1], ys[j + 1], Z[j + 1, i + 1]),
                  (xs[i], ys[j + 1], Z[j + 1, i])]
            g.quad('trim', Pq, NOUV, col, nref=UP)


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
    'facade': dict(atlas=FACADE, rough=0.8, metal=0.0),
    'glassy': dict(atlas=GLASSY, rough=0.3, metal=0.35),
    'trim': dict(color=(255, 255, 255), rough=0.7, metal=0.0, vcol=True),
    'rail': dict(color=(255, 255, 255), rough=0.15, metal=0.2, vcol=True, alpha=0.4),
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
        gm = {"name": m, "pbrMetallicRoughness": pbr}
        if 'atlas' in d:
            buf = io.BytesIO()
            d['atlas'].img.save(buf, 'JPEG', quality=90, optimize=True)
            images.append({"bufferView": push(buf.getvalue()), "mimeType": "image/jpeg", "name": m})
            textures.append({"sampler": 0, "source": len(images) - 1})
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
            if 'atlas' in MATS[m]:
                attrs.append(("TEXCOORD_0", uv, "VEC2"))
                # номер клетки фасада: ночью окно горит целиком (viewer/night.js)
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
    gltf = {"asset": {"version": "2.0", "generator": "build_iq_house.py"},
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
    order = [NODE, NODE5, 'Ground']
    groups = {k: Group(k) for k in order}
    g = groups[NODE]
    balc, tops = build_volumes(groups)
    build_balconies(balc)
    build_roofs(groups, tops)
    build_tower_roof(g)
    build_ns_roof(g)
    build_street(g)
    build_ground(groups['Ground'])
    size = write_glb([groups[k] for k in order], OUT, {
        "units": "m", "up": "Y", "north": "-Z",
        "origin": "центр контура OSM way/1221527240 и минимальная отметка рельефа под его вершинами (см. site.json)",
        "site_origin_scene_m": SITE['origin'],
        "optional": "Ground — рельеф участка из site.json, для отдельного просмотра; на карте скрыт",
        "night": {"window_uv": night_rects(), "window_kind": "res", "window_attr": True},
    })
    zmax = max(np.concatenate(g.prims[m][0]).reshape(-1, 3)[:, 2].max() for m in g.prims)
    print('дом 5: %.1f × %.1f м, %d эт., кровля %.1f м над z0' % (S5, W5, 11, zf(12)))
    print('%s: %.0f KB; треугольников: %s; атласы: facade %dx%d, glassy %dx%d; окон в атласах: %s' % (
        OUT.name, size / 1024, {k: groups[k].ntris() for k in order}, FACADE.W, FACADE.H, GLASSY.W, GLASSY.H,
        {k: len(v) for k, v in night_rects().items()}))
    print('«Г»: длинное крыло %.1f × %.1f м, короткое %.1f × %.1f м; пол 1-го этажа %.2f (рельеф %.2f..%.2f); '
          'кровли: 9 эт. %.1f, 11 эт. %.1f, 15 эт. %.1f, 20 эт. %.1f; верх модели %.1f м над z0 (%.1f над полом)' % (
              SL, WL, TL, WS, F0, Z_GMIN, gmax(_FP), zf(10), zf(12), zf(16), zf(21), zmax, zmax - F0))
    if '--textures' in sys.argv:
        (HERE / 'preview').mkdir(exist_ok=True)
        FACADE.img.save(HERE / 'preview' / 'atlas_facade.jpg', quality=90)
        GLASSY.img.save(HERE / 'preview' / 'atlas_glassy.jpg', quality=90)


if __name__ == '__main__':
    main()
