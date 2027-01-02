"""
Генератор 3D-модели ЖК (БФК) «MAYAK» (вул. Січеславська Набережна, 53-А, Дніпро) — самого высокого здания города:
башня в 36 этажей на четырёхуровневом стилобате.

Запуск:  python build_mayak.py   ->  mayak.glb (glTF 2.0, метры, Y вверх, текстуры внутри)
         --textures  дополнительно сохраняет атласы в preview/
Нужны: numpy, pillow, shapely, mapbox_earcut. Данные карты — только site.json (см. extract_site.py).

Координаты при построении — как у карты: x восток, y север, z вверх; начало — центр контура здания из OSM
(way/1153608329), z = 0 — минимальная отметка рельефа под ним (северо-западный угол, у набережной).
Экспорт (x, y, z) -> (x, z, -y).

Башня строится в своих осях u, v (u — вдоль северного фасада на восток-северо-восток, азимут ~75°; v — на
север-северо-запад), начало — юго-западный угол квадрата башни OSM (way/1498161813, ~32.7 × 32.5 м, с вырезом
на юго-западе ~5.9 × 9.3 м).

Что по фото (buildings/mayak/*.png; река к северу, фото 1, 3 и «вид с набережной» сняты с северо-востока):
  * высокий корпус T (восточная часть башни): серые металлические кассеты с «шахматными» окнами — окна
    соседних этажей сдвинуты на полмодуля, грани кассет с изломом;
  * косой верх: кровля T — наклонная плоскость, выше всего северо-восточный угол; верхние этажи срезаны
    уступами, над ними глухие кассеты (парапет), по кромкам — ограждение кровли;
  * северный фасад T — красный кирпич: у северо-восточного угла столбец узких окон, посередине щель, у
    западного края — колонна балконов с V-образными в плане плитами и тёмными ограждениями (до верха низкого
    корпуса), выше — глухая кладка;
  * низкий корпус S («отдельный слой сбоку», западная часть башни): те же серые кассеты, верх — конёк
    (на северном фасаде верх поднимается от T и спадает к западу), выступает к северу перед кирпичом T;
    его открытый восточный торец — кирпичный (фото 4: кирпичная полоса с балконами на краю);
  * стилобат — тёмно-красный кирпич; на север и восток (к набережной и под башней) — «стол»: кирпичный
    навес-пояс 13.6..17 м на кирпичных колоннах, за ними утопленные витражи и кирпичные стены с окнами;
    по краю кровли — стеклянное ограждение, на кровле — двор (газоны, площадка).
Оценки (нет в OSM и чертежей): высоты (127 м по общедоступным данным, а не по документации), этажность
корпусов (T — 32 этажа над стилобатом, S — 25 полных), уклоны кровель, раскладка T/S в плане и глубина
кирпичной ниши, состав фасадов стилобата; южный и западный фасады стилобата на фото не видны.
"""
import io
import json
import math
import struct
import sys
from pathlib import Path

import mapbox_earcut as earcut
import numpy as np
from PIL import Image, ImageDraw
from shapely.geometry import Point, Polygon, box
from shapely.geometry.polygon import orient

HERE = Path(__file__).parent
OUT = HERE / 'mayak.glb'
SITE = json.loads((HERE / 'site.json').read_text(encoding='utf-8'))
OX, OY, OZ = SITE['origin']['x'], SITE['origin']['y'], SITE['origin']['z']
ROOT = 'ZhK_Mayak'
PPM = 100                    # пикселей на метр в атласах

# ---- высоты (оценка: 127 м — общая высота по открытым данным; 4 уровня стилобата + 32 этажа башни)
Z_POD = 17.0                 # кровля стилобата (двор на кровле), низ жилых этажей башни
Z_CAN = 13.6                 # низ кирпичного пояса-навеса
LV = 4.5                     # уровень стилобата
FH = 3.3                     # жилой этаж
NF_T = 32                    # этажей T над стилобатом (всего 36)
PAR = 1.2                    # парапет над линией кровли
RAIL = 1.3                   # ограждение кровли над парапетом
ZT_NE = Z_POD + NF_T * FH + 3.0     # линия кровли T у северо-восточного угла: 125.6
AT, BT = 0.80, 0.35          # уклоны кровли T: вниз к западу и к югу
ZS_R, UR = Z_POD + 25 * FH + 5.5, 6.8   # конёк S: 105.0 на u = 6.8 (2/3 ширины S от T)
AS_E, AS_W = 0.30, 0.60      # уклоны S к востоку и к западу от конька
US = 20.5                    # граница S / T по u: T ~12 м (кирпичная треть северного фасада на фото)
NICHE = 2.5                  # кирпичный фасад T утоплен относительно северной линии S
CAN_IN = 4.5                 # утопленный фасад под навесом


def unit(v):
    v = np.asarray(v, float)
    return v / max(np.linalg.norm(v), 1e-12)


def lin(c):
    """sRGB 0..255 -> линейный 0..1."""
    c = np.asarray(c, float) / 255.0
    return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)


# ============================================================================ оси башни и контуры
_T = SITE['terrain']
_TH = np.array(_T['h'])
_O = np.array([OX, OY])
_TW = np.array(SITE['parts']['tower'])[:-1] - _O
# вершины выреза и углов башни (порядок OSM: внутренний угол выреза, (uN, vN), (uN, 0), ЮВ, СВ, СЗ)
_NW, _NE = _TW[5], _TW[4]
EU = unit(_NE - _NW)                         # u — вдоль северного фасада
EV = np.array([-EU[1], EU[0]])               # v — на север (u повёрнут на +90°)
_uv = np.array([[(p - _NW) @ EU, (p - _NW) @ EV] for p in _TW])
U0, V0 = _uv[:, 0].min(), _uv[:, 1].min()
_uv -= [U0, V0]
W = float(_uv[:, 0].max())                   # ширина башни по u
D = float(_uv[:, 1].max())                   # глубина по v
UN = float((_uv[1, 0] + _uv[2, 0]) / 2)      # вырез на юго-западе
VN = float((_uv[0, 1] + _uv[1, 1]) / 2)
DT = D - NICHE                               # северный (кирпичный) фасад T


def P(u, v):
    """Точка (u, v) башни -> осям модели (x, y)."""
    return _NW + EU * (u + U0) + EV * (v + V0)


S_UV = [(0, VN), (UN, VN), (UN, 0), (US, 0), (US, D), (0, D)]
T_UV = [(US, 0), (W, 0), (W, DT), (US, DT)]
TOWER = orient(Polygon([P(*q) for q in [(0, VN), (UN, VN), (UN, 0), (W, 0), (W, DT), (US, DT), (US, D),
                                        (0, D)]]), 1.0)


def zT(u, v):
    return ZT_NE - AT * (W - u) - BT * (DT - v)


def zS(u):
    return ZS_R - (AS_E * (u - UR) if u >= UR else AS_W * (UR - u))


# внешний контур здания: стилобат по OSM, углы башни — по выровненному квадрату
_FP = np.array(SITE['footprint'])[:-1] - _O


def _outline():
    pts = []
    for p in _FP:
        d = np.linalg.norm(_TW - p, axis=1)
        k = int(d.argmin())
        if d[k] < 0.5:
            q = {0: (0, VN), 1: (UN, VN), 2: (UN, 0), 3: (W, 0), 4: (W, D), 5: (0, D)}[k]
            pts.append(P(*q))
        else:
            pts.append(p)
    return orient(Polygon(pts), 1.0)


OUTLINE = _outline()
TOWER_FULL = orient(Polygon([P(*q) for q in S_UV[:4] + [(W, 0), (W, D), (0, D)]]), 1.0)


def ground(x, y):
    """Отметка рельефа сцены в осях модели."""
    r = np.clip((np.asarray(y) + OY - _T['y0']) / _T['step'], 0, _TH.shape[0] - 1.001)
    c = np.clip((np.asarray(x) + OX - _T['x0']) / _T['step'], 0, _TH.shape[1] - 1.001)
    r0, c0 = np.floor(r).astype(int), np.floor(c).astype(int)
    fr, fc = r - r0, c - c0
    h = (_TH[r0, c0] * (1 - fr) * (1 - fc) + _TH[r0, c0 + 1] * (1 - fr) * fc + _TH[r0 + 1, c0] * fr * (1 - fc)
         + _TH[r0 + 1, c0 + 1] * fr * fc)
    return h - OZ


def edge_ground(a, b, n=12):
    t = np.linspace(0, 1, n)[:, None]
    q = a[None] * (1 - t) + b[None] * t
    return ground(q[:, 0], q[:, 1])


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


def px(m):
    return int(round(m * PPM))


def to_img(a):
    return Image.fromarray(np.clip(a, 0, 255).astype(np.uint8))


def brick(wm, hm, base, joint, var=0.08, seed=1, course=0.0825, blen=0.25, mj=0.012):
    """Кирпичная кладка (тайлится по ширине и высоте клетки)."""
    W_, H_ = px(wm), px(hm)
    y = (np.arange(H_) + 0.5) / PPM
    x = (np.arange(W_) + 0.5) / PPM
    yb = hm - y
    row = np.floor(yb / course).astype(np.int64)
    off = (row % 2) * blen / 2
    X = x[None, :] + off[:, None]
    col = np.floor(X / blen).astype(np.int64)
    ncol = max(1, int(round(wm / blen)))
    nrow = max(1, int(round(hm / course)))
    fy = (yb / course) % 1.0
    fx = (X / blen) % 1.0
    jm = (fy < mj / course)[:, None] | (fx < mj / blen)
    rnd = hash2(row[:, None] % nrow + seed * 1000, col % ncol, seed)
    tone = 1 + var * (rnd - 0.5) * 2
    img = np.asarray(base, np.float32)[None, None, :] * tone[..., None]
    img *= (1 + 0.05 * value_noise(W_, H_, 18, seed))[..., None]
    img = np.where(jm[..., None], np.asarray(joint, np.float32)[None, None, :], img)
    return img


BRICK_T, BRICK_TJ = (132, 56, 42), (96, 52, 44)        # кирпич башни: красно-коричневый
BRICK_P, BRICK_PJ = (112, 50, 40), (84, 48, 42)        # кирпич стилобата: темнее
FRAME = (40, 42, 46)                                   # рамы, профили
PANEL = (146, 150, 156)                                # металлические кассеты


def glass_fill(a, x0, y0, x1, y1, kind, seed, base=None):
    """Стекло окна в массиве a (y вниз): тёмно-синее отражение неба, шторы, жалюзи или тёмная комната."""
    x0, y0, x1, y1 = (int(round(v)) for v in (x0, y0, x1, y1))
    if x1 <= x0 or y1 <= y0:
        return
    h, w = y1 - y0, x1 - x0
    t = np.linspace(0, 1, h)[:, None]
    rng = np.random.default_rng(seed)
    top, bot = base or ((118, 136, 160), (42, 52, 68))
    sky = np.array(top) * (1 - t[..., None]) + np.array(bot) * t[..., None]
    sky = np.broadcast_to(sky, (h, w, 3)).copy()
    xs = np.arange(w)[None, :]
    sky *= (1 + 0.12 * np.sin(xs / max(w, 1) * 2.6 + rng.random() * 6))[..., None]
    if kind == 'curtain':
        cw = int(w * rng.uniform(0.2, 0.45))
        cur = np.array([196, 188, 172]) * (0.93 + 0.07 * np.sin(np.arange(w) / max(1, px(0.06)) * 6.28))[None, :, None]
        m = (xs < cw) if rng.random() < 0.5 else (xs >= w - cw)
        sky = np.where(m[..., None], cur * 0.6 + sky * 0.4, sky)
    elif kind == 'blind':
        yy = np.arange(h)[:, None]
        slat = 0.82 + 0.18 * ((yy % max(2, px(0.04))) < max(1, px(0.025)))
        bl = np.array([190, 186, 176]) * slat[..., None]
        m = np.broadcast_to(yy < h * rng.uniform(0.2, 0.7), (h, w))
        sky = np.where(m[..., None], bl * 0.7 + sky * 0.3, sky)
    elif kind == 'dark':
        sky = sky * 0.55 + np.array([20, 22, 26]) * 0.45
    elif kind == 'warm':
        sky = sky * 0.45 + np.array([206, 180, 136]) * 0.55
    a[y0:y1, x0:x1] = sky


KINDS = ['sky', 'curtain', 'sky', 'dark', 'blind', 'sky']


def cassette_cell(win, v, seed):
    """Модуль серого фасада 3.0 м × этаж: две кассеты по 1.5 м с изломом (левая половина светлее), окно
    1.45 × 2.25 м в левой (win = 'A') или правой (win = 'B') кассете; win = None — глухой модуль."""
    wm, hm = 3.0, FH
    W_, H_ = px(wm), px(hm)
    a = np.ones((H_, W_, 3), np.float32) * np.array(PANEL, np.float32)
    x = (np.arange(W_) + 0.5) / PPM
    fold = np.where((x % 1.5) < 0.75, 1.07 - 0.06 * (x % 0.75) / 0.75, 0.90 + 0.05 * (x % 0.75) / 0.75)
    a *= fold[None, :, None]
    a *= (1 + 0.025 * value_noise(W_, H_, 8, seed))[..., None]
    for xs_ in (0, px(1.5), W_ - 1):                       # швы кассет
        a[:, max(0, xs_ - 1):xs_ + 2] *= 0.62
    a[H_ - 3:H_] *= 0.6                                     # шов по перекрытию
    a[px(hm - 0.55):px(hm - 0.55) + 2] *= 0.75              # горизонтальный шов под окнами
    if win:
        x0 = px(0.03) if win == 'A' else px(1.52)
        x1 = x0 + px(1.45)
        y0, y1 = px(hm - 2.95), px(hm - 0.7)
        a[y0 - 3:y1 + 3, x0 - 3:x1 + 3] = FRAME
        glass_fill(a, x0 + 3, y0 + 3, x1 - 3, y1 - 3, KINDS[v % 6], seed + 1)
        xm = x0 + px(0.5) if win == 'A' else x1 - px(0.5)
        a[y0:y1, xm - 2:xm + 2] = FRAME                     # импост створки
    return to_img(a)


def brick_win_cell(base, joint, wm, ww, wh, sill, seed, v=0, door=False):
    """Кирпичная клетка wm × этаж с окном ww × wh (низ на sill от пола) по центру; door — балконная дверь
    и окно рядом (задняя стена балкона)."""
    hm = FH
    a = brick(wm, hm, base, joint, seed=seed)
    if door:
        for (x0m, w_, s_, h_) in ((0.35, 0.9, 0.05, 2.35), (1.45, 1.25, 0.9, 1.5)):
            x0, x1 = px(x0m), px(x0m + w_)
            y0, y1 = px(hm - s_ - h_), px(hm - s_)
            a[y0 - 3:y1 + 3, x0 - 3:x1 + 3] = FRAME
            glass_fill(a, x0 + 3, y0 + 3, x1 - 3, y1 - 3, KINDS[(v + x0) % 6], seed + x0, ((92, 104, 120), (34, 40, 50)))
        return to_img(a)
    x0, x1 = px((wm - ww) / 2), px((wm + ww) / 2)
    y0, y1 = px(hm - sill - wh), px(hm - sill)
    a[y0 - px(0.05):y1, x0 - px(0.04):x1 + px(0.04)] *= 0.55
    a[y0:y1, x0:x1] = FRAME
    glass_fill(a, x0 + 3, y0 + 3, x1 - 3, y1 - 3, KINDS[v % 6], seed + 1, ((100, 114, 132), (36, 42, 54)))
    a[y1:y1 + px(0.05), x0 - px(0.05):x1 + px(0.05)] = (120, 118, 116)
    return to_img(a)


def podium_win_cell(v, seed):
    """Стилобат 3.0 × 4.5 м: тёмно-красный кирпич, окно 1.9 × 2.9 м в тёмной раме с фрамугой."""
    wm, hm = 3.0, LV
    a = brick(wm, hm, BRICK_P, BRICK_PJ, seed=seed)
    x0, x1 = px(0.55), px(2.45)
    y0, y1 = px(hm - 3.75), px(hm - 0.85)
    a[y0 - px(0.06):y1, x0 - px(0.05):x1 + px(0.05)] *= 0.5
    a[y0:y1, x0:x1] = FRAME
    yt = y0 + px(0.75)
    glass_fill(a, x0 + 4, y0 + 4, x1 - 4, yt - 2, 'sky', seed + 3, ((104, 118, 134), (52, 60, 72)))
    xm = (x0 + x1) // 2
    glass_fill(a, x0 + 4, yt + 2, xm - 2, y1 - 4, KINDS[v % 6], seed + 4, ((96, 108, 124), (34, 40, 50)))
    glass_fill(a, xm + 2, yt + 2, x1 - 4, y1 - 4, KINDS[(v + 3) % 6], seed + 5, ((96, 108, 124), (34, 40, 50)))
    a[y1:y1 + px(0.06), x0 - px(0.06):x1 + px(0.06)] = (104, 100, 98)
    return to_img(a)


def curtain_cell(seed, hm=LV, warm=False):
    """Витраж 2.0 м × уровень: тёмные стойки и ригели, тёмное стекло (под навесом в тени)."""
    wm = 2.0
    W_, H_ = px(wm), px(hm)
    a = np.ones((H_, W_, 3), np.float32) * np.array(FRAME, np.float32)
    f = px(0.06)
    ytr = px(hm - 3.0) if hm > 3.5 else px(0.3)
    for y0, y1 in ((f, ytr - f // 2), (ytr + f // 2, H_ - f)):
        glass_fill(a, f, y0, W_ - f, y1, 'warm' if warm and y0 > f else 'dark', seed + y0,
                   ((88, 98, 112), (30, 34, 42)))
    return to_img(a)


def rail_cell():
    """Стеклянное ограждение 2.0 × 1.1 м: светлое стекло, стойки и поручень."""
    wm, hm = 2.0, 1.1
    W_, H_ = px(wm), px(hm)
    t = np.linspace(0, 1, H_)[:, None, None]
    a = np.broadcast_to(np.array([150, 166, 178]) * (1 - t) + np.array([110, 124, 136]) * t,
                        (H_, W_, 3)).astype(np.float32).copy()
    a[:px(0.06)] = (70, 72, 76)
    a[:, :px(0.04)] = (70, 72, 76)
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
        canvas = np.zeros((self.H, self.W, 3), np.uint8)
        x = y = shelf = 0
        p = self.pad
        for key, img, wm, hm in items:
            w, h = img.size
            if x + w + 2 * p > self.W:
                x, y = 0, y + shelf
                shelf = 0
            assert y + h + 2 * p <= self.H, 'атлас %s мал: %s' % (self.name, key)
            arr = np.pad(np.asarray(img.convert('RGB')), ((p, p), (p, p), (0, 0)), mode='wrap')
            canvas[y:y + h + 2 * p, x:x + w + 2 * p] = arr
            self.cells[key] = dict(rect=(x + p, y + p, w, h), w=wm, h=hm, atlas=self.name)
            x += w + 2 * p
            shelf = max(shelf, h + 2 * p)
        self.used = y + shelf
        self.H = -(-self.used // 16) * 16
        self.img = Image.fromarray(canvas[:self.H])

    def uv(self, key, fu, fv):
        x, y, w, h = self.cells[key]['rect']
        return ((x + fu * w) / self.W, (y + fv * h) / self.H)


FACADE = Atlas('facade', 2048, 2048)       # кассеты, витражи, ограждения (блестящий материал)
MATTE = Atlas('matte', 2048, 2048)         # кирпич
CELLS = {}
ATLAS = {'facade': FACADE, 'matte': MATTE}
NV = 3                                     # вариантов окон каждого вида


def build_atlases():
    for v in range(NV):
        FACADE.add('casA%d' % v, cassette_cell('A', v, 100 + v), 3.0, FH)
        FACADE.add('casB%d' % v, cassette_cell('B', v + 2, 110 + v), 3.0, FH)
    FACADE.add('casN', cassette_cell(None, 0, 120), 3.0, FH)
    FACADE.add('curtain', curtain_cell(130), 2.0, LV)
    FACADE.add('curtain_shop', curtain_cell(131, warm=True), 2.0, LV)
    FACADE.add('rail', rail_cell(), 2.0, 1.1)
    MATTE.add('brickT', to_img(brick(2.0, FH, BRICK_T, BRICK_TJ, seed=11)), 2.0, FH)
    MATTE.add('brickP', to_img(brick(2.0, LV, BRICK_P, BRICK_PJ, seed=21)), 2.0, LV)
    for v in range(NV):
        MATTE.add('bwin%d' % v, brick_win_cell(BRICK_T, BRICK_TJ, 1.6, 1.0, 2.25, 0.6, 200 + v, v), 1.6, FH)
        MATTE.add('bbal%d' % v, brick_win_cell(BRICK_T, BRICK_TJ, 3.0, 0, 0, 0, 210 + v, v, door=True), 3.0, FH)
        MATTE.add('pwin%d' % v, podium_win_cell(v, 300 + v), 3.0, LV)
    MATTE.add('bslit', brick_win_cell(BRICK_T, BRICK_TJ, 0.8, 0.28, 2.9, 0.2, 220, 3), 0.8, FH)
    for A in (FACADE, MATTE):
        A.pack()
        CELLS.update(A.cells)


# ============================================================================ геометрия
class Group:
    """Треугольники одного узла glTF по материалам (координаты Z-up)."""

    def __init__(self, name):
        self.name = name
        self.prims = {}

    def tri(self, m, Pt, uv, col, seed=0.0):
        e = self.prims.setdefault(m, [[], [], [], [], []])
        Pt = np.asarray(Pt, float)
        n = np.cross(Pt[1] - Pt[0], Pt[2] - Pt[0])
        ln = np.linalg.norm(n)
        if ln < 1e-10:
            return
        e[0].append(Pt)
        e[1].append(np.repeat((n / ln)[None], 3, 0))
        e[2].append(np.asarray(uv, float))
        e[3].append(np.repeat(np.asarray(col, float)[None], 3, 0))
        e[4].append([seed] * 3)

    def quad(self, m, Pt, uv, col=(1, 1, 1)):
        self.tri(m, [Pt[0], Pt[1], Pt[2]], [uv[0], uv[1], uv[2]], col)
        self.tri(m, [Pt[0], Pt[2], Pt[3]], [uv[0], uv[2], uv[3]], col)


NOUV = [(0, 0)] * 4


def v3(p2, z):
    return np.array([p2[0], p2[1], z], float)


def clip_top(poly, s0, z0, s1, z1):
    """Многоугольник (s, z) ∩ {z <= линия через (s0, z0)-(s1, z1)} (Сазерленд — Ходжмен)."""
    k = (z1 - z0) / (s1 - s0) if abs(s1 - s0) > 1e-9 else 0.0

    def f(p):
        return p[1] - (z0 + k * (p[0] - s0))
    out = []
    for i in range(len(poly)):
        a, b = poly[i], poly[(i + 1) % len(poly)]
        fa, fb = f(a), f(b)
        if fa <= 0:
            out.append(a)
        if (fa < 0 < fb) or (fb < 0 < fa):
            t = fa / (fa - fb)
            out.append((a[0] + t * (b[0] - a[0]), a[1] + t * (b[1] - a[1])))
    return out


WIN_SEQ = [0]   # номер стены: вместе с клеткой даёт номер окна (_WINSEED) для ночного режима просмотрщика


def win_seed(i, j):
    """Номер клетки фасада (столбец i, ряд j текущей стены) — целое, точно представимое во float32."""
    return float((WIN_SEQ[0] * 1009 + i * 37 + j * 3) % 999983)


def wall(g, p0, p1, zb, zt0, zt1, pick, ch, zref, cw=None, n=None):
    """Стена от p0 (слева снаружи) до p1, низ zb, верх — прямая zt0..zt1 (наклонный верх срезает клетки).
    Клетки по высоте — ряды ch от zref; по длине — n равных (fit) или ширины cw (tile, от p0).
    pick(i, j, full) — имя клетки для столбца i и ряда j; full — ряд целиком ниже верха (с запасом 0.3 м)."""
    p0, p1 = np.asarray(p0, float), np.asarray(p1, float)
    L = float(np.linalg.norm(p1 - p0))
    if L < 0.02:
        return
    u = (p1 - p0) / L
    WIN_SEQ[0] += 1
    if n:
        cols = [(L * i / n, L * (i + 1) / n, L * i / n, L / n) for i in range(n)]
    else:
        nc = int(math.ceil(L / cw - 1e-6))
        cols = [(i * cw, min(L, (i + 1) * cw), i * cw, cw) for i in range(nc)]
    ztop = max(zt0, zt1)
    j0 = int(math.floor((zb - zref) / ch + 1e-6))
    j1 = int(math.ceil((ztop - zref) / ch - 1e-6))
    for i, (sa, sb, so, sw) in enumerate(cols):
        if sb - sa < 1e-4:
            continue
        ta, tb = zt0 + (zt1 - zt0) * sa / L, zt0 + (zt1 - zt0) * sb / L
        for j in range(j0, j1):
            za, zz = zref + j * ch, zref + (j + 1) * ch
            lo = max(za, zb)
            if lo >= max(ta, tb) or zz <= zb:
                continue
            full = min(ta, tb) >= zz + 0.3
            name = pick(i, j, full)
            if name is None:
                continue
            poly = clip_top([(sa, lo), (sb, lo), (sb, zz), (sa, zz)], 0.0, zt0, L, zt1)
            if len(poly) < 3:
                continue
            A = ATLAS[CELLS[name]['atlas']]
            pts = [v3(p0 + u * s, z) for s, z in poly]
            uvs = [A.uv(name, (s - so) / sw, (zz - z) / ch) for s, z in poly]
            seed = win_seed(i, j)
            for k in range(1, len(poly) - 1):
                g.tri(A.name, [pts[0], pts[k], pts[k + 1]], [uvs[0], uvs[k], uvs[k + 1]], (1, 1, 1), seed)


def tface(g, col, p0, p1, z0, z1, zt1=None):
    """Однотонная вертикальная полоса (материал trim), верх может быть наклонным (z1 у p0, zt1 у p1)."""
    zt1 = z1 if zt1 is None else zt1
    g.quad('trim', [v3(p0, z0), v3(p1, z0), v3(p1, zt1), v3(p0, z1)], NOUV, lin(col))


def flat(g, m, poly, zf, up=True, col=(1, 1, 1)):
    """Плоская (или наклонная: zf — функция (x, y)) грань по многоугольнику shapely."""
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
            pa, pb, pc = verts[a], verts[b], verts[c]
            ccw = (pb[0] - pa[0]) * (pc[1] - pa[1]) - (pb[1] - pa[1]) * (pc[0] - pa[0]) > 0
            tri = [pa, pb, pc] if ccw == up else [pa, pc, pb]
            zz = [zf(*p) if callable(zf) else zf for p in tri]
            g.tri(m, [v3(p, z) for p, z in zip(tri, zz)], [(0, 0)] * 3, lin(col) if m == 'trim' else col)


def prism(g, plan, z0, z1, col, top=True, bottom=False):
    Pp = orient(Polygon(plan), 1.0)
    ring = np.array(Pp.exterior.coords)[:-1]
    for i in range(len(ring)):
        tface(g, col, ring[i], ring[(i + 1) % len(ring)], z0, z1)
    if top:
        flat(g, 'trim', Pp, z1, True, col)
    if bottom:
        flat(g, 'trim', Pp, z0, False, col)


def bar(g, a, b, z, w, h, col):
    """Тонкий брус вдоль a-b (ограждения, поручни): z — низ, w — ширина, h — высота."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    if np.linalg.norm(b - a) < 1e-3:
        return
    d = unit(b - a)
    nn = np.array([d[1], -d[0]]) * w / 2
    prism(g, [a - nn, b - nn, b + nn, a + nn], z, z + h, col, bottom=True)


# ---- цвета однотонных деталей (sRGB)
C_ROOF = (110, 110, 108)
C_CAP = (150, 152, 156)       # отливы парапетов (металл)
C_RAILM = (176, 178, 182)     # ограждение кровли
C_BALC = (64, 64, 66)         # плиты балконов
C_BRAIL = (34, 36, 40)        # тёмные ограждения балконов
C_SOFFIT = (72, 62, 58)       # потолок навеса
C_TERR = (118, 114, 106)      # покрытие двора на кровле стилобата
C_GRASS = (84, 112, 62)
C_PLAY = (150, 62, 50)        # резиновое покрытие площадки (фото 4)
C_PLINTH = (70, 64, 60)


def cas_pick(seed):
    """Серый фасад: окна соседних этажей сдвинуты (шахматка), над последним полным этажом — глухие кассеты."""
    def f(i, j, full):
        if not full:
            return 'casN'
        k = int(hash2(seed + i, j, 3) * NV)
        return ('casA%d' if (i + j) % 2 == 0 else 'casB%d') % k
    return f


def gwall(g, a_uv, b_uv, zb, zt_a, zt_b, seed):
    """Серый кассетный фасад башни (между точками (u, v)), модуль ~3 м, ряды — этажи от кровли стилобата."""
    p0, p1 = P(*a_uv), P(*b_uv)
    L = float(np.linalg.norm(p1 - p0))
    wall(g, p0, p1, zb, zt_a + PAR, zt_b + PAR, cas_pick(seed), FH, Z_POD, n=max(1, int(round(L / 3.0))))
    parapet(g, p0, p1, zt_a, zt_b)


def parapet(g, p0, p1, za, zb):
    """Внутренняя сторона парапета, отлив и ограждение кровли (стойки через ~2.5 м, поручень)."""
    d = unit(p1 - p0)
    n_in = np.array([-d[1], d[0]]) * 0.3            # внутрь контура (контур против часовой)
    # низ идёт по линии кровли za..zb (раньше был плоским на zb: на стенах с наклонным верхом при za < zb
    # грань вылезала над парапетом треугольником, видимым только изнутри)
    g.quad('trim', [v3(p1 + n_in, zb), v3(p0 + n_in, za), v3(p0 + n_in, za + PAR), v3(p1 + n_in, zb + PAR)], NOUV,
           lin(C_ROOF))
    q = [p0 + n_in * 0.0, p1, p1 + n_in, p0 + n_in]
    g.quad('trim', [v3(q[0], za + PAR), v3(q[1], zb + PAR), v3(q[2], zb + PAR + 0.02), v3(q[3], za + PAR + 0.02)],
           NOUV, lin(C_CAP))
    g.quad('trim', [v3(q[3], za + PAR + 0.02), v3(q[2], zb + PAR + 0.02), v3(q[1], zb + PAR), v3(q[0], za + PAR)],
           NOUV, lin(C_CAP))
    L = float(np.linalg.norm(p1 - p0))
    m = max(1, int(round(L / 2.5)))
    r0, r1 = p0 + n_in * 0.5, p1 + n_in * 0.5
    for k in range(m + 1):
        t = k / m
        pk = r0 * (1 - t) + r1 * t
        zk = za + (zb - za) * t + PAR
        bar(g, pk - d * 0.03, pk + d * 0.03, zk, 0.06, RAIL, C_RAILM)
    # поручень — наклонный брус
    nn = np.array([d[1], -d[0]]) * 0.03
    for z_off in (RAIL - 0.06, RAIL * 0.5):
        za_, zb_ = za + PAR + z_off, zb + PAR + z_off
        g.quad('trim', [v3(r0 - nn, za_), v3(r1 - nn, zb_), v3(r1 - nn, zb_ + 0.06), v3(r0 - nn, za_ + 0.06)], NOUV,
               lin(C_RAILM))
        g.quad('trim', [v3(r1 + nn, zb_), v3(r0 + nn, za_), v3(r0 + nn, za_ + 0.06), v3(r1 + nn, zb_ + 0.06)], NOUV,
               lin(C_RAILM))
        g.quad('trim', [v3(r0 - nn, za_ + 0.06), v3(r1 - nn, zb_ + 0.06), v3(r1 + nn, zb_ + 0.06),
                        v3(r0 + nn, za_ + 0.06)], NOUV, lin(C_RAILM))


# ---------------------------------------------------------------------------- башня
def build_tower(g):
    # --- высокий корпус T: юг, восток (серые), запад над S (серый), север (кирпич)
    gwall(g, (US, 0), (W, 0), Z_POD, zT(US, 0), zT(W, 0), 1000)
    gwall(g, (W, 0), (W, DT), Z_POD, zT(W, 0), zT(W, DT), 2000)
    gwall(g, (US, DT), (US, 0), zS(US), zT(US, DT), zT(US, 0), 3000)
    build_brick_north(g)
    # --- низкий корпус S: конёк на u = UR, север и юг выреза делятся по коньку
    gwall(g, (US, D), (UR, D), Z_POD, zS(US), zS(UR), 4000)
    gwall(g, (UR, D), (0, D), Z_POD, zS(UR), zS(0), 4100)
    gwall(g, (0, D), (0, VN), Z_POD, zS(0), zS(0), 5000)
    gwall(g, (0, VN), (UR, VN), Z_POD, zS(0), zS(UR), 6000)
    gwall(g, (UR, VN), (UN, VN), Z_POD, zS(UR), zS(UN), 6100)
    gwall(g, (UN, VN), (UN, 0), Z_POD, zS(UN), zS(UN), 7000)
    gwall(g, (UN, 0), (US, 0), Z_POD, zS(UN), zS(US), 8000)
    # открытый восточный торец S перед кирпичным фасадом T — кирпич (фото 1 и 4)
    a, b = P(US, DT), P(US, D)
    wall(g, a, b, Z_POD, zS(US) + PAR, zS(US) + PAR, lambda i, j, f: 'brickT', FH, Z_POD, cw=2.0)
    parapet(g, a, b, zS(US), zS(US))
    # кровли: T — наклонная плоскость, S — два ската от конька
    t_roof = Polygon([P(*q) for q in T_UV])

    def uvof(x, y):
        q = np.array([x, y]) - _NW
        return q @ EU - U0, q @ EV - V0
    flat(g, 'trim', t_roof, lambda x, y: zT(*uvof(x, y)) + 0.02, True, C_ROOF)
    s_poly = Polygon([P(*q) for q in S_UV])
    west = Polygon([P(-1, -1), P(UR, -1), P(UR, D + 1), P(-1, D + 1)])
    flat(g, 'trim', s_poly.intersection(west), lambda x, y: zS(uvof(x, y)[0]) + 0.02, True, C_ROOF)
    flat(g, 'trim', s_poly.difference(west), lambda x, y: zS(uvof(x, y)[0]) + 0.02, True, C_ROOF)


def build_brick_north(g):
    """Северный фасад T (кирпич, смотрит на реку): от СВ угла к западу — узкие окна, глухая кладка, щель,
    кладка, задняя стена балконов (до верха S) и колонна V-образных балконов."""
    zt = lambda u: zT(u, DT)
    bal1, bal0 = W - 1.0, W - 7.0                       # колонна балконов (ниже — до верха S)
    nb = int((zS(US) - Z_POD) // FH)
    w1, w0 = W - 1.2, W - 2.4                           # над балконами: столбец узких окон и щель
    s1, s0 = W - 4.6, W - 5.4

    def above(f, back=True):
        return lambda i, j, full: f(i, j, full) if j >= nb else (
            'bbal%d' % int(hash2(i, j, 5) * NV) if back else 'brickT')
    segs = [  # (u справа налево, если смотреть с севера: от W к US), тип
        (W, bal1, 'b'), (bal1, w1, 'bal'), (w1, w0, 'win'), (w0, s1, 'bal'), (s1, s0, 'slit'), (s0, bal0, 'bal'),
        (bal0, US, 'b')]
    for ua, ub, typ in segs:
        p0, p1 = P(ua, DT), P(ub, DT)
        L = ua - ub
        if typ == 'b':
            pick, kw = (lambda i, j, f: 'brickT'), dict(cw=2.0)
        elif typ == 'win':
            pick, kw = above(lambda i, j, f: 'bwin%d' % (j % NV) if f else 'brickT'), dict(n=1)
        elif typ == 'slit':
            pick, kw = above(lambda i, j, f: 'bslit' if f else 'brickT'), dict(n=1)
        else:                                           # за балконами: двери и окна (узкие куски — кладка)
            pick, kw = above(lambda i, j, f: 'brickT', L >= 1.5), dict(n=max(1, int(round(L / 2.2))))
        wall(g, p0, p1, Z_POD, zt(ua) + PAR, zt(ub) + PAR, pick, FH, Z_POD, **kw)
    parapet(g, P(W, DT), P(US, DT), zt(W), zt(US))
    # балконы: плита V-образная в плане (вершина выступает на 2.1 м), тёмное ограждение по двум граням
    a, b = P(bal1, DT), P(bal0, DT)
    nrm = EV
    mid = (a + b) / 2
    apex = mid + nrm * 2.1
    ea, eb = a + nrm * 0.9, b + nrm * 0.9
    for k in range(nb):
        z = Z_POD + k * FH
        plan = [a, b, eb, apex, ea]
        prism(g, plan, z - 0.22, z, C_BALC, bottom=True)
        for p, q in ((ea, apex), (apex, eb), (a, ea), (eb, b)):
            tface(g, C_BRAIL, p, q, z, z + 1.1)
            tface(g, C_BRAIL, q, p, z, z + 1.1)
    zc = Z_POD + nb * FH
    prism(g, [a, b, eb, apex, ea], zc - 0.25, zc, C_BALC, bottom=True)          # козырёк над верхним


# ---------------------------------------------------------------------------- стилобат
class Edge:
    def __init__(self, a, b):
        self.a, self.b = np.asarray(a, float), np.asarray(b, float)
        self.L = float(np.linalg.norm(self.b - self.a))
        self.u = (self.b - self.a) / self.L
        self.n = np.array([self.u[1], -self.u[0]])     # наружу (контур против часовой)

    def p(self, s, d=0.0):
        return self.a + self.u * s + self.n * d


def outline_edges():
    c = np.array(OUTLINE.exterior.coords)
    out = []
    for i in range(len(c) - 1):
        e = Edge(c[i], c[i + 1])
        az = math.degrees(math.atan2(e.n[0], e.n[1])) % 360
        # к набережной (север, северо-восток) и восточный фасад под башней — «стол» на колоннах
        e.role = 'canopy' if (az < 100 or az > 330) else 'yard'
        e.zg = float(edge_ground(e.a, e.b).min())
        out.append(e)
    return out


def mitre(n1, n2, d):
    return d * (n1 + n2) / (1 + n1 @ n2)


def build_podium(g):
    edges = outline_edges()
    can = [e for e in edges if e.role == 'canopy']
    idx = {id(e): k for k, e in enumerate(edges)}
    rng = np.random.default_rng(53)
    for e in edges:
        zb = e.zg - 0.8
        if e.role == 'yard':
            # кирпич с окнами по уровням (уровни ниже рельефа — глухие), сверху кирпичный пояс 13.6..17
            def pk(i, j, full, e=e):
                s = (i + 0.5) * e.L / max(1, int(round(e.L / 3.0)))
                gz = float(ground(*e.p(s)))
                zl = j * LV
                if zl + LV > Z_CAN + 0.01:
                    return 'brickP'
                if gz > zl + 1.2:
                    return 'brickP'
                if gz > zl - 0.5 and abs(s - e.L / 2) < 4.5 and e.L > 20:
                    return 'curtain_shop'                  # вход со двора
                return 'pwin%d' % int(hash2(int(e.a[0] * 10), i * 7 + j, 9) * NV)
            n = max(1, int(round(e.L / 3.0)))
            wall(g, e.a, e.b, zb, Z_CAN, Z_CAN, pk, LV, 0.0, n=n)
            wall(g, e.a, e.b, Z_CAN, Z_POD, Z_POD, lambda i, j, f: 'brickP', LV, 0.0, cw=2.0)
        else:
            k = idx[id(e)]
            pe, ne = edges[k - 1], edges[(k + 1) % len(edges)]
            oa = mitre(pe.n, e.n, -CAN_IN) if pe.role == 'canopy' else -e.n * CAN_IN
            ob = mitre(e.n, ne.n, -CAN_IN) if ne.role == 'canopy' else -e.n * CAN_IN
            A, B = e.a + oa, e.b + ob
            Lr = float(np.linalg.norm(B - A))
            # навес-пояс: лицевая кладка, торец снизу, потолок
            wall(g, e.a, e.b, Z_CAN, Z_POD, Z_POD, lambda i, j, f: 'brickP', LV, 0.0, cw=2.0)
            g.quad('trim', [v3(e.a, Z_CAN), v3(A, Z_CAN), v3(B, Z_CAN), v3(e.b, Z_CAN)], NOUV, lin(C_SOFFIT))
            # утопленный фасад: витрины внизу, выше — витраж (под башней и у неё) или кирпич с окнами
            under_tower = TOWER_FULL.buffer(1.0).contains(Polygon([e.a, e.b, B, A]).centroid)
            near_ne = e.L < 15

            def pk(i, j, full, e=e, ut=under_tower or near_ne, n=max(1, int(round(Lr / 3.0)))):
                if j == 0:
                    return 'curtain_shop'
                if ut or (i * 3.0 > (n * 3.0 - 21.0)):   # у башни — витраж, дальше к западу — кирпич с окнами
                    return 'curtain'
                return 'pwin%d' % int(hash2(i, j, 13) * NV)
            n = max(1, int(round(Lr / 3.0)))
            wall(g, A, B, zb, Z_CAN, Z_CAN, pk, LV, 0.0, n=n)
            tface(g, C_PLINTH, A, B, zb, e.zg + 0.05)
            # колонны 1.1 × 1.1 м под кромкой навеса, шаг ~7.5 м
            nc = max(1, int(round(e.L / 7.5)))
            for c in range(nc):
                s = e.L * (c + 0.5) / nc
                q = [e.p(s - 0.55, -0.6), e.p(s + 0.55, -0.6), e.p(s + 0.55, -1.7), e.p(s - 0.55, -1.7)]
                for m in range(4):
                    wall(g, q[m], q[(m + 1) % 4], zb, Z_CAN, Z_CAN, lambda i, j, f: 'brickP', LV, 0.0, cw=2.0)
            # торцы цепочки навеса: глухая кирпичная стена от кромки до утопленного фасада
            if pe.role != 'canopy':
                wall(g, A, e.a, zb, Z_CAN, Z_CAN, lambda i, j, f: 'brickP', LV, 0.0, cw=2.0)
            if ne.role != 'canopy':
                wall(g, e.b, B, zb, Z_CAN, Z_CAN, lambda i, j, f: 'brickP', LV, 0.0, cw=2.0)
        # стеклянное ограждение по краю кровли стилобата (кроме рёбер, над которыми стоит башня)
        if TOWER_FULL.exterior.distance(Point((e.a + e.b) / 2)) > 0.3:
            ra, rb = e.p(0.0, -0.15), e.p(e.L, -0.15)
            nr = max(1, int(round(e.L / 2.0)))
            wall(g, ra, rb, Z_POD, Z_POD + 1.1, Z_POD + 1.1, lambda i, j, f: 'rail', 1.1, Z_POD, n=nr)
            wall(g, rb, ra, Z_POD, Z_POD + 1.1, Z_POD + 1.1, lambda i, j, f: 'rail', 1.1, Z_POD, n=nr)
        prism(g, [e.a, e.b, e.p(e.L, -0.4), e.p(0, -0.4)], Z_POD, Z_POD + 0.15, C_CAP)
    # кровля стилобата — двор: покрытие, газоны, площадка (расстановка условная)
    roof = OUTLINE.difference(TOWER_FULL.difference(Polygon([P(US, DT), P(W, DT), P(W, D), P(US, D)])))
    flat(g, 'trim', roof, Z_POD + 0.01, True, C_TERR)
    inner = roof.buffer(-2.5)
    beds = []
    for k in range(40):
        x0, y0, x1, y1 = inner.bounds
        c = np.array([rng.uniform(x0, x1), rng.uniform(y0, y1)])
        r = box(c[0] - rng.uniform(2.5, 5), c[1] - rng.uniform(1.5, 3), c[0] + rng.uniform(2.5, 5),
                c[1] + rng.uniform(1.5, 3))
        if inner.contains(r) and not any(r.buffer(2.0).intersects(b) for b in beds):
            beds.append(r)
        if len(beds) >= 9:
            break
    for k, r in enumerate(beds):
        if k == 0:
            flat(g, 'trim', r, Z_POD + 0.04, True, C_PLAY)          # площадка с резиновым покрытием
        else:
            prism(g, list(r.exterior.coords)[:-1], Z_POD, Z_POD + 0.45, C_GRASS)


def build_ground(g):
    """Рельеф вокруг (для отдельного просмотра; на карте узел Ground скрывается)."""
    xs = _T['x0'] + np.arange(_TH.shape[1]) * _T['step'] - OX
    ys = _T['y0'] + np.arange(_TH.shape[0]) * _T['step'] - OY
    Z = _TH - OZ - 0.03
    col = lin((128, 126, 122))
    for j in range(len(ys) - 1):
        for i in range(len(xs) - 1):
            Pq = [(xs[i], ys[j], Z[j, i]), (xs[i + 1], ys[j], Z[j, i + 1]), (xs[i + 1], ys[j + 1], Z[j + 1, i + 1]),
                  (xs[i], ys[j + 1], Z[j + 1, i])]
            g.quad('trim', Pq, NOUV, col)


# ============================================================================ ночь
def night_rects():
    """Стёкла окон в атласах для ночного режима просмотрщика: [u0, v0, u1, v1, 0] по материалам (клетка окна —
    те же размеры, что в cassette_cell / brick_win_cell / podium_win_cell / curtain_cell)."""
    def r(A, key, x0, y0, x1, y1):            # метры внутри клетки, y — от верха клетки
        c = A.cells[key]
        (u0, v0), (u1, v1) = A.uv(key, x0 / c['w'], y0 / c['h']), A.uv(key, x1 / c['w'], y1 / c['h'])
        return [round(u0, 5), round(v0, 5), round(u1, 5), round(v1, 5), 0]
    fac, mat = [], []
    for v in range(NV):
        fac.append(r(FACADE, 'casA%d' % v, 0.03, FH - 2.95, 1.48, FH - 0.7))
        fac.append(r(FACADE, 'casB%d' % v, 1.52, FH - 2.95, 2.97, FH - 0.7))
        mat.append(r(MATTE, 'bwin%d' % v, 0.3, FH - 0.6 - 2.25, 1.3, FH - 0.6))
        mat.append(r(MATTE, 'bbal%d' % v, 0.35, FH - 0.05 - 2.35, 1.25, FH - 0.05))
        mat.append(r(MATTE, 'bbal%d' % v, 1.45, FH - 0.9 - 1.5, 2.7, FH - 0.9))
        mat.append(r(MATTE, 'pwin%d' % v, 0.55, LV - 3.75, 2.45, LV - 0.85))
    mat.append(r(MATTE, 'bslit', 0.26, FH - 0.2 - 2.9, 0.54, FH - 0.2))
    for k in ('curtain', 'curtain_shop'):
        fac.append(r(FACADE, k, 0, 0, 2.0, LV))
    return {'facade': fac, 'matte': mat}


# ============================================================================ экспорт glTF
MATS = {
    'facade': dict(atlas=FACADE, rough=0.32, metal=0.45),
    'matte': dict(atlas=MATTE, rough=0.88, metal=0.0),
    'trim': dict(color=(255, 255, 255), rough=0.7, metal=0.0, vcol=True),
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
    gltf = {"asset": {"version": "2.0", "generator": "build_mayak.py"},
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
    groups = {k: Group(k) for k in ('Mayak_Tower', 'Mayak_Podium', 'Ground')}
    build_tower(groups['Mayak_Tower'])
    build_podium(groups['Mayak_Podium'])
    build_ground(groups['Ground'])
    order = ['Mayak_Tower', 'Mayak_Podium', 'Ground']
    size = write_glb([groups[k] for k in order], OUT, {
        "units": "m", "up": "Y", "north": "-Z",
        "origin": "центр контура OSM way/1153608329 и минимальная отметка рельефа под ним (см. site.json)",
        "site_origin_scene_m": SITE['origin'],
        "optional": "Ground — рельеф участка из site.json, для отдельного просмотра; на карте скрыт",
        "night": {"window_uv": night_rects(), "window_kind": "res", "window_attr": True},
    })
    tris = sum(len(gr.prims[m][0]) for k, gr in groups.items() for m in gr.prims if k != 'Ground')
    zmax = max(np.concatenate(gr.prims[m][0]).reshape(-1, 3)[:, 2].max() for k, gr in groups.items()
               for m in gr.prims if k != 'Ground')
    print('%s: %.0f KB, %d треугольников без Ground; атласы: facade %d px, matte %d px по высоте' % (
        OUT.name, size / 1024, tris, FACADE.H, MATTE.H))
    print('башня W=%.2f D=%.2f, вырез %.2f x %.2f; T: кровля %.1f (СВ) .. %.1f (ЮЗ); S: конёк %.1f; верх модели '
          '%.1f м над z0, над землёй у СВ угла %.1f м' % (W, D, UN, VN, zT(W, DT), zT(US, 0), ZS_R, zmax,
                                                          zmax - float(ground(*P(W, D)))))
    if '--textures' in sys.argv:
        (HERE / 'preview').mkdir(exist_ok=True)
        FACADE.img.save(HERE / 'preview' / 'atlas_facade.jpg', quality=90)
        MATTE.img.save(HERE / 'preview' / 'atlas_matte.jpg', quality=90)


if __name__ == '__main__':
    main()
