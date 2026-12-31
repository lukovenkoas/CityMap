"""
Генератор 3D-модели многофункционального комплекса «Менора» (вул. Шолом-Алейхема, 4, Дніпро): семь башен-«свечей»
ступенями до 77 м и синагога «Золота Роза» с белыми пристройками во дворе.

Запуск:  python build_menorah.py   ->  menorah.glb (glTF 2.0, метры, Y вверх, текстуры внутри)
         --textures  дополнительно сохраняет атласы в preview/
Нужны: numpy, pillow, shapely, mapbox_earcut. Данные карты — только site.json (см. extract_site.py).

Координаты при построении — как у карты: x восток, y север, z вверх; начало — центр контура центра «Менора»
(relation/3206479), z = 0 — минимальная отметка рельефа под ним. Экспорт (x, y, z) -> (x, z, -y).

План (OSM): семь квадратов 20 × 20 м (building:part) стоят буквой «Г» по сетке, повёрнутой на ~9°: южное крыло
с запада на восток — 24.5, 42, 59.5 м, на юго-восточном углу центральная башня 77 м, северное крыло к северу —
59.5, 42, 24.5 м. На каждой башне — стеклянная «корона» высотой 3 м (контур OSM). Во дворе «Г» (на северо-запад) —
синагога с портиком на улицу Шолом-Алейхема (запад) и пристройки. Башни строятся в осях u (вдоль южного крыла на
восток) и v (на север), квадраты выровнены по этой сетке (отклонения OSM от неё — сантиметры).

Что по фото (buildings/menorah/*.png; «1» и «ночь со стороны» сняты сверху с севера-северо-запада, «2» — с улицы
Шолом-Алейхема с запада, «вход» — вход башни 24.5 м с запада, «макет» — макет в холле):
  * облицовка — кремовые каменные плиты; на каждом фасаде башни по 7 вертикальных лент окон (зеркальное стекло,
    тёмные бронзовые перемычки по этажам), сверху два ряда парных узких окон с бронзовой решёткой «крестом» и
    поясом каменных вставок между рядами; по верху — тёмная бронзовая полоса карниза;
  * углы башен утоплены: тёмные стеклянные «швы», между соседними башнями — тёмный канал;
  * вход — выступающий каменный портал на два этажа, за ним стеклянная стена; надписи «CENTER · MENORAH ·» и
    «ЦЕНТР · МЕНОРА ·»; ленты окон 2–6 над входом начинаются с третьего этажа, крайние идут до земли;
  * «короны» — многогранные стеклянные павильоны с бронзовыми фермами «крестом», крыша — стеклянный шатёр;
  * синагога — светлая рустованная штукатурка, коринфский портик из четырёх колонн с фронтоном и звездой Давида,
    крупные окна с частым переплётом, кровля красная (roof:colour в OSM), над карнизом — аттик;
  * пристройки — белая штукатурка с окнами; на восточной — антенны, кондиционеры, будка выхода на кровлю.
Оценки (нет в OSM и чертежей): ритм этажей 3.5 м и состав фасадов, глубина «швов» и оконных откосов, высоты
синагоги (карниз 10.6, аттик 12.4, конёк 14.8 м; в OSM height=10), высота восточной пристройки (4 этажа, 13.6 м;
в OSM 8 м), окна синагоги и пристроек на невидимых фасадах.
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
from shapely.geometry import Polygon, box
from shapely.geometry.polygon import orient
from shapely.ops import unary_union

HERE = Path(__file__).parent
OUT = HERE / 'menorah.glb'
SITE = json.loads((HERE / 'site.json').read_text(encoding='utf-8'))
OX, OY, OZ = SITE['origin']['x'], SITE['origin']['y'], SITE['origin']['z']
ROOT = 'Menorah_Center'
FONT_B = 'C:/Windows/Fonts/arialbd.ttf'

# ---- высоты и ритм (оценка; высоты башен и корон — OSM)
ZF = 0.5                     # пол первого этажа (рельеф под комплексом 0..1.0 м)
ZB = -0.8                    # низ стен (под землёй)
FH = 3.5                     # этаж: уступы башен в OSM ровно через 17.5 м = 5 этажей
NOTCH = 0.45                 # утопленный угол башни («шов»)
PITCH, WW = 2.05, 1.025      # шаг лент окон и их ширина (= плитка облицовки)
PAR = 1.0                    # парапет над кровлей башни
REV = 0.22                   # глубина оконных откосов
C_H = 3.0                    # «корона» над парапетом (OSM: min_height .. height = 3 м)

SYN_COL, SYN_CORN, SYN_ATT, SYN_RIDGE, SYN_PED = 8.8, 10.6, 12.4, 14.8, 13.0   # синагога (над ZF)
H_ANNEX_E, H_ANNEX_S, H_WING_N = 13.6, 8.0, 8.0                                # пристройки (над ZF)


def unit(v):
    v = np.asarray(v, float)
    return v / max(np.linalg.norm(v), 1e-12)


def lin(c):
    """sRGB 0..255 -> линейный 0..1."""
    c = np.asarray(c, float) / 255.0
    return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)


def hash2(i, j, k=0):
    h = (int(i) * 73856093) ^ (int(j) * 19349663) ^ (k * 83492791 + 12345)
    h = (h * 2654435761) & 0xffffffff
    h ^= h >> 13
    h = (h * 1274126177) & 0xffffffff
    return (h % 100003) / 100003.0


# ============================================================================ сетка башен
_O = np.array([OX, OY])
TW = SITE['towers']
CELL = [(0, 0), (1, 0), (2, 0), (3, 0), (3, 1), (3, 2), (3, 3)]      # (iu, iv) башен в порядке site.json
_C = np.array([Polygon(np.array(t['footprint']) - _O).centroid.coords[0] for t in TW])
_eu = (_C[3] - _C[0]) / 3
_ev = (_C[6] - _C[3]) / 3
A = float((np.linalg.norm(_eu) + np.linalg.norm(_ev)) / 2)          # сторона квадрата башни
_th = (math.atan2(_eu[1], _eu[0]) + math.atan2(_ev[1], _ev[0]) - math.pi / 2) / 2
EU = np.array([math.cos(_th), math.sin(_th)])
EV = np.array([-EU[1], EU[0]])
G0 = np.mean([_C[k] - (iu * EU + iv * EV) * A for k, (iu, iv) in enumerate(CELL)], axis=0)


def P(u, v):
    """Точка (u, v) сетки -> оси модели (x, y). Башня (iu, iv) — квадрат с центром (iu·A, iv·A)."""
    return G0 + EU * u + EV * v


def to_uv(p):
    d = np.asarray(p, float) - G0
    return np.array([d @ EU, d @ EV])


def site_poly(pts):
    return orient(Polygon(np.array(pts) - _O), 1.0)


def uv_rect(pts):
    """Контур OSM -> прямоугольник по осям сетки (u0, v0, u1, v1)."""
    q = np.array([to_uv(p) for p in np.array(pts)[:-1] - _O])
    return q[:, 0].min(), q[:, 1].min(), q[:, 0].max(), q[:, 1].max()


def rect_poly(r):
    u0, v0, u1, v1 = r
    return Polygon([P(u0, v0), P(u1, v0), P(u1, v1), P(u0, v1)])


_T = SITE['terrain']
_TH = np.array(_T['h'])


def ground(x, y):
    r = np.clip((np.asarray(y) + OY - _T['y0']) / _T['step'], 0, _TH.shape[0] - 1.001)
    c = np.clip((np.asarray(x) + OX - _T['x0']) / _T['step'], 0, _TH.shape[1] - 1.001)
    r0, c0 = np.floor(r).astype(int), np.floor(c).astype(int)
    fr, fc = r - r0, c - c0
    h = (_TH[r0, c0] * (1 - fr) * (1 - fc) + _TH[r0, c0 + 1] * (1 - fr) * fc + _TH[r0 + 1, c0] * fr * (1 - fc)
         + _TH[r0 + 1, c0 + 1] * fr * fc)
    return h - OZ


# ============================================================================ текстуры
PPM = 100


def px(m, ppm=PPM):
    return max(1, int(round(m * ppm)))


def to_img(a):
    return Image.fromarray(np.clip(a, 0, 255).astype(np.uint8))


def noise(w, h, cells, seed):
    rng = np.random.default_rng(seed)
    cw, ch = max(2, int(round(w / cells))), max(2, int(round(h / cells)))
    a = rng.random((ch + 2, cw + 2)).astype(np.float32)
    im = Image.fromarray((a * 255).astype(np.uint8)).resize((w + 2 * w // cw, h + 2 * h // ch), Image.BICUBIC)
    a = np.asarray(im, np.float32)[h // ch:h // ch + h, w // cw:w // cw + w] / 255.0
    return a - a.mean()


STONE = (224, 212, 192)       # облицовка башен (кремовая, фото 1 и «вход»)
STONE_J = (178, 166, 150)
BRONZE = (78, 60, 44)         # рамы, карниз, решётки
BRONZE_D = (44, 36, 30)
GRANITE = (176, 158, 142)     # портал
STUCCO = (204, 204, 212)      # синагога: светло-серая с сиреневым (building:colour=lightgrey)
WHITE = (226, 224, 218)       # пристройки
ROOF_RED = (188, 98, 98)      # roof:colour=#bc6262 (OSM)


def stone_tile(wm=4.1, hm=3.5, ppm=200, seed=5, base=STONE):
    """Тайлящаяся облицовка: плиты 1.025 × 0.875 м, тонкие швы, разброс тона, мелкое зерно."""
    W_, H_ = px(wm, ppm), px(hm, ppm)
    tw, th = 1.025, 0.875
    x = (np.arange(W_) + 0.5) / ppm
    y = hm - (np.arange(H_) + 0.5) / ppm
    ci = np.floor(x / tw).astype(int)
    ri = np.floor(y / th).astype(int)
    tone = np.array([[hash2(i, j, seed) for i in ci] for j in ri], np.float32)
    a = np.ones((H_, W_, 3), np.float32) * np.array(base, np.float32)
    a *= (0.975 + 0.05 * tone)[..., None]
    a *= (1 + 0.025 * noise(W_, H_, 60, seed) + 0.015 * noise(W_, H_, 6, seed + 1))[..., None]
    rng = np.random.default_rng(seed)
    a *= (1 + 0.035 * (rng.random((H_, W_)) - 0.5))[..., None]
    jx = ((x % tw) < 0.012) | ((x % tw) > tw - 0.006)
    jy = ((y % th) < 0.012) | ((y % th) > th - 0.006)
    a[:, jx] = a[:, jx] * 0.3 + np.array(STONE_J) * 0.7
    a[jy, :] = a[jy, :] * 0.3 + np.array(STONE_J) * 0.7
    return to_img(a)


def sky_glass(h, w, seed, kind='sky', top=(176, 190, 204), bot=(96, 108, 124)):
    """Зеркальное стекло (отражение неба), тёмная комната, тёплый свет или жалюзи."""
    rng = np.random.default_rng(seed)
    t = np.linspace(0, 1, h)[:, None, None]
    a = np.array(top) * (1 - t) + np.array(bot) * t
    a = np.broadcast_to(a, (h, w, 3)).astype(np.float32).copy()
    a *= (1 + 0.10 * np.sin(np.arange(w) / max(w, 1) * 2.2 + rng.random() * 6))[None, :, None]
    a *= (1 + 0.06 * np.sin(np.arange(h) / max(h, 1) * 3.0 + rng.random() * 6))[:, None, None]
    if kind == 'dark':
        a = a * 0.55 + np.array([30, 30, 34]) * 0.45
    elif kind == 'warm':
        a = a * 0.55 + np.array([214, 176, 120]) * 0.45
    elif kind == 'blind':
        yy = np.arange(h)[:, None]
        sl = 0.85 + 0.15 * ((yy % 5) < 3)
        m = (yy < h * rng.uniform(0.3, 0.8))
        a = np.where(m[..., None], a * 0.35 + np.array([200, 192, 178]) * sl[..., None] * 0.65, a)
    return a


def strip_cell(v, seed):
    """Лента окон, один этаж 1.025 × 3.5 м: внизу тёмная бронзовая перемычка 0.45 м, выше зеркальное стекло 3.05 м
    с ригелем (фото 2 и «вход»: ленты читаются сплошными)."""
    W_, H_ = px(WW), px(FH)
    a = np.ones((H_, W_, 3), np.float32) * np.array(BRONZE_D, np.float32)
    f = 4
    ys = px(FH - 0.45)
    kinds = ['sky', 'sky', 'dark', 'warm', 'blind', 'sky']
    k = kinds[v % len(kinds)]
    gm = px(1.5)
    a[f:gm - 2, f:W_ - f] = sky_glass(gm - 2 - f, W_ - 2 * f, seed, k, (196, 206, 216), (132, 144, 158))
    a[gm + 2:ys - 2, f:W_ - f] = sky_glass(ys - gm - 4, W_ - 2 * f, seed + 1, k, (196, 206, 216), (132, 144, 158))
    # перемычка — тёмное стекло-панель с бликом
    a[ys + 2:H_ - f, f:W_ - f] = sky_glass(H_ - f - ys - 2, W_ - 2 * f, seed + 2, 'sky', (98, 82, 66), (58, 46, 38))
    a[:, W_ // 2 - 1:W_ // 2 + 1] *= 0.7 if v % 3 == 0 else 1.0
    return to_img(a)


def slit_cell(v, seed):
    """Узкое окно 0.38 × 2.1 м с бронзовой решёткой «крестами» (два креста по высоте)."""
    W_, H_ = px(0.38), px(2.1)
    a = np.ones((H_, W_, 3), np.float32) * np.array(BRONZE, np.float32)
    a[3:H_ - 3, 3:W_ - 3] = sky_glass(H_ - 6, W_ - 6, seed, ['dark', 'sky', 'warm'][v % 3],
                                      (120, 130, 142), (54, 58, 66))
    im = to_img(a)
    d = ImageDraw.Draw(im)
    c = tuple(int(x) for x in np.array(BRONZE) * 1.25)
    for k in range(2):
        y0, y1 = k * H_ // 2, (k + 1) * H_ // 2
        d.line([(2, y0), (W_ - 3, y1)], fill=c, width=3)
        d.line([(W_ - 3, y0), (2, y1)], fill=c, width=3)
        d.rectangle([1, y0, W_ - 2, y1], outline=c, width=2)
    return im


def chan_cell():
    """Тёмный стеклянный «шов» в углу башни 0.45 × 3.5 м: ригели через полэтажа."""
    W_, H_ = px(NOTCH), px(FH)
    a = sky_glass(H_, W_, 7, 'sky', (88, 76, 64), (40, 34, 30))
    for y in (0, H_ // 2):
        a[y:y + 4] = BRONZE_D
    a[:, :3] = BRONZE_D
    a[:, W_ - 3:] = BRONZE_D
    return to_img(a)


def crown_cell(wm, seed):
    """Грань «короны» wm × 4 м: нижний метр — бронза (за парапетом), выше янтарное стекло с фермой «крестом»."""
    ppm = 80
    W_, H_ = px(wm, ppm), px(C_H + PAR, ppm)
    a = np.ones((H_, W_, 3), np.float32) * np.array(BRONZE, np.float32)
    gy = px(C_H, ppm)
    a[:gy] = sky_glass(gy, W_, seed, 'sky', (206, 188, 150), (150, 128, 96))
    im = to_img(a)
    d = ImageDraw.Draw(im)
    c = (96, 74, 52)
    for x in (0, W_ - 1):
        d.line([(x, 0), (x, gy)], fill=c, width=7)
    d.line([(0, 3), (W_, 3)], fill=c, width=6)
    d.line([(0, gy // 2), (W_, gy // 2)], fill=c, width=4)
    for y0, y1 in ((0, gy // 2), (gy // 2, gy)):
        d.line([(0, y0), (W_, y1)], fill=c, width=4)
        d.line([(W_, y0), (0, y1)], fill=c, width=4)
    return im


def croof_cell():
    """Сектор стеклянного шатра «короны» (треугольник: основание внизу клетки, вершина — середина верха)."""
    ppm = 50
    W_, H_ = px(7.0, ppm), px(6.5, ppm)
    a = sky_glass(H_, W_, 21, 'sky', (196, 200, 202), (160, 164, 166))
    im = to_img(a)
    d = ImageDraw.Draw(im)
    c = (92, 72, 52)
    d.line([(0, H_ - 1), (W_ // 2, 0), (W_ - 1, H_ - 1), (0, H_ - 1)], fill=c, width=6)
    for t in (0.35, 0.7):
        y = int(t * (H_ - 1))
        d.line([(W_ // 2 - t * W_ / 2, y), (W_ // 2 + t * W_ / 2, y)], fill=c, width=3)
    d.line([(W_ // 2, 0), (W_ // 2, H_ - 1)], fill=c, width=3)
    return im


def door_cell():
    """Стеклянная стена за порталом 6.0 × 6.0 м: бронзовый переплёт 4 × 5, двери внизу, тёплый свет холла."""
    ppm = 80
    W_, H_ = px(6.0, ppm), px(6.0, ppm)
    a = sky_glass(H_, W_, 31, 'warm', (150, 132, 110), (90, 70, 52))
    im = to_img(a)
    d = ImageDraw.Draw(im)
    c = BRONZE_D
    for k in range(5):
        x = int(k * (W_ - 1) / 4)
        d.line([(x, 0), (x, H_)], fill=c, width=8)
    for z in (0.0, 1.25, 2.4, 3.6, 4.8, 6.0):
        y = int((6.0 - z) / 6.0 * (H_ - 1))
        d.line([(0, y), (W_, y)], fill=c, width=7 if z in (0.0, 2.4, 6.0) else 4)
    for xm in (2.25, 3.0, 3.75):                     # двери
        x = int(xm * ppm)
        d.line([(x, int((6.0 - 2.4) * ppm)), (x, H_)], fill=c, width=5)
    for xm in (2.75, 3.25):
        x = int(xm * ppm)
        d.line([(x, int(4.6 * ppm)), (x, int(5.1 * ppm))], fill=(170, 160, 140), width=4)
    return im


def orn_cell():
    """Каменная вставка между рядами узких окон 1.225 × 0.8 м: светлая плита с бронзовым ромбическим орнаментом."""
    W_, H_ = px(1.225), px(0.8)
    a = np.ones((H_, W_, 3), np.float32) * np.array(STONE, np.float32) * 0.94
    a *= (1 + 0.04 * noise(W_, H_, 12, 41))[..., None]
    im = to_img(a)
    d = ImageDraw.Draw(im)
    c = (124, 98, 72)
    m = 9
    d.rectangle([m, m, W_ - m, H_ - m], outline=c, width=3)
    n = 5
    for k in range(n):
        x0 = m + k * (W_ - 2 * m) / n
        x1 = m + (k + 1) * (W_ - 2 * m) / n
        xm, ym = (x0 + x1) / 2, H_ / 2
        d.polygon([(x0 + 3, ym), (xm, m + 4), (x1 - 3, ym), (xm, H_ - m - 4)], outline=c, width=3)
        d.ellipse([xm - 4, ym - 4, xm + 4, ym + 4], fill=c)
    return im


def sign_cell(text):
    """Бронзовые буквы на облицовке (фото «вход»): полоса 1.7 × 0.3 м."""
    ppm = 240
    W_, H_ = px(1.7, ppm), px(0.3, ppm)
    a = np.ones((H_, W_, 3), np.float32) * np.array(STONE, np.float32)
    a *= (1 + 0.04 * noise(W_, H_, 30, 51))[..., None]
    im = to_img(a)
    d = ImageDraw.Draw(im)
    size = 44
    while True:
        f = ImageFont.truetype(FONT_B, size)
        bb = d.textbbox((0, 0), text, font=f)
        if bb[2] - bb[0] < W_ - 16 or size < 10:
            break
        size -= 2
    x = (W_ - (bb[2] - bb[0])) // 2 - bb[0]
    y = (H_ - (bb[3] - bb[1])) // 2 - bb[1]
    d.text((x + 2, y + 2), text, font=f, fill=(120, 108, 94))
    d.text((x, y), text, font=f, fill=(70, 56, 44))
    return im


# ---- синагога и пристройки (матовый атлас, 50 пикс/м)
SPM = 50


def rustic(wm, hm, base=STUCCO, seed=1, block=(1.8, 0.6), joints=True):
    """Рустованная штукатурка: горизонтальные швы через 0.6 м, вертикальные вразбежку."""
    W_, H_ = px(wm, SPM), px(hm, SPM)
    a = np.ones((H_, W_, 3), np.float32) * np.array(base, np.float32)
    a *= (1 + 0.03 * noise(W_, H_, 10, seed) + 0.02 * noise(W_, H_, 2, seed + 3))[..., None]
    if joints:
        y = hm - (np.arange(H_) + 0.5) / SPM
        x = (np.arange(W_) + 0.5) / SPM
        row = np.floor(y / block[1]).astype(int)
        jy = (y % block[1]) < 0.03
        X = x[None, :] + (row[:, None] % 2) * block[0] / 2
        jx = (X % block[0]) < 0.03
        m = jy[:, None] | jx
        a[m] *= 0.84
    return a


def win_grid(d, x0, y0, x1, y1, nx, ny, frame=(70, 78, 72), glass=((150, 160, 158), (80, 90, 92))):
    """Окно с частым переплётом (фото 2: зеленоватое стекло в металлической сетке)."""
    t = np.linspace(0, 1, max(1, y1 - y0))
    for k, tt in enumerate(t):
        c = tuple(int(glass[0][i] * (1 - tt) + glass[1][i] * tt) for i in range(3))
        d.line([(x0, y0 + k), (x1, y0 + k)], fill=c)
    for i in range(nx + 1):
        x = x0 + (x1 - x0) * i / nx
        d.line([(x, y0), (x, y1)], fill=frame, width=3)
    for j in range(ny + 1):
        y = y0 + (y1 - y0) * j / ny
        d.line([(x0, y), (x1, y)], fill=frame, width=3)


def syn_front_cell(wm, hm, win_w, win_h, win_z):
    """Боковая часть главного фасада синагоги: руст и крупное окно с частым переплётом."""
    im = to_img(rustic(wm, hm, seed=3))
    d = ImageDraw.Draw(im)
    W_, H_ = im.size
    x0 = int((wm - win_w) / 2 * SPM)
    x1 = x0 + int(win_w * SPM)
    y1 = int((hm - win_z) * SPM)
    y0 = y1 - int(win_h * SPM)
    d.rectangle([x0 - 5, y0 - 5, x1 + 5, y1 + 5], fill=(186, 186, 196))
    win_grid(d, x0, y0, x1, y1, max(2, round(win_w / 0.42)), max(3, round(win_h / 0.42)))
    return im


def syn_side_cell(wm, hm, seed):
    """Пролёт длинного фасада синагоги: высокое окно с полуциркульным верхом и наличником (оценка)."""
    im = to_img(rustic(wm, hm, seed=seed))
    d = ImageDraw.Draw(im)
    ww, wh, wz = 1.9, 4.6, 2.4
    x0 = int((wm - ww) / 2 * SPM)
    x1 = x0 + int(ww * SPM)
    y1 = int((hm - wz) * SPM)
    y0 = y1 - int(wh * SPM)
    r = (x1 - x0) // 2
    d.rectangle([x0 - 7, y0 - 7 + r, x1 + 7, y1 + 9], fill=(186, 186, 196))
    d.pieslice([x0 - 7, y0 - 7, x1 + 7, y0 + 2 * r + 7], 180, 360, fill=(186, 186, 196))
    d.rectangle([x0, y0 + r, x1, y1], fill=(80, 90, 96))
    d.pieslice([x0, y0, x1, y0 + 2 * r], 180, 360, fill=(80, 90, 96))
    im2 = Image.new('L', im.size, 0)
    d2 = ImageDraw.Draw(im2)
    d2.rectangle([x0, y0 + r, x1, y1], fill=255)
    d2.pieslice([x0, y0, x1, y0 + 2 * r], 180, 360, fill=255)
    g = Image.new('RGB', im.size)
    win_grid(ImageDraw.Draw(g), x0, y0, x1, y1, 4, 11)
    im.paste(g, (0, 0), im2)
    d.rectangle([x0 - 10, y1 + 4, x1 + 10, y1 + 12], fill=(176, 176, 186))      # подоконник
    # второй ярус — квадратное окно над аркой
    sy1 = int((hm - 7.9) * SPM)
    d.rectangle([x0 + 8, sy1 - int(1.3 * SPM), x1 - 8, sy1], fill=(80, 90, 96))
    win_grid(d, x0 + 8, sy1 - int(1.3 * SPM), x1 - 8, sy1, 3, 3)
    return im


def syn_portico_cell(wm, hm):
    """Стена за колоннами: руст, арочная дверь по центру (фото 2) и два окна по сторонам."""
    im = to_img(rustic(wm, hm, seed=9))
    d = ImageDraw.Draw(im)
    W_, H_ = im.size
    dw, dh = 2.2, 4.2
    x0 = int((wm - dw) / 2 * SPM)
    x1 = x0 + int(dw * SPM)
    y1 = H_ - int(0.6 * SPM)
    y0 = y1 - int(dh * SPM)
    r = (x1 - x0) // 2
    d.rectangle([x0 - 8, y0 + r - 8, x1 + 8, y1], fill=(180, 180, 190))
    d.pieslice([x0 - 8, y0 - 8, x1 + 8, y0 + 2 * r + 8], 180, 360, fill=(180, 180, 190))
    d.rectangle([x0, y0 + r, x1, y1], fill=(86, 72, 60))
    d.pieslice([x0, y0, x1, y0 + 2 * r], 180, 360, fill=(70, 80, 84))
    d.line([((x0 + x1) // 2, y0 + r), ((x0 + x1) // 2, y1)], fill=(60, 48, 40), width=3)
    for xc in (wm * 0.2, wm * 0.8):
        a0, a1 = int((xc - 0.8) * SPM), int((xc + 0.8) * SPM)
        b1 = H_ - int(2.6 * SPM)
        d.rectangle([a0 - 5, b1 - int(3.8 * SPM) - 5, a1 + 5, b1 + 5], fill=(186, 186, 196))
        win_grid(d, a0, b1 - int(3.8 * SPM), a1, b1, 4, 9)
    return im


def tymp_cell(wm, hm):
    """Тимпан фронтона со звездой Давида (фото 2). Треугольник: основание внизу, вершина — середина верха."""
    ppm = 60
    W_, H_ = px(wm, ppm), px(hm, ppm)
    a = np.ones((H_, W_, 3), np.float32) * np.array(STUCCO, np.float32) * 0.97
    a *= (1 + 0.02 * noise(W_, H_, 10, 61))[..., None]
    im = to_img(a)
    d = ImageDraw.Draw(im)
    cx, cy, R = W_ / 2, H_ * 0.58, H_ * 0.3
    for rot in (math.pi / 2, -math.pi / 2):
        pts = [(cx + R * math.cos(rot + k * 2 * math.pi / 3), cy - R * math.sin(rot + k * 2 * math.pi / 3))
               for k in range(3)]
        d.polygon(pts, outline=(150, 150, 162), width=7)
        d.polygon([(x + 2, y + 2) for x, y in pts], outline=(232, 232, 238), width=3)
    return im


def tiles_cell(wm, hm, seed):
    """Красная черепица (roof:colour=#bc6262): ряды вдоль ската."""
    ppm = 40
    W_, H_ = px(wm, ppm), px(hm, ppm)
    a = np.ones((H_, W_, 3), np.float32) * np.array(ROOF_RED, np.float32)
    y = (np.arange(H_) + 0.5) / ppm
    x = (np.arange(W_) + 0.5) / ppm
    row = np.floor(y / 0.32).astype(int)
    fy = (y % 0.32) / 0.32
    a *= (0.80 + 0.22 * fy)[:, None, None]
    X = x[None, :] + (row[:, None] % 2) * 0.12
    a *= np.where((X % 0.24) < 0.02, 0.85, 1.0)[..., None]
    a *= (1 + 0.06 * noise(W_, H_, 30, seed) + 0.05 * noise(W_, H_, 4, seed + 1))[..., None]
    return to_img(a)


def white_win_cell(wm, hm, v, seed, door=False):
    """Белая штукатурка, окно 1.4 × 1.6 м в тёмной раме (пристройки; расположение окон — оценка)."""
    a = rustic(wm, hm, base=WHITE, seed=seed, joints=False)
    W_, H_ = a.shape[1], a.shape[0]
    ww, wh, wz = (1.5, 2.6, 0.0) if door else (1.4, 1.6, 0.9)
    x0, x1 = int((wm - ww) / 2 * SPM), int((wm + ww) / 2 * SPM)
    y1 = H_ - int(wz * SPM)
    y0 = y1 - int(wh * SPM)
    a[y0 - 3:y1 + 3, x0 - 3:x1 + 3] = (90, 92, 96)
    a[y0:y1, x0:x1] = sky_glass(y1 - y0, x1 - x0, seed, ['sky', 'dark', 'blind', 'sky'][v % 4],
                                (150, 162, 176), (70, 80, 92))
    a[y0:y1, (x0 + x1) // 2 - 2:(x0 + x1) // 2 + 2] = (230, 230, 228)
    if not door:
        a[y1:y1 + 5, x0 - 6:x1 + 6] = (176, 176, 174)
    return to_img(a)


class Atlas:
    def __init__(self, name, W_, H_, pad=6):
        self.name, self.W, self.H, self.pad = name, W_, H_, pad
        self.cells = {}
        self.order = []

    def add(self, key, img):
        self.order.append((key, img))

    def pack(self):
        items = sorted(self.order, key=lambda t: -t[1].size[1])
        canvas = np.zeros((self.H, self.W, 3), np.uint8)
        x = y = shelf = 0
        p = self.pad
        for key, img in items:
            w, h = img.size
            if x + w + 2 * p > self.W:
                x, y = 0, y + shelf
                shelf = 0
            assert y + h + 2 * p <= self.H, 'атлас %s мал: %s' % (self.name, key)
            arr = np.pad(np.asarray(img.convert('RGB')), ((p, p), (p, p), (0, 0)), mode='edge')
            canvas[y:y + h + 2 * p, x:x + w + 2 * p] = arr
            self.cells[key] = (x + p, y + p, w, h)
            x += w + 2 * p
            shelf = max(shelf, h + 2 * p)
        self.H = -(-(y + shelf) // 16) * 16
        self.img = Image.fromarray(canvas[:self.H])

    def uv(self, key, fu, fv):
        x, y, w, h = self.cells[key]
        return ((x + 0.5 + fu * (w - 1)) / self.W, (y + 0.5 + fv * (h - 1)) / self.H)


GLASS = Atlas('glass', 2048, 2048)
MATTE = Atlas('matte', 2048, 2048)
ATL = {}
NSTRIP = 6
CROWN_W = (1.6, 2.4, 3.2)     # варианты ширины граней «короны» (под длину грани)


def build_atlases(syn):
    for v in range(NSTRIP):
        GLASS.add('strip%d' % v, strip_cell(v, 100 + v))
    for v in range(3):
        GLASS.add('slit%d' % v, slit_cell(v, 200 + v))
    GLASS.add('chan', chan_cell())
    for k, w in enumerate(CROWN_W):
        GLASS.add('crown%d' % k, crown_cell(w, 300 + k))
    GLASS.add('croof', croof_cell())
    GLASS.add('door', door_cell())
    MATTE.add('orn', orn_cell())
    MATTE.add('sign_en', sign_cell('CENTER · MENORAH ·'))
    MATTE.add('sign_ru', sign_cell('ЦЕНТР · МЕНОРА ·'))
    # синагога
    MATTE.add('syn_fn', syn_front_cell(syn['front_n'], SYN_CORN + 0.8, 2.2, 5.4, 2.6))
    MATTE.add('syn_fs', syn_front_cell(syn['front_s'], SYN_CORN + 0.8, 1.5, 4.4, 2.6))
    MATTE.add('syn_por', syn_portico_cell(syn['portico_w'], SYN_COL + 0.8))
    for k in range(2):
        MATTE.add('syn_side%d' % k, syn_side_cell(syn['bay'], SYN_CORN + 0.8, 70 + k))
    MATTE.add('syn_plain', to_img(rustic(4.0, SYN_CORN + 0.8, seed=81)))
    MATTE.add('syn_att', to_img(rustic(8.0, SYN_ATT - SYN_CORN, seed=82, joints=False)))
    MATTE.add('syn_gable', to_img(rustic(8.0, 3.0, seed=83, joints=False)))
    MATTE.add('tymp', tymp_cell(syn['portico_w'], SYN_PED - SYN_CORN))
    MATTE.add('roof_lo', tiles_cell(syn['att_len'], 2.9, 91))
    MATTE.add('roof_hi', tiles_cell(syn['att_len'], 6.6, 92))
    MATTE.add('roof_ped', tiles_cell(syn['portico_w'] / 2 + 0.6, 5.5, 93))
    for v in range(4):
        MATTE.add('wwin%d' % v, white_win_cell(3.0, 3.4, v, 400 + v))
    MATTE.add('wdoor', white_win_cell(3.0, 3.4, 0, 410, door=True))
    MATTE.add('wplain', to_img(rustic(3.0, 3.4, base=WHITE, seed=420, joints=False)))
    for At in (GLASS, MATTE):
        At.pack()
        for k in At.cells:
            ATL[k] = At


# ============================================================================ геометрия
class Group:
    """Треугольники одного узла glTF по материалам (координаты Z-up)."""

    def __init__(self, name):
        self.name = name
        self.prims = {}

    def tri(self, m, Pt, uv, col=(1, 1, 1), hint=None):
        Pt = [np.asarray(p, float) for p in Pt]
        n = np.cross(Pt[1] - Pt[0], Pt[2] - Pt[0])
        ln = np.linalg.norm(n)
        if ln < 1e-10:
            return
        if hint is not None and np.dot(n, hint) < 0:
            Pt = [Pt[0], Pt[2], Pt[1]]
            uv = [uv[0], uv[2], uv[1]]
            n = -n
        e = self.prims.setdefault(m, [[], [], [], []])
        e[0].append(np.array(Pt))
        e[1].append(np.repeat((n / ln)[None], 3, 0))
        e[2].append(np.asarray(uv, float))
        e[3].append(np.repeat(np.asarray(col, float)[None], 3, 0))

    def quad(self, m, Pt, uv, col=(1, 1, 1), hint=None):
        self.tri(m, [Pt[0], Pt[1], Pt[2]], [uv[0], uv[1], uv[2]], col, hint)
        self.tri(m, [Pt[0], Pt[2], Pt[3]], [uv[0], uv[2], uv[3]], col, hint)

    def ntris(self):
        return sum(len(e[0]) for e in self.prims.values())


NOUV = [(0, 0)] * 4


def v3(p2, z):
    return np.array([p2[0], p2[1], z], float)


class Frame:
    """Плоскость фасада: от p0 к p1 (p0 слева, если смотреть снаружи), n — наружу (контур против часовой)."""

    def __init__(self, p0, p1):
        self.p0 = np.asarray(p0, float)
        self.p1 = np.asarray(p1, float)
        self.L = float(np.linalg.norm(self.p1 - self.p0))
        self.d = (self.p1 - self.p0) / max(self.L, 1e-9)
        self.n = np.array([self.d[1], -self.d[0]])

    def pt(self, s, z, off=0.0):
        p = self.p0 + self.d * s + self.n * off
        return np.array([p[0], p[1], z])

    def hint(self, k=1.0):
        return np.array([self.n[0] * k, self.n[1] * k, 0.0])


def tris2d(poly):
    """shapely (Multi)Polygon в плоскости (s, z) -> треугольники против часовой."""
    out = []
    polys = [poly] if poly.geom_type == 'Polygon' else [q for q in getattr(poly, 'geoms', []) if q.geom_type == 'Polygon']
    for Pp in polys:
        if Pp.area < 1e-4:
            continue
        Pp = orient(Pp, 1.0)
        rings = [np.array(Pp.exterior.coords)[:-1]] + [np.array(r.coords)[:-1] for r in Pp.interiors]
        verts = np.vstack(rings)
        ends = np.cumsum([len(r) for r in rings]).astype(np.uint32)
        idx = np.asarray(earcut.triangulate_float64(verts, ends)).reshape(-1, 3)
        for a, b, c in idx:
            out.append((verts[a], verts[b], verts[c]))
    return out


def face_poly(g, m, F, poly2d, uvf, off=0.0, col=(1, 1, 1)):
    """Многоугольник в плоскости фасада (s, z) -> треугольники с uv = uvf(s, z), лицом наружу."""
    for t in tris2d(poly2d):
        g.tri(m, [F.pt(s, z, off) for s, z in t], [uvf(s, z) for s, z in t], col, F.hint())


def cell_rect(g, F, s0, s1, z0, z1, cell, crop=(0, 1, 0, 1), off=0.0):
    """Прямоугольник фасада с клеткой атласа; crop = (fu0, fu1, fz0, fz1) — доли клетки (fz от низа)."""
    At = ATL[cell]
    fu0, fu1, fz0, fz1 = crop
    uv = [At.uv(cell, fu0, 1 - fz0), At.uv(cell, fu1, 1 - fz0), At.uv(cell, fu1, 1 - fz1), At.uv(cell, fu0, 1 - fz1)]
    g.quad(At.name, [F.pt(s0, z0, off), F.pt(s1, z0, off), F.pt(s1, z1, off), F.pt(s0, z1, off)], uv, hint=F.hint())


def cells_v(g, F, s0, s1, z0, z1, zref, ch, cell_of, off=0.0):
    """Столбец клеток высотой ch от zref (клетка по ряду j: cell_of(j)); обрезка по [z0, z1]."""
    j0 = int(math.floor((z0 - zref) / ch + 1e-6))
    j1 = int(math.ceil((z1 - zref) / ch - 1e-6))
    for j in range(j0, j1):
        za, zz = zref + j * ch, zref + (j + 1) * ch
        a, b = max(za, z0), min(zz, z1)
        if b - a < 1e-3:
            continue
        c = cell_of(j)
        if c:
            cell_rect(g, F, s0, s1, a, b, c, (0, 1, (a - za) / ch, (b - za) / ch), off)


def tface(g, col, a, b, za, zb):
    """Однотонная вертикальная грань a-b (материал trim)."""
    g.quad('trim', [v3(a, za), v3(b, za), v3(b, zb), v3(a, zb)], NOUV, lin(col))


def flat(g, m, poly, z, up=True, col=(1, 1, 1), uvf=None):
    polys = [poly] if poly.geom_type == 'Polygon' else [q for q in getattr(poly, 'geoms', []) if q.geom_type == 'Polygon']
    for Pp in polys:
        for t in tris2d(Pp):
            zz = [z(*p) if callable(z) else z for p in t]
            uv = [uvf(*p) for p in t] if uvf else [(0, 0)] * 3
            g.tri(m, [v3(p, h) for p, h in zip(t, zz)], uv, lin(col) if m == 'trim' else col,
                  np.array([0, 0, 1.0 if up else -1.0]))


def prism(g, plan, z0, z1, col, top=True, bottom=False):
    Pp = orient(Polygon(plan), 1.0)
    ring = np.array(Pp.exterior.coords)[:-1]
    for i in range(len(ring)):
        tface(g, col, ring[i], ring[(i + 1) % len(ring)], z0, z1)
    if top:
        flat(g, 'trim', Pp, z1, True, col)
    if bottom:
        flat(g, 'trim', Pp, z0, False, col)


def fbox(g, F, s0, s1, z0, z1, o0, o1, col, front=None, top=True, bottom=True):
    """Брус на фасаде: по s от s0 до s1, по высоте z0..z1, выступ o0..o1 (наружу); front — клетка лицевой грани."""
    if front:
        cell_rect(g, F, s0, s1, z0, z1, front, off=o1)
    else:
        g.quad('trim', [F.pt(s0, z0, o1), F.pt(s1, z0, o1), F.pt(s1, z1, o1), F.pt(s0, z1, o1)], NOUV, lin(col),
               F.hint())
    sd = np.array([F.d[0], F.d[1], 0.0])
    g.quad('trim', [F.pt(s0, z0, o0), F.pt(s0, z0, o1), F.pt(s0, z1, o1), F.pt(s0, z1, o0)], NOUV, lin(col), -sd)
    g.quad('trim', [F.pt(s1, z0, o1), F.pt(s1, z0, o0), F.pt(s1, z1, o0), F.pt(s1, z1, o1)], NOUV, lin(col), sd)
    if top:
        g.quad('trim', [F.pt(s0, z1, o1), F.pt(s1, z1, o1), F.pt(s1, z1, o0), F.pt(s0, z1, o0)], NOUV, lin(col),
               np.array([0, 0, 1.0]))
    if bottom:
        g.quad('trim', [F.pt(s0, z0, o0), F.pt(s1, z0, o0), F.pt(s1, z0, o1), F.pt(s0, z0, o1)], NOUV, lin(col),
               np.array([0, 0, -1.0]))


def reveal(g, F, s0, s1, z0, z1, depth, col, sides=(True, True, True, True)):
    """Откосы проёма (левый, правый, низ, верх) глубиной depth внутрь стены."""
    sd = np.array([F.d[0], F.d[1], 0.0])
    up = np.array([0, 0, 1.0])
    L, R, B, T = sides
    if L:
        g.quad('trim', [F.pt(s0, z0, 0), F.pt(s0, z0, -depth), F.pt(s0, z1, -depth), F.pt(s0, z1, 0)], NOUV, lin(col), sd)
    if R:
        g.quad('trim', [F.pt(s1, z0, 0), F.pt(s1, z0, -depth), F.pt(s1, z1, -depth), F.pt(s1, z1, 0)], NOUV, lin(col), -sd)
    if B:
        g.quad('trim', [F.pt(s0, z0, 0), F.pt(s1, z0, 0), F.pt(s1, z0, -depth), F.pt(s0, z0, -depth)], NOUV,
               lin(mul(col, 1.08)), up)
    if T:
        g.quad('trim', [F.pt(s0, z1, 0), F.pt(s1, z1, 0), F.pt(s1, z1, -depth), F.pt(s0, z1, -depth)], NOUV,
               lin(mul(col, 0.7)), -up)


def mul(c, k):
    return tuple(min(255, x * k) for x in c)


def cyl(g, c, r0, r1, z0, z1, col, n=16, top=False):
    """Усечённый конус (колонна, капитель)."""
    for k in range(n):
        a0, a1 = 2 * math.pi * k / n, 2 * math.pi * (k + 1) / n
        p = [np.array([c[0] + r0 * math.cos(a0), c[1] + r0 * math.sin(a0), z0]),
             np.array([c[0] + r0 * math.cos(a1), c[1] + r0 * math.sin(a1), z0]),
             np.array([c[0] + r1 * math.cos(a1), c[1] + r1 * math.sin(a1), z1]),
             np.array([c[0] + r1 * math.cos(a0), c[1] + r1 * math.sin(a0), z1])]
        am = (a0 + a1) / 2
        g.quad('trim', p, NOUV, lin(col), np.array([math.cos(am), math.sin(am), 0.0]))
        if top:
            g.tri('trim', [np.array([c[0], c[1], z1]), p[3], p[2]], [(0, 0)] * 3, lin(col), np.array([0, 0, 1.0]))


# ============================================================================ окружение: что заслоняет фасады
class Vol:
    def __init__(self, name, poly, top):
        self.name, self.poly, self.top = name, poly, top


VOLS = []


def exposure(F, own, zmin=ZB):
    """Участки фасада F, не закрытые соседними объёмами: [(s0, s1, zb)] — открыто выше zb."""
    strip = Polygon([F.pt(0, 0, 0.04)[:2], F.pt(F.L, 0, 0.04)[:2], F.pt(F.L, 0, 0.3)[:2], F.pt(0, 0, 0.3)[:2]])
    cuts = {0.0, F.L}
    hits = []
    for V in VOLS:
        if V.name == own:
            continue
        it = strip.intersection(V.poly)
        if it.is_empty or it.area < 1e-3:
            continue
        for q in getattr(it, 'geoms', [it]):
            if q.area < 1e-3:
                continue
            ss = [(np.array(c) - F.p0) @ F.d for c in q.exterior.coords]
            a, b = max(0.0, min(ss)), min(F.L, max(ss))
            if b - a > 0.02:
                hits.append((a, b, V.top))
                cuts |= {a, b}
    cuts = sorted(cuts)
    segs = []
    for a, b in zip(cuts[:-1], cuts[1:]):
        if b - a < 0.02:
            continue
        m = (a + b) / 2
        zb = max([zmin] + [h for (p, q, h) in hits if p <= m <= q])
        if segs and abs(segs[-1][2] - zb) < 1e-6 and abs(segs[-1][1] - a) < 1e-6:
            segs[-1] = (segs[-1][0], b, zb)
        else:
            segs.append((a, b, zb))
    return segs


# ============================================================================ башни
class Tower:
    def __init__(self, k):
        t = TW[k]
        self.k = k
        self.iu, self.iv = CELL[k]
        self.H = float(t['height'])
        self.N = int(round(self.H / FH))
        self.top = ZF + self.H
        self.roof = self.top - PAR
        c = np.array([self.iu * A, self.iv * A])
        h, n = A / 2, NOTCH
        q = [(-h + n, -h), (h - n, -h), (h - n, -h + n), (h, -h + n), (h, h - n), (h - n, h - n), (h - n, h),
             (-h + n, h), (-h + n, h - n), (-h, h - n), (-h, -h + n), (-h + n, -h + n)]
        self.uvp = [c + np.array(p) for p in q]
        self.plan = orient(Polygon([P(*p) for p in self.uvp]), 1.0)
        self.crown = site_poly(t['crown'])
        self.osm = t['osm']


def entrance_faces(towers):
    """Грани с входом: середина грани у точки entrance=main из OSM."""
    out = {}
    for e in SITE['entrances']:
        p = np.array(e['xy']) - _O
        best = None
        for T_ in towers:
            ring = np.array(T_.plan.exterior.coords)
            for i in range(len(ring) - 1):
                F = Frame(ring[i], ring[i + 1])
                if F.L < 5:
                    continue
                s = (p - F.p0) @ F.d
                d = abs((p - F.p0) @ F.n)
                if -1 < s < F.L + 1 and (best is None or d < best[0]):
                    best = (d, T_.k, i, s)
        if best and best[0] < 1.5:
            out[(best[1], best[2])] = best[3]
    return out


def first_floor_above(z):
    return ZF + FH * math.ceil((z - ZF) / FH - 1e-6)


def tower_main_face(g, T_, F, segs, entr, sign):
    """Основной фасад башни (19.1 м): облицовка с проёмами, ленты окон, узкие окна, вставки, портал."""
    L, top = F.L, T_.top
    sc = L / 2
    zexp = lambda s0, s1: max([zb for a, b, zb in segs if b > s0 and a < s1] or [top])  # noqa: E731
    region = unary_union([box(a, zb, b, top) for a, b, zb in segs if zb < top - 0.3])
    if region.is_empty:
        return
    holes = []
    stone_uv = lambda s, z: ((s - (sc - WW / 2)) / 4.1, -(z - ZF) / 3.5)      # noqa: E731
    z_strip_top = top - 7.0
    # --- ленты окон
    for j in range(7):
        c = sc + (j - 3) * PITCH
        s0, s1 = c - WW / 2, c + WW / 2
        zlo = ZF + 2 * FH if (entr is not None and 1 <= j <= 5) else ZF + 0.6
        ze = zexp(s0, s1)
        if ze > zlo - 0.3:
            zlo = first_floor_above(ze + 0.3)
        if z_strip_top - zlo < 1.5:
            continue
        holes.append(box(s0, zlo, s1, z_strip_top))
        reveal(g, F, s0, s1, zlo, z_strip_top, REV, mul(STONE, 0.86))
        cells_v(g, F, s0, s1, zlo, z_strip_top, ZF, FH,
                lambda jj, jx=j: 'strip%d' % int(hash2(T_.k * 31 + jx, jj, 7) * NSTRIP), off=-REV)
    # --- два ряда узких окон и вставки между ними
    rows = [(top - 3.4, top - 1.3), (top - 6.2, top - 4.2)]
    for j in range(7):
        c = sc + (j - 3) * PITCH
        for ri, (za, zz) in enumerate(rows):
            if zexp(c - 0.6, c + 0.6) > za - 0.3:
                continue
            for s0 in (c - WW / 2, c + WW / 2 - 0.38):
                holes.append(box(s0, za, s0 + 0.38, zz))
                reveal(g, F, s0, s0 + 0.38, za, zz, REV, mul(STONE, 0.86))
                cell_rect(g, F, s0, s0 + 0.38, za, zz, 'slit%d' % int(hash2(T_.k, j * 2 + ri, 3) * 3), off=-REV)
        if zexp(c - 0.62, c + 0.62) < top - 4.5:
            fbox(g, F, c - 0.6125, c + 0.6125, top - 4.15, top - 3.45, 0.0, 0.09, mul(STONE, 0.9), front='orn')
    # --- портал входа
    if entr is not None:
        pg = float(ground(*F.pt(sc, 0)[:2]))
        z0 = min(ZF, pg) - 0.05
        holes.append(box(sc - 3.0, z0, sc + 3.0, ZF + 6.0))
        reveal(g, F, sc - 3.0, sc + 3.0, z0, ZF + 6.0, 0.9, GRANITE, (True, True, False, True))
        cell_rect(g, F, sc - 3.0, sc + 3.0, ZF, ZF + 6.0, 'door', off=-0.9)
        g.quad('trim', [F.pt(sc - 3.0, z0 + 0.02, 0), F.pt(sc + 3.0, z0 + 0.02, 0), F.pt(sc + 3.0, z0 + 0.02, -0.9),
                        F.pt(sc - 3.0, z0 + 0.02, -0.9)], NOUV, lin((120, 112, 104)), np.array([0, 0, 1.0]))
        fbox(g, F, sc - 3.7, sc - 3.0, z0, ZF + 6.0, 0.0, 0.5, GRANITE, top=False, bottom=False)
        fbox(g, F, sc + 3.0, sc + 3.7, z0, ZF + 6.0, 0.0, 0.5, GRANITE, top=False, bottom=False)
        fbox(g, F, sc - 3.7, sc + 3.7, ZF + 6.0, ZF + 6.9, 0.0, 0.5, GRANITE)
        g.quad('trim', [F.pt(sc - 3.0, ZF + 6.0, 0.5), F.pt(sc + 3.0, ZF + 6.0, 0.5), F.pt(sc + 3.0, ZF + 6.0, 0.0),
                        F.pt(sc - 3.0, ZF + 6.0, 0.0)], NOUV, lin(mul(GRANITE, 0.72)), np.array([0, 0, -1.0]))
        if sign:
            for cell, s0 in (('sign_en', sc - 5.55), ('sign_ru', sc + 3.85)):
                cell_rect(g, F, s0, s0 + 1.7, ZF + 2.35, ZF + 2.65, cell, off=0.012)
    wall = region.difference(unary_union(holes)) if holes else region
    face_poly(g, 'stone', F, wall, stone_uv)
    cornice(g, F, segs, top)


def cornice(g, F, segs, top):
    """Тёмная бронзовая полоса карниза по верху открытых участков."""
    for a, b, zb in segs:
        if zb < top - 0.35:
            fbox(g, F, a, b, top - 0.35, top, 0.0, 0.07, BRONZE, bottom=True, top=False)


def tower_notch_face(g, T_, F, segs):
    """Грань утопленного угла — тёмное стекло по этажам."""
    for a, b, zb in segs:
        if zb >= T_.top - 0.4:
            continue
        cells_v(g, F, a, b, max(zb, ZB), T_.top - 0.35, ZF, FH, lambda j: 'chan')
    cornice(g, F, segs, T_.top)


def build_tower(g, T_, entr):
    ring = np.array(T_.plan.exterior.coords)
    for i in range(len(ring) - 1):
        F = Frame(ring[i], ring[i + 1])
        segs = exposure(F, T_.osm)
        if F.L > 5:
            e = entr.get((T_.k, i))
            tower_main_face(g, T_, F, segs, e, sign=(e is not None and T_.k == 0))
        else:
            tower_notch_face(g, T_, F, segs)
    # кровля, парапет, отлив
    inner = T_.plan.buffer(-0.3, join_style=2)
    flat(g, 'trim', inner, T_.roof, True, (150, 148, 144))
    ir = np.array(orient(inner, 1.0).exterior.coords)
    for i in range(len(ir) - 1):
        tface(g, mul(STONE, 0.9), ir[i + 1], ir[i], T_.roof, T_.top)
    cap = T_.plan.buffer(0.07, join_style=2).difference(inner)
    flat(g, 'trim', cap, T_.top + 0.02, True, BRONZE)
    build_crown(g, T_)


def build_crown(g, T_):
    """Стеклянная «корона» по контуру OSM: грани с фермами «крестом», стеклянный шатёр."""
    ring = np.array(T_.crown.exterior.coords)
    z0, z1 = T_.roof, T_.top + C_H
    cxy = np.array(T_.crown.centroid.coords[0])
    apex = v3(cxy, z1 + 0.7)
    for i in range(len(ring) - 1):
        F = Frame(ring[i], ring[i + 1])
        if F.L < 0.05:
            continue
        k = int(np.argmin([abs(F.L - w) for w in CROWN_W]))
        cell_rect(g, F, 0, F.L, z0, z1, 'crown%d' % k)
        At = ATL['croof']
        g.tri('glass', [v3(ring[i], z1), v3(ring[i + 1], z1), apex],
              [At.uv('croof', 0, 1), At.uv('croof', 1, 1), At.uv('croof', 0.5, 0)], hint=np.array([0, 0, 1.0]))
    # бронзовый обод по верху граней
    rim = T_.crown.buffer(0.06, join_style=2).difference(T_.crown.buffer(-0.12, join_style=2))
    flat(g, 'trim', rim, z1 + 0.02, True, BRONZE)


# ============================================================================ синагога «Золота Роза»
def syn_geometry():
    nb = SITE['neighbours']
    r = uv_rect(nb['synagogue']['footprint'])
    pr = uv_rect(nb['portico']['footprint'])
    u0, v0, u1, v1 = r
    return dict(rect=r, portico=pr, front_n=v1 - pr[3], front_s=pr[1] - v0, portico_w=pr[3] - pr[1],
                bay=(u1 - u0) / 5, att_len=(u1 - u0) - 2.4)


def build_synagogue(g, syn):
    u0, v0, u1, v1 = syn['rect']
    pu0, pv0, pu1, pv1 = syn['portico']
    zc = ZF + SYN_CORN
    ch = SYN_CORN + 0.8          # клетки стен: от ZF - 0.8 до карниза
    # --- стены
    corners = [(u0, v0), (u1, v0), (u1, v1), (u0, v1)]
    for i in range(4):
        a, b = P(*corners[i]), P(*corners[(i + 1) % 4])
        F = Frame(a, b)
        segs = exposure(F, 'synagogue')
        for sa, sb, zb in segs:
            if zb >= zc - 0.2:
                continue
            if i == 3:          # запад: главный фасад (от северного угла к южному)
                parts = [(0, syn['front_n'], 'syn_fn'), (syn['front_n'], syn['front_n'] + syn['portico_w'], 'syn_por'),
                         (syn['front_n'] + syn['portico_w'], F.L, 'syn_fs')]
            elif i in (0, 2):   # длинные фасады: 5 пролётов с окнами
                parts = [(F.L * k / 5, F.L * (k + 1) / 5, 'syn_side%d' % (k % 2)) for k in range(5)]
            else:
                parts = [(F.L * k / 4, F.L * (k + 1) / 4, 'syn_plain') for k in range(4)]
            for ps0, ps1, cell in parts:
                s0, s1 = max(ps0, sa), min(ps1, sb)
                if s1 - s0 < 0.01:
                    continue
                if cell == 'syn_por':
                    hz = SYN_COL + 0.8
                    z_top = ZF + SYN_COL
                    zb_ = max(zb, ZB)
                    cell_rect(g, F, s0, s1, zb_, z_top, cell,
                              ((s0 - ps0) / (ps1 - ps0), (s1 - ps0) / (ps1 - ps0), (zb_ - ZB) / hz, 1.0))
                    continue
                zb_ = max(zb, ZB)
                cell_rect(g, F, s0, s1, zb_, zc, cell,
                          ((s0 - ps0) / (ps1 - ps0), (s1 - ps0) / (ps1 - ps0), (zb_ - ZB) / ch, 1.0))
            # карниз: антаблемент с выносом
            fbox(g, F, sa - 0.0, sb, zc - 1.0, zc - 0.35, 0.0, 0.12, mul(STUCCO, 0.97), bottom=True, top=False)
            fbox(g, F, sa - 0.0, sb, zc - 0.35, zc, 0.0, 0.42, mul(STUCCO, 1.02))
    # --- аттик и кровля (вальмы нет: гамбрельная с фронтонами на торцах, roof:shape=gambrel в OSM)
    ins = 1.2
    au0, av0, au1, av1 = u0 + ins, v0 + ins, u1 - ins, v1 - ins
    flat(g, 'trim', rect_poly((u0, v0, u1, v1)).difference(rect_poly((au0, av0, au1, av1))), zc + 0.01, True,
         (150, 150, 156))
    zat = ZF + SYN_ATT
    ac = [(au0, av0), (au1, av0), (au1, av1), (au0, av1)]
    for i in range(4):
        F = Frame(P(*ac[i]), P(*ac[(i + 1) % 4]))
        cell_rect(g, F, 0, F.L, zc, zat, 'syn_att', (0, min(1, F.L / 8.0), 0, 1))
        fbox(g, F, 0, F.L, zat - 0.3, zat, 0.0, 0.18, mul(STUCCO, 1.02))
    # гамбрельная кровля вдоль u: нижние скаты круче, верхние положе
    W2 = (av1 - av0) / 2
    vb = 2.6
    zbk, zr = ZF + SYN_ATT + 1.5, ZF + SYN_RIDGE
    prof = [(av0, zat), (av0 + vb, zbk), (av0 + W2, zr), (av1 - vb, zbk), (av1, zat)]
    names = ['roof_lo', 'roof_hi', 'roof_hi', 'roof_lo']
    for k in range(4):
        (va, za), (vb_, zb_) = prof[k], prof[k + 1]
        cell = names[k]
        At = ATL[cell]
        lo_first = za < zb_
        pts = [v3(P(au0 - 0.3, va), za), v3(P(au1 + 0.3, va), za), v3(P(au1 + 0.3, vb_), zb_),
               v3(P(au0 - 0.3, vb_), zb_)]
        if lo_first:
            uvs = [At.uv(cell, 0, 1), At.uv(cell, 1, 1), At.uv(cell, 1, 0), At.uv(cell, 0, 0)]
        else:
            uvs = [At.uv(cell, 0, 0), At.uv(cell, 1, 0), At.uv(cell, 1, 1), At.uv(cell, 0, 1)]
        g.quad('matte', pts, uvs, hint=np.array([0, 0, 1.0]))
    for uu, sgn in ((au0, -1), (au1, 1)):            # фронтоны кровли на торцах
        poly = [(v, z) for v, z in prof]
        At = ATL['syn_gable']
        for a_, b_, c_ in ((0, 1, 4), (1, 3, 4), (1, 2, 3)):
            pa, pb, pc = poly[a_], poly[b_], poly[c_]
            g.tri('matte', [v3(P(uu, p[0]), p[1]) for p in (pa, pb, pc)],
                  [At.uv('syn_gable', (p[0] - av0) / (av1 - av0), 1 - (p[1] - zat) / 3.0) for p in (pa, pb, pc)],
                  hint=np.array([*(EU * sgn), 0.0]))
    for (uu, vv) in ((u0 + 7.5, v1 - 4.0), (u0 + 19.0, v1 - 3.6), (u1 - 6.0, v0 + 3.8)):   # трубы (фото 1)
        c = P(uu, vv)
        prism(g, [c + (-EU - EV) * 0.45, c + (EU - EV) * 0.45, c + (EU + EV) * 0.45, c + (-EU + EV) * 0.45],
              zat, zr + 0.4, (150, 104, 92))
    # --- портик: стилобат, колонны, антаблемент, фронтон
    Fw = Frame(P(pu0, pv1), P(pu0, pv0))          # плоскость фронта портика (смотрит на запад)
    depth = u0 - pu0                               # вынос портика от стены
    zst = ZF + 0.6
    prism(g, [P(pu0 - 0.6, pv0 - 0.3), P(u0, pv0 - 0.3), P(u0, pv1 + 0.3), P(pu0 - 0.6, pv1 + 0.3)], ZB, zst,
          mul(STUCCO, 0.92))
    for k in range(3):                             # ступени
        o = 0.6 + 0.35 * (k + 1)
        prism(g, [P(pu0 - o, pv0 + 0.5), P(pu0 - o + 0.36, pv0 + 0.5), P(pu0 - o + 0.36, pv1 - 0.5),
                  P(pu0 - o, pv1 - 0.5)], ZB, zst - 0.2 * (k + 1), mul(STUCCO, 0.9))
    cols = SITE['columns']
    for cdat in cols:
        c = np.array(cdat['center']) - _O
        r = cdat['diameter'] / 2
        cu = to_uv(c)
        cxy = P(pu0 + r + 0.15, cu[1])           # колонны — у фронта портика, на оси OSM по v
        sq = [cxy + (-EU - EV) * (r + 0.1), cxy + (EU - EV) * (r + 0.1), cxy + (EU + EV) * (r + 0.1),
              cxy + (-EU + EV) * (r + 0.1)]
        prism(g, sq, zst, zst + 0.3, mul(STUCCO, 1.0))
        cyl(g, cxy, r * 0.98, r * 0.92, zst + 0.3, zst + 0.55, mul(STUCCO, 1.02))
        cyl(g, cxy, r * 0.86, r * 0.74, zst + 0.55, ZF + SYN_COL - 1.15, mul(STUCCO, 1.04))
        cyl(g, cxy, r * 0.76, r * 1.0, ZF + SYN_COL - 1.15, ZF + SYN_COL - 0.2, mul(STUCCO, 0.95), n=12)
        sq2 = [cxy + (-EU - EV) * (r + 0.12), cxy + (EU - EV) * (r + 0.12), cxy + (EU + EV) * (r + 0.12),
               cxy + (-EU + EV) * (r + 0.12)]
        prism(g, sq2, ZF + SYN_COL - 0.2, ZF + SYN_COL, mul(STUCCO, 1.02))
    # антаблемент: архитрав+фриз и карниз с выносом
    zcol = ZF + SYN_COL
    prism(g, [P(pu0, pv0), P(u0, pv0), P(u0, pv1), P(pu0, pv1)], zcol, zc - 0.35, mul(STUCCO, 1.0), bottom=True)
    prism(g, [P(pu0 - 0.4, pv0 - 0.4), P(u0, pv0 - 0.4), P(u0, pv1 + 0.4), P(pu0 - 0.4, pv1 + 0.4)], zc - 0.35, zc,
          mul(STUCCO, 1.03), bottom=True)
    # фронтон: тимпан, раскреповка и скаты
    zped = ZF + SYN_PED
    vm = (pv0 + pv1) / 2
    At = ATL['tymp']
    tri = [(pv1, zc), (pv0, zc), (vm, zped)]
    g.tri('matte', [v3(P(pu0 - 0.1, v), z) for v, z in tri],
          [At.uv('tymp', (pv1 - v) / (pv1 - pv0), 1 - (z - zc) / (zped - zc)) for v, z in tri], hint=np.array([*-EU, 0]))
    for (va, vb_) in ((pv0 - 0.4, vm), (pv1 + 0.4, vm)):
        a2, b2 = np.array([va, zc]), np.array([vb_, zped + 0.35])
        d2 = unit(b2 - a2)
        nrm = np.array([-d2[1], d2[0]]) * (0.4 if vb_ > va else -0.4)
        for (ua, ub) in ((pu0 - 0.45, u0 + 0.5),):
            pts = [(a2, 0), (b2, 0), (b2 + nrm, 1), (a2 + nrm, 1)]
            g.quad('trim', [v3(P(ua, p[0]), p[1]) for p, _ in pts], NOUV, lin(mul(STUCCO, 1.03)),
                   np.array([*-EU, 0]))
            # скат кровли фронтона
            At2 = ATL['roof_ped']
            top_a, top_b = a2 + nrm, b2 + nrm
            g.quad('matte', [v3(P(ua, top_a[0]), top_a[1]), v3(P(ua, top_b[0]), top_b[1]),
                             v3(P(ub, top_b[0]), top_b[1]), v3(P(ub, top_a[0]), top_a[1])],
                   [At2.uv('roof_ped', 0, 1), At2.uv('roof_ped', 1, 1), At2.uv('roof_ped', 1, 0),
                    At2.uv('roof_ped', 0, 0)], hint=np.array([0, 0, 1.0]))
            g.quad('trim', [v3(P(ua, a2[0]), a2[1]), v3(P(ua, b2[0]), b2[1]), v3(P(ua, top_b[0]), top_b[1]),
                            v3(P(ua, top_a[0]), top_a[1])], NOUV, lin(mul(STUCCO, 1.0)), np.array([*-EU, 0]))
    _ = depth


# ============================================================================ белые пристройки
def build_white(g, name, poly_uv, ztop, floors, roof_extra=None):
    """Пристройка: белые стены с окнами по этажам (расположение окон — оценка), плоская кровля с парапетом."""
    u0, v0, u1, v1 = poly_uv
    zt = ZF + ztop
    fh = ztop / floors
    corners = [(u0, v0), (u1, v0), (u1, v1), (u0, v1)]
    for i in range(4):
        F = Frame(P(*corners[i]), P(*corners[(i + 1) % 4]))
        nb = max(1, int(round(F.L / 3.0)))
        bw = F.L / nb
        for sa, sb, zb in exposure(F, name):
            if zb >= zt - 0.2:
                continue
            for b in range(nb):
                s0, s1 = max(sa, b * bw), min(sb, (b + 1) * bw)
                if s1 - s0 < 0.01:
                    continue

                def cell_of(j, b=b, i=i):
                    if j < 0:
                        return 'wplain'
                    if j >= floors:
                        return 'wplain'
                    return 'wwin%d' % int(hash2(i * 17 + b, j, len(name)) * 4)
                fu0, fu1 = (s0 - b * bw) / bw, (s1 - b * bw) / bw
                j0 = int(math.floor((max(zb, ZB) - ZF) / fh))
                for j in range(j0, floors + 1):
                    za, zz = ZF + j * fh, min(ZF + (j + 1) * fh, zt)
                    a, c_ = max(za, zb, ZB), zz
                    if c_ - a < 0.01:
                        continue
                    cell = cell_of(j)
                    cell_rect(g, F, s0, s1, a, c_, cell, (fu0, fu1, (a - za) / fh, (c_ - za) / fh))
            fbox(g, F, sa, sb, zt - 0.25, zt, 0.0, 0.06, (196, 196, 194), bottom=True, top=False)
    poly = rect_poly(poly_uv)
    inner = poly.buffer(-0.25, join_style=2)
    flat(g, 'trim', inner, zt - 0.6, True, (126, 126, 126))
    ir = np.array(orient(inner, 1.0).exterior.coords)
    for k in range(len(ir) - 1):
        tface(g, (206, 206, 202), ir[k + 1], ir[k], zt - 0.6, zt)
    flat(g, 'trim', poly.difference(inner), zt + 0.01, True, (190, 190, 188))
    if roof_extra:
        roof_extra(g, poly_uv, zt - 0.6)


def annex_roof(g, r, zr):
    """Кровля восточной пристройки (фото 1): будка выхода, кондиционеры, спутниковые антенны."""
    u0, v0, u1, v1 = r
    c = P(u0 + 3.0, v1 - 4.0)
    q = [c + (-EU * 2.0 - EV * 2.2), c + (EU * 2.0 - EV * 2.2), c + (EU * 2.0 + EV * 2.2), c + (-EU * 2.0 + EV * 2.2)]
    prism(g, q, zr, zr + 3.0, WHITE)
    for k, vv in enumerate((v0 + 4.0, v0 + 6.5, v0 + 9.0, v1 - 10.0)):
        c = P(u1 - 2.2, vv)
        prism(g, [c + (-EU * 0.9 - EV * 0.6), c + (EU * 0.9 - EV * 0.6), c + (EU * 0.9 + EV * 0.6),
                  c + (-EU * 0.9 + EV * 0.6)], zr, zr + 1.1, (206, 208, 210))
    for uu, vv in ((u0 + 1.6, v0 + 12.0), (u0 + 1.6, v0 + 15.0), (u0 + 4.5, v1 - 8.0)):
        c = P(uu, vv)
        cyl(g, c, 0.05, 0.05, zr, zr + 1.0, (120, 120, 120), n=6)
        dc = c - EU * 0.15
        cyl(g, dc, 0.05, 0.55, zr + 0.9, zr + 1.35, (224, 224, 222), n=12, top=True)


# ============================================================================ рельеф
def build_ground(g):
    xs = _T['x0'] + np.arange(_TH.shape[1]) * _T['step'] - OX
    ys = _T['y0'] + np.arange(_TH.shape[0]) * _T['step'] - OY
    Z = _TH - OZ - 0.03
    col = lin((128, 126, 122))
    for j in range(len(ys) - 1):
        for i in range(len(xs) - 1):
            Pq = [(xs[i], ys[j], Z[j, i]), (xs[i + 1], ys[j], Z[j, i + 1]), (xs[i + 1], ys[j + 1], Z[j + 1, i + 1]),
                  (xs[i], ys[j + 1], Z[j + 1, i])]
            g.quad('trim', Pq, NOUV, col, np.array([0, 0, 1.0]))


# ============================================================================ экспорт glTF
STONE_IMG = None
MATS = {
    'stone': dict(rough=0.82, metal=0.0, repeat=True),
    'glass': dict(atlas=GLASS, rough=0.12, metal=0.55),
    'matte': dict(atlas=MATTE, rough=0.86, metal=0.0),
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
        img = d['atlas'].img if 'atlas' in d else (STONE_IMG if m == 'stone' else None)
        if img is not None:
            buf = io.BytesIO()
            img.save(buf, 'JPEG', quality=90, optimize=True)
            images.append({"bufferView": push(buf.getvalue()), "mimeType": "image/jpeg", "name": m})
            textures.append({"sampler": 1 if d.get('repeat') else 0, "source": len(images) - 1})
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
            pl, nl, ul, cl = g.prims[m]
            pos = to_yup(np.concatenate(pl).reshape(-1, 3))
            nrm = to_yup(np.concatenate(nl).reshape(-1, 3))
            uv = np.concatenate(ul).reshape(-1, 2).astype(np.float32)
            attrs = [("POSITION", pos, "VEC3"), ("NORMAL", nrm, "VEC3"), ("TEXCOORD_0", uv, "VEC2")]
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
    gltf = {"asset": {"version": "2.0", "generator": "build_menorah.py"},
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
def main():
    global STONE_IMG
    syn = syn_geometry()
    build_atlases(syn)
    STONE_IMG = stone_tile()
    nb = SITE['neighbours']
    towers = [Tower(k) for k in range(len(TW))]
    for T_ in towers:
        VOLS.append(Vol(T_.osm, T_.plan, T_.roof))
    r_syn = syn['rect']
    VOLS.append(Vol('synagogue', rect_poly(r_syn), ZF + SYN_CORN))
    pr = syn['portico']
    r_ae, r_as, r_wn = (uv_rect(nb[k]['footprint']) for k in ('annex_e', 'annex_s', 'wing_n'))
    # пристройки примыкают к синагоге и башням вплотную: границы — по соседям (OSM расходится на десятки см)
    r_ae = (r_syn[2], r_ae[1], r_ae[2], r_ae[3])
    r_as = (towers[0].uvp[10][0] + NOTCH, r_as[1], r_as[2], r_syn[1])
    r_as = (r_as[0], A / 2 + 0.0, r_as[2], r_syn[1]) if r_as[1] < A / 2 else r_as
    r_wn = (r_wn[0], r_syn[3], r_wn[2], r_wn[3])
    VOLS.append(Vol('annex_e', rect_poly(r_ae), ZF + H_ANNEX_E - 0.6))
    VOLS.append(Vol('annex_s', rect_poly(r_as), ZF + H_ANNEX_S - 0.6))
    VOLS.append(Vol('wing_n', rect_poly(r_wn), ZF + H_WING_N - 0.6))

    groups = {k: Group(k) for k in ('Menorah_Towers', 'Golden_Rose', 'Annex_East', 'Annex_South', 'Wing_North',
                                     'Ground')}
    entr = entrance_faces(towers)
    for T_ in towers:
        build_tower(groups['Menorah_Towers'], T_, entr)
    build_synagogue(groups['Golden_Rose'], syn)
    build_white(groups['Annex_East'], 'annex_e', r_ae, H_ANNEX_E, 4, annex_roof)
    build_white(groups['Annex_South'], 'annex_s', r_as, H_ANNEX_S, 2)
    build_white(groups['Wing_North'], 'wing_n', r_wn, H_WING_N, 2)
    build_ground(groups['Ground'])
    order = ['Menorah_Towers', 'Golden_Rose', 'Annex_East', 'Annex_South', 'Wing_North', 'Ground']
    size = write_glb([groups[k] for k in order], OUT, {
        "units": "m", "up": "Y", "north": "-Z",
        "origin": "центр контура OSM relation/3206479 и минимальная отметка рельефа под ним (см. site.json)",
        "site_origin_scene_m": SITE['origin'],
        "optional": "Ground — рельеф участка из site.json, для отдельного просмотра; на карте скрыт",
    })
    tris = sum(groups[k].ntris() for k in order if k != 'Ground')
    print('%s: %.0f KB, %d треугольников без Ground (%s); атласы: glass %dx%d, matte %dx%d, stone %dx%d' % (
        OUT.name, size / 1024, tris, ', '.join('%s %d' % (k, groups[k].ntris()) for k in order[:-1]),
        GLASS.W, GLASS.H, MATTE.W, MATTE.H, *STONE_IMG.size))
    print('сетка: сторона %.2f м, поворот %.2f°, входы на гранях %s' % (A, math.degrees(_th), sorted(entr)))
    if '--textures' in sys.argv:
        (HERE / 'preview').mkdir(exist_ok=True)
        GLASS.img.save(HERE / 'preview' / 'atlas_glass.jpg', quality=90)
        MATTE.img.save(HERE / 'preview' / 'atlas_matte.jpg', quality=90)
        STONE_IMG.save(HERE / 'preview' / 'stone.jpg', quality=90)


if __name__ == '__main__':
    main()
