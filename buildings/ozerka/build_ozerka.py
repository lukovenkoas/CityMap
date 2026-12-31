"""
Генератор 3D-модели: Центральний міський ринок «Озерка» (Дніпро) — вся территория рынка одним блоком:
главный корпус-ангар с полукруглой крышей, крылья и магазины на фасадной (восточной) стороне, ротонда на углу
Майдану Озерного, павильоны и плотно стоящие крытые ряды, тыльные стены рядов по периметру.

Запуск:  python build_ozerka.py   ->  ozerka.glb (glTF 2.0, метры, Y вверх, текстуры внутри)
Нужны: numpy, pillow, shapely, mapbox_earcut. Данные карты — только site.json (см. extract_site.py).

Система координат при построении — как у карты, со сдвигом: x восток, y север, z вверх; начало — центр контура
главного корпуса из OSM (way/207172085), z = 0 — минимальная отметка рельефа под его вершинами.
При экспорте (x, y, z) -> (x, z, -y): ось −Z модели смотрит на север, поворачивать при установке не нужно.

Что взято с фотографий (buildings/ozerka/*), положение и размеры деталей — оценка по фото, не по чертежам:
  * главный корпус — ангар ~36 x 86 м, ось на азимут ~105° (восток — запад), полукруглая крыша: карниз 9 м,
    конёк 16 м (как в OSM), на коньке световой фонарь; крыша тёмно-коричневая, средняя полоса светлее;
  * восточный торец — арка с белым ободом, витраж из синего стекла с белыми пилонами, золотая надпись «Озерка»
    с росчерком и фигура ангела над ней, жёлтый пояс с красными буквами «ЦЕНТРАЛЬНИЙ РИНОК», внизу белые колонны,
    входы, баннеры, «ОБМІН ВАЛЮТ»;
  * крылья по бокам — двухэтажные, белые и кремовые, с красными пилястрами и красным зубчатым фризом;
    справа «Эра цветов», «eva» (фронтон с вывеской), «ОБУВЬ / ЛЮСТРЫ»; слева павильон с цветочным панно и арки
    «ЛАСКАВО ПРОСИМО!»; на углу Майдану Озерного — ротонда с фонариком, «ЕКОНОМ АПТЕКА»;
  * вся остальная территория — плотные крытые ряды и ангары из профлиста разных цветов, ориентированы с востока
    на запад; по ул. Пастера и Майдану Озерному снаружи видна их глухая тыльная стена, на Майдан Озерный выходят
    киоски; с севера (жилые дома) — забор из профлиста; с востока — площадь перед фасадом и небольшая парковка.
Расположение рядов условное (процедурное), вывески рядов и киосков — обобщённые товарные группы.
"""
import io
import json
import math
import struct
from pathlib import Path

import mapbox_earcut as earcut
import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont
from shapely.geometry import LineString, MultiPolygon, Point, Polygon
from shapely.geometry.polygon import orient
from shapely.ops import unary_union

HERE = Path(__file__).parent
OUT = HERE / 'ozerka.glb'
SITE = json.loads((HERE / 'site.json').read_text(encoding='utf-8'))
OX, OY, OZ = SITE['origin']['x'], SITE['origin']['y'], SITE['origin']['z']

FONT_B = 'C:/Windows/Fonts/arialbd.ttf'
FONT_R = 'C:/Windows/Fonts/arial.ttf'
FONT_I = 'C:/Windows/Fonts/ariali.ttf'
FONT_SCRIPT = 'C:/Windows/Fonts/Gabriola.ttf'
FONT_SERIF = 'C:/Windows/Fonts/cambriab.ttf'
FONT_C = 'C:/Windows/Fonts/calibrib.ttf'
FONT_N = 'C:/Windows/Fonts/bahnschrift.ttf'

# ============================================================================ рельеф и контуры
_T = SITE['terrain']
_TH = np.array(_T['h'])


def ground(x, y):
    """Отметка рельефа сцены в осях модели."""
    r = np.clip((np.asarray(y) + OY - _T['y0']) / _T['step'], 0, _TH.shape[0] - 1.001)
    c = np.clip((np.asarray(x) + OX - _T['x0']) / _T['step'], 0, _TH.shape[1] - 1.001)
    ri, ci = np.floor(r).astype(int), np.floor(c).astype(int)
    fr, fc = r - ri, c - ci
    h = (_TH[ri, ci] * (1 - fr) * (1 - fc) + _TH[ri, ci + 1] * (1 - fr) * fc +
         _TH[ri + 1, ci] * fr * (1 - fc) + _TH[ri + 1, ci + 1] * fr * fc)
    return h - OZ


def lp(pts):
    return orient(Polygon([(x - OX, y - OY) for x, y in pts]).buffer(0), 1.0)


def sp(x, y):
    """Точка из координат сцены в оси модели."""
    return np.array([x - OX, y - OY])


def polys_of(g):
    if g is None or g.is_empty:
        return []
    if isinstance(g, Polygon):
        return [g]
    return [p for p in getattr(g, 'geoms', []) if isinstance(p, Polygon) and p.area > 0.05]


def unit(v):
    v = np.asarray(v, float)
    return v / (np.linalg.norm(v) + 1e-12)


def v2(p):
    return np.array(p[:2], float)


MARKET = lp(SITE['market'])
BLD = {k: lp(v['pts']) for k, v in SITE['buildings'].items()}
PRT = {k: lp(v['pts']) for k, v in SITE['parts'].items()}

AZ = 105.0                                                  # ось главного корпуса и рядов
U = np.array([math.sin(math.radians(AZ)), math.cos(math.radians(AZ))])   # к фасаду (восток-юго-восток)
V = np.array([-U[1], U[0]])                                  # поперёк (северо-северо-восток)


def P2(u, v):
    return U * u + V * v


def uvof(p):
    p = v2(p)
    return float(p @ U), float(p @ V)


def gstat(poly):
    cs = np.array(poly.exterior.coords)
    c = poly.centroid
    h = np.append(ground(cs[:, 0], cs[:, 1]), ground(c.x, c.y))
    return float(h.mean()), float(h.min())


# стороны территории (контур против часовой): восток (фасад), север (жилые дома), Пастера, Майдан Озерний
_ring = list(MARKET.exterior.coords)[:-1]


def _nearest(x, y):
    q = sp(x, y)
    return min(range(len(_ring)), key=lambda i: np.hypot(*(np.array(_ring[i]) - q)))


_anch = {'east': _nearest(21, 272), 'north': _nearest(41, 506), 'pastera': _nearest(-178, 565),
         'maidan': _nearest(-306, 449)}
_order = ['east', 'north', 'pastera', 'maidan']
SIDES = {}
for i, k in enumerate(_order):
    a, b = _anch[k], _anch[_order[(i + 1) % 4]]
    idx = [a]
    while idx[-1] != b:
        idx.append((idx[-1] + 1) % len(_ring))
    SIDES[k] = [np.array(_ring[j]) for j in idx]
SIDE_LS = {k: LineString(v) for k, v in SIDES.items()}


def side_of(p):
    q = Point(*p[:2])
    return min(SIDE_LS, key=lambda k: SIDE_LS[k].distance(q))


INNER = MARKET.buffer(-0.05)

# ============================================================================ текстуры: общие помощники


def font(path, size):
    for p in (path, FONT_B, FONT_R):
        try:
            return ImageFont.truetype(p, max(4, int(size)))
        except OSError:
            continue
    return ImageFont.load_default()


def fit_text(d, text, box, path=FONT_B, fill=(255, 255, 255), stroke=0, stroke_fill=None, align='c'):
    x0, y0, x1, y1 = box
    w, h = x1 - x0, y1 - y0
    if w < 3 or h < 3:
        return
    size = h * 1.4
    while size > 5:
        f = font(path, size)
        sw = int(round(stroke * size)) if isinstance(stroke, float) else stroke
        bb = d.textbbox((0, 0), text, font=f, stroke_width=sw)
        tw, th = bb[2] - bb[0], bb[3] - bb[1]
        if tw <= w and th <= h:
            break
        size *= 0.93
    x = x0 + (w - tw) / 2 if align == 'c' else x0
    d.text((x - bb[0], y0 + (h - th) / 2 - bb[1]), text, font=f, fill=fill, stroke_width=sw,
           stroke_fill=stroke_fill)


def value_noise(w, h, cells, seed):
    rng = np.random.default_rng(seed)
    gw, gh = max(2, int(w / cells) + 2), max(2, int(h / cells) + 2)
    a = rng.random((gh, gw)).astype(np.float32)
    im = Image.fromarray((a * 255).astype(np.uint8)).resize((w, h), Image.BICUBIC)
    return np.asarray(im, np.float32) / 255.0 - 0.5


class Canvas:
    """Развёртка грани: s — метры вдоль грани, z — метры по высоте (от zlo до zhi)."""

    def __init__(self, L, R, zlo, zhi, base=(240, 240, 236), mode='RGB'):
        self.L, self.R, self.zlo, self.zhi = L, R, zlo, zhi
        self.img = Image.new(mode, (max(4, int(round(L * R))), max(4, int(round((zhi - zlo) * R)))), base)
        self.d = ImageDraw.Draw(self.img, 'RGBA')

    def X(self, s):
        return s * self.R

    def Y(self, z):
        return (self.zhi - z) * self.R

    def box(self, s0, z0, s1, z1):
        return [self.X(s0), self.Y(z1), self.X(s1) - 1, self.Y(z0) - 1]

    def rect(self, s0, z0, s1, z1, fill, outline=None, width=1):
        self.d.rectangle(self.box(s0, z0, s1, z1), fill=fill, outline=outline, width=width)

    def poly(self, pts, fill):
        self.d.polygon([(self.X(s), self.Y(z)) for s, z in pts], fill=fill)

    def line(self, pts, fill, width_m):
        self.d.line([(self.X(s), self.Y(z)) for s, z in pts], fill=fill, width=max(1, int(width_m * self.R)))

    def ellipse(self, s0, z0, s1, z1, fill, outline=None, width=1):
        self.d.ellipse(self.box(s0, z0, s1, z1), fill=fill, outline=outline, width=width)

    def text(self, s0, z0, s1, z1, txt, **kw):
        fit_text(self.d, txt, self.box(s0, z0, s1, z1), **kw)

    def paste(self, im, s0, z0, s1, z1):
        b = self.box(s0, z0, s1, z1)
        w, h = int(b[2] - b[0] + 1), int(b[3] - b[1] + 1)
        im = im.resize((max(1, w), max(1, h)), Image.LANCZOS)
        if im.mode == 'RGBA':
            self.img.paste(im, (int(b[0]), int(b[1])), im)
        else:
            self.img.paste(im, (int(b[0]), int(b[1])))


GOODS = [(214, 52, 40), (240, 150, 30), (250, 210, 60), (110, 170, 60), (60, 130, 60), (150, 90, 50),
         (230, 230, 220), (200, 60, 120), (80, 120, 200), (170, 40, 60), (240, 120, 100), (90, 60, 40)]
WORDS = ['ОВОЧІ', 'ФРУКТИ', "М'ЯСО", 'РИБА', 'СИР', 'МОЛОКО', 'ХЛІБ', 'МЕД', 'СПЕЦІЇ', 'КАВА', 'ЧАЙ', 'ГОРІХИ',
         'КВІТИ', 'ОДЯГ', 'ВЗУТТЯ', 'СУМКИ', 'ТКАНИНИ', 'ПОСУД', 'ГОСПТОВАРИ', 'ІГРАШКИ', 'ВАГИ', 'КЛЮЧІ',
         'ТЕЛЕФОНИ', 'БІЖУТЕРІЯ', 'НАСІННЯ', 'ЗООТОВАРИ', 'СОЛОДОЩІ', 'КОВБАСИ', 'ДЛЯ ДОМУ', 'КОСМЕТИКА',
         'СУХОФРУКТИ', 'ЯЙЦЯ', 'ТЮЛЬ', 'БІЛИЗНА']
SIGN_BG = [(200, 30, 40), (30, 90, 170), (40, 140, 60), (250, 200, 40), (240, 120, 30), (250, 250, 245),
           (120, 40, 140), (20, 160, 170), (230, 60, 120), (60, 60, 64)]
AWN = [((200, 40, 40), (245, 245, 240)), ((40, 130, 60), (245, 245, 240)), ((40, 80, 160), (245, 245, 240)),
       ((240, 190, 40), (220, 60, 40)), ((230, 110, 30), (250, 230, 200)), ((200, 40, 40), (250, 210, 60))]


def sign_board(cv, s0, z0, s1, z1, rng, word=None):
    bg = SIGN_BG[rng.integers(len(SIGN_BG))]
    fg = (30, 30, 30) if sum(bg) > 600 or bg == (250, 200, 40) else (255, 255, 255)
    cv.rect(s0, z0, s1, z1, bg)
    cv.text(s0 + 0.12, z0 + 0.05, s1 - 0.12, z1 - 0.05, word or WORDS[rng.integers(len(WORDS))], path=FONT_B,
            fill=fg)


def goods(cv, s0, z0, s1, z1, rng, rows=3):
    """Пёстрый товар на полках / прилавке."""
    hz = (z1 - z0) / rows
    for r in range(rows):
        s = s0 + 0.05
        while s < s1 - 0.1:
            w = rng.uniform(0.12, 0.45)
            c = np.array(GOODS[rng.integers(len(GOODS))]) * rng.uniform(0.75, 1.05)
            cv.rect(s, z0 + r * hz + 0.04, min(s1 - 0.05, s + w), z0 + (r + 1) * hz - rng.uniform(0.02, 0.15),
                    tuple(int(x) for x in np.clip(c, 0, 255)))
            s += w + rng.uniform(0.0, 0.06)


def stalls_tex(seed, Lm=18.0, R=40):
    """Фасад торговых рядов со стороны прохода: открытые прилавки, роллеты, маркизы, вывески (z от −0.2 до 3.2)."""
    rng = np.random.default_rng(seed)
    cv = Canvas(Lm, R, -0.2, 3.2, (110, 110, 108))
    s = 0.0
    while s < Lm - 0.01:
        w = min(rng.uniform(1.8, 3.4), Lm - s)
        if Lm - s - w < 1.2:
            w = Lm - s
        kind = rng.choice(['open', 'open', 'shutter', 'half', 'open'])
        if kind == 'shutter':
            col = [(150, 156, 160), (110, 140, 170), (120, 150, 110), (190, 180, 150), (170, 170, 172)][
                rng.integers(5)]
            cv.rect(s, -0.2, s + w, 2.55, col)
            for z in np.arange(0.0, 2.55, 0.09):
                cv.line([(s, z), (s + w, z)], tuple(int(c * 0.82) for c in col), 0.02)
        else:
            cv.rect(s, -0.2, s + w, 2.55, (46, 42, 40))
            goods(cv, s + 0.1, 1.0, s + w - 0.1, 2.4, rng, rows=3)
            cv.rect(s + 0.05, 0.0, s + w - 0.05, 0.95, (150, 120, 90))       # прилавок
            goods(cv, s + 0.1, 0.75, s + w - 0.1, 1.05, rng, rows=1)
            if kind == 'half':
                col = (160, 164, 168)
                cv.rect(s, 1.7, s + w, 2.55, col)
                for z in np.arange(1.7, 2.55, 0.09):
                    cv.line([(s, z), (s + w, z)], (130, 132, 136), 0.02)
        # маркиза и вывеска
        a, b = AWN[rng.integers(len(AWN))]
        if rng.random() < 0.7:
            k = 0
            x = s
            while x < s + w - 0.01:
                cv.rect(x, 2.55, min(s + w, x + 0.3), 2.85, a if k % 2 == 0 else b)
                x += 0.3
                k += 1
            sign_board(cv, s + 0.15, 2.88, s + w - 0.15, 3.18, rng)
        else:
            sign_board(cv, s + 0.1, 2.6, s + w - 0.1, 3.1, rng)
        cv.rect(s, -0.2, s + 0.06, 3.2, (70, 70, 72))                          # стойка
        s += w
    return cv.img


def kiosk_tex(seed, Lm=24.0, R=40):
    """Ряд киосков на улицу: витрины в алюминиевых рамах, крупные вывески (z от −0.2 до 3.6)."""
    rng = np.random.default_rng(seed)
    cv = Canvas(Lm, R, -0.2, 3.6, (225, 225, 222))
    s = 0.0
    while s < Lm - 0.01:
        w = min(rng.uniform(2.5, 4.5), Lm - s)
        if Lm - s - w < 1.5:
            w = Lm - s
        frame = (215, 218, 220)
        cv.rect(s, -0.2, s + w, 2.7, frame)
        # витрина и дверь
        cv.rect(s + 0.12, 0.35, s + w - 0.12, 2.55, (60, 74, 86))
        goods(cv, s + 0.2, 0.4, s + w - 0.2, 1.9, rng, rows=3)
        dw = 0.9
        ds = s + w - 0.2 - dw if rng.random() < 0.5 else s + 0.2
        cv.rect(ds, 0.0, ds + dw, 2.2, (90, 104, 116))
        cv.rect(ds, 0.0, ds + dw, 2.2, None, (200, 204, 206), 2)
        for m in np.arange(s + 0.12, s + w - 0.12, 1.2):
            cv.rect(m, 0.35, m + 0.05, 2.55, frame)
        # товар у входа (вёдра, тазы)
        if rng.random() < 0.4:
            goods(cv, s + 0.1, -0.2, s + w * 0.5, 0.5, rng, rows=1)
        if rng.random() < 0.6:
            sign_board(cv, s + 0.05, 2.75, s + w - 0.05, 3.55, rng)
        else:
            cv.rect(s, 2.7, s + w, 3.6, (232, 232, 228))
            sign_board(cv, s + w * 0.15, 2.85, s + w * 0.85, 3.4, rng)
        cv.rect(s, -0.2, s + 0.08, 3.6, (180, 182, 184))
        s += w
    return cv.img


def corr_tex(n=256, ribs=10, base=228):
    """Профлист (рёбра по u): светло-серый, тонируется цветом материала. 256 px = 2 м."""
    x = (np.arange(n) + 0.5) / n * ribs
    prof = 0.86 + 0.14 * np.cos(2 * np.pi * x) ** 2 * np.sign(np.cos(2 * np.pi * x)) * 0.5 + 0.07
    img = np.ones((n, n, 3), np.float32) * base
    img *= prof[None, :, None]
    img *= (1 + 0.05 * value_noise(n, n, 50, 3) + 0.03 * value_noise(n, n, 6, 4))[..., None]
    return Image.fromarray(np.clip(img, 0, 255).astype(np.uint8))


def roof_tex(n=256, ribs=6, seed=5):
    """Кровля из профнастила: рёбра поперёк конька, лёгкие потёки."""
    x = (np.arange(n) + 0.5) / n * ribs
    t = (x % 1.0)
    prof = np.where(t < 0.18, 1.08 - 0.25 * np.abs(t - 0.09) / 0.09, 0.93)
    img = np.ones((n, n, 3), np.float32) * 232
    img *= prof[None, :, None]
    img *= (1 + 0.08 * value_noise(n, n, 40, seed) + 0.05 * value_noise(n, n, 5, seed + 1))[..., None]
    return Image.fromarray(np.clip(img, 0, 255).astype(np.uint8))


def membrane_tex(n=256):
    img = np.ones((n, n, 3), np.float32) * 225
    img *= (1 + 0.08 * value_noise(n, n, 40, 21) + 0.04 * value_noise(n, n, 6, 22))[..., None]
    img[(np.arange(n) % (n // 4)) < 2] *= 0.9
    return Image.fromarray(np.clip(img, 0, 255).astype(np.uint8))


def poly_canopy_tex(n=128):
    """Поликарбонат над проходами: светлый с рёбрами."""
    x = (np.arange(n) + 0.5) / n * 4
    prof = 0.9 + 0.1 * (np.abs((x % 1.0) - 0.5) < 0.08)
    img = np.ones((n, n, 3), np.float32) * np.array([226, 234, 236], np.float32)
    img *= prof[None, :, None]
    img *= (1 + 0.05 * value_noise(n, n, 20, 30))[..., None]
    return Image.fromarray(np.clip(img, 0, 255).astype(np.uint8))


def brick_tex(n=256, base=(176, 92, 62), R=64):
    rng = np.random.default_rng(7)
    img = np.ones((n, n, 3), np.float32) * np.array(base, np.float32)
    bh, bw = int(0.075 * R), int(0.25 * R)
    for r in range(0, n, bh):
        off = (bw // 2) * ((r // bh) % 2)
        img[r:r + 1] = (205, 200, 190)
        for c in range(-off, n, bw):
            img[r:r + bh, max(0, c):max(0, c) + 1] = (205, 200, 190)
            img[r + 1:r + bh, max(0, c + 1):max(0, c + bw)] *= rng.uniform(0.85, 1.1)
    return Image.fromarray(np.clip(img, 0, 255).astype(np.uint8))


# ---------------------------------------------------------------------------- «старые» корпуса рынка
CREAM, WHITE, RED, RED_D = (232, 222, 196), (240, 238, 232), (172, 46, 40), (140, 36, 32)


def crenel_frieze(cv, s0, s1, z, h=0.55, col=RED, bg=None):
    """Красный зубчатый фриз под карнизом: полоса и ряд «зубцов» (как на фото фасадов рынка)."""
    if bg:
        cv.rect(s0, z - h, s1, z, bg)
    cv.rect(s0, z - 0.12, s1, z, col)
    cv.rect(s0, z - h, s1, z - h + 0.08, col)
    x = s0 + 0.1
    while x < s1 - 0.2:
        cv.rect(x, z - h + 0.08, x + 0.28, z - 0.25, col)
        x += 0.56


def arched_window(cv, s0, s1, z0, z1, frame=RED, glass=(70, 84, 96), grille=(235, 235, 230)):
    w = s1 - s0
    r = w / 2
    cv.rect(s0 - 0.12, z0 - 0.12, s1 + 0.12, z1 - r, frame)
    cv.ellipse(s0 - 0.12, z1 - 2 * r - 0.12, s1 + 0.12, z1 + 0.12, frame)
    cv.rect(s0, z0, s1, z1 - r, glass)
    cv.ellipse(s0, z1 - 2 * r, s1, z1, glass)
    for k in range(1, 4):
        x = s0 + w * k / 4
        cv.line([(x, z0), (x, z1 - r * 0.3)], grille, 0.04)
    for z in np.arange(z0 + 0.35, z1 - r, 0.45):
        cv.line([(s0, z), (s1, z)], grille, 0.04)
    cv.d.arc(cv.box(s0 + w * 0.2, z1 - 2 * r + w * 0.2, s1 - w * 0.2, z1 - w * 0.2), 180, 360, fill=grille,
             width=max(1, int(0.04 * cv.R)))


def rect_window(cv, s0, s1, z0, z1, frame=RED, glass=(72, 86, 98), white=(236, 236, 232)):
    cv.rect(s0 - 0.14, z0 - 0.14, s1 + 0.14, z1 + 0.14, frame)
    cv.rect(s0, z0, s1, z1, glass)
    cv.line([((s0 + s1) / 2, z0), ((s0 + s1) / 2, z1)], white, 0.05)
    cv.line([(s0, z1 - (z1 - z0) * 0.3), (s1, z1 - (z1 - z0) * 0.3)], white, 0.05)
    cv.poly([((s0 + s1) / 2 - 0.25, z1 + 0.14), ((s0 + s1) / 2 + 0.25, z1 + 0.14), ((s0 + s1) / 2 + 0.15, z1 + 0.5),
             ((s0 + s1) / 2 - 0.15, z1 + 0.5)], frame)   # замковый камень


def flower_panel(cv, s0, z0, s1, z1, rng):
    """Панно с цветами в простенках второго этажа (на фото — букеты/цветы на белом)."""
    cv.rect(s0 - 0.1, z0 - 0.1, s1 + 0.1, z1 + 0.1, RED)
    cv.rect(s0, z0, s1, z1, (246, 243, 236))
    cx = (s0 + s1) / 2
    for k in range(9):
        a = rng.uniform(0, 2 * np.pi)
        r = rng.uniform(0.0, 0.32) * (s1 - s0)
        x, z = cx + r * math.cos(a), (z0 + z1) / 2 + 0.15 + r * math.sin(a) * 0.8
        cv.line([(x, z), (cx, z0 + 0.2)], (60, 120, 50), 0.05)
    for k in range(9):
        a = rng.uniform(0, 2 * np.pi)
        r = rng.uniform(0.0, 0.32) * (s1 - s0)
        x, z = cx + r * math.cos(a), (z0 + z1) / 2 + 0.15 + r * math.sin(a) * 0.8
        rr = rng.uniform(0.12, 0.22)
        col = [(220, 60, 90), (240, 160, 40), (250, 230, 80), (200, 40, 50), (240, 120, 160), (250, 250, 250)][
            rng.integers(6)]
        cv.ellipse(x - rr, z - rr, x + rr, z + rr, col)
        cv.ellipse(x - rr * 0.35, z - rr * 0.35, x + rr * 0.35, z + rr * 0.35, (240, 200, 60))


def old_module(cv, s0, s1, H, kind, rng):
    """Модуль фасада старых корпусов: пилястра, окно 1-го этажа (арочное), окно/панно 2-го этажа, зубчатый фриз."""
    w = s1 - s0
    base = CREAM if kind == 'cream' else WHITE
    cv.rect(s0, -2.0, s1, H, base)
    cv.rect(s0, -2.0, s1, 0.5, (150, 60, 50))                              # цоколь
    cv.rect(s0, 0.5, s0 + 0.55, H - 0.6, RED if kind != 'plain' else (205, 196, 172))   # пилястра
    m = s0 + 0.55 + (w - 0.55) / 2
    if kind == 'plain':
        rect_window(cv, m - 0.75, m + 0.75, 1.0, 2.6, frame=(200, 192, 170))
        rect_window(cv, m - 0.75, m + 0.75, H * 0.55, H * 0.55 + 1.5, frame=(200, 192, 170))
        cv.rect(s0, H - 0.4, s1, H, (215, 206, 182))
        return
    arched_window(cv, m - 0.7, m + 0.7, 0.9, min(3.4, H * 0.42))
    if kind == 'white' and rng.random() < 0.6:
        flower_panel(cv, m - 0.9, H * 0.5, m + 0.9, H * 0.5 + 1.6, rng)
    else:
        rect_window(cv, m - 0.65, m + 0.65, H * 0.52, H * 0.52 + 1.5)
    crenel_frieze(cv, s0, s1, H - 0.25)
    cv.rect(s0, H - 0.25, s1, H, (225, 220, 210))


def old_tex(kind, H=8.0, R=40, seed=1):
    rng = np.random.default_rng(seed)
    cv = Canvas(10.0, R, 0.0, H, CREAM)
    old_module(cv, 0.0, 5.0, H, kind, rng)
    old_module(cv, 5.0, 10.0, H, kind, rng)
    return cv.img


def clerestory_tex(R=40):
    cv = Canvas(4.0, R, 0.0, 2.5, WHITE)
    cv.rect(0.3, 0.3, 3.7, 2.1, (70, 92, 130))
    for x in (1.15, 2.0, 2.85):
        cv.rect(x - 0.03, 0.3, x + 0.03, 2.1, (230, 230, 228))
    cv.rect(0.3, 1.15, 3.7, 1.21, (230, 230, 228))
    return cv.img


# ============================================================================ геометрия
class Group:
    """Треугольники одного узла glTF по материалам (координаты Z-up)."""

    def __init__(self, name):
        self.name = name
        self.prims = {}

    def _add(self, m, P, N, UV):
        e = self.prims.setdefault(m, [[], [], [], [], 0])
        n = len(P)
        e[0].append(np.asarray(P, np.float64))
        e[1].append(np.asarray(N, np.float64))
        e[2].append(np.asarray(UV, np.float64))
        e[3].append(np.arange(n) + e[4])
        e[4] += n

    def poly(self, m, pts, uvs, n=None):
        """Плоский выпуклый многоугольник; n — нормаль лицевой стороны (обход подстраивается)."""
        P = np.asarray(pts, np.float64)
        nn = newell(P)
        if np.linalg.norm(nn) < 1e-10:
            return
        if n is not None and nn @ np.asarray(n, float) < 0:
            P = P[::-1]
            uvs = list(uvs)[::-1]
            nn = -nn
        nn = unit(nn)
        for i in range(1, len(P) - 1):
            self._add(m, [P[0], P[i], P[i + 1]], [nn] * 3, [uvs[0], uvs[i], uvs[i + 1]])


def newell(P):
    n = np.zeros(3)
    for i in range(len(P)):
        a, b = P[i], P[(i + 1) % len(P)]
        n += np.array([(a[1] - b[1]) * (a[2] + b[2]), (a[2] - b[2]) * (a[0] + b[0]), (a[0] - b[0]) * (a[1] + b[1])])
    return n


def tiled_uv(P, n):
    P, n = np.asarray(P, float), unit(n)
    if abs(n[2]) > 0.7:
        return [(p[0], -p[1]) for p in P]
    hdir = unit([-n[1], n[0], 0.0])
    return [(p @ hdir, -p[2]) for p in P]


def tquad(g, m, pts, n=None):
    P = np.asarray(pts, float)
    nn = newell(P) if n is None else np.asarray(n, float)
    g.poly(m, P, tiled_uv(P, nn), nn)


def hexa(g, m, q, skip=(), mats=None):
    """Шестигранник по 8 вершинам: q[0..3] — одна грань, q[4..7] — противоположная."""
    q = np.asarray(q, float)
    cen = q.mean(0)
    faces = [(0, 1, 2, 3), (4, 5, 6, 7), (0, 1, 5, 4), (1, 2, 6, 5), (2, 3, 7, 6), (3, 0, 4, 7)]
    for k, f in enumerate(faces):
        if k in skip:
            continue
        P = q[list(f)]
        n = newell(P)
        if np.linalg.norm(n) < 1e-9:
            continue
        if n @ (P.mean(0) - cen) < 0:
            P, n = P[::-1], -n
        g.poly((mats or {}).get(k, m), P, tiled_uv(P, n), n)


def box_uv(g, m, p, u, v, a0, a1, b0, b1, z0, z1, skip=(), mats=None):
    """Брус в осях (u, v) от точки p: a — вдоль u, b — вдоль v, z — высота."""
    p, u, v = v2(p), v2(u), v2(v)
    q = []
    for z in (z0, z1):
        for a, b in ((a0, b0), (a1, b0), (a1, b1), (a0, b1)):
            xy = p + u * a + v * b
            q.append((xy[0], xy[1], z))
    hexa(g, m, q, skip=skip, mats=mats)


def surf(g, m, poly, zf, uvf, up=True):
    """Поверхность над многоугольником (можно с дырами): z = zf(x, y), должна быть плоской на каждом куске."""
    for P in polys_of(poly):
        P = orient(P, 1.0)
        rings = [np.array(P.exterior.coords)[:-1]] + [np.array(r.coords)[:-1] for r in P.interiors]
        verts = np.vstack(rings)
        ends = np.cumsum([len(r) for r in rings]).astype(np.uint32)
        idx = np.asarray(earcut.triangulate_float64(verts, ends)).reshape(-1, 3)
        for a, b, c in idx:
            T = [verts[a], verts[b], verts[c]]
            P3 = np.array([(p[0], p[1], zf(p[0], p[1])) for p in T])
            nn = np.cross(P3[1] - P3[0], P3[2] - P3[0])
            if np.linalg.norm(nn) < 1e-10:
                continue
            if (nn[2] < 0) == up:
                P3, T, nn = P3[[0, 2, 1]], [T[0], T[2], T[1]], -nn
            g._add(m, P3, [unit(nn)] * 3, [uvf(p[0], p[1]) for p in T])


def slab(c, ax, n, t0, t1, big=3000.0):
    return Polygon([c + n * t0 - ax * big, c + n * t0 + ax * big, c + n * t1 + ax * big, c + n * t1 - ax * big])


def block(g, poly, c, ax, prof, zg, zb, roof_m, wall_fn, roof_up=True):
    """Объём над многоугольником poly: крыша — кусочно-плоская по профилю prof [(t, h)] поперёк оси ax
    (t — расстояние от линии через c вдоль левой нормали n), стены по всем рёбрам контура от zb до крыши.
    wall_fn(g, a, b, z0, za, zb_, nrm, edge) рисует участок стены a->b (nrm — наружу)."""
    c, ax = v2(c), unit(ax)
    n = np.array([-ax[1], ax[0]])
    ts = [float(t) for t, _ in prof]
    hs = [float(h) for _, h in prof]

    def tf(x, y):
        return (x - c[0]) * n[0] + (y - c[1]) * n[1]

    def zf(x, y):
        return zg + float(np.interp(tf(x, y), ts, hs))

    bounds = [-1e4] + ts + [1e4]
    cut_ts = ts if len(ts) > 1 else []
    for i in range(len(bounds) - 1):
        piece = poly.intersection(slab(c, ax, n, bounds[i], bounds[i + 1])) if len(ts) > 1 else poly
        surf(g, roof_m, piece, zf, lambda x, y: (x * ax[0] + y * ax[1], x * n[0] + y * n[1]), up=roof_up)
        if len(ts) <= 1:
            break
    for P in polys_of(poly):
        P = orient(P, 1.0)
        for ring in [P.exterior] + list(P.interiors):
            cs = np.array(ring.coords)
            for k in range(len(cs) - 1):
                p, q = cs[k], cs[k + 1]
                L = np.hypot(*(q - p))
                if L < 0.05:
                    continue
                d = (q - p) / L
                nrm = np.array([d[1], -d[0]])
                tp, tq = tf(*p), tf(*q)
                cuts = sorted(f for f in ((tk - tp) / (tq - tp) for tk in cut_ts if abs(tq - tp) > 1e-9)
                              if 1e-6 < f < 1 - 1e-6)
                fs = [0.0] + cuts + [1.0]
                for f0, f1 in zip(fs[:-1], fs[1:]):
                    a, b = p + (q - p) * f0, p + (q - p) * f1
                    wall_fn(g, a, b, zb, zf(*a), zf(*b), nrm, (p, q))


def wall_quad(g, m, a, b, z0a, z0b, z1a, z1b, nrm, uvf):
    P = [(a[0], a[1], z0a), (b[0], b[1], z0b), (b[0], b[1], z1b), (a[0], a[1], z1a)]
    if z1a - z0a < 0.01 and z1b - z0b < 0.01:
        return
    g.poly(m, P, [uvf(a, z0a), uvf(b, z0b), uvf(b, z1b), uvf(a, z1a)], (nrm[0], nrm[1], 0.0))


def uv_along(d, vref):
    """Плиточные координаты на стене: u — метры вдоль d (абсолютные), v — метры вниз от vref."""
    return lambda p, z: (float(v2(p) @ d), vref - z)


def cylinder(g, m, c, r, z0, z1, n=24, vref=None, a0=0.0, a1=2 * math.pi, cap=None):
    c = v2(c)
    vref = z1 if vref is None else vref
    angs = np.linspace(a0, a1, n + 1)
    for i in range(n):
        t0, t1 = angs[i], angs[i + 1]
        pa = c + r * np.array([math.cos(t0), math.sin(t0)])
        pb = c + r * np.array([math.cos(t1), math.sin(t1)])
        nm = np.array([math.cos((t0 + t1) / 2), math.sin((t0 + t1) / 2), 0.0])
        g.poly(m, [(*pa, z0), (*pb, z0), (*pb, z1), (*pa, z1)],
               [(r * t0, vref - z0), (r * t1, vref - z0), (r * t1, vref - z1), (r * t0, vref - z1)], nm)
    if cap:
        pts = [(*(c + r * np.array([math.cos(t), math.sin(t)])), z1) for t in angs[:-1]]
        g.poly(cap, pts, [(p[0], -p[1]) for p in pts], (0, 0, 1))


def cone(g, m, c, r0, z0, r1, z1, n=24):
    c = v2(c)
    angs = np.linspace(0, 2 * math.pi, n + 1)
    for i in range(n):
        t0, t1 = angs[i], angs[i + 1]
        e0, e1 = np.array([math.cos(t0), math.sin(t0)]), np.array([math.cos(t1), math.sin(t1)])
        P = [(*(c + r0 * e0), z0), (*(c + r0 * e1), z0), (*(c + r1 * e1), z1), (*(c + r1 * e0), z1)]
        if r1 < 1e-3:
            P = P[:3]
        nm = np.array([*(unit(e0 + e1) * (z1 - z0)), r0 - r1])
        g.poly(m, P, tiled_uv(P, nm), nm)


# ============================================================================ грань с собственной текстурой
FACES = []


class Face:
    """Плоская стена a->b (наружу — вправо) с уникальной развёрткой; контур — многоугольник в (s, z)."""

    def __init__(self, name, a, b, zg, zlo, zhi, R=28, base=WHITE, off=0.0):
        self.name = name
        self.a, self.b = v2(a), v2(b)
        self.L = float(np.linalg.norm(self.b - self.a))
        self.d = (self.b - self.a) / self.L
        self.n = np.array([self.d[1], -self.d[0]])
        self.zg, self.off = zg, off
        self.cv = Canvas(self.L, R, zlo, zhi, base)
        FACES.append(self)

    def P(self, s, z, off=None):
        p = self.a + self.d * s + self.n * (self.off if off is None else off)
        return np.array([p[0], p[1], self.zg + z])

    def uv(self, s, z):
        return (s / self.L, (self.cv.zhi - z) / (self.cv.zhi - self.cv.zlo))

    def outline(self, g, pts, off=None, m=None):
        ring = np.array(pts, float)
        idx = np.asarray(earcut.triangulate_float64(ring, np.array([len(ring)], np.uint32))).reshape(-1, 3)
        nn = (self.n[0], self.n[1], 0.0)
        for i, j, k in idx:
            g.poly(m or self.name, [self.P(*ring[i], off), self.P(*ring[j], off), self.P(*ring[k], off)],
                   [self.uv(*ring[i]), self.uv(*ring[j]), self.uv(*ring[k])], nn)

    def rect(self, g, s0, z0, s1, z1, off=None):
        self.outline(g, [(s0, z0), (s1, z0), (s1, z1), (s0, z1)], off)


# ============================================================================ материалы
MATERIALS = {}


def mat(name, img=None, color=None, tile=(1.0, 1.0), rough=0.8, metal=0.0, alpha=None, double=False):
    MATERIALS[name] = dict(img=img, color=color, tile=tile, rough=rough, metal=metal, alpha=alpha, double=double)


CORR = corr_tex()
ROOFT = roof_tex()
WALL_COLS = {'w_gray': (150, 154, 158), 'w_light': (196, 198, 200), 'w_white': (232, 232, 228),
             'w_beige': (206, 194, 168), 'w_blue': (80, 118, 168), 'w_green': (88, 138, 96),
             'w_red': (150, 58, 50), 'w_back': (156, 160, 164), 'w_yellow': (222, 196, 110)}
ROOF_COLS = {'r_galv': (168, 172, 174), 'r_light': (204, 206, 206), 'r_dark': (104, 108, 112),
             'r_red': (170, 52, 44), 'r_brown': (122, 66, 50), 'r_green': (74, 120, 84),
             'r_blue': (66, 100, 146), 'r_white': (226, 228, 228), 'r_rust': (140, 92, 62)}
ROOF_W = {'r_galv': 5, 'r_light': 4, 'r_dark': 2, 'r_red': 2, 'r_brown': 2, 'r_green': 1.5, 'r_blue': 1,
          'r_white': 2, 'r_rust': 1}
WALL_W = {'w_gray': 4, 'w_light': 4, 'w_white': 3, 'w_beige': 2, 'w_blue': 1.5, 'w_green': 1, 'w_red': 1,
          'w_yellow': 0.7}


def pick(rng, w):
    k = list(w)
    p = np.array([w[x] for x in k], float)
    return k[rng.choice(len(k), p=p / p.sum())]


# ============================================================================ главный корпус
def part(pid):
    return PRT['way/%d' % pid]


HALL = part(1334483566)
_hu = [uvof(p) for p in list(HALL.exterior.coords)[:-1]]
UW, UE = min(u for u, _ in _hu), max(u for u, _ in _hu)
VS, VN = min(v for _, v in _hu), max(v for _, v in _hu)
HW = VN - VS                                   # ширина ангара (~36 м)
VM = (VS + VN) / 2
E_H, CROWN = 9.0, 16.0                         # карниз и конёк над полом корпуса (OSM: height 16, roof:height 7)
SAG = CROWN - E_H
RR = ((HW / 2) ** 2 + SAG ** 2) / (2 * SAG)    # радиус свода
ZC, ZCMIN = gstat(BLD['way/207172085'])
ZC = round(ZC, 2)
ZBC = ZCMIN - 1.0
BAND0, BAND1 = 4.1, 6.3                        # жёлтый пояс с надписью
WING_H = 7.5


def arch_z(s):
    """Высота свода (над полом корпуса) в точке s поперёк (0 — южный край, HW — северный)."""
    x = s - HW / 2
    return E_H + math.sqrt(max(RR ** 2 - x ** 2, 0.0)) - (RR - SAG)


def gable_outline(n=28, zlo=None):
    zlo = ZBC - ZC if zlo is None else zlo
    pts = [(0.0, zlo), (HW, zlo)]
    for i in range(n + 1):
        s = HW - HW * i / n
        pts.append((s, arch_z(s)))
    return pts


def paint_glass(cv, s0, s1, z0, z1, clip, pane=(1.2, 1.05), seed=0):
    """Синий витраж в сетке переплётов; clip(s, z) -> bool — где стекло."""
    W, H = cv.img.size
    xs = (np.arange(W) + 0.5) / cv.R
    zs = cv.zhi - (np.arange(H) + 0.5) / cv.R
    S, Z = np.meshgrid(xs, zs)
    inside = (S >= s0) & (S <= s1) & (Z >= z0) & (Z <= z1) & clip(S, Z)
    pi, pj = np.floor((S - s0) / pane[0]).astype(np.int64), np.floor((Z - z0) / pane[1]).astype(np.int64)
    h = ((pi * 73856093) ^ (pj * 19349663) ^ seed) % 1000 / 1000.0
    t = np.clip((Z - z0) / max(z1 - z0, 1e-3), 0, 1)
    col = np.stack([40 + 50 * t, 70 + 70 * t, 150 + 70 * t], -1) * (0.85 + 0.25 * h)[..., None]
    fs = np.abs(((S - s0) / pane[0] + 0.5) % 1.0 - 0.5) * pane[0] < 0.05
    fz = np.abs(((Z - z0) / pane[1] + 0.5) % 1.0 - 0.5) * pane[1] < 0.05
    col = np.where((fs | fz)[..., None], np.array([28, 38, 86], np.float32), col)
    a = np.asarray(cv.img).astype(np.float32).copy()
    a[inside] = col[inside]
    cv.img.paste(Image.fromarray(np.clip(a, 0, 255).astype(np.uint8)))
    cv.d = ImageDraw.Draw(cv.img, 'RGBA')


def banner_img(w, h, rng, kind='fruit'):
    """Вертикальный баннер с фруктами/цветами (обобщённо)."""
    im = Image.new('RGB', (w, h), (250, 240, 220))
    d = ImageDraw.Draw(im)
    d.rectangle([0, 0, w - 1, int(h * 0.22)], fill=(245, 200, 120) if kind == 'fruit' else (230, 120, 150))
    fit_text(d, 'СЕЗОН' if kind == 'fruit' else 'КВІТИ', (w * 0.1, h * 0.03, w * 0.9, h * 0.19), FONT_B,
             (150, 40, 30))
    for k in range(26):
        x, y = rng.uniform(0.1, 0.9) * w, rng.uniform(0.35, 0.95) * h
        r = rng.uniform(0.07, 0.16) * w
        c = GOODS[rng.integers(len(GOODS))] if kind == 'fruit' else [(230, 60, 90), (250, 160, 40), (250, 230, 80),
                                                                     (200, 40, 60)][rng.integers(4)]
        d.ellipse([x - r, y - r, x + r, y + r], fill=c)
    return im


def paint_hall_east(cv, rng):
    """Восточный торец ангара: стекло арки, пилоны, первый этаж с колоннами, входами и баннерами."""
    rin = RR - 1.2
    zcen = E_H - (RR - SAG)

    def clip(S, Z):
        return (S - HW / 2) ** 2 + (Z - zcen) ** 2 <= rin ** 2

    cv.rect(0, cv.zlo, HW, cv.zhi, WHITE)
    paint_glass(cv, 1.1, HW - 1.1, BAND1, CROWN, clip, seed=11)
    for s in (0.21 * HW, 0.37 * HW, 0.63 * HW, 0.79 * HW):        # белые пилоны витража
        cv.rect(s - 0.38, BAND1, s + 0.38, CROWN, (244, 244, 240))
    # первый этаж
    cv.rect(0, cv.zlo, HW, 0.45, (150, 64, 52))
    cv.rect(0, 3.55, HW, BAND0, (236, 236, 232))
    cols = [1.2, 7.3, 13.4, 22.6, 28.7, 34.8]
    bays = list(zip(cols[:-1], cols[1:]))
    for k, (a, b) in enumerate(bays):
        a, b = a + 0.5, b - 0.5
        cv.rect(a, 2.6, b, 3.45, (72, 88, 102))                       # фрамуги
        for x in np.arange(a, b, 1.1):
            cv.rect(x, 2.6, x + 0.05, 3.45, (230, 230, 228))
        if k in (1, 3):                                               # баннеры
            cv.paste(banner_img(200, 300, rng, 'fruit' if k == 1 else 'flower'), a + 0.6, 0.45, b - 0.6, 2.5)
        elif k == 2:                                                   # главный вход
            for x0 in (a + 0.6, (a + b) / 2 + 0.4):
                cv.rect(x0, 0.0, x0 + 3.2, 2.5, (60, 74, 86))
                cv.rect(x0 + 1.58, 0.0, x0 + 1.62, 2.5, (200, 200, 200))
                cv.rect(x0, 0.0, x0 + 3.2, 2.5, None, (225, 225, 225), 3)
        else:
            cv.rect(a + 0.3, 0.9, b - 0.3, 2.45, (72, 88, 102))
            cv.rect((a + b) / 2 - 0.6, 0.0, (a + b) / 2 + 0.6, 2.3, (88, 100, 112))
            cv.rect((a + b) / 2 - 0.6, 0.0, (a + b) / 2 + 0.6, 2.3, None, (230, 230, 230), 3)
    # «ОБМІН ВАЛЮТ» справа (северная сторона)
    cv.rect(HW - 6.0, 2.5, HW - 1.6, 3.4, (30, 120, 70))
    cv.text(HW - 5.9, 2.55, HW - 1.7, 3.35, 'ОБМІН ВАЛЮТ', path=FONT_B, fill=(255, 255, 255))


def paint_hall_west(cv, rng):
    rin = RR - 1.2
    zcen = E_H - (RR - SAG)
    cv.rect(0, cv.zlo, HW, cv.zhi, CREAM)

    def clip(S, Z):
        return ((S - HW / 2) ** 2 + (Z - zcen) ** 2 <= rin ** 2) & (np.abs(S - HW / 2) < 9)

    paint_glass(cv, 1.1, HW - 1.1, 8.0, CROWN, clip, seed=5)
    for s in (HW / 2 - 3, HW / 2 + 3):
        cv.rect(s - 0.3, 8.0, s + 0.3, CROWN, CREAM)
    for k in range(6):
        s = 3 + k * (HW - 6) / 5
        arched_window(cv, s - 0.7, s + 0.7, 5.0, 7.0)
    cv.rect(0, cv.zlo, HW, 0.45, (150, 64, 52))


def ozerka_sign(Wm=17.0, Hm=4.4, R=60):
    """Надпись «Озерка»: золотой рукописный шрифт с росчерком и веточкой (обобщённо по фото)."""
    W, H = int(Wm * R), int(Hm * R)
    im = Image.new('RGBA', (W, H), (0, 0, 0, 0))
    d = ImageDraw.Draw(im)
    gold, dark = (246, 206, 70, 255), (150, 104, 20, 255)
    # росчерк — эллиптическая дуга под словом, уходящая вправо
    for wdt, col in ((int(0.32 * R), dark), (int(0.2 * R), gold)):
        d.arc([W * 0.08, H * 0.38, W * 0.98, H * 0.98], 25, 200, fill=col, width=wdt)
    # веточка слева
    for wdt, col in ((int(0.16 * R), dark), (int(0.09 * R), gold)):
        d.line([(W * 0.02, H * 0.62), (W * 0.15, H * 0.35)], fill=col, width=wdt)
    for k in range(5):
        x, y = W * (0.04 + k * 0.025), H * (0.58 - k * 0.055)
        for sgn in (-1, 1):
            d.ellipse([x + sgn * 0.25 * R - 0.22 * R, y - 0.12 * R, x + sgn * 0.25 * R + 0.22 * R, y + 0.12 * R],
                      fill=gold, outline=dark, width=max(1, int(0.04 * R)))
    fit_text(d, 'Озерка', (W * 0.12, H * 0.0, W * 0.9, H * 0.8), FONT_SCRIPT, gold, stroke=0.045, stroke_fill=dark)
    return im


def angel_img(Wm=2.6, R=80):
    W = int(Wm * R)
    im = Image.new('RGBA', (W, W), (0, 0, 0, 0))
    d = ImageDraw.Draw(im)
    wcol, edge = (250, 250, 246, 255), (170, 170, 176, 255)
    for sgn in (-1, 1):                                                   # крылья
        cx = W / 2 + sgn * W * 0.24
        d.ellipse([cx - W * 0.2, W * 0.18, cx + W * 0.2, W * 0.62], fill=wcol, outline=edge, width=3)
        for k in range(3):
            d.arc([cx - W * 0.16 + k * 6, W * 0.25 + k * 14, cx + W * 0.16, W * 0.55], 200, 340, fill=edge, width=2)
    d.polygon([(W * 0.5, W * 0.38), (W * 0.33, W * 0.95), (W * 0.67, W * 0.95)], fill=wcol, outline=edge)
    d.ellipse([W * 0.41, W * 0.16, W * 0.59, W * 0.36], fill=(250, 226, 200, 255), outline=edge, width=2)
    d.arc([W * 0.39, W * 0.12, W * 0.61, W * 0.3], 180, 360, fill=(240, 200, 80, 255), width=8)
    return im


def rynok_sign(Wm, Hm, R=44):
    cv = Canvas(Wm, R, 0.0, Hm, (248, 210, 52))
    a = np.asarray(cv.img).astype(np.float32)
    t = np.linspace(0, 1, a.shape[0])[:, None, None]
    a = a * (1.04 - 0.12 * t)
    cv.img.paste(Image.fromarray(np.clip(a, 0, 255).astype(np.uint8)))
    cv.d = ImageDraw.Draw(cv.img, 'RGBA')
    cv.rect(0, Hm - 0.18, Wm, Hm, (252, 232, 120))
    cv.rect(0, 0, Wm, 0.15, (200, 150, 30))
    cv.text(Wm * 0.08, 0.3, Wm * 0.92, Hm - 0.3, 'ЦЕНТРАЛЬНИЙ РИНОК', path=FONT_SERIF, fill=(196, 22, 30),
            stroke=0.05, stroke_fill=(110, 10, 16))
    return cv.img


def arc_text_img(Wm, Hm, cx, cz, r, a0, a1, text, R=80, fill=(30, 40, 110, 255)):
    """Текст по дуге (для арки «ЛАСКАВО ПРОСИМО!»): центр дуги (cx, cz) в метрах от левого-нижнего угла."""
    W, H = int(Wm * R), int(Hm * R)
    im = Image.new('RGBA', (W, H), (0, 0, 0, 0))
    f = font(FONT_B, 0.36 * R)
    n = len(text)
    for i, ch in enumerate(text):
        a = a0 + (a1 - a0) * (i + 0.5) / n
        x, z = cx + r * math.cos(a), cz + r * math.sin(a)
        g = Image.new('RGBA', (int(0.5 * R), int(0.5 * R)), (0, 0, 0, 0))
        ImageDraw.Draw(g).text((0.25 * R, 0.25 * R), ch, font=f, fill=fill, anchor='mm')
        g = g.rotate(math.degrees(a) - 90, resample=Image.BICUBIC)
        im.alpha_composite(g, (int(x * R - g.width / 2), int(H - z * R - g.height / 2)))
    return im


def build_hall(g, g_glass, g_sign):
    zc = ZC

    def pa(u, v, z):
        return (*P2(u, v), zc + z)
    # свод: полосы поперёк, средняя полоса светлее (как на аэрофото)
    N = 24
    ss = [HW * i / N for i in range(N + 1)]
    arcl = [0.0]
    for i in range(N):
        arcl.append(arcl[-1] + math.hypot(ss[i + 1] - ss[i], arch_z(ss[i + 1]) - arch_z(ss[i])))
    u0, u1 = UW - 0.5, UE + 0.5
    for i in range(N):
        sa, sb = ss[i], ss[i + 1]
        m = 'vault_mid' if abs((sa + sb) / 2 - HW / 2) < HW * 0.2 else 'vault_side'
        P = [pa(u0, VS + sa, arch_z(sa)), pa(u1, VS + sa, arch_z(sa)), pa(u1, VS + sb, arch_z(sb)),
             pa(u0, VS + sb, arch_z(sb))]
        g.poly(m, P, [(u0, arcl[i]), (u1, arcl[i]), (u1, arcl[i + 1]), (u0, arcl[i + 1])], (0, 0, 1))
    # световой фонарь на коньке
    zt = CROWN - 0.3
    box_uv(g_glass, 'glass', P2(0, VM), U, V, UW + 4, UE - 4, -1.5, 1.5, zc + zt, zc + CROWN + 1.1,
           mats={1: 'steel'})
    # боковые стены над крыльями — ленточное остекление
    for (ua, va), (ub, vb) in (((UE, VN), (UW, VN)), ((UW, VS), (UE, VS))):
        a, b = P2(ua, va), P2(ub, vb)
        d = unit(b - a)
        nrm = np.array([d[1], -d[0]])
        wall_quad(g, 'clerestory', a, b, zc + 5.5, zc + 5.5, zc + E_H, zc + E_H, nrm, uv_along(d, zc + E_H))
    # торцы
    east = Face('hall_east', P2(UE, VS), P2(UE, VN), zc, ZBC - zc, CROWN + 0.2, R=26)
    paint_hall_east(east.cv, np.random.default_rng(3))
    east.outline(g, gable_outline())
    west = Face('hall_west', P2(UW, VN), P2(UW, VS), zc, ZBC - zc, CROWN + 0.2, R=16, base=CREAM)
    paint_hall_west(west.cv, np.random.default_rng(4))
    west.outline(g, [(HW - s, z) for s, z in gable_outline()][::-1])
    # белый обод арки (обоих торцов) и пилоны до жёлтого пояса
    for f, o, z_low in ((east, 0.7, BAND0), (west, 0.5, 5.0)):
        zcen = E_H - (RR - SAG)
        r0, r1 = RR - 1.2, RR + 0.35
        th = math.asin((HW / 2) / RR)
        K = 28
        prev = None
        for i in range(K + 1):
            t = -th + 2 * th * i / K
            pin = (HW / 2 + r0 * math.sin(t), zcen + r0 * math.cos(t))
            pout = (HW / 2 + r1 * math.sin(t), zcen + r1 * math.cos(t))
            if prev:
                qi, qo = prev
                tm = t - th / K
                rad = np.array([*(f.d * math.sin(tm)), math.cos(tm)])
                g.poly('white', [f.P(*qi, o), f.P(*pin, o), f.P(*pout, o), f.P(*qo, o)],
                       [(0, 0)] * 4, (*f.n, 0))
                g.poly('rim_top', [f.P(*qo, 0), f.P(*qo, o), f.P(*pout, o), f.P(*pout, 0)], [(0, 0)] * 4, rad)
                g.poly('white', [f.P(*qi, 0), f.P(*pin, 0), f.P(*pin, o), f.P(*qi, o)], [(0, 0)] * 4, -rad)
            prev = (pin, pout)
        for s0, s1 in ((-0.35, 1.2), (HW - 1.2, HW + 0.35)):
            zt_ = arch_z(min(max((s0 + s1) / 2, 0), HW)) - 0.2
            q = [f.P(s0, z_low, 0), f.P(s1, z_low, 0), f.P(s1, z_low, o), f.P(s0, z_low, o),
                 f.P(s0, zt_, 0), f.P(s1, zt_, 0), f.P(s1, zt_, o), f.P(s0, zt_, o)]
            hexa(g, 'white', q)
    # жёлтый пояс с надписью
    s0, s1 = -0.9, HW + 0.9
    band = Face('sign_rynok', east.a + east.d * s0, east.a + east.d * s1, zc, BAND0, BAND1, R=44, off=1.0)
    band.cv.img = rynok_sign(s1 - s0, BAND1 - BAND0)
    band.rect(g_sign, 0, BAND0, s1 - s0, BAND1)
    q = [east.P(s0, BAND0, 0), east.P(s1, BAND0, 0), east.P(s1, BAND0, 1.0), east.P(s0, BAND0, 1.0),
         east.P(s0, BAND1, 0), east.P(s1, BAND1, 0), east.P(s1, BAND1, 1.0), east.P(s0, BAND1, 1.0)]
    hexa(g_sign, 'yellow', q, skip=(2, 4))
    # «Озерка» и ангел — отдельные плоскости перед витражом
    sw, sh, sz = 19.5, 4.7, 8.1
    oz = Face('sign_ozerka', east.a + east.d * (HW / 2 - sw / 2), east.a + east.d * (HW / 2 + sw / 2), zc,
              sz, sz + sh, R=60, off=0.45)
    oz.cv.img = ozerka_sign(sw, sh)
    oz.rect(g_sign, 0, sz, sw, sz + sh)
    az0 = sz + sh - 0.35                                   # ангел — под самым ободом арки
    an = Face('angel', east.a + east.d * (HW / 2 - 1.2), east.a + east.d * (HW / 2 + 1.2), zc, az0, az0 + 2.4,
              R=80, off=0.4)
    an.cv.img = angel_img(2.4)
    an.rect(g_sign, 0, az0, 2.4, az0 + 2.4)
    # колонны первого этажа
    for s in [1.2, 7.3, 13.4, 22.6, 28.7, 34.8]:
        c = east.a + east.d * s + east.n * 0.8
        cylinder(g, 'white', c, 0.42, ZBC, zc + BAND0, n=10)
        cylinder(g, 'red_dark', c, 0.5, ZBC, zc + 0.6, n=10, cap='red_dark')
    return east


# ---------------------------------------------------------------------------- крылья и магазины фасада
SPECIAL = []          # (здание, середина ребра в осях модели, функция (g, a, b, zg, zb, H))


def special_face(key, scene_mid, fn):
    SPECIAL.append((key, sp(*scene_mid), fn))


def old_wall_fn(key, H, kind, zg, roof_split=None):
    m = {'cream': 'old_cream', 'white': 'old_white', 'plain': 'old_plain'}[kind]

    def fn(g, a, b, z0, za, zb_, nrm, edge):
        p, q = edge
        mid = (p + q) / 2
        for k, c, f in SPECIAL:
            if k == key and np.hypot(*(mid - c)) < 2.0:
                if np.allclose(a, p) and np.allclose(b, q):
                    f(g, p, q, zg, z0, H)
                return
        d = unit(b - a)
        wall_quad(g, m, a, b, z0, z0, za, zb_, nrm, uv_along(d, zg + H))
    return fn


def paint_old_canvas(cv, L, H, kind, rng, s_from=0.0):
    s = s_from
    while s < L - 0.5:
        old_module(cv, s, min(L, s + 5.0), H, kind, rng)
        s += 5.0
    if L - s > 0.0:
        cv.rect(s, -2, L, H, CREAM if kind == 'cream' else WHITE)


def face_nwing(g, p, q, zg, z0, H):
    """Северное крыло (справа от арки): белое, панно с цветами, «Эра цветов»."""
    f = Face('f_nwing', p, q, zg, z0 - zg, H + 0.01, R=30)
    rng = np.random.default_rng(21)
    cv = f.cv
    cv.rect(0, cv.zlo, f.L, H, WHITE)
    cv.rect(0, cv.zlo, f.L, 0.5, (150, 64, 52))
    for k in range(4):
        s = 1.4 + k * (f.L - 2.8) / 4
        flower_panel(cv, s + 0.6, 3.9, s + (f.L - 2.8) / 4 - 0.6, 6.1, rng)
    crenel_frieze(cv, 0, f.L, H - 0.25)
    cv.rect(0, H - 0.25, f.L, H, (225, 220, 210))
    for k in range(4):
        s = 1.0 + k * 4.6
        cv.rect(s, 0.6, s + 3.4, 2.7, (70, 86, 100))
        goods(cv, s + 0.2, 0.7, s + 3.2, 1.6, rng, rows=2)
        cv.rect(s + 1.5, 0.6, s + 1.56, 2.7, (220, 220, 220))
    cv.rect(0.8, 2.95, f.L - 0.8, 3.55, (40, 70, 160))
    cv.rect(0.8, 2.85, f.L - 0.8, 2.95, (200, 30, 40))
    cv.text(3.0, 3.0, f.L - 3.0, 3.5, 'Эра цветов', path=FONT_I, fill=(255, 255, 255))
    cv.text(f.L - 3.0, 3.0, f.L - 1.0, 3.5, '00-24', path=FONT_B, fill=(255, 230, 90))
    f.rect(g, 0, z0 - zg, f.L, H)


def face_eva(g, p, q, zg, z0, H):
    """Магазин «eva»: белый, коричнево-красные рамы, фронтон с зелёной вывеской."""
    f = Face('f_eva', p, q, zg, z0 - zg, H + 2.8, R=30)
    rng = np.random.default_rng(22)
    cv, L = f.cv, f.L
    cv.rect(0, cv.zlo, L, cv.zhi, WHITE)
    cv.rect(0, cv.zlo, L, 0.45, (150, 64, 52))
    for k in range(5):
        s = 1.2 + k * (L - 2.4) / 5
        w = (L - 2.4) / 5
        cv.rect(s + 0.2, 0.5, s + w - 0.2, 3.0, (60, 74, 86))
        goods(cv, s + 0.4, 0.6, s + w - 0.4, 1.8, rng, rows=2)
        rect_window(cv, s + 0.6, s + w - 0.6, 4.4, 6.6, frame=(150, 50, 40))
    for k in range(6):                                                      # фриз-вывеска первого этажа
        s0 = k * L / 6
        cv.rect(s0, 3.1, s0 + L / 6, 3.75, (100, 176, 60) if k % 2 == 0 else (240, 140, 40))
        cv.text(s0 + 0.4, 3.15, s0 + L / 6 - 0.4, 3.7, 'eva', path=FONT_B, fill=(255, 255, 255))
    cv.rect(0, H - 0.5, L, H, (225, 220, 210))
    crenel_frieze(cv, 0, L, H - 0.5, h=0.45, col=(150, 50, 40))
    # фронтон
    c, w2 = L / 2, 3.6
    cv.rect(c - w2, H - 0.5, c + w2, H + 1.2, WHITE)
    cv.ellipse(c - w2, H - 0.4, c + w2, H + 2.8 + 1.3, WHITE)
    cv.d.arc(cv.box(c - w2 + 0.25, H - 0.1, c + w2 - 0.25, H + 2.55 + 1.1), 180, 360, fill=(150, 50, 40),
             width=int(0.22 * cv.R))
    cv.ellipse(c - 2.5, H + 0.2, c + 2.5, H + 2.4, (100, 176, 60), (255, 255, 255), 4)
    cv.text(c - 2.1, H + 0.4, c + 2.1, H + 2.2, 'eva', path=FONT_B, fill=(255, 255, 255))
    cv.ellipse(c - 1.05, H + 1.75, c - 0.65, H + 2.15, (220, 40, 40))
    pts = [(0, z0 - zg), (L, z0 - zg), (L, H), (c + w2, H), (c + w2, H + 0.6)]
    for i in range(13):
        t = math.pi * i / 12
        pts.append((c + w2 * math.cos(t), H + 0.6 + 2.0 * math.sin(t)))
    pts += [(c - w2, H + 0.6), (c - w2, H), (0, H)]
    f.outline(g, pts)


def face_2a(g, p, q, zg, z0, H):
    """Магазины «ОБУВЬ / ЛЮСТРЫ» (2-А) у прохода с парковки."""
    f = Face('f_2a', p, q, zg, z0 - zg, H, R=30, base=(236, 232, 222))
    rng = np.random.default_rng(23)
    cv, L = f.cv, f.L
    cv.rect(0, cv.zlo, L, 0.45, (120, 120, 120))
    for k in range(3):
        s = 0.8 + k * (L - 1.6) / 3
        w = (L - 1.6) / 3
        cv.rect(s + 0.2, 0.5, s + w - 0.2, 2.9, (64, 80, 92))
        goods(cv, s + 0.4, 0.6, s + w - 0.4, 1.6, rng, rows=2)
        rect_window(cv, s + 0.5, s + w - 0.5, 3.6, 5.2, frame=(200, 196, 186))
    cv.rect(0.3, 3.05, L - 0.3, 3.45, (60, 140, 200))
    cv.rect(0.2, 5.7, L * 0.52, 6.6, (30, 80, 170))
    cv.ellipse(0.4, 5.75, 1.2, 6.55, (240, 240, 250))
    cv.text(1.4, 5.78, L * 0.5, 6.52, 'ОБУВЬ', path=FONT_B, fill=(255, 255, 255))
    cv.rect(L * 0.66, 5.7, L - 0.2, 6.6, (24, 24, 26))
    cv.text(L * 0.67, 5.78, L - 0.3, 6.52, 'ЛЮСТРЫ', path=FONT_B, fill=(255, 255, 255))
    cv.text(L * 0.53, 5.85, L * 0.65, 6.45, 'МЕБЕЛЬ', path=FONT_R, fill=(170, 170, 170))
    cv.rect(0, H - 0.35, L, H, (210, 206, 196))
    f.rect(g, 0, z0 - zg, L, H)


def face_pav1(g, p, q, zg, z0, H):
    """Одноэтажный павильон перед южным крылом: большое цветочное панно, витрины."""
    f = Face('f_pav1', p, q, zg, z0 - zg, H, R=24)
    rng = np.random.default_rng(24)
    cv, L = f.cv, f.L
    cv.rect(0, cv.zlo, L, H, WHITE)
    # панно с герберами (по фото — на северной половине)
    x0, x1 = L - 15.0, L - 0.5
    cv.rect(x0, 0.3, x1, H - 0.3, (190, 120, 120))
    for k in range(34):
        x, z = rng.uniform(x0 + 0.6, x1 - 0.6), rng.uniform(0.8, H - 0.8)
        r = rng.uniform(0.5, 1.2)
        col = [(240, 120, 150), (250, 170, 180), (230, 80, 110), (250, 200, 120)][rng.integers(4)]
        for j in range(12):
            a = j * math.pi / 6
            cv.ellipse(x + r * 0.6 * math.cos(a) - r * 0.35, z + r * 0.6 * math.sin(a) - r * 0.35,
                       x + r * 0.6 * math.cos(a) + r * 0.35, z + r * 0.6 * math.sin(a) + r * 0.35, col)
        cv.ellipse(x - r * 0.3, z - r * 0.3, x + r * 0.3, z + r * 0.3, (120, 70, 40))
    s = 0.5
    while s < x0 - 2.5:
        w = rng.uniform(2.6, 3.6)
        cv.rect(s, 0.2, s + w - 0.3, 2.6, (64, 80, 92))
        goods(cv, s + 0.2, 0.3, s + w - 0.5, 1.6, rng, rows=2)
        sign_board(cv, s, 2.8, s + w - 0.3, 3.5, rng)
        s += w
    cv.rect(0, H - 0.3, L, H, (200, 40, 40))
    f.rect(g, 0, z0 - zg, L, H)


def face_strip(g, p, q, zg, z0, H):
    """Южная часть фасада (от ротонды к арке): кремовая, красные пилястры, «ЕКОНОМ АПТЕКА»."""
    f = Face('f_strip', p, q, zg, z0 - zg, H, R=24, base=CREAM)
    rng = np.random.default_rng(25)
    cv, L = f.cv, f.L
    paint_old_canvas(cv, L, H, 'cream', rng)
    cv.rect(L - 7.5, 3.4, L - 1.0, 4.3, (250, 250, 250))
    cv.rect(L - 7.5, 3.4, L - 1.0, 4.3, None, (20, 140, 70), 3)
    cv.text(L - 6.4, 3.45, L - 1.2, 4.25, 'ЕКОНОМ АПТЕКА', path=FONT_B, fill=(20, 140, 70))
    cv.rect(L - 7.3, 3.55, L - 6.7, 4.15, (20, 160, 80))
    cv.rect(L - 7.15, 3.7, L - 6.85, 4.0, (255, 255, 255))
    f.rect(g, 0, z0 - zg, L, H)


def gate_arches(g, g_sign, face_pts, zg):
    """Арки «ЛАСКАВО ПРОСИМО!»: кирпичные столбы и белые арки перед павильоном."""
    p, q = face_pts
    d = unit(q - p)
    n = np.array([d[1], -d[0]])
    off = 2.6
    piers = [9.5, 16.5, 23.5]
    for s in piers:
        c = p + d * s + n * off
        box_uv(g, 'brick', c, d, n, -0.5, 0.5, -0.5, 0.5, zg - 1.0, zg + 3.0)
        box_uv(g, 'white', c, d, n, -0.6, 0.6, -0.6, 0.6, zg + 3.0, zg + 3.25)
    for s0, s1 in zip(piers[:-1], piers[1:]):
        cs, half = (s0 + s1) / 2, (s1 - s0) / 2
        rise = 1.9
        r = (half ** 2 + rise ** 2) / (2 * rise)
        zc_ = 3.25 + rise - r
        th = math.asin(half / r)
        K = 14
        for i in range(K):
            t0, t1 = -th + 2 * th * i / K, -th + 2 * th * (i + 1) / K
            for (rr0, rr1) in ((r - 0.3, r + 0.05),):
                a0 = (cs + rr0 * math.sin(t0), zc_ + rr0 * math.cos(t0))
                a1 = (cs + rr0 * math.sin(t1), zc_ + rr0 * math.cos(t1))
                b0 = (cs + rr1 * math.sin(t0), zc_ + rr1 * math.cos(t0))
                b1 = (cs + rr1 * math.sin(t1), zc_ + rr1 * math.cos(t1))
                Q = lambda sz, o: (*(p + d * sz[0] + n * o), zg + sz[1])
                for o0, o1 in ((off - 0.25, off + 0.25),):
                    hexa(g, 'white', [Q(a0, o0), Q(a1, o0), Q(b1, o0), Q(b0, o0),
                                      Q(a0, o1), Q(a1, o1), Q(b1, o1), Q(b0, o1)])
        if s0 == piers[0]:
            Wm, Hm = s1 - s0 + 1.0, 3.2
            im = arc_text_img(Wm, Hm, half + 0.5, zc_ - 2.0, r + 0.25, math.pi / 2 + th * 0.85,
                              math.pi / 2 - th * 0.85, 'ЛАСКАВО ПРОСИМО!')
            f = Face('gate_text', p + d * (s0 - 0.5), p + d * (s1 + 0.5), zg, 2.0, 2.0 + Hm, R=80, off=off + 0.27)
            f.cv.img = im
            f.rect(g_sign, 0, 2.0, Wm, 2.0 + Hm)


def rotunda(g, c, r, zg, zb):
    """Ротонда на углу Майдану Озерного: барабан с арочными окнами, карниз, низкий купол и фонарик."""
    cylinder(g, 'old_cream_rot', c, r, zb, zg + 8.6, n=32, vref=zg + 8.6)
    cylinder(g, 'cornice', c, r + 0.45, zg + 8.6, zg + 9.3, n=32, cap=None)
    cone(g, 'cornice', c, r + 0.45, zg + 8.6, r, zg + 8.6, n=32)
    cone(g, 'cornice', c, r + 0.45, zg + 9.3, r - 0.2, zg + 9.3, n=32)
    cylinder(g, 'cornice', c, r - 0.2, zg + 9.3, zg + 10.0, n=32)
    cone(g, 'dome', c, r - 0.2, zg + 10.0, 1.3, zg + 11.6, n=32)
    cylinder(g, 'lantern', c, 1.0, zg + 11.6, zg + 13.3, n=12)
    cone(g, 'dome', c, 1.25, zg + 13.3, 0.0, zg + 14.4, n=12)


def build_complex(g, g_glass, g_sign):
    east = build_hall(g, g_glass, g_sign)
    zc, zb = ZC, ZBC
    # части главного корпуса (building:part)
    spec = [  # (часть, высота, отделка, кровля)
        (part(1334483568), 'nwing', WING_H, 'white', 'roof_flat'),
        (part(1334483567), 'swing', WING_H, 'white', 'roof_flat'),
        (part(1334483569), 'eva', 8.3, 'white', 'roof_flat'),
        (part(1334483570), 'link', 6.5, 'white', 'roof_flat'),
        (BLD['way/207172086'], 'shop2a', 8.0, 'plain', 'roof_flat'),
        (BLD['way/1334483571'], 'pav1', 4.6, 'white', 'r_red'),
    ]
    special_face('nwing', (44.55, 406.4), face_nwing)
    special_face('eva', (49.8, 430.55), face_eva)
    special_face('shop2a', (57.8, 458.8), face_2a)
    special_face('pav1', (39.0, 347.15), face_pav1)
    special_face('swing', (29.75, 312.15), face_strip)
    for poly, key, H, kind, roof in spec:
        if key == 'swing':
            poly = poly.difference(BLD['way/1334483571'].buffer(0.05))
        block(g, poly, poly.centroid.coords[0], U, [(0.0, H)], zc, zb, roof, old_wall_fn(key, H, kind, zc))
    # арки «ЛАСКАВО ПРОСИМО!» перед павильоном
    gate_arches(g, g_sign, (sp(43.3, 363.7), sp(34.7, 330.6)), zc)
    # корпус вдоль Майдану Озерного с ротондой на восточном углу
    wm = BLD['way/338460394']
    zg_m, zmin_m = gstat(wm)
    rp = np.array([sp(19.4, 295.1), sp(18.2, 289.9), sp(15.7, 286.3), sp(11.0, 283.8)])
    A = np.c_[2 * rp, np.ones(len(rp))]
    bx, by, cc = np.linalg.lstsq(A, (rp ** 2).sum(1), rcond=None)[0]
    rc, rr = np.array([bx, by]), math.sqrt(cc + bx ** 2 + by ** 2)
    rr = min(max(rr, 5.0), 9.0)
    body = wm.difference(Point(*rc).buffer(rr - 0.3, 48))
    edges = np.array(wm.minimum_rotated_rectangle.exterior.coords)
    ax = max((edges[i + 1] - edges[i] for i in range(4)), key=lambda e: np.hypot(*e))
    ax = unit(ax)
    nn = np.array([-ax[1], ax[0]])
    t = [(np.array(p) - np.array(wm.centroid.coords[0])) @ nn for p in wm.exterior.coords]
    w = max(t) - min(t)
    tm = (max(t) + min(t)) / 2
    prof = [(tm - w / 2, 8.0), (tm, 9.6), (tm + w / 2, 8.0)]
    block(g, body, wm.centroid.coords[0], ax, prof, zg_m, zmin_m - 1.0, 'r_red', old_wall_fn('wm', 8.0, 'cream', zg_m))
    rotunda(g, rc, rr, zg_m, zmin_m - 1.0)
    return east


# ============================================================================ ряды, павильоны, периметр
COMPLEX_IDS = {'way/207172085', 'way/207172086', 'way/1334483571', 'way/338460394'}
COMPLEX = unary_union([BLD[k] for k in COMPLEX_IDS])
STALL_MATS = ['stalls_a', 'stalls_b', 'stalls_c', 'stalls_d']
KIOSK_MATS = ['kiosk_a', 'kiosk_b', 'kiosk_c']


def row_wall_fn(ax, zg, wcol, rng, kiosk_out=False):
    """Стены рядов: в проход — прилавки/роллеты внизу и профлист выше; на улицу — глухая тыльная стена
    (Пастера, север) или киоски (Майдан Озерний); торцы — профлист."""
    sm = STALL_MATS[rng.integers(len(STALL_MATS))]
    km = KIOSK_MATS[rng.integers(len(KIOSK_MATS))]

    def fn(g, a, b, z0, za, zb_, nrm, edge):
        p, q = edge
        mid = (p + q) / 2
        d = unit(b - a)
        probe = mid + nrm * 1.6
        out = not INNER.contains(Point(*probe))
        long_side = abs(d @ ax) > 0.8
        low = None
        if out:
            if side_of(probe) == 'maidan' or kiosk_out:
                low = (km, zg + 3.6)
            else:
                wall_quad(g, 'w_back', a, b, z0, z0, za, zb_, nrm, uv_along(d, zg))
                return
        elif long_side:
            low = (sm, zg + 3.2)
        if low is None:
            wall_quad(g, wcol, a, b, z0, z0, za, zb_, nrm, uv_along(d, zg))
            return
        m, zs = low
        wall_quad(g, m, a, b, z0, z0, min(zs, za), min(zs, zb_), nrm, uv_along(d, zs))
        if za > zs + 0.01 or zb_ > zs + 0.01:
            wall_quad(g, wcol, a, b, zs, zs, max(za, zs), max(zb_, zs), nrm, uv_along(d, zg))
    return fn


def roof_profile(kind, w, e, rng):
    if kind == 'gable':
        r = w / 2 * math.tan(math.radians(rng.uniform(10, 17)))
        return [(-w / 2, e), (0.0, e + r), (w / 2, e)]
    if kind == 'shed':
        r = w * rng.uniform(0.08, 0.14)
        return [(-w / 2, e), (w / 2, e + r)] if rng.random() < 0.5 else [(-w / 2, e + r), (w / 2, e)]
    if kind == 'barrel':
        s = w * rng.uniform(0.16, 0.24)
        R = ((w / 2) ** 2 + s ** 2) / (2 * s)
        ts = np.linspace(-w / 2, w / 2, 9)
        return [(float(t), e + math.sqrt(R ** 2 - t ** 2) - (R - s)) for t in ts]
    return [(-w / 2, e), (w / 2, e)]


def piece_ok(pc, ax):
    if pc.area < 14:
        return False
    cs = np.array(pc.exterior.coords)
    n = np.array([-ax[1], ax[0]])
    a, b = cs @ ax, cs @ n
    return (a.max() - a.min()) > 3.0 and (b.max() - b.min()) > 2.5 and pc.area / ((a.max() - a.min()) *
                                                                                  (b.max() - b.min())) > 0.35


def build_rows(g, g_can, rng):
    others = {k: p for k, p in BLD.items() if k not in COMPLEX_IDS}
    north = SIDE_LS['north']
    open_east = Polygon([P2(UE - 3.0, -400), P2(400, -400), P2(400, 400), P2(UE - 3.0, 400)])
    gates = [sp(-172.0, 376.6), sp(-92.0, 332.7), sp(-52.0, 311.6)]
    gate_cut = unary_union([Point(*gp).buffer(3.2) for gp in gates])
    base = MARKET.buffer(-0.4, join_style='mitre')
    blocked = unary_union([COMPLEX.buffer(3.0, join_style='mitre'), open_east, north.buffer(4.5),
                           gate_cut] + [p.buffer(2.0 if p.area > 60 else 1.2, join_style='mitre')
                                        for p in others.values()])
    # --- периметр: тыльные стены рядов вдоль Пастера и Майдану Озерного (односкатная кровля внутрь)
    perim_lines = []
    for side in ('pastera', 'maidan'):
        pts = SIDES[side]
        for a, b in zip(pts[:-1], pts[1:]):
            if np.hypot(*(b - a)) > 15:
                perim_lines.append((side, a, b))
    band_used = Polygon()
    DEP = 7.0
    for side, a, b in perim_lines:
        d = unit(b - a)
        nin = np.array([-d[1], d[0]])
        L = np.hypot(*(b - a))
        strip = Polygon([a - d * 6, b + d * 6, b + d * 6 + nin * DEP, a - d * 6 + nin * DEP])
        band = strip.intersection(base).difference(band_used).difference(blocked)
        band_used = band_used.union(strip.intersection(base))
        s = -6.0
        while s < L + 6:
            ln = rng.uniform(18, 40)
            cut = Polygon([a + d * s - nin * 5, a + d * (s + ln) - nin * 5, a + d * (s + ln) + nin * 20,
                           a + d * s + nin * 20])
            wcol = 'w_back'
            roof = pick(rng, {'r_galv': 5, 'r_light': 3, 'r_dark': 2, 'r_red': 1, 'r_rust': 1})
            e = rng.uniform(4.0, 4.6)
            for pc in polys_of(band.intersection(cut)):
                if not piece_ok(pc, d):
                    continue
                zg, zmin = gstat(pc)
                prof = [(0.4, e), (DEP + 0.4, e + rng.uniform(0.9, 1.4))]
                # линия отсчёта t — сама сторона (t растёт внутрь территории)
                block(g, pc, a, d, prof, zg, zmin - 0.8, roof, row_wall_fn(d, zg, wcol, rng))
            s += ln
    # --- внутренние ряды: полосы вдоль оси корпуса (восток — запад)
    fill = base.difference(blocked).difference(band_used.buffer(0.01))
    cs = np.array([c for p in polys_of(fill) for c in p.exterior.coords])
    us, vs = cs @ U, cs @ V
    v = vs.min() + 0.5
    nrows = 0
    while v < vs.max():
        w = float(rng.choice([8, 10, 10, 12, 12, 12, 14, 16, 18, 24]))
        aisle = float(rng.uniform(2.6, 3.4))
        u = us.min() - rng.uniform(0, 20)
        big = w >= 16
        while u < us.max():
            ln = rng.uniform(30, 70) if big else rng.uniform(16, 48)
            rect = Polygon([P2(u, v), P2(u + ln, v), P2(u + ln, v + w), P2(u, v + w)])
            kind = (rng.choice(['barrel', 'gable', 'gable', 'flat']) if big else
                    rng.choice(['gable', 'gable', 'shed', 'flat', 'flat', 'gable', 'shed', 'barrel'],
                               p=[0.2, 0.2, 0.14, 0.14, 0.14, 0.1, 0.05, 0.03]))
            e = rng.uniform(5.0, 7.0) if big else rng.uniform(3.6, 5.2)
            prof = roof_profile(kind, w, e, rng)
            roof = pick(rng, ROOF_W)
            wcol = pick(rng, WALL_W)
            for pc in polys_of(rect.intersection(fill)):
                if not piece_ok(pc, U):
                    continue
                zg, zmin = gstat(pc)
                block(g, pc, P2(0, v + w / 2), U, prof, zg, zmin - 0.8, roof, row_wall_fn(U, zg, wcol, rng))
                nrows += 1
            u += ln + (0.0 if rng.random() < 0.35 else rng.uniform(2.5, 3.5))
        # навес из поликарбоната над продольным проходом (большей частью прохода)
        av0, av1 = v + w, v + w + aisle
        u = us.min()
        while u < us.max():
            ln = rng.uniform(20, 60)
            if rng.random() < 0.72:
                rect = Polygon([P2(u, av0 - 0.3), P2(u + ln, av0 - 0.3), P2(u + ln, av1 + 0.3), P2(u, av1 + 0.3)])
                for pc in polys_of(rect.intersection(fill)):
                    if pc.area < 8:
                        continue
                    zg, _ = gstat(pc)
                    zz = zg + 3.35
                    surf(g_can, 'canopy', pc, lambda x, y, zz=zz: zz,
                         lambda x, y: (x * U[0] + y * U[1], x * V[0] + y * V[1]))
            u += ln + rng.uniform(3, 10)
        v += w + aisle
    # --- павильоны и киоски по контурам OSM внутри рынка
    for k, pg in sorted(others.items()):
        zg, zmin = gstat(pg)
        rect = np.array(pg.minimum_rotated_rectangle.exterior.coords)
        ax = unit(max((rect[i + 1] - rect[i] for i in range(4)), key=lambda e_: np.hypot(*e_)))
        if ax @ U < 0:
            ax = -ax
        nn = np.array([-ax[1], ax[0]])
        c = np.array(pg.centroid.coords[0])
        t = [(np.array(p) - c) @ nn for p in pg.exterior.coords]
        w = max(t) - min(t)
        tm = (max(t) + min(t)) / 2
        c2 = c + nn * tm
        if k == 'way/877826836':                   # двухэтажный кремовый корпус с красными наличниками
            block(g, pg, c2, ax, [(-w / 2, 8.0), (0, 9.8), (w / 2, 8.0)], zg, zmin - 1.0, 'r_brown',
                  old_wall_fn(k, 8.0, 'cream', zg))
        elif k == 'way/877826835':
            block(g, pg, c2, ax, [(-w / 2, 7.0), (w / 2, 7.0)], zg, zmin - 1.0, 'r_dark',
                  old_wall_fn(k, 7.0, 'cream', zg))
        elif pg.area < 30:                         # будки и киоски
            col = ['w_blue', 'w_green', 'w_white', 'w_yellow', 'w_red'][rng.integers(5)]
            block(g, pg, c2, ax, [(-w / 2, 2.7), (w / 2, 2.9)], zg, zmin - 0.5, 'r_galv',
                  row_wall_fn(ax, zg, col, rng, kiosk_out=True) if pg.area > 15 else
                  (lambda g_, a_, b_, z0, za, zb_, nrm, e_, col=col: wall_quad(
                      g_, col, a_, b_, z0, z0, za, zb_, nrm, uv_along(unit(b_ - a_), zg))))
        elif pg.area < 260:                        # ряды киосков
            block(g, pg, c2, ax, [(-w / 2, 3.6), (w / 2, 4.2)], zg, zmin - 0.6, pick(rng, ROOF_W),
                  row_wall_fn(ax, zg, 'w_white', rng, kiosk_out=True))
        else:                                      # крытые павильоны-ангары
            kind = 'barrel' if pg.area > 900 else rng.choice(['gable', 'shed', 'barrel'])
            prof = roof_profile(kind, w, rng.uniform(5.0, 6.5), rng)
            block(g, pg, c2, ax, prof, zg, zmin - 1.0, pick(rng, ROOF_W),
                  row_wall_fn(ax, zg, pick(rng, WALL_W), rng))
    return nrows, gates


def build_perimeter_details(g, gates, rng):
    # забор из профлиста с севера (жилые дома)
    pts = SIDES['north']
    for a, b in zip(pts[:-1], pts[1:]):
        L = np.hypot(*(b - a))
        if L < 0.5:
            continue
        d = unit(b - a)
        nin = np.array([-d[1], d[0]])
        a2, b2 = a + nin * 0.5, b + nin * 0.5
        za, zb_ = float(ground(*a2)), float(ground(*b2))
        wall_quad(g, 'fence', a2, b2, za - 0.5, zb_ - 0.5, za + 2.4, zb_ + 2.4, -nin, uv_along(d, 0))
    # ограждение-решётка вдоль тротуара ул. Пастера (на фото — у самой стены)
    pts = SIDES['pastera']
    for a, b in zip(pts[:-1], pts[1:]):
        L = np.hypot(*(b - a))
        if L < 2:
            continue
        d = unit(b - a)
        nout = np.array([d[1], -d[0]])
        for s in np.arange(0, L, 2.5):
            c = a + d * s + nout * 0.5
            z = float(ground(*c))
            box_uv(g, 'steel', c, d, nout, -0.03, 0.03, -0.03, 0.03, z - 0.3, z + 1.5)
        for zz in (0.2, 1.45):
            p0, p1 = a + nout * 0.5, b + nout * 0.5
            z0, z1 = float(ground(*p0)), float(ground(*p1))
            q = [(*(p0 - nout * 0.02), z0 + zz), (*(p1 - nout * 0.02), z1 + zz), (*(p1 + nout * 0.02), z1 + zz),
                 (*(p0 + nout * 0.02), z0 + zz)]
            q += [(x, y, z + 0.05) for x, y, z in q]
            hexa(g, 'steel', q)
    # ворота на Майдан Озерний: стойки, ригель, табличка
    side = SIDE_LS['maidan']
    for gp in gates:
        s = side.project(Point(*gp))
        p = np.array(side.interpolate(s).coords[0])
        q = np.array(side.interpolate(s + 1.0).coords[0])
        d = unit(q - p)
        nin = np.array([-d[1], d[0]])
        z = float(ground(*p))
        for off in (-3.0, 3.0):
            box_uv(g, 'gate', p + d * off + nin * 0.6, d, nin, -0.15, 0.15, -0.15, 0.15, z - 0.5, z + 4.2)
        box_uv(g, 'gate', p + nin * 0.6, d, nin, -3.1, 3.1, -0.12, 0.12, z + 3.9, z + 4.2)
        box_uv(g, 'red_paint', p + nin * 0.45, d, nin, -1.6, 1.6, -0.05, 0.05, z + 4.25, z + 4.9)
        # створки (распахнуты внутрь)
        for off, sg in ((-3.0, 1), (3.0, -1)):
            hp = p + d * off + nin * 0.6
            dd = unit(nin * 0.9 + d * sg * 0.45)
            box_uv(g, 'gate', hp, dd, np.array([-dd[1], dd[0]]), 0, 2.7, -0.03, 0.03, z, z + 2.2)
    # рыночные зонтики на площади и у ворот
    um = [P2(UE + 3.0, VS - 1.5), P2(UE + 8.0, VM - 9.0), P2(UE + 8.0, VM + 11.0)]
    um += [gp + unit(np.array(side.interpolate(side.project(Point(*gp)) + 1).coords[0]) - gp) * k
           for gp in gates for k in (-6.5, 6.5)]
    cols = ['umb_red', 'umb_green', 'umb_red', 'umb_white']
    for i, c in enumerate(um):
        if not MARKET.buffer(6).contains(Point(*c)):
            continue
        z = float(ground(*c))
        cylinder(g, 'steel', c, 0.04, z, z + 2.4, n=6)
        cone(g, cols[i % len(cols)], c, 1.4, z + 2.15, 0.0, z + 2.75, n=10)


def build_parking(g, rng):
    """Небольшая парковка с востока (между магазинами и ул. Бандери): разметка, шлагбаум, будка, машины."""
    a, b = sp(60.5, 426.0), sp(70.5, 458.0)       # вдоль края территории (с юга на север)
    d = unit(b - a)
    nin = np.array([-d[1], d[0]])
    L = np.hypot(*(b - a))
    for s in np.arange(0.0, L, 2.6):
        p0 = a + d * s + nin * 0.6
        p1 = p0 + nin * 5.0
        z0, z1 = float(ground(*p0)), float(ground(*p1))
        q = [(*(p0 - d * 0.06), z0 + 0.06), (*(p0 + d * 0.06), z0 + 0.06), (*(p1 + d * 0.06), z1 + 0.06),
             (*(p1 - d * 0.06), z1 + 0.06)]
        g.poly('marking', q, [(0, 0)] * 4, (0, 0, 1))
    colors = ['car_white', 'car_silver', 'car_dark', 'car_red', 'car_blue', 'car_silver', 'car_white']
    for k, s in enumerate([1.3, 3.9, 9.1, 11.7, 17.0, 22.2, 27.3]):
        if s > L - 1:
            continue
        c = a + d * s + nin * 3.1
        z = float(ground(*c))
        m = colors[k % len(colors)]
        box_uv(g, m, c, nin, d, -2.15, 2.15, -0.85, 0.85, z + 0.3, z + 0.95)
        box_uv(g, 'car_glass', c, nin, d, -1.1, 1.0, -0.78, 0.78, z + 0.95, z + 1.42, mats={1: m})
    # шлагбаум у прохода к рынку (между «eva» и «ОБУВЬ»)
    p = sp(55.0, 449.5)
    z = float(ground(*p))
    box_uv(g, 'gate', p, U, V, -0.2, 0.2, -0.2, 0.2, z, z + 1.1)
    box_uv(g, 'barrier', p, V, U, 0.0, 4.2, -0.04, 0.04, z + 0.95, z + 1.05)
    box_uv(g, 'kiosk_booth', sp(57.5, 446.5), U, V, -0.9, 0.9, -0.9, 0.9, z, z + 2.4)


def build_ground(g):
    """Рельеф вокруг (только для просмотра модели отдельно; на карте узел Ground скрывается)."""
    k = 3                                             # прореживание сетки рельефа: 6 м достаточно для просмотра
    xs = (_T['x0'] + np.arange(_TH.shape[1]) * _T['step'] - OX)[::k]
    ys = (_T['y0'] + np.arange(_TH.shape[0]) * _T['step'] - OY)[::k]
    Z = (_TH - OZ - 0.03)[::k, ::k]
    for j in range(len(ys) - 1):
        for i in range(len(xs) - 1):
            P = [(xs[i], ys[j], Z[j, i]), (xs[i + 1], ys[j], Z[j, i + 1]), (xs[i + 1], ys[j + 1], Z[j + 1, i + 1]),
                 (xs[i], ys[j + 1], Z[j + 1, i])]
            tquad(g, 'asphalt', P)


# ============================================================================ экспорт glTF
def to_yup(a):
    a = np.asarray(a, np.float32)
    return np.stack([a[:, 0], a[:, 2], -a[:, 1]], axis=1)


def img_bytes(im, alpha):
    buf = io.BytesIO()
    if alpha:
        im.save(buf, 'PNG', optimize=True)
    else:
        im.convert('RGB').save(buf, 'JPEG', quality=86, optimize=True)
    return buf.getvalue()


def write_glb(groups, path, root_name, extras):
    bin_data = bytearray()
    views, accessors, meshes, nodes, images, textures_, gl_mats = [], [], [], [], [], [], []
    img_index = {}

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
    missing = {m for g in groups for m in g.prims} - set(MATERIALS)
    assert not missing, 'нет материалов: %s' % missing
    for m in used:
        d = MATERIALS[m]
        pbr = {"metallicFactor": d['metal'], "roughnessFactor": d['rough']}
        gm = {"name": m, "pbrMetallicRoughness": pbr}
        if d['img'] is not None:
            alpha = d['alpha'] == 'MASK'
            key = (id(d['img']), alpha)
            if key not in img_index:
                images.append({"bufferView": push(img_bytes(d['img'], alpha)),
                               "mimeType": "image/png" if alpha else "image/jpeg", "name": m})
                textures_.append({"sampler": 0, "source": len(images) - 1})
                img_index[key] = len(textures_) - 1
            pbr["baseColorTexture"] = {"index": img_index[key]}
        if d['color'] is not None:
            pbr["baseColorFactor"] = [*[c / 255 for c in d['color']], 1.0]
        if d['alpha'] == 'MASK':
            gm["alphaMode"] = "MASK"
            gm["alphaCutoff"] = 0.5
        if d['double']:
            gm["doubleSided"] = True
        gl_mats.append(gm)

    children = []
    for g in groups:
        prims = []
        for m, (pl, nl, ul, il, _) in g.prims.items():
            pos = to_yup(np.concatenate(pl))
            nrm = to_yup(np.concatenate(nl))
            nrm /= np.maximum(np.linalg.norm(nrm, axis=1, keepdims=True), 1e-12)
            uv = (np.concatenate(ul) / np.array(MATERIALS[m]['tile'])).astype(np.float32)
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
        if not prims:
            continue
        meshes.append({"name": g.name, "primitives": prims})
        nodes.append({"name": g.name, "mesh": len(meshes) - 1})
        children.append(len(nodes) - 1)
    nodes.append({"name": root_name, "children": children, "extras": extras})
    gltf = {"asset": {"version": "2.0", "generator": "build_ozerka.py"},
            "scene": 0, "scenes": [{"nodes": [len(nodes) - 1]}], "nodes": nodes, "meshes": meshes,
            "materials": gl_mats, "textures": textures_, "images": images,
            "samplers": [{"magFilter": 9729, "minFilter": 9987, "wrapS": 10497, "wrapT": 10497}],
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
    rng = np.random.default_rng(1957)
    names = ['Market_Hall', 'Market_Glass', 'Market_Signs', 'Market_Rows', 'Market_Canopies', 'Market_Details',
             'Parking', 'Ground']
    G = {k: Group(k) for k in names}
    build_complex(G['Market_Hall'], G['Market_Glass'], G['Market_Signs'])
    nrows, gates = build_rows(G['Market_Rows'], G['Market_Canopies'], rng)
    build_perimeter_details(G['Market_Details'], gates, rng)
    build_parking(G['Parking'], rng)
    build_ground(G['Ground'])

    # уникальные развёртки граней
    for f in FACES:
        if f.name not in MATERIALS:
            alpha = f.cv.img.mode == 'RGBA'
            mat(f.name, f.cv.img, rough=0.55 if alpha else 0.7, alpha='MASK' if alpha else None, double=alpha)
    # плиточные материалы
    for k, c in WALL_COLS.items():
        mat(k, CORR, color=c, tile=(2.0, 2.0), rough=0.55, metal=0.35)
    for k, c in ROOF_COLS.items():
        mat(k, ROOFT, color=c, tile=(2.0, 2.0), rough=0.5, metal=0.45)
    for i, k in enumerate(STALL_MATS):
        mat(k, stalls_tex(100 + i), tile=(18.0, 3.4), rough=0.8)
    for i, k in enumerate(KIOSK_MATS):
        mat(k, kiosk_tex(200 + i), tile=(24.0, 3.8), rough=0.6)
    mat('old_cream', old_tex('cream', seed=1), tile=(10.0, 8.0), rough=0.85)
    mat('old_white', old_tex('white', seed=2), tile=(10.0, 7.5), rough=0.85)
    mat('old_plain', old_tex('plain', seed=3), tile=(10.0, 8.0), rough=0.85)
    mat('old_cream_rot', MATERIALS['old_cream']['img'], tile=(10.0, 8.6), rough=0.85)
    mat('clerestory', clerestory_tex(), tile=(4.0, 3.5), rough=0.6)
    mat('roof_flat', membrane_tex(), color=(136, 138, 138), tile=(8.0, 8.0), rough=0.95)
    mat('vault_mid', ROOFT, color=(150, 62, 42), tile=(2.0, 2.0), rough=0.55, metal=0.4, double=True)
    mat('vault_side', ROOFT, color=(70, 52, 46), tile=(2.0, 2.0), rough=0.55, metal=0.4, double=True)
    mat('canopy', poly_canopy_tex(), tile=(3.0, 3.0), rough=0.4, metal=0.1, double=True)
    mat('fence', CORR, color=(120, 140, 128), tile=(2.0, 2.0), rough=0.6, metal=0.3, double=True)
    mat('brick', brick_tex(), tile=(4.0, 4.0), rough=0.9)
    mat('glass', color=(70, 100, 140), rough=0.15, metal=0.4)
    mat('white', color=(244, 244, 240), rough=0.6)
    mat('rim_top', color=(176, 52, 44), rough=0.6)
    mat('yellow', color=(246, 204, 50), rough=0.5)
    mat('red_dark', color=(150, 52, 44), rough=0.7)
    mat('red_paint', color=(200, 32, 36), rough=0.5)
    mat('steel', color=(150, 154, 158), rough=0.4, metal=0.6)
    mat('gate', color=(120, 60, 46), rough=0.6, metal=0.4)
    mat('cornice', color=(236, 228, 208), rough=0.8)
    mat('dome', color=(176, 180, 182), rough=0.45, metal=0.5)
    mat('lantern', color=(220, 214, 196), rough=0.7)
    mat('umb_red', color=(210, 60, 60), rough=0.8, double=True)
    mat('umb_green', color=(60, 150, 80), rough=0.8, double=True)
    mat('umb_white', color=(240, 240, 235), rough=0.8, double=True)
    mat('marking', color=(235, 235, 230), rough=0.9)
    mat('barrier', color=(230, 60, 50), rough=0.5)
    mat('kiosk_booth', color=(230, 232, 228), rough=0.6)
    for k, c in {'car_white': (232, 232, 230), 'car_silver': (170, 174, 178), 'car_dark': (40, 44, 50),
                 'car_red': (160, 30, 30), 'car_blue': (40, 70, 140)}.items():
        mat(k, color=c, rough=0.35, metal=0.5)
    mat('car_glass', color=(30, 36, 44), rough=0.1, metal=0.5)
    mat('asphalt', color=(128, 126, 122), rough=0.95)

    size = write_glb([G[k] for k in names], OUT, 'Market_Ozerka', {
        "units": "m", "up": "Y", "north": "-Z",
        "origin": "центр контура главного корпуса OSM way/207172085 и минимальная отметка рельефа под ним "
                  "(см. site.json)",
        "site_origin_scene_m": SITE['origin'],
        "covers": SITE['osm']['market'],
        "optional": "Ground — рельеф участка из site.json, для отдельного просмотра; на карте скрыт",
    })
    tris = sum(sum(len(i) for i in p[3]) for gr in G.values() for p in gr.prims.values()) // 3
    print(f"{OUT.name}: {size / 1024:.0f} KB, {tris} triangles, рядов {nrows}; ангар {HW:.1f} x {UE - UW:.1f} м, "
          f"пол {ZC:.2f}")
    if '--textures' in __import__('sys').argv:
        (HERE / 'preview').mkdir(exist_ok=True)
        for f in FACES:
            f.cv.img.convert('RGB').save(HERE / 'preview' / f'face_{f.name}.jpg', quality=85)


if __name__ == '__main__':
    main()
