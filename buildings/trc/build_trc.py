"""
Генератор 3D-модели: ТРЦ «Приозерний» (вул. Степана Бандери, 1, Дніпро) с прилегающим магазином «Теремок»,
павильоном рядом с ним и одноэтажной пристройкой в «кармане» южного фасада.

Запуск:  python build_trc.py   ->  trc.glb (glTF 2.0, метры, Y вверх, текстуры внутри)
Нужны: numpy, pillow, shapely, mapbox_earcut. Данные карты — только site.json (см. extract_site.py).

Система координат при построении — как у карты, но со сдвигом: x восток, y север, z вверх; начало —
центр контура ТРЦ из OSM, z = 0 — минимальная отметка рельефа под контуром (угол у ул. Бандери).
При экспорте (x, y, z) -> (x, z, -y): ось −Z модели смотрит на север, поворачивать при установке не нужно.

Что взято с фотографий (buildings/trc/*.png), всё положение деталей — оценка по фото, не по чертежам:
  * восточный фасад (на ул. Бандери) — стеклянная навесная стена; снизу-слева (юг) белая часть,
    отделённая от стекла ступенчатой белой «лестницей», наверху стальная перголa и горизонтальная надпись;
  * северо-восточный угол — стеклянный цилиндр; рядом на северном фасаде вертикальная надпись,
    под ней главный вход с красным козырьком-порталом;
  * северный и южный фасады — белые кассеты с ленточными окнами и пёстрыми рекламными щитами
    (тексты щитов обобщённые, реальные вывески не копируются);
  * западный фасад и юго-западное крыло — оштукатуренные, мелкие окна; крыло ступенями понижается к западу;
  * на крыше — красный объём крытого бассейна с наклонным восточным торцом;
  * «Теремок» — кирпичный двухэтажный дом под двускатной крышей с фронтоном на восточном фасаде.
"""
import io
import json
import math
import struct
from pathlib import Path

import mapbox_earcut as earcut
import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont
from shapely.geometry import MultiPolygon, Point, Polygon
from shapely.geometry.polygon import orient

HERE = Path(__file__).parent
OUT = HERE / 'trc.glb'
SITE = json.loads((HERE / 'site.json').read_text(encoding='utf-8'))
OX, OY, OZ = SITE['origin']['x'], SITE['origin']['y'], SITE['origin']['z']

# этажи ТРЦ (м над z=0): первый этаж высокий (витрины), дальше по 4 м; 6 этажей, кровля 25 м, парапет 0.8 м
FLOORS = [0.0, 5.0, 9.0, 13.0, 17.0, 21.0, 25.0]
H_ROOF, PARAPET = 25.0, 0.8
ZLO, ZHI = -1.5, 26.0          # вертикальный охват текстур фасадов ТРЦ
WALL_BOTTOM = -1.5             # стены уходят под рельеф

FONT_B = 'C:/Windows/Fonts/arialbd.ttf'
FONT_R = 'C:/Windows/Fonts/arial.ttf'
FONT_C = 'C:/Windows/Fonts/calibrib.ttf'
FONT_I = 'C:/Windows/Fonts/impact.ttf'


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


def local_poly(key):
    return orient(Polygon([(x - OX, y - OY) for x, y in SITE['footprints'][key]]), 1.0)


def polys_of(g):
    if isinstance(g, Polygon):
        return [g] if not g.is_empty else []
    if isinstance(g, MultiPolygon):
        return [p for p in g.geoms if p.area > 0.05]
    return [p for p in getattr(g, 'geoms', []) if isinstance(p, Polygon) and p.area > 0.05]


def v2(p):
    return np.array(p[:2], float)


def unit(v):
    v = np.asarray(v, float)
    return v / (np.linalg.norm(v) + 1e-12)


# контур ТРЦ: убираем точки на прямой (въезд в паркинг и мойка — узлы OSM на восточном фасаде)
_fp = local_poly('trc').simplify(0.3)
_c = list(_fp.exterior.coords)[:-1]
_k = min(range(len(_c)), key=lambda i: _c[i][0] + 0.2 * _c[i][1])      # юго-западный угол — первый
FP_PTS = [np.array(p) for p in _c[_k:] + _c[:_k]]
assert len(FP_PTS) == 8, 'ожидался 8-угольник контура ТРЦ, получено %d вершин' % len(FP_PTS)
FP = Polygon(FP_PTS)
# A ЮЗ угол, B, C (карман), D, E, F ЮВ угол, G СВ угол, H С угол
A, B, C, D, E, F, G, H = FP_PTS
EDGE_KEYS = ['sw', 'notch', 'south_mid', 'jog', 'south_east', 'east', 'north', 'west']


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
    size = h * 1.3
    while size > 5:
        f = font(path, size)
        sw = int(round(stroke * size)) if isinstance(stroke, float) else stroke
        bb = d.textbbox((0, 0), text, font=f, stroke_width=sw)
        tw, th = bb[2] - bb[0], bb[3] - bb[1]
        if tw <= w and th <= h:
            break
        size *= 0.92
    x = x0 + (w - tw) / 2 if align == 'c' else x0
    d.text((x - bb[0], y0 + (h - th) / 2 - bb[1]), text, font=f, fill=fill, stroke_width=sw,
           stroke_fill=stroke_fill)


def value_noise(w, h, cells, seed, smooth=Image.BICUBIC):
    rng = np.random.default_rng(seed)
    gw, gh = max(2, int(w / cells) + 2), max(2, int(h / cells) + 2)
    a = rng.random((gh, gw)).astype(np.float32)
    im = Image.fromarray((a * 255).astype(np.uint8)).resize((w, h), smooth)
    return np.asarray(im, np.float32) / 255.0 - 0.5


def mix(a, b, t):
    t = np.asarray(t, np.float32)
    if t.ndim == 2:
        t = t[..., None]
    return np.asarray(a, np.float32) * (1 - t) + np.asarray(b, np.float32) * t


def grid_coords(s0, s1, z0, z1, R):
    W, Hh = max(1, int(round((s1 - s0) * R))), max(1, int(round((z1 - z0) * R)))
    s = s0 + (np.arange(W) + 0.5) / R
    z = z1 - (np.arange(Hh) + 0.5) / R
    return np.meshgrid(s, z)


def pane_hash(i, j, k=0):
    v = (i * 73856093) ^ (j * 19349663) ^ (k * 83492791)
    return (v % 1009) / 1009.0


def glass_array(s0, s1, z0, z1, R, pane_w=1.5, seed=0, floors=FLOORS, inner=True):
    """Навесная стеклянная стена в абсолютных координатах фасада (s, z): отражение неба светлее кверху,
    плиты перекрытий и ограждения за стеклом, светлые импосты и ригели."""
    S, Z = grid_coords(s0, s1, z0, z1, R)
    t = np.clip(Z / 26.0, 0, 1)[..., None]
    base = mix(np.array([96, 116, 128]), np.array([176, 196, 212]), t)
    refl = (np.sin(S * 0.23 + Z * 0.07 + seed) * 0.5 + np.sin(S * 0.071 - Z * 0.11 + 2 * seed) * 0.5)
    base = base * (1 + 0.07 * refl)[..., None]
    pi, pj = np.floor(S / pane_w).astype(np.int64), np.floor((Z - 1.0) / 2.0).astype(np.int64)
    pv = 0.93 + 0.14 * pane_hash(pi, pj, seed)
    img = base * pv[..., None]
    if inner:
        for f in floors[1:-1]:
            dz = Z - f
            img = np.where(((dz > -0.05) & (dz < 0.5))[..., None], img * 0.62 + np.array([30, 32, 34]) * 0.2, img)
            img = np.where(((dz > 1.02) & (dz < 1.1))[..., None], img * 0.75 + 60, img)
        # тёплый свет внутренних помещений нижних этажей
        warm = ((Z > 0.4) & (Z < 4.6))
        img = np.where(warm[..., None], img * 0.8 + np.array([34, 28, 18]), img)
    # импосты и ригели
    ms = np.abs(((S + pane_w / 2) % pane_w) - pane_w / 2) < 0.045
    zz = (Z - 1.0) % 2.0
    mz = (zz < 0.05) | (zz > 1.95)
    for f in floors:
        mz |= np.abs(Z - f) < 0.06
    img = np.where((ms | mz)[..., None], np.array([214, 218, 220], np.float32), img)
    return Image.fromarray(np.clip(img, 0, 255).astype(np.uint8))


def panel_array(s0, s1, z0, z1, R, pw=1.2, ph=0.8, base=(238, 238, 234), seed=3):
    """Белые композитные кассеты со швами."""
    S, Z = grid_coords(s0, s1, z0, z1, R)
    img = np.ones(S.shape + (3,), np.float32) * np.array(base, np.float32)
    pv = 0.975 + 0.04 * pane_hash(np.floor(S / pw).astype(np.int64), np.floor(Z / ph).astype(np.int64), seed)
    img *= pv[..., None]
    img *= (1 + 0.025 * value_noise(S.shape[1], S.shape[0], 12, seed))[..., None]
    js = np.abs(((S + pw / 2) % pw) - pw / 2) < 0.03
    jz = np.abs(((Z + ph / 2) % ph) - ph / 2) < 0.03
    img = np.where((js | jz)[..., None], img * 0.84, img)
    return Image.fromarray(np.clip(img, 0, 255).astype(np.uint8))


def plaster_array(w, h, base=(212, 211, 206), seed=5, R=12):
    img = np.ones((h, w, 3), np.float32) * np.array(base, np.float32)
    n = 0.05 * value_noise(w, h, 3 * R, seed) + 0.03 * value_noise(w, h, R / 2, seed + 1)
    st = value_noise(w, 4, R / 2, seed + 2)[0]                       # вертикальные потёки
    img *= (1 + n - 0.04 * np.clip(st, 0, None)[None, :] * np.linspace(1.4, 0.4, h)[:, None])[..., None]
    return Image.fromarray(np.clip(img, 0, 255).astype(np.uint8))


def brick_array(w, h, R, base=(176, 92, 62), seed=7, bw=0.25, bh=0.075):
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32) / R
    row = np.floor(yy / bh).astype(np.int64)
    off = (row % 2) * bw / 2
    col = np.floor((xx + off) / bw).astype(np.int64)
    v = 0.82 + 0.3 * pane_hash(col, row, seed)
    img = np.array(base, np.float32)[None, None] * v[..., None]
    mort = ((yy % bh) < 0.012) | (((xx + off) % bw) < 0.012)
    img = np.where(mort[..., None], np.array([196, 186, 170], np.float32), img)
    return Image.fromarray(np.clip(img, 0, 255).astype(np.uint8))


class Canvas:
    """Текстура одного фасада: s — вдоль фасада (слева направо, если смотреть снаружи), z — высота."""

    def __init__(self, L, R, zlo=ZLO, zhi=ZHI, base=(230, 230, 226)):
        self.L, self.R, self.zlo, self.zhi = L, R, zlo, zhi
        self.W, self.H = max(8, int(round(L * R))), max(8, int(round((zhi - zlo) * R)))
        self.img = Image.new('RGB', (self.W, self.H), base)
        self.d = ImageDraw.Draw(self.img)

    def X(self, s):
        return s * self.R

    def Y(self, z):
        return (self.zhi - z) * self.R

    def box(self, s0, z0, s1, z1):
        return (int(round(self.X(s0))), int(round(self.Y(z1))), int(round(self.X(s1))), int(round(self.Y(z0))))

    def rect(self, s0, z0, s1, z1, fill, outline=None, width=1):
        x0, y0, x1, y1 = self.box(s0, z0, s1, z1)
        self.d.rectangle([x0, y0, max(x0, x1 - 1), max(y0, y1 - 1)], fill=fill, outline=outline, width=width)

    def poly(self, pts, fill):
        self.d.polygon([(self.X(s), self.Y(z)) for s, z in pts], fill=fill)

    def line(self, pts, fill, width_m):
        self.d.line([(self.X(s), self.Y(z)) for s, z in pts], fill=fill, width=max(1, int(width_m * self.R)),
                    joint='curve')

    def paste(self, im, s0, z0, mask=None):
        x0, y0, _, _ = self.box(s0, z0, s0, z0)
        self.img.paste(im, (x0, y0 - im.size[1]), mask)

    def paste_box(self, im, s0, z0, s1, z1):
        x0, y0, x1, y1 = self.box(s0, z0, s1, z1)
        if x1 - x0 < 1 or y1 - y0 < 1:
            return
        self.img.paste(im.resize((x1 - x0, y1 - y0), Image.LANCZOS), (x0, y0))

    def region(self, fn, s0, z0, s1, z1, clip=None):
        """Заполнить прямоугольник массивом fn(s0, s1, z0, z1, R); clip — многоугольник (s, z) маски."""
        s0, s1 = max(s0, 0), min(s1, self.L)
        z0, z1 = max(z0, self.zlo), min(z1, self.zhi)
        if s1 - s0 < 1 / self.R or z1 - z0 < 1 / self.R:
            return
        x0, y0, x1, y1 = self.box(s0, z0, s1, z1)
        im = fn(x0 / self.R, x1 / self.R, self.zhi - y1 / self.R, self.zhi - y0 / self.R, self.R)
        im = im.resize((x1 - x0, y1 - y0)) if im.size != (x1 - x0, y1 - y0) else im
        m = None
        if clip is not None:
            m = Image.new('L', im.size, 0)
            ImageDraw.Draw(m).polygon([(self.X(s) - x0, self.Y(z) - y0) for s, z in clip], fill=255)
        self.img.paste(im, (x0, y0), m)

    def text(self, s0, z0, s1, z1, txt, **kw):
        fit_text(self.d, txt, self.box(s0, z0, s1, z1), **kw)


# ---------------------------------------------------------------------------- окна и рекламные щиты
def strip_window(cv, s0, z0, s1, z1, mull=1.2, frame=(226, 228, 228), glass=(64, 80, 92)):
    cv.rect(s0, z0, s1, z1, fill=frame)
    cv.rect(s0 + 0.06, z0 + 0.06, s1 - 0.06, z1 - 0.06, fill=glass)
    # отражение: светлее в верхней части стекла
    cv.rect(s0 + 0.06, z1 - 0.06 - (z1 - z0) * 0.3, s1 - 0.06, z1 - 0.06, fill=tuple(min(255, c + 22) for c in glass))
    n = max(1, round((s1 - s0) / mull))
    for k in range(1, n):
        s = s0 + (s1 - s0) * k / n
        cv.rect(s - 0.04, z0, s + 0.04, z1, fill=frame)


PALETTES = [
    ((214, 32, 39), (255, 255, 255), (255, 214, 0)),
    ((255, 214, 0), (24, 24, 24), (214, 32, 39)),
    ((22, 130, 64), (255, 255, 255), (255, 230, 80)),
    ((120, 190, 40), (255, 255, 255), (230, 60, 40)),
    ((96, 40, 140), (255, 255, 255), (255, 200, 40)),
    ((20, 70, 160), (255, 255, 255), (255, 120, 0)),
    ((255, 255, 255), (214, 32, 39), (20, 70, 160)),
    ((20, 20, 24), (255, 214, 0), (214, 32, 39)),
    ((236, 110, 30), (24, 24, 24), (255, 255, 255)),
    ((0, 150, 170), (255, 255, 255), (255, 240, 120)),
    ((230, 80, 140), (255, 255, 255), (255, 230, 0)),
    ((238, 226, 196), (120, 60, 30), (200, 40, 40)),
]
WORDS = [('БОУЛІНГ', 'КАРАОКЕ · 24/7'), ('БАСЕЙН 25 м', 'ВІДКРИТО!'), ('ФІТНЕС', 'клуб · 6 поверх'),
         ('МЕБЛІ', '3-4 поверх'), ('КАФЕ', 'смачно і швидко'), ('ДИТЯЧИЙ СВІТ', 'іграшки · одяг'),
         ('ВЗУТТЯ', 'нова колекція'), ('ЗНИЖКИ', 'до −50%'), ('КІНО', 'щодня'), ('ОДЯГ', '2 поверх'),
         ('СКЕЙТ-ПАРК', 'ролердром'), ('СУПЕРМАРКЕТ', 'щодня 8–22'), ('ПІЦА', 'доставка'),
         ('ТЕХНІКА', 'розстрочка 0%'), ('МОДА', 'весна–літо'), ('СПОРТ', 'все для спорту'),
         ('КАВА', 'з собою'), ('ІГРОВА ЗОНА', 'для дітей'), ('ПОДАРУНКИ', 'сувеніри'), ('ОПТИКА', 'окуляри')]


def banner_image(w, h, rng, word=None, pal=None, style=None):
    """Рекламный щит: фон, простая графика («фото», круги, полосы) и крупная надпись."""
    w, h = max(8, int(w)), max(8, int(h))
    bg, fg, acc = PALETTES[rng.integers(len(PALETTES))] if pal is None else pal
    title, sub = WORDS[rng.integers(len(WORDS))] if word is None else word
    style = style or ['photo', 'circle', 'stripes', 'plain'][rng.integers(4)]
    im = Image.new('RGB', (w, h), bg)
    d = ImageDraw.Draw(im)
    if style == 'photo':
        # размытые цветные пятна — «фотография» людей/товаров на щите
        ph = Image.new('RGB', (w, h), tuple(int(c * 0.7) for c in bg))
        pd = ImageDraw.Draw(ph)
        for _ in range(7):
            cx, cy, r = rng.random() * w, rng.random() * h * 0.7 + h * 0.2, (0.15 + rng.random() * 0.25) * min(w, h)
            col = tuple(int(c) for c in rng.integers(40, 250, 3))
            pd.ellipse([cx - r, cy - r * 1.4, cx + r, cy + r * 1.4], fill=col)
        for _ in range(2):           # «лица»
            cx, cy, r = (0.25 + 0.5 * rng.random()) * w, (0.35 + 0.2 * rng.random()) * h, 0.11 * min(w, h)
            pd.ellipse([cx - r, cy - r, cx + r, cy + r], fill=(232, 190, 160))
        im = ph.filter(ImageFilter.GaussianBlur(max(1, min(w, h) / 40)))
        d = ImageDraw.Draw(im)
        d.rectangle([0, int(h * 0.68), w, h], fill=bg)
        fit_text(d, title, (w * 0.06, h * 0.70, w * 0.94, h * 0.88), FONT_B, fg, stroke=0.04, stroke_fill=acc)
        fit_text(d, sub, (w * 0.12, h * 0.88, w * 0.88, h * 0.98), FONT_R, fg)
    elif style == 'circle':
        r = min(w, h) * 0.3
        cx, cy = w * (0.25 + 0.5 * rng.random()), h * 0.36
        d.ellipse([cx - r, cy - r, cx + r, cy + r], fill=acc)
        d.ellipse([cx - r * 0.55, cy - r * 0.55, cx + r * 0.55, cy + r * 0.55], fill=fg)
        fit_text(d, title, (w * 0.06, h * 0.68, w * 0.94, h * 0.86), FONT_B, fg, stroke=0.04, stroke_fill=acc)
        fit_text(d, sub, (w * 0.1, h * 0.86, w * 0.9, h * 0.97), FONT_R, fg)
    elif style == 'stripes':
        step = max(4, int(min(w, h) / 6))
        for k in range(-h, w + h, step * 2):
            d.polygon([(k, h), (k + step, h), (k + step + h * 0.5, h * 0.5), (k + h * 0.5, h * 0.5)], fill=acc)
        d.rectangle([0, 0, w, int(h * 0.5)], fill=bg)
        fit_text(d, title, (w * 0.05, h * 0.08, w * 0.95, h * 0.32), FONT_B, fg, stroke=0.04, stroke_fill=acc)
        fit_text(d, sub, (w * 0.1, h * 0.33, w * 0.9, h * 0.46), FONT_R, fg)
    else:
        fit_text(d, title, (w * 0.05, h * 0.15, w * 0.95, h * 0.62), FONT_B, fg, stroke=0.04, stroke_fill=acc)
        fit_text(d, sub, (w * 0.1, h * 0.64, w * 0.9, h * 0.85), FONT_R, acc)
    d.rectangle([0, 0, w - 1, h - 1], outline=tuple(int(c * 0.6) for c in bg), width=max(1, int(min(w, h) / 60)))
    return im


def banner(cv, s0, z0, s1, z1, rng, **kw):
    x0, y0, x1, y1 = cv.box(s0, z0, s1, z1)
    cv.img.paste(banner_image(x1 - x0, y1 - y0, rng, **kw), (x0, y0))
    cv.rect(s0, z0 - 0.12, s1, z0, fill=(90, 92, 96))            # нижняя кромка рамы


def logo_sign(cv, s0, z0, s1, z1, text, bg, fg, font_path=FONT_B, border=None):
    cv.rect(s0, z0, s1, z1, fill=bg, outline=border or tuple(int(c * 0.7) for c in bg), width=max(1, int(cv.R * 0.08)))
    cv.text(s0 + 0.25, z0 + 0.15, s1 - 0.25, z1 - 0.15, text, path=font_path, fill=fg)


def empty_frame(cv, s0, z0, s1, z1):
    """Пустой каркас рекламного щита (металлические уголки)."""
    c = (150, 152, 156)
    for s in np.linspace(s0, s1, 4):
        cv.rect(s - 0.04, z0, s + 0.04, z1, fill=c)
    for z in (z0, (z0 + z1) / 2, z1):
        cv.rect(s0, z - 0.04, s1, z + 0.04, fill=c)


def ground_profile(cv, gfun, color, h=0.5):
    """Цоколь по линии рельефа вдоль фасада."""
    ss = np.linspace(0, cv.L, max(3, int(cv.L / 1.5)))
    pts = [(s, gfun(s) + h) for s in ss] + [(cv.L, cv.zlo - 1), (0, cv.zlo - 1)]
    cv.poly(pts, fill=color)


# ============================================================================ геометрия: сетка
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
        """Плоский выпуклый многоугольник, вершины против часовой, если смотреть с лицевой стороны."""
        P = np.asarray(pts, np.float64)
        if n is None:
            n = np.zeros(3)
            for i in range(len(P)):               # метод Ньюэлла
                a, b = P[i], P[(i + 1) % len(P)]
                n += np.array([(a[1] - b[1]) * (a[2] + b[2]), (a[2] - b[2]) * (a[0] + b[0]),
                               (a[0] - b[0]) * (a[1] + b[1])])
        n = unit(n)
        for i in range(1, len(P) - 1):
            self._add(m, [P[0], P[i], P[i + 1]], [n] * 3, [uvs[0], uvs[i], uvs[i + 1]])


def tiled_uv(pts, n):
    """Координаты текстуры в метрах: на стенах u — вдоль стены, v — высота; на горизонтальных — план."""
    P, n = np.asarray(pts, float), unit(n)
    if abs(n[2]) > 0.7:
        return [(p[0], -p[1]) for p in P]
    hdir = unit([-n[1], n[0], 0.0])
    return [(p @ hdir, -p[2]) for p in P]


def newell(P):
    n = np.zeros(3)
    for i in range(len(P)):
        a, b = P[i], P[(i + 1) % len(P)]
        n += np.array([(a[1] - b[1]) * (a[2] + b[2]), (a[2] - b[2]) * (a[0] + b[0]), (a[0] - b[0]) * (a[1] + b[1])])
    return n


def tquad(g, m, pts):
    """Грань с текстурой «плиткой» (материал с размером плитки tile)."""
    P = np.asarray(pts, float)
    n = newell(P)
    g.poly(m, P, tiled_uv(P, n), n)


def hexa(g, m, q, skip=()):
    """Шестигранник по 8 вершинам: q[0..3] — одна грань, q[4..7] — противоположная; грани ориентируются
    наружу по центру тела. skip — номера граней, которые не нужны (0, 1 — торцы, 2..5 — бока)."""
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
        g.poly(m, P, tiled_uv(P, n), n)


def flat(g, m, poly, z, up=True, uvf=None):
    for P in polys_of(poly):
        P = orient(P, 1.0)
        rings = [np.array(P.exterior.coords)[:-1]] + [np.array(r.coords)[:-1] for r in P.interiors]
        verts = np.vstack(rings)
        ends = np.cumsum([len(r) for r in rings]).astype(np.uint32)
        idx = np.asarray(earcut.triangulate_float64(verts, ends)).reshape(-1, 3)
        for a, b, c in idx:
            pa, pb, pc = verts[a], verts[b], verts[c]
            ccw = (pb[0] - pa[0]) * (pc[1] - pa[1]) - (pb[1] - pa[1]) * (pc[0] - pa[0]) > 0
            tri = [pa, pb, pc] if ccw == up else [pa, pc, pb]
            P3 = [(p[0], p[1], z) for p in tri]
            uv = [uvf(p) for p in tri] if uvf else [(p[0], -p[1]) for p in tri]
            g._add(m, P3, [(0, 0, 1 if up else -1)] * 3, uv)


def prism_profile(g, m, prof, O, U, V, W, w0, w1, cap_m=None, cap_uv=None):
    """Призма: профиль prof [(u, v)] в плоскости (U, V) от точки O, вытянутый вдоль W от w0 до w1."""
    O, U, V, W = (np.asarray(x, float) for x in (O, U, V, W))
    pts = [O + U * u + V * v for u, v in prof]
    ring = np.array(prof, float)
    ends = np.array([len(ring)], np.uint32)
    idx = np.asarray(earcut.triangulate_float64(ring, ends)).reshape(-1, 3)
    for ww, sgn in ((w0, -1), (w1, 1)):
        nrm = unit(np.cross(U, V)) * sgn * np.sign(np.cross(U, V) @ W)
        for a, b, c in idx:
            P = [pts[a] + W * ww, pts[b] + W * ww, pts[c] + W * ww]
            if np.cross(P[1] - P[0], P[2] - P[0]) @ nrm < 0:
                P = [P[0], P[2], P[1]]
                abc = (a, c, b)
            else:
                abc = (a, b, c)
            uv = [cap_uv(prof[i]) for i in abc] if cap_uv else tiled_uv(P, nrm)
            g._add(cap_m or m, P, [nrm] * 3, uv)
    for i in range(len(pts)):
        p, q = pts[i], pts[(i + 1) % len(pts)]
        hexa_face = [p + W * w0, q + W * w0, q + W * w1, p + W * w1]
        P = np.array(hexa_face)
        n = newell(P)
        cen = np.mean(pts, axis=0) + W * (w0 + w1) / 2
        if n @ (P.mean(0) - cen) < 0:
            P, n = P[::-1], -n
        g.poly(m, P, tiled_uv(P, n), n)


# ============================================================================ фасады (рёбра контура)
class Facade:
    def __init__(self, key, a, b, R, mat, zlo=ZLO, zhi=ZHI, zref=0.0, base=(230, 230, 226)):
        self.key, self.mat = key, mat
        self.a, self.b = v2(a), v2(b)
        self.L = float(np.linalg.norm(self.b - self.a))
        self.u = (self.b - self.a) / self.L
        self.n = np.array([self.u[1], -self.u[0]])          # наружу (контур против часовой)
        self.zlo, self.zhi, self.zref = zlo, zhi, zref
        self.cv = Canvas(self.L, R, zlo, zhi, base)

    def P(self, s, z, off=0.0):
        p = self.a + self.u * s + self.n * off
        return np.array([p[0], p[1], z])

    def g(self, s):
        p = self.a + self.u * s + self.n * 1.2
        return float(ground(p[0], p[1])) - self.zref

    def s_of(self, p):
        return float((v2(p) - self.a) @ self.u)

    def on(self, p, q):
        for x in (p, q):
            d = v2(x) - self.a
            if abs(d @ self.n) > 0.05 or not (-0.05 <= d @ self.u <= self.L + 0.05):
                return False
        return True

    def uv(self, p, z):
        return (self.s_of(p) / self.L, (self.zhi - (z - self.zref)) / (self.zhi - self.zlo))

    def wall(self, g, p, q, z0, z1):
        """Участок стены p->q этого фасада (p левее q, если смотреть снаружи)."""
        P = [(p[0], p[1], z0), (q[0], q[1], z0), (q[0], q[1], z1), (p[0], p[1], z1)]
        UV = [self.uv(p, z0), self.uv(q, z0), self.uv(q, z1), self.uv(p, z1)]
        g.poly(self.mat, P, UV, (self.n[0], self.n[1], 0.0))

    def tri(self, g, pts_sz):
        P = [self.P(s, z + self.zref) for s, z in pts_sz]
        UV = [(s / self.L, (self.zhi - z) / (self.zhi - self.zlo)) for s, z in pts_sz]
        g.poly(self.mat, P, UV, (self.n[0], self.n[1], 0.0))


FAC = {}
for i, k in enumerate(EDGE_KEYS):
    a, b = FP_PTS[i], FP_PTS[(i + 1) % 8]
    R = {'east': 26, 'north': 26, 'south_east': 22, 'south_mid': 16, 'west': 12}.get(k, 14)
    FAC[k] = Facade(k, a, b, R, 'f_' + k)


# ---------------------------------------------------------------------------- объёмы ТРЦ
def frame_pt(O, u, n_in, s, d):
    return O + u * s + n_in * d


# юго-западное крыло ступенями понижается к западу (силуэт на фото с юга): полосы вдоль западного фасада
_w_dir = unit(A - H)                         # вдоль западного фасада к ЮЗ углу
_w_in = -FAC['west'].n                        # внутрь здания


def west_zone(d0, d1, t1):
    pts = [A + (-_w_dir) * t + _w_in * d for t, d in ((-30, d0), (t1, d0), (t1, d1), (-30, d1))]
    return Polygon(pts).intersection(FP)


STEP1, STEP2 = west_zone(-30, 5.0, 34.0), west_zone(5.0, 10.0, 34.0)
PIECES = [(FP.difference(STEP1).difference(STEP2), H_ROOF), (STEP1, 17.0), (STEP2, 21.0)]
PIECES = [(p, top) for g_, top in PIECES for p in polys_of(g_)]

# северный фасад: рамка (s от СВ угла G на запад, d — вглубь здания)
N_U = unit(H - G)
N_IN = -FAC['north'].n
E_U = unit(G - F)
E_IN = -FAC['east'].n


def nq(s, d):
    return frame_pt(G, N_U, N_IN, s, d)


def line_offset_intersect(p0, u0, n0, p1, u1, n1, d0, d1):
    """Пересечение двух прямых, смещённых внутрь на d0 и d1."""
    a0, a1 = p0 + n0 * d0, p1 + n1 * d1
    M = np.array([u0, -u1]).T
    t = np.linalg.solve(M, a1 - a0)
    return a0 + u0 * t[0]


# стеклянный цилиндр на СВ углу: центр в 3.2 м внутрь от обоих фасадов, радиус 5.6 м
CYL_R = 5.6
CYL_C = line_offset_intersect(G, N_U, N_IN, F, E_U, E_IN, 3.2, 3.2)
CYL_TOP = 26.6
_sc = FAC['north'].s_of(CYL_C)
CYL_N_END = _sc + math.sqrt(CYL_R ** 2 - 3.2 ** 2)     # где цилиндр отходит от северного фасада
CYL_E_START = FAC['east'].s_of(CYL_C) - math.sqrt(CYL_R ** 2 - 3.2 ** 2)

# главный вход: вертикальная надпись и красный портал сразу за цилиндром
VSIGN_S = (CYL_N_END + 0.3, CYL_N_END + 2.1)
CANOPY_S = (CYL_N_END + 0.1, CYL_N_END + 9.3)
NORTH_WHITE_S = CYL_N_END + 2.6

# бассейн: красный объём на крыше (в рамке северного фасада)
POOL = dict(s0=4.0, s_top=13.0, s_mid=32.0, s1=48.0, d0=6.0, d1=33.0, z_hi=37.0, z_lo=33.0)

# угловой стеклянный «фонарь» над ЮВ углом (вынос за южный и восточный фасады)
_S_U = unit(E - F)          # от ЮВ угла вдоль южного фасада на запад
CB0 = line_offset_intersect(F, E_U, E_IN, F, _S_U, -FAC['south_east'].n, -0.8, -1.4)
CORNER_BOX = [CB0, CB0 + E_U * 9.5, CB0 + E_U * 9.5 + _S_U * 6.5, CB0 + _S_U * 6.5]
CB_Z = (19.0, 26.0)

# ступенчатая белая «лестница» восточного фасада: (s, z), s — от ЮВ угла на север
ZIGZAG = [(0.0, 19.0), (2.8, 19.0), (6.6, 15.0), (10.4, 15.0), (14.2, 11.0), (18.0, 11.0), (21.8, 7.0),
          (25.6, 7.0), (29.4, 3.0), (33.2, 3.0), (36.0, ZLO)]

# горизонтальная надпись на восточном фасаде вверху
HSIGN = dict(s0=2.6, s1=20.5, z0=21.3, z1=23.7, off=0.86)


# ============================================================================ рисование фасадов ТРЦ
def paint_east(f, rng):
    cv = f.cv
    cv.region(lambda s0, s1, z0, z1, R: glass_array(s0, s1, z0, z1, R, seed=1), 0, ZLO, f.L, H_ROOF)
    white = ZIGZAG + [(0.0, ZLO)]
    cv.region(lambda s0, s1, z0, z1, R: panel_array(s0, s1, z0, z1, R), 0, ZLO, 37, 20, clip=white)
    # окна в белой части: ряды ленточных окон, не доходя до «лестницы»
    for zr in (6.0, 10.0, 14.0):
        smax = max(s for s, z in ZIGZAG if z >= zr + 2.4) - 1.5
        s = 1.2
        while s + 2.6 < smax:
            strip_window(cv, s, zr, s + 2.6, zr + 0.9)
            s += 4.0
    g0 = f.g(4.0)
    cv.rect(2.0, ZLO, 8.2, g0 + 3.6, fill=(38, 40, 44))                           # въезд в паркинг
    cv.rect(2.0, g0 + 3.6, 8.2, g0 + 3.8, fill=(150, 150, 150))
    cv.text(8.8, g0 + 2.6, 15.5, g0 + 3.8, 'PARKING', path=FONT_B, fill=(30, 70, 170))
    cv.d.ellipse(cv.box(16.0, g0 + 2.6, 17.2, g0 + 3.8), fill=(255, 255, 255), outline=(200, 30, 30),
                 width=max(1, int(cv.R * 0.1)))
    cv.line(ZIGZAG[:-1], (246, 246, 244), 0.9)
    # главный вход с восточной стороны (у цилиндра): двери
    gd = f.g(CYL_E_START - 5)
    for k in range(3):
        s = CYL_E_START - 8.0 + k * 2.2
        cv.rect(s, gd, s + 2.0, gd + 3.0, fill=(70, 84, 92), outline=(205, 210, 212), width=max(1, int(cv.R * .06)))
        cv.rect(s + 0.98, gd, s + 1.02, gd + 3.0, fill=(205, 210, 212))
    cv.rect(0, H_ROOF, f.L, ZHI, fill=(208, 212, 214))                              # парапет


def paint_north(f, rng):
    cv, L = f.cv, f.L
    cv.region(lambda s0, s1, z0, z1, R: glass_array(s0, s1, z0, z1, R, seed=2), 0, ZLO, NORTH_WHITE_S, H_ROOF)
    cv.region(lambda s0, s1, z0, z1, R: panel_array(s0, s1, z0, z1, R), NORTH_WHITE_S, ZLO, L, ZHI)
    cv.region(lambda s0, s1, z0, z1, R: glass_array(s0, s1, z0, z1, R, seed=3, pane_w=1.6),
              NORTH_WHITE_S, 21.0, 48.0, H_ROOF)
    for zr in (7.6, 11.6, 15.6, 19.6):
        strip_window(cv, NORTH_WHITE_S + 0.6, zr, L - 1.0, zr + 0.85, mull=1.6)
    strip_window(cv, 48.6, 22.4, L - 1.0, 23.4, mull=1.6)
    # первый этаж: витрины магазинов с вывесками
    shops = ['ВЗУТТЯ', 'ОДЯГ', 'АПТЕКА', 'КАВА', 'САЛОН', 'ОБМІН ВАЛЮТ', 'СУМКИ', 'ПАРФУМИ', 'ТЕЛЕФОНИ',
             'ІГРАШКИ', 'КВІТИ']
    s, k = CANOPY_S[1] + 0.4, 0
    while s + 4.6 < L - 7.0:
        g0 = f.g(s + 2.5)
        cv.rect(s, ZLO, s + 4.6, g0 + 3.3, fill=(58, 70, 78))
        for _ in range(4):                              # товары и плакаты за стеклом
            x0 = s + 0.3 + rng.random() * 3.4
            z0 = g0 + 0.3 + rng.random() * 1.6
            col = tuple(int(c) for c in rng.integers(60, 230, 3))
            cv.rect(x0, z0, x0 + 0.5 + rng.random() * 0.8, z0 + 0.6 + rng.random() * 1.0, fill=col)
        cv.rect(s, g0 + 3.3, s + 4.6, g0 + 3.36, fill=(220, 222, 222))
        bg, fg, _ = PALETTES[rng.integers(len(PALETTES))]
        logo_sign(cv, s + 0.2, g0 + 3.5, s + 4.4, g0 + 4.3, shops[k % len(shops)], bg, fg)
        s += 5.2
        k += 1
    gp = f.g(L - 3.5)
    cv.rect(L - 6.4, ZLO, L - 1.2, gp + 3.5, fill=(34, 36, 40))                    # въезд в паркинг
    cv.d.ellipse(cv.box(L - 4.4, gp + 3.9, L - 3.2, gp + 5.1), fill=(214, 32, 39))
    cv.rect(L - 4.2, gp + 4.38, L - 3.4, gp + 4.62, fill=(255, 255, 255))
    # вход под красным порталом
    gc = f.g(CANOPY_S[0] + 4)
    cv.rect(CANOPY_S[0], ZLO, CANOPY_S[1], gc + 4.4, fill=(64, 78, 88))
    for k in range(4):
        s = CANOPY_S[0] + 0.6 + k * 2.1
        cv.rect(s, gc, s + 1.9, gc + 3.0, fill=(84, 98, 106), outline=(210, 214, 216), width=max(1, int(cv.R * .06)))
    # рекламные щиты (по фото с северо-востока и северо-запада; содержание обобщённое)
    s0 = NORTH_WHITE_S + 0.5
    logo_sign(cv, s0, 17.3, s0 + 7.2, 19.6, 'ФІТНЕС-КЛУБ', (255, 255, 255), (210, 30, 40), border=(210, 30, 40))
    logo_sign(cv, s0 + 7.8, 17.4, s0 + 12.4, 19.4, 'ВЗУТТЯ', (200, 28, 36), (255, 255, 255))
    logo_sign(cv, s0 + 13.0, 17.3, s0 + 17.6, 19.5, 'ДИТЯЧИЙ', (60, 40, 30), (120, 220, 90))
    logo_sign(cv, s0 + 18.2, 17.3, s0 + 22.4, 19.5, 'ОДЯГ', (22, 22, 24), (255, 255, 255))
    logo_sign(cv, s0 + 23.0, 17.2, s0 + 31.0, 19.6, 'БОУЛІНГ · КАРАОКЕ', (92, 46, 140), (255, 255, 255))
    # большая вывеска супермаркета: белое поле, красные буквы
    cv.rect(s0, 10.6, s0 + 12.0, 16.4, fill=(250, 250, 250), outline=(220, 220, 220), width=2)
    cv.text(s0 + 0.4, 14.0, s0 + 11.6, 16.2, 'ДИТЯЧИЙ СВІТ', path=FONT_B, fill=(214, 32, 39), stroke=0.05,
            stroke_fill=(255, 210, 0))
    cv.text(s0 + 0.8, 13.0, s0 + 11.2, 14.0, 'ДИТЯЧИЙ СУПЕРМАРКЕТ', path=FONT_B, fill=(214, 32, 39))
    cv.text(s0 + 1.5, 10.8, s0 + 11.5, 12.8, 'ПРОДУКТИ', path=FONT_B, fill=(214, 32, 39))
    cv.d.polygon([(cv.X(s0 + 0.3), cv.Y(10.9)), (cv.X(s0 + 1.3), cv.Y(12.7)), (cv.X(s0 + 2.0), cv.Y(10.9))],
                 outline=(214, 32, 39), width=2)
    posters = [(12.6, 17.2, 9.4, 16.2, ('МОДА', 'нова колекція'), PALETTES[9], 'plain'),
               (17.6, 21.6, 9.0, 16.4, ('СКЕЙТ-ПАРК', 'ролердром'), PALETTES[7], 'stripes'),
               (22.0, 26.0, 9.2, 16.0, ('ПРИОЗЕРНИЙ', 'усе в одному місці'), PALETTES[3], 'photo'),
               (26.4, 30.4, 9.2, 16.2, ('КІНО', 'щодня'), PALETTES[0], 'photo'),
               (30.8, 35.0, 9.0, 16.4, ('ІГРОВА ЗОНА', 'для дітей'), PALETTES[10], 'circle'),
               (35.4, 39.8, 9.2, 16.2, ('МЕБЛІ', '3-4 поверх'), PALETTES[11], 'photo')]
    for a_, b_, z0, z1, w, p, st in posters:
        banner(cv, s0 + a_, z0, s0 + b_, z1, rng, word=w, pal=p, style=st)
    lower = [(0.0, 5.0, ('КАФЕ', '4 поверх'), PALETTES[6], 'plain'),
             (5.6, 10.6, ('СПОРЯДЖЕННЯ', 'туризм · полювання'), PALETTES[11], 'photo'),
             (11.4, 16.2, ('ЗНИЖКИ', 'до −50%'), PALETTES[2], 'circle'),
             (24.0, 28.0, ('ПОДАРУНКИ', 'сувеніри'), PALETTES[10], 'photo'),
             (28.4, 32.4, ('ДИТЯЧИЙ СВІТ', 'іграшки'), PALETTES[4], 'photo'),
             (34.0, 39.6, ('ПІЦА', 'доставка'), PALETTES[3], 'circle'),
             (40.2, 47.0, ('КАФЕ', 'смачно і швидко'), PALETTES[2], 'photo')]
    for a_, b_, w, p, st in lower:
        banner(cv, s0 + a_, 5.5, s0 + b_, 8.6, rng, word=w, pal=p, style=st)
    empty_frame(cv, s0 + 41.0, 9.4, s0 + 48.0, 16.2)
    empty_frame(cv, s0 + 48.5, 10.0, s0 + 54.0, 17.4)
    cv.rect(0, H_ROOF, L, ZHI, fill=(222, 224, 224))


def plaster_windows(cv, f, rng, rows, s_from=1.0, s_to=None, density=0.5, big=False):
    s_to = cv.L - 1.0 if s_to is None else s_to
    for zr in rows:
        s = s_from + rng.random() * 2
        while s < s_to - 1.0:
            if rng.random() < density and zr > f.g(s) + 1.0:
                if rng.random() < 0.65 or big:
                    w = 2.4 if not big else 3.6
                    if s + w < s_to:
                        strip_window(cv, s, zr, s + w, zr + 1.0, mull=w / 2, frame=(206, 206, 202),
                                     glass=(70, 80, 86))
                    s += w
                else:
                    cv.rect(s, zr + 0.3, s + 0.6, zr + 0.8, fill=(80, 80, 78), outline=(200, 200, 196))
                    s += 0.6
            s += 2.5 + rng.random() * 4


def paint_plaster(f, rng, rows=(5.6, 9.6, 13.6, 17.6, 21.6), density=0.45, panels_to=0.0):
    cv = f.cv
    cv.img.paste(plaster_array(cv.W, cv.H, seed=int(rng.integers(1000)), R=cv.R), (0, 0))
    if panels_to > 0:
        cv.region(lambda s0, s1, z0, z1, R: panel_array(s0, s1, z0, z1, R), 0, ZLO, panels_to, ZHI)
    for s in np.arange(9.5, cv.L, 9.5):                                       # деформационные швы
        cv.rect(s - 0.03, ZLO, s + 0.03, ZHI, fill=(176, 176, 172))
    ground_profile(cv, f.g, (150, 150, 146), 0.5)
    plaster_windows(cv, f, rng, rows, s_from=panels_to + 1.0, density=density)
    cv.rect(0, H_ROOF, cv.L, ZHI, fill=(200, 200, 196))


def paint_west(f, rng):
    paint_plaster(f, rng, density=0.4, panels_to=6.0)
    cv = f.cv
    for k in range(5):                    # большие окна нижнего этажа там, где земля ниже
        s = 8 + k * 7.5
        g0 = f.g(s + 2)
        strip_window(cv, s, g0 + 0.9, s + 4.0, g0 + 2.1, mull=2.0, frame=(206, 206, 202), glass=(60, 66, 72))


def paint_south_mid(f, rng):
    paint_plaster(f, rng, rows=(5.6, 9.6, 13.6), density=0.55)
    cv = f.cv
    # «4 поверх — дитячий розважальний центр»: большой щит, рядом пустые каркасы
    s0, s1, z0, z1 = f.L - 15.0, f.L - 3.0, 13.2, 19.4
    im = Image.new('RGB', cv.box(s0, z0, s1, z1)[2:4], (0, 0, 0))
    x0, y0, x1, y1 = cv.box(s0, z0, s1, z1)
    im = Image.new('RGB', (x1 - x0, y1 - y0), (128, 46, 34))
    d = ImageDraw.Draw(im)
    w, h = im.size
    d.rectangle([w * 0.55, 0, w, h], fill=(244, 232, 200))
    fit_text(d, '4 ПОВЕРХ', (w * 0.04, h * 0.08, w * 0.5, h * 0.38), FONT_B, (255, 255, 255))
    fit_text(d, 'ДИТЯЧИЙ', (w * 0.04, h * 0.45, w * 0.5, h * 0.64), FONT_B, (255, 214, 120))
    fit_text(d, 'РОЗВАЖАЛЬНИЙ ЦЕНТР', (w * 0.04, h * 0.68, w * 0.5, h * 0.84), FONT_B, (255, 214, 120))
    d.ellipse([w * 0.6, h * 0.12, w * 0.8, h * 0.62], fill=(240, 150, 110))
    d.ellipse([w * 0.66, h * 0.24, w * 0.74, h * 0.4], fill=(255, 220, 190))
    d.rectangle([w * 0.6, h * 0.62, w * 0.8, h * 0.92], fill=(220, 70, 60))
    for k in range(4):
        d.line([(w * 0.83, h * (0.2 + k * 0.17)), (w * 0.97, h * (0.2 + k * 0.17))], fill=(120, 60, 40), width=2)
    cv.img.paste(im, (x0, y0))
    empty_frame(cv, s0 - 9.0, 19.6, s0 - 1.0, 24.4)
    empty_frame(cv, s1 + 0.4, 12.4, f.L - 0.2, 20.0)


def paint_south_east(f, rng):
    cv, L = f.cv, f.L
    cv.region(lambda s0, s1, z0, z1, R: panel_array(s0, s1, z0, z1, R), 0, ZLO, L, ZHI)
    strip_window(cv, 1.5, 22.3, L - 7.5, 23.4, mull=1.6)
    for zr in (7.6, 11.6):
        strip_window(cv, 1.5, zr, L - 2.0, zr + 0.85, mull=1.6)
    g0 = f.g(L - 6)
    cv.rect(L - 10.5, ZLO, L - 5.2, g0 + 3.4, fill=(36, 38, 42))                  # въезд в паркинг
    cv.text(L - 17.5, g0 + 3.8, L - 11.0, g0 + 5.0, 'PARKING', path=FONT_B, fill=(30, 70, 170))
    banner(cv, 4.0, 12.6, 12.6, 19.6, rng, word=('БОУЛІНГ', 'КАРАОКЕ · 24 години'), pal=(
        (236, 150, 20), (20, 20, 24), (214, 32, 39)), style='circle')
    banner(cv, 13.2, 13.0, 18.8, 20.2, rng, word=('КАФЕ', 'швидко, смачно, недорого'), pal=PALETTES[3],
           style='circle')
    # «БАСЕЙН 25 м» — жёлтое на чёрном (выделяется на фото с юга и юго-востока)
    x0, y0, x1, y1 = cv.box(19.4, 13.6, 25.6, 21.2)
    im = Image.new('RGB', (x1 - x0, y1 - y0), (18, 18, 20))
    d = ImageDraw.Draw(im)
    w, h = im.size
    d.rectangle([w * 0.05, h * 0.03, w * 0.95, h * 0.16], fill=(255, 255, 255))
    fit_text(d, 'ФІТНЕС-КЛУБ', (w * 0.1, h * 0.04, w * 0.9, h * 0.15), FONT_B, (200, 30, 40))
    d.rectangle([w * 0.05, h * 0.2, w * 0.95, h * 0.8], fill=(255, 230, 0))
    fit_text(d, 'БАСЕЙН', (w * 0.08, h * 0.22, w * 0.92, h * 0.42), FONT_B, (18, 18, 20))
    fit_text(d, '25 м', (w * 0.08, h * 0.44, w * 0.92, h * 0.66), FONT_B, (18, 18, 20))
    fit_text(d, 'ВІДКРИТО!!!', (w * 0.08, h * 0.66, w * 0.92, h * 0.79), FONT_B, (18, 18, 20))
    fit_text(d, '24 години', (w * 0.2, h * 0.84, w * 0.8, h * 0.95), FONT_R, (255, 255, 255))
    cv.img.paste(im, (x0, y0))
    cv.region(lambda s0, s1, z0, z1, R: glass_array(s0, s1, z0, z1, R, seed=4), L - 3.0, 19.0, L, H_ROOF)
    ground_profile(cv, f.g, (170, 170, 166), 0.3)
    cv.rect(0, H_ROOF, L, ZHI, fill=(222, 224, 224))


# ============================================================================ надписи
def letter_sign(text, vertical, h_px=220):
    """«ПРИОЗЕРНИЙ»: буквы, «О» — синий круг. Горизонтальная — RGBA (буквы на прозрачном), вертикальная —
    светлая панель с тёмными буквами."""
    f = font(FONT_B, h_px)
    tmp = ImageDraw.Draw(Image.new('L', (8, 8)))
    sizes = []
    for ch in text:
        bb = tmp.textbbox((0, 0), ch, font=f)
        sizes.append((bb, bb[2] - bb[0], bb[3] - bb[1]))
    cap = max(s[2] for s in sizes)
    if vertical:
        cell = int(cap * 1.32)
        W, Hh = int(max(s[1] for s in sizes) * 1.7), cell * len(text) + int(cap * 0.4)
        im = Image.new('RGBA', (W, Hh), (226, 229, 232, 255))
        d = ImageDraw.Draw(im)
        for i, (ch, (bb, w, h)) in enumerate(zip(text, sizes)):
            cy = int(cap * 0.2) + i * cell + cell // 2
            if ch == 'О':
                r = cap * 0.52
                d.ellipse([W / 2 - r, cy - r, W / 2 + r, cy + r], fill=(0, 112, 200))
                d.ellipse([W / 2 - r * 0.62, cy - r * 0.62, W / 2 + r * 0.62, cy + r * 0.62], fill=(240, 246, 250))
                d.ellipse([W / 2 - r * 0.42, cy - r * 0.42, W / 2 + r * 0.42, cy + r * 0.42], fill=(0, 112, 200))
            else:
                d.text((W / 2 - w / 2 - bb[0], cy - h / 2 - bb[1]), ch, font=f, fill=(58, 62, 72))
        d.rectangle([0, 0, W - 1, Hh - 1], outline=(170, 174, 178), width=6)
        return im.convert('RGB')
    gap = int(cap * 0.12)
    W = sum(s[1] for s in sizes) + gap * (len(text) + 1)
    Hh = int(cap * 1.4)
    im = Image.new('RGBA', (W, Hh), (0, 0, 0, 0))
    d = ImageDraw.Draw(im)
    x = gap
    for ch, (bb, w, h) in zip(text, sizes):
        cy = Hh / 2
        if ch == 'О':
            r = cap * 0.52
            d.ellipse([x + w / 2 - r, cy - r, x + w / 2 + r, cy + r], fill=(0, 112, 200, 255),
                      outline=(235, 240, 245, 255), width=8)
        else:
            d.text((x - bb[0], cy - h / 2 - bb[1]), ch, font=f, fill=(250, 250, 250, 255), stroke_width=7,
                   stroke_fill=(70, 76, 86, 255))
        x += w + gap
    return im


# ============================================================================ материалы
def solid(rgb, n=64):
    return Image.new('RGB', (n, n), rgb)


def red_cladding(n=512):
    """Красные кассеты бассейна с рассыпанными квадратиками светлее (на фото — «точки» по красному)."""
    S, Z = np.meshgrid((np.arange(n) + 0.5) / n * 12.0, (np.arange(n) + 0.5) / n * 12.0)
    img = np.ones((n, n, 3), np.float32) * np.array([200, 24, 30], np.float32)
    img *= (1 + 0.04 * value_noise(n, n, 40, 9))[..., None]
    pi, pj = np.floor(S / 1.5).astype(np.int64), np.floor(Z / 1.0).astype(np.int64)
    img *= (0.95 + 0.08 * pane_hash(pi, pj, 5))[..., None]
    js = np.abs(((S + 0.75) % 1.5) - 0.75) < 0.025
    jz = np.abs(((Z + 0.5) % 1.0) - 0.5) < 0.025
    img = np.where((js | jz)[..., None], img * 0.78, img)
    dots = (pane_hash(np.floor(S / 3.0).astype(np.int64), np.floor(Z / 3.0).astype(np.int64), 11) > 0.55)
    dots &= (np.abs((S % 3.0) - 1.5) < 0.18) & (np.abs((Z % 3.0) - 1.5) < 0.18)
    img = np.where(dots[..., None], np.array([250, 60, 60], np.float32), img)
    return Image.fromarray(np.clip(img, 0, 255).astype(np.uint8))


def roof_membrane(n=512):
    img = np.ones((n, n, 3), np.float32) * np.array([128, 128, 124], np.float32)
    img *= (1 + 0.08 * value_noise(n, n, 60, 21) + 0.04 * value_noise(n, n, 8, 22))[..., None]
    rows = (np.arange(n) % (n // 8)) < 2
    img[rows] *= 0.85
    return Image.fromarray(np.clip(img, 0, 255).astype(np.uint8))


def roof_tiles(n=512):
    """Металлочерепица «Теремка»: коричневые ряды."""
    yy, xx = np.mgrid[0:n, 0:n].astype(np.float32)
    img = np.ones((n, n, 3), np.float32) * np.array([92, 58, 44], np.float32)
    wave = 0.88 + 0.12 * np.sin(xx / n * 2 * np.pi * 12)
    step = (yy % (n / 10)) / (n / 10)
    img *= (wave * (0.8 + 0.3 * step))[..., None]
    return Image.fromarray(np.clip(img, 0, 255).astype(np.uint8))


def glass_tile():
    return glass_array(0, 6.0, 0.0, 8.0, 64, seed=7, floors=[0.0, 4.0, 8.0])


MATERIALS = {}


def mat(name, img=None, color=None, tile=(1.0, 1.0), rough=0.8, metal=0.0, alpha=None, double=False):
    MATERIALS[name] = dict(img=img, color=color, tile=tile, rough=rough, metal=metal, alpha=alpha, double=double)


# ============================================================================ построение ТРЦ
def build_trc(g, g_glass, g_det, g_pool, g_signs):
    # --- объёмы: стены по контуру с текстурами фасадов, внутренние уступы — штукатурка
    for poly, top in PIECES:
        ring = list(orient(poly, 1.0).exterior.coords)
        for p, q in zip(ring[:-1], ring[1:]):
            p, q = np.array(p), np.array(q)
            if np.linalg.norm(q - p) < 0.05:
                continue
            m = (p + q) / 2
            d = unit(q - p)
            probe = Point(m + np.array([d[1], -d[0]]) * 0.08)
            if not FP.buffer(-0.01).contains(probe):
                fac = next((f for f in FAC.values() if f.on(p, q)), None)
                if fac is None:
                    tquad(g, 'plaster', [(*p, WALL_BOTTOM), (*q, WALL_BOTTOM), (*q, top + PARAPET), (*p, top + PARAPET)])
                else:
                    fac.wall(g, p, q, WALL_BOTTOM, top + PARAPET)
                # парапет: внутренняя грань и верх
                n_in = np.array([-d[1], d[0]])
                pi_, qi_ = p + n_in * 0.3, q + n_in * 0.3
                tquad(g, 'plaster', [(*qi_, top), (*pi_, top), (*pi_, top + PARAPET), (*qi_, top + PARAPET)])
                tquad(g, 'coping', [(*p, top + PARAPET), (*q, top + PARAPET), (*qi_, top + PARAPET), (*pi_, top + PARAPET)])
            else:
                other = max((t for pp, t in PIECES if pp.buffer(0.01).contains(probe)), default=None)
                if other is not None and other < top:
                    tquad(g, 'plaster', [(*p, other), (*q, other), (*q, top + PARAPET), (*p, top + PARAPET)])
        flat(g, 'roof', poly, top)

    # --- крышное оборудование
    for s, d_, w, dd, h in ((54, 10, 3.0, 2.2, 1.8), (58, 22, 4.0, 2.5, 2.2), (62, 34, 2.2, 2.2, 1.4),
                            (20, 36, 3.0, 2.0, 1.6), (40, 38, 2.0, 2.0, 2.6)):
        c0 = nq(s, d_)
        if not PIECES[0][0].buffer(-1.5).contains(Point(c0)):
            continue
        q = [nq(s, d_), nq(s + w, d_), nq(s + w, d_ + dd), nq(s, d_ + dd)]
        hexa(g_det, 'hvac', [(*p, H_ROOF) for p in q] + [(*p, H_ROOF + h) for p in q])

    # --- бассейн: красный объём с наклонным восточным торцом
    P_ = POOL
    for (sa, sb, sta, ztop) in ((P_['s0'], P_['s_mid'], P_['s_top'], P_['z_hi']),
                                (P_['s_mid'], P_['s1'], P_['s_mid'], P_['z_lo'])):
        bot = [nq(sa, P_['d0']), nq(sb, P_['d0']), nq(sb, P_['d1']), nq(sa, P_['d1'])]
        top = [nq(sta, P_['d0']), nq(sb, P_['d0']), nq(sb, P_['d1']), nq(sta, P_['d1'])]
        for p in bot:
            assert FP.buffer(-2).contains(Point(p)), 'бассейн выходит за контур'
        hexa(g_pool, 'red', [(*p, H_ROOF) for p in bot] + [(*p, ztop) for p in top], skip=(0, 1))
        flat(g_pool, 'red_roof', Polygon(top), ztop)
    # окна-полоса под карнизом бассейна (северная сторона, высокая часть)
    for s in np.arange(P_['s_top'] + 1.0, P_['s_mid'] - 1.0, 3.0):
        q = [nq(s, P_['d0'] - 0.05), nq(s + 2.2, P_['d0'] - 0.05)]
        tquad(g_pool, 'dark_glass', [(*q[1], P_['z_hi'] - 2.4), (*q[0], P_['z_hi'] - 2.4), (*q[0], P_['z_hi'] - 1.4),
                                     (*q[1], P_['z_hi'] - 1.4)])

    # --- стеклянный цилиндр на СВ углу
    seg = 40
    angs = np.linspace(0, 2 * np.pi, seg + 1)
    ring = [CYL_C + CYL_R * np.array([math.cos(a), math.sin(a)]) for a in angs]
    for k in range(seg):
        p, q = ring[k], ring[k + 1]
        u0, u1 = angs[k] * CYL_R, angs[k + 1] * CYL_R
        n0, n1 = unit(p - CYL_C), unit(q - CYL_C)
        P = [(*p, WALL_BOTTOM), (*q, WALL_BOTTOM), (*q, CYL_TOP), (*p, CYL_TOP)]
        UV = [(u0, -WALL_BOTTOM), (u1, -WALL_BOTTOM), (u1, -CYL_TOP), (u0, -CYL_TOP)]
        nn = unit((n0 + n1) / 2)
        g_glass._add('glass', [P[0], P[1], P[2]], [(*nn, 0)] * 3, [UV[0], UV[1], UV[2]])
        g_glass._add('glass', [P[0], P[2], P[3]], [(*nn, 0)] * 3, [UV[0], UV[2], UV[3]])
    flat(g_glass, 'roof', Polygon(ring[:-1]), CYL_TOP)
    # стальное кольцо-корона наверху цилиндра
    ring_out = Polygon([CYL_C + (CYL_R + 1.2) * np.array([math.cos(a), math.sin(a)]) for a in angs[:-1]])
    ring_in = Polygon([CYL_C + (CYL_R - 0.3) * np.array([math.cos(a), math.sin(a)]) for a in angs[:-1]])
    annulus = ring_out.difference(ring_in)
    flat(g_det, 'steel', annulus, CYL_TOP + 0.35)
    flat(g_det, 'steel', annulus, CYL_TOP + 0.05, up=False)
    for k in range(seg):
        a0, a1 = angs[k], angs[k + 1]
        p = CYL_C + (CYL_R + 1.2) * np.array([math.cos(a0), math.sin(a0)])
        q = CYL_C + (CYL_R + 1.2) * np.array([math.cos(a1), math.sin(a1)])
        tquad(g_det, 'steel', [(*p, CYL_TOP + 0.05), (*q, CYL_TOP + 0.05), (*q, CYL_TOP + 0.35), (*p, CYL_TOP + 0.35)])
    # белый рекламный баннер на цилиндре (с северо-востока)
    mid = math.atan2(*(unit(FAC['north'].n + FAC['east'].n)[::-1]))
    a0, a1 = mid - 0.55, mid + 0.25
    nb = 10
    for k in range(nb):
        aa, ab = a0 + (a1 - a0) * k / nb, a0 + (a1 - a0) * (k + 1) / nb
        p = CYL_C + (CYL_R + 0.1) * np.array([math.cos(aa), math.sin(aa)])
        q = CYL_C + (CYL_R + 0.1) * np.array([math.cos(ab), math.sin(ab)])
        u0, u1 = k / nb, (k + 1) / nb
        nn = unit((p + q) / 2 - CYL_C)
        P = [(*p, 9.0), (*q, 9.0), (*q, 17.5), (*p, 17.5)]
        UV = [(u0, 1), (u1, 1), (u1, 0), (u0, 0)]
        g_signs._add('cyl_banner', [P[0], P[1], P[2]], [(*nn, 0)] * 3, [UV[0], UV[1], UV[2]])
        g_signs._add('cyl_banner', [P[0], P[2], P[3]], [(*nn, 0)] * 3, [UV[0], UV[2], UV[3]])

    # --- белая «лестница» восточного фасада: выступающая полоса по ступенчатой линии
    fe = FAC['east']
    for (sa, za), (sb, zb) in zip(ZIGZAG[:-2], ZIGZAG[1:-1]):
        q = [fe.P(sa, za - 0.9, 0.0), fe.P(sb, zb - 0.9, 0.0), fe.P(sb, zb, 0.0), fe.P(sa, za, 0.0)]
        r = [fe.P(sa, za - 0.9, 1.0), fe.P(sb, zb - 0.9, 1.0), fe.P(sb, zb, 1.0), fe.P(sa, za, 1.0)]
        hexa(g_det, 'white', q + r)
    sa, za = ZIGZAG[-2]
    sb = ZIGZAG[-1][0]
    zb = fe.g(sb) - 0.2
    hexa(g_det, 'white', [fe.P(sa, za - 0.9, 0), fe.P(sb, zb - 0.9, 0), fe.P(sb, zb, 0), fe.P(sa, za, 0),
                          fe.P(sa, za - 0.9, 1), fe.P(sb, zb - 0.9, 1), fe.P(sb, zb, 1), fe.P(sa, za, 1)])

    # --- стальная пергола над восточным фасадом
    zp = H_ROOF + PARAPET
    for s in np.arange(0.4, fe.L - 0.2, 1.25):
        hexa(g_det, 'steel', [fe.P(s, zp - 0.3, -0.3), fe.P(s + 0.1, zp - 0.3, -0.3), fe.P(s + 0.1, zp - 0.3, 2.2),
                              fe.P(s, zp - 0.3, 2.2), fe.P(s, zp + 0.05, -0.3), fe.P(s + 0.1, zp + 0.05, -0.3),
                              fe.P(s + 0.1, zp + 0.05, 2.2), fe.P(s, zp + 0.05, 2.2)])
    for off in (1.0, 2.1):
        hexa(g_det, 'steel', [fe.P(0, zp - 0.3, off), fe.P(fe.L, zp - 0.3, off), fe.P(fe.L, zp - 0.3, off + 0.12),
                              fe.P(0, zp - 0.3, off + 0.12), fe.P(0, zp - 0.12, off), fe.P(fe.L, zp - 0.12, off),
                              fe.P(fe.L, zp - 0.12, off + 0.12), fe.P(0, zp - 0.12, off + 0.12)])

    # --- угловой стеклянный фонарь над ЮВ углом
    z0, z1 = CB_Z
    cb = [np.array(p) for p in CORNER_BOX]
    hexa(g_glass, 'glass', [(*p, z0) for p in cb] + [(*p, z1) for p in cb], skip=(0, 1))
    flat(g_glass, 'white', Polygon(cb), z0, up=False)
    flat(g_glass, 'roof', Polygon(cb), z1)
    # белый подкос под фонарём на южной стороне (начало «лестницы»)
    fs = FAC['south_east']
    s_c = fs.L
    hexa(g_det, 'white', [fs.P(s_c - 6.0, z0, 0), fs.P(s_c, z0, 0), fs.P(s_c, z0, 1.4), fs.P(s_c - 6.0, z0, 1.4),
                          fs.P(s_c - 6.0, z0 + 0.05, 0), fs.P(s_c, z0 - 3.5, 0), fs.P(s_c, z0 - 3.5, 1.4),
                          fs.P(s_c - 6.0, z0 + 0.05, 1.4)])

    # --- красный портал над главным (северным) входом
    fn = FAC['north']
    gz = fn.g(sum(CANOPY_S) / 2)
    s0, s1 = CANOPY_S
    dep = 4.2
    hexa(g_det, 'red_paint', [fn.P(s0, gz + 4.6, 0), fn.P(s1, gz + 4.6, 0), fn.P(s1, gz + 4.6, dep),
                              fn.P(s0, gz + 4.6, dep), fn.P(s0, gz + 5.9, 0), fn.P(s1, gz + 5.9, 0),
                              fn.P(s1, gz + 5.9, dep), fn.P(s0, gz + 5.9, dep)])
    for s in (s0 + 0.2, s1 - 0.75):
        hexa(g_det, 'red_paint', [fn.P(s, gz - 1.0, dep - 0.75), fn.P(s + 0.55, gz - 1.0, dep - 0.75),
                                  fn.P(s + 0.55, gz - 1.0, dep - 0.2), fn.P(s, gz - 1.0, dep - 0.2),
                                  fn.P(s, gz + 4.6, dep - 0.75), fn.P(s + 0.55, gz + 4.6, dep - 0.75),
                                  fn.P(s + 0.55, gz + 4.6, dep - 0.2), fn.P(s, gz + 4.6, dep - 0.2)])

    # --- вертикальная надпись над входом
    a_, b_ = VSIGN_S
    z0, z1 = 6.8, 22.6
    q = [fn.P(a_, z0, 0.05), fn.P(b_, z0, 0.05), fn.P(b_, z0, 0.55), fn.P(a_, z0, 0.55),
         fn.P(a_, z1, 0.05), fn.P(b_, z1, 0.05), fn.P(b_, z1, 0.55), fn.P(a_, z1, 0.55)]
    hexa(g_det, 'steel', q, skip=(3,))
    pf = [fn.P(a_, z0, 0.56), fn.P(b_, z0, 0.56), fn.P(b_, z1, 0.56), fn.P(a_, z1, 0.56)]
    g_signs.poly('vsign', pf, [(0, 1), (1, 1), (1, 0), (0, 0)], (*fn.n, 0))

    # --- горизонтальная надпись на восточном фасаде
    hs = HSIGN
    pf = [fe.P(hs['s0'], hs['z0'], hs['off']), fe.P(hs['s1'], hs['z0'], hs['off']),
          fe.P(hs['s1'], hs['z1'], hs['off']), fe.P(hs['s0'], hs['z1'], hs['off'])]
    g_signs.poly('hsign', pf, [(0, 1), (1, 1), (1, 0), (0, 0)], (*fe.n, 0))
    for s in np.linspace(hs['s0'] + 1, hs['s1'] - 1, 5):          # кронштейны
        hexa(g_det, 'steel', [fe.P(s, hs['z0'] + 0.9, 0), fe.P(s + 0.08, hs['z0'] + 0.9, 0),
                              fe.P(s + 0.08, hs['z0'] + 0.9, hs['off']), fe.P(s, hs['z0'] + 0.9, hs['off']),
                              fe.P(s, hs['z0'] + 1.0, 0), fe.P(s + 0.08, hs['z0'] + 1.0, 0),
                              fe.P(s + 0.08, hs['z0'] + 1.0, hs['off']), fe.P(s, hs['z0'] + 1.0, hs['off'])])


# ============================================================================ «Теремок», павильон, пристройка
def base_of(poly):
    cs = np.array(poly.exterior.coords)
    h = ground(cs[:, 0], cs[:, 1])
    return float(h.min()), float(h.mean())


def build_teremok(g, rng):
    poly = local_poly('teremok').simplify(0.1)
    pts = [np.array(p) for p in list(poly.exterior.coords)[:-1]]
    # фасад с входом — длинная сторона, обращённая на восток (к ул. Бандери)
    L_ = [np.linalg.norm(pts[(i + 1) % 4] - pts[i]) for i in range(4)]
    cand = [i for i in range(4) if L_[i] > min(L_) + 1]
    fi = max(cand, key=lambda i: np.array([pts[(i + 1) % 4][1] - pts[i][1], -(pts[(i + 1) % 4][0] - pts[i][0])])[0])
    pts = pts[fi:] + pts[:fi]
    zmin, zmean = base_of(poly)
    zb = zmean
    EAVE, PITCH = 6.4, math.radians(40)
    facs = []
    for i in range(4):
        f = Facade('ter%d' % i, pts[i], pts[(i + 1) % 4], 40, 'ter_f%d' % i, zlo=-2.5, zhi=9.2, zref=zb)
        cv = f.cv
        cv.img.paste(brick_array(cv.W, cv.H, cv.R, seed=i), (0, 0))
        upper = brick_array(cv.W, cv.H, cv.R, base=(104, 66, 52), seed=i + 10)
        cv.img.paste(upper.crop((0, 0, cv.W, int(cv.Y(3.3)))), (0, 0))
        cv.rect(0, 3.15, f.L, 3.35, fill=(150, 100, 80))
        ground_profile(cv, f.g, (120, 116, 112), 0.55)
        facs.append(f)
    W2 = L_[(fi + 1) % 4] / 2
    rise = W2 * math.tan(PITCH)
    # --- рисунок фасадов
    f0 = facs[0]
    cv, Lf = f0.cv, f0.L
    sc = Lf / 2
    cv.rect(0.8, 0.6, 4.8, 2.9, fill=(205, 205, 200))
    strip_window(cv, 0.9, 0.7, 4.7, 2.5, mull=1.3, frame=(240, 240, 240), glass=(70, 84, 96))
    logo_sign(cv, 0.6, 2.55, 5.0, 3.15, 'ЄВРОСТОК', (240, 240, 240), (200, 30, 40))
    cv.rect(sc - 0.9, 0.0, sc + 0.9, 2.6, fill=(240, 240, 240))
    cv.rect(sc - 0.75, 0.0, sc + 0.75, 2.45, fill=(80, 90, 100))
    logo_sign(cv, sc - 1.7, 2.7, sc + 1.7, 3.3, 'Теремок', (250, 245, 240), (190, 30, 40), font_path=FONT_C)
    strip_window(cv, Lf - 4.6, 0.9, Lf - 0.9, 2.6, mull=1.2, frame=(240, 240, 240), glass=(70, 84, 96))
    logo_sign(cv, 0.6, 3.7, 4.6, 4.7, 'CASA', (250, 250, 250), (30, 90, 180))
    logo_sign(cv, Lf - 4.6, 3.7, Lf - 0.6, 4.7, 'NOVA', (250, 250, 250), (30, 90, 180))
    strip_window(cv, sc - 1.6, 3.9, sc - 0.3, 5.4, mull=1.3, frame=(245, 245, 245))
    strip_window(cv, sc + 0.3, 3.9, sc + 1.6, 5.4, mull=1.3, frame=(245, 245, 245))
    cv.poly([(sc - 1.5, 6.6), (sc + 1.5, 6.6), (sc, 8.3)], fill=(245, 245, 245))     # окно во фронтоне
    cv.poly([(sc - 1.25, 6.72), (sc + 1.25, 6.72), (sc, 8.1)], fill=(70, 84, 96))
    cv.rect(sc - 0.04, 6.7, sc + 0.04, 8.1, fill=(245, 245, 245))
    for f in facs[1:]:
        c2 = f.cv
        for s in np.arange(1.5, f.L - 1.5, 3.2):
            strip_window(c2, s, 1.0, s + 1.3, 2.4, mull=1.3, frame=(240, 240, 240))
            strip_window(c2, s, 4.0, s + 1.3, 5.4, mull=1.3, frame=(240, 240, 240))
    for f in facs:
        mat(f.mat, f.cv.img, rough=0.85)
    # --- стены (короткие торцы с фронтонами)
    for i, f in enumerate(facs):
        p, q = f.a, f.b
        f.wall(g, p, q, zb - 2.5, zb + EAVE)
        if i % 2 == 1:
            f.tri(g, [(0, EAVE), (f.L, EAVE), (f.L / 2, EAVE + rise)])
    # --- двускатная крыша вдоль фасада, свес 0.4 м
    u = f0.u
    n_out = f0.n
    ov = 0.4
    c_front = [f0.P(-ov, 0, 0), f0.P(Lf + ov, 0, 0)]
    for side in (0, 1):
        sgn = 1 if side == 0 else -1
        # ось ската: от карниза (снаружи стены) к коньку
        base_off = ov if side == 0 else -(2 * W2 + ov)
        e0 = f0.a + n_out * base_off - u * ov
        e1 = f0.a + n_out * base_off + u * (Lf + ov)
        r0 = f0.a - n_out * W2 - u * ov
        r1 = f0.a - n_out * W2 + u * (Lf + ov)
        ze, zr = zb + EAVE - ov * math.tan(PITCH), zb + EAVE + rise
        P = [(*e0, ze), (*e1, ze), (*r1, zr), (*r0, zr)]
        if side == 1:
            P = [P[1], P[0], P[3], P[2]]
        tquad(g, 'roof_tiles', P)
    # --- поперечный фронтон над входом
    hw, zt = 2.5, zb + EAVE + 2.5
    f0.tri(g, [(sc - hw, EAVE), (sc + hw, EAVE), (sc, EAVE + 2.5)])
    t_v = 2.5 / math.tan(PITCH)
    fwd = 0.35
    A1 = f0.P(sc - hw - fwd, zb + EAVE - fwd, fwd)
    B1 = f0.P(sc, zt, fwd)
    C1 = f0.P(sc, zt, -t_v)
    A2 = f0.P(sc + hw + fwd, zb + EAVE - fwd, fwd)
    tquad(g, 'roof_tiles', [A1, B1, C1])
    tquad(g, 'roof_tiles', [B1, A2, C1])
    # --- трубы и крыльцо
    for s in (Lf * 0.2, Lf * 0.75):
        p = f0.a + u * s - n_out * (W2 + 1.0)
        q = [p, p + u * 0.6, p + u * 0.6 - n_out * 0.6, p - n_out * 0.6]
        hexa(g, 'brick_dark', [(*x, zb + EAVE + rise - 1.4) for x in q] + [(*x, zb + EAVE + rise + 1.0) for x in q])
    q = [f0.P(sc - 1.4, 0, 0)[:2], f0.P(sc + 1.4, 0, 0)[:2], f0.P(sc + 1.4, 0, 1.8)[:2], f0.P(sc - 1.4, 0, 1.8)[:2]]
    hexa(g, 'paving', [(*x, zmin - 0.5) for x in q] + [(*x, zb + 0.05) for x in q])
    return pts, f0, zb


def build_pavilion(g, ter_pts, zb_ter):
    """Павильон «одяг» между «Теремком» и ТРЦ: тёмный фасад со ступенчатым фронтоном."""
    T1, T2 = ter_pts[1], ter_pts[2]
    u = unit(T2 - T1)
    n = np.array([u[1], -u[0]])                         # наружу от «Теремка» (к ТРЦ)
    O = T1 + u * 0.3 + n * 0.15
    depth, width = 4.2, 5.0
    # не залезать на ТРЦ
    while FP.buffer(0.4).intersects(Polygon([O, O + n * depth, O + n * depth + u * width, O + u * width])):
        depth -= 0.2
    zb = zb_ter - 0.3
    q = [O, O + u * width, O + u * width + n * depth, O + n * depth]
    hexa(g, 'pav_wall', [(*p, zb - 1.0) for p in q] + [(*p, zb + 3.3) for p in q])
    flat(g, 'roof', Polygon(q), zb + 3.3)
    prof = [(0, 0), (depth, 0), (depth, 3.5), (depth / 2, 4.6), (0, 3.5)]
    prism_profile(g, 'pav_dark', prof, np.array([*(O - u * 0.25), zb]), np.array([*n, 0]), np.array([0, 0, 1.0]),
                  np.array([*u, 0]), 0.0, 0.25, cap_m='pav_front',
                  cap_uv=lambda p: (p[0] / depth, (4.6 - p[1]) / 4.6))


def build_annex(g):
    poly = local_poly('annex').simplify(0.1)
    zmin, zmean = base_of(poly)
    zb = zmean
    ring = list(orient(poly, 1.0).exterior.coords)
    for p, q in zip(ring[:-1], ring[1:]):
        p, q = np.array(p), np.array(q)
        tquad(g, 'annex_wall', [(*p, zmin - 1.0), (*q, zmin - 1.0), (*q, zb + 4.2), (*p, zb + 4.2)])
        d = unit(q - p)
        nrm = np.array([d[1], -d[0]])
        if nrm[1] < -0.5:                               # южная сторона: ворота, двери, навес
            Lq = np.linalg.norm(q - p)
            for s, w in ((2.0, 3.6), (7.5, 1.2), (11.0, 3.6), (17.0, 1.2)):
                if s + w < Lq - 0.5:
                    a_, b_ = p + d * s + nrm * 0.03, p + d * (s + w) + nrm * 0.03
                    tquad(g, 'gate', [(*a_, zmin - 0.2), (*b_, zmin - 0.2), (*b_, zb + 2.8), (*a_, zb + 2.8)])
            a_, b_ = p + d * 0.5, p + d * (Lq - 0.5)
            hexa(g, 'awning', [(*a_, zb + 3.3), (*b_, zb + 3.3), (*(b_ + nrm * 2.4), zb + 2.9), (*(a_ + nrm * 2.4), zb + 2.9),
                               (*a_, zb + 3.42), (*b_, zb + 3.42), (*(b_ + nrm * 2.4), zb + 3.02), (*(a_ + nrm * 2.4), zb + 3.02)])
    flat(g, 'roof', poly, zb + 4.2)


def build_ground(g):
    """Рельеф вокруг (только для просмотра модели отдельно; на карте узел Ground скрывается)."""
    xs = _T['x0'] + np.arange(_TH.shape[1]) * _T['step'] - OX
    ys = _T['y0'] + np.arange(_TH.shape[0]) * _T['step'] - OY
    Z = _TH - OZ - 0.03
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
        im.convert('RGB').save(buf, 'JPEG', quality=88, optimize=True)
    return buf.getvalue()


def write_glb(groups, path, root_name, extras):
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
    missing = {m for g in groups for m in g.prims} - set(MATERIALS)
    assert not missing, 'нет материалов: %s' % missing
    for m in used:
        d = MATERIALS[m]
        pbr = {"metallicFactor": d['metal'], "roughnessFactor": d['rough']}
        gm = {"name": m, "pbrMetallicRoughness": pbr}
        if d['img'] is not None:
            alpha = d['alpha'] == 'MASK'
            images.append({"bufferView": push(img_bytes(d['img'], alpha)), "mimeType": "image/png" if alpha else
                           "image/jpeg", "name": m})
            textures_.append({"sampler": 0, "source": len(images) - 1})
            pbr["baseColorTexture"] = {"index": len(textures_) - 1}
        else:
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
    gltf = {"asset": {"version": "2.0", "generator": "build_trc.py"},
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
    rng = np.random.default_rng(1978)
    groups = {k: Group(k) for k in ('TRC_Building', 'TRC_Glass', 'TRC_Details', 'TRC_Pool', 'TRC_Signs',
                                    'Teremok', 'Annex', 'Ground')}
    build_trc(groups['TRC_Building'], groups['TRC_Glass'], groups['TRC_Details'], groups['TRC_Pool'],
              groups['TRC_Signs'])
    ter_pts, _, zb_ter = build_teremok(groups['Teremok'], rng)
    build_pavilion(groups['Teremok'], ter_pts, zb_ter)
    build_annex(groups['Annex'])
    build_ground(groups['Ground'])

    # фасады ТРЦ
    painters = {'east': paint_east, 'north': paint_north, 'west': paint_west, 'south_mid': paint_south_mid,
                'south_east': paint_south_east}
    for k, f in FAC.items():
        painters.get(k, lambda f_, r_: paint_plaster(f_, r_, density=0.55))(f, rng)
        mat(f.mat, f.cv.img, rough=0.62)

    mat('glass', glass_tile(), tile=(6.0, 8.0), rough=0.18, metal=0.35)
    mat('plaster', plaster_array(512, 512, R=40), tile=(10.0, 10.0), rough=0.9)
    mat('annex_wall', plaster_array(512, 512, base=(226, 224, 218), seed=31, R=40), tile=(8.0, 8.0), rough=0.9)
    mat('coping', color=(196, 198, 198), rough=0.6, metal=0.2)
    mat('roof', roof_membrane(), tile=(10.0, 10.0), rough=0.95)
    mat('red', red_cladding(), tile=(12.0, 12.0), rough=0.55)
    mat('red_roof', color=(150, 30, 32), rough=0.8)
    mat('red_paint', color=(212, 26, 32), rough=0.45)
    mat('white', color=(244, 244, 241), rough=0.6)
    mat('steel', color=(196, 200, 204), rough=0.35, metal=0.6)
    mat('hvac', color=(170, 172, 170), rough=0.6, metal=0.3)
    mat('dark_glass', color=(50, 60, 70), rough=0.2, metal=0.3)
    mat('roof_tiles', roof_tiles(), tile=(4.0, 4.0), rough=0.6, metal=0.2, double=True)
    mat('brick_dark', brick_array(256, 256, 64, base=(110, 66, 50)), tile=(4.0, 4.0), rough=0.9)
    mat('paving', color=(150, 146, 140), rough=0.95)
    mat('pav_wall', color=(170, 168, 164), rough=0.8)
    mat('pav_dark', color=(36, 36, 40), rough=0.7)
    mat('gate', color=(156, 160, 164), rough=0.5, metal=0.4)
    mat('awning', color=(120, 124, 130), rough=0.5, metal=0.4, double=True)
    pav = Image.new('RGB', (256, 280), (28, 28, 32))
    d = ImageDraw.Draw(pav)
    d.rectangle([20, 60, 236, 130], fill=(200, 30, 40))
    fit_text(d, 'ОДЯГ', (30, 66, 226, 124), FONT_B, (255, 255, 255))
    d.rectangle([40, 150, 216, 280], fill=(70, 84, 96))
    d.rectangle([124, 150, 132, 280], fill=(200, 200, 200))
    mat('pav_front', pav, rough=0.7)
    mat('vsign', letter_sign('ПРИОЗЕРНИЙ', True), rough=0.5)
    mat('hsign', letter_sign('ПРИОЗЕРНИЙ', False), rough=0.5, alpha='MASK', double=True)
    cb = banner_image(600, 640, rng, word=('МОДА', 'так виглядає стиль'), pal=((250, 250, 250), (60, 60, 64),
                                                                                (180, 180, 184)), style='plain')
    mat('cyl_banner', cb, rough=0.6)

    mat('asphalt', color=(128, 126, 122), rough=0.95)
    order = ['TRC_Building', 'TRC_Glass', 'TRC_Details', 'TRC_Pool', 'TRC_Signs', 'Teremok', 'Annex', 'Ground']
    size = write_glb([groups[k] for k in order], OUT, 'TRC_Priozerny', {
        "units": "m", "up": "Y", "north": "-Z",
        "origin": "центр контура ТРЦ OSM way/148692040 и минимальная отметка рельефа под ним (см. site.json)",
        "site_origin_scene_m": SITE['origin'],
        "parts": {"Teremok": SITE['osm']['teremok'], "Annex": SITE['osm']['annex']},
        "optional": "Ground — рельеф участка из site.json, для отдельного просмотра; на карте скрыт",
    })
    tris = sum(sum(len(i) for i in p[3]) for gr in groups.values() for p in gr.prims.values()) // 3
    print(f"{OUT.name}: {size / 1024:.0f} KB, {tris} triangles")
    print('  цилиндр: s_north_end %.1f, s_east_start %.1f; длины фасадов: %s' % (
        CYL_N_END, CYL_E_START, ', '.join('%s %.1f' % (k, f.L) for k, f in FAC.items())))
    if '--textures' in __import__('sys').argv:
        (HERE / 'preview').mkdir(exist_ok=True)
        for k, f in FAC.items():
            f.cv.img.save(HERE / 'preview' / f'facade_{k}.jpg', quality=85)


if __name__ == '__main__':
    main()
