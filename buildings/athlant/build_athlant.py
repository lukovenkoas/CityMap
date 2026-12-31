"""
Генератор 3D-модели ЖК «Атлант» (вул. Володимира Антоновича, 36, Дніпро): пять смыкающихся корпусов
36-К, 36-Д, 36-Б, 36-А, 36-М вокруг двора, открытого на запад.

Запуск:  python build_athlant.py   ->  athlant.glb (glTF 2.0, метры, Y вверх, текстуры внутри)
         --textures  дополнительно сохраняет атласы в preview/
Нужны: numpy, pillow, shapely, mapbox_earcut. Данные карты — только site.json (см. extract_site.py).

Координаты при построении — как у карты: x восток, y север, z вверх; начало — центр контура 36-Д из OSM
(way/1479977683), z = 0 — минимальная отметка рельефа под ним. Экспорт (x, y, z) -> (x, z, -y).

Что по фото (buildings/athlant/*.png), положение деталей вдоль фасадов — оценка по фото, не по чертежам:
  * 12 этажей: высокий первый (коммерческий на улицу, гаражи/кладовые и входы во двор) и 11 жилых;
  * фасады из чередующихся вертикальных модулей: светлые кирпичные пилястры (внизу руст), эркеры с деревянными
    рамами и коваными ограждениями на каждом этаже, зеркальные витражи (сиреневое стекло, коричневые импосты),
    простенки из тёмно-коричневого кирпича с окнами;
  * пилястры поднимаются над парапетом, на углах — коричневые ступенчатые надстройки с полосами;
  * на улицу (восток, юг по ул. Антоновича) — одноэтажный стеклянный подиум магазинов с коричневым фризом
    (вывеска «Стоматологія» у юго-восточного угла; номер телефона с фото не переносится);
  * западные торцы корпусов К и М глухие.
Оценки (нет в OSM и чертежей): этажность и высоты, выступ эркеров, витражей и подиума, состав модулей
каждого фасада, северный фасад (на фото его нет) сделан как уличный, но без подиума.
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
from shapely.geometry import Point, Polygon
from shapely.geometry.polygon import orient
from shapely.ops import unary_union

HERE = Path(__file__).parent
OUT = HERE / 'athlant.glb'
SITE = json.loads((HERE / 'site.json').read_text(encoding='utf-8'))
OX, OY, OZ = SITE['origin']['x'], SITE['origin']['y'], SITE['origin']['z']
ROOT = 'ZhK_Atlant'

# ---- этажность (оценка по фото): первый этаж 4.5 м, 11 жилых по 3.1 м, парапет 1.2 м
Z_G, FH, NF = 4.5, 3.1, 11
H = Z_G + NF * FH            # 38.6 — кровля
PAR = 1.2                    # парапет (коричневый фриз с полосами)
P_TOP = H + 2.0              # верх пилястр
G_TOP = H + 1.0              # верх витражей
Z_PL = -1.5                  # цоколь уходит под рельеф
Z_POD, POD_D = 4.4, 1.6      # подиум магазинов: высота и вынос от фасада
PPM = 150                    # пикселей на метр в атласах

FONT_BI = 'C:/Windows/Fonts/arialbi.ttf'


def unit(v):
    v = np.asarray(v, float)
    return v / max(np.linalg.norm(v), 1e-12)


def lin(c):
    """sRGB 0..255 -> линейный 0..1 (цвета вершин и коэффициенты материалов в glTF линейные)."""
    c = np.asarray(c, float) / 255.0
    return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)


# ============================================================================ рельеф и контуры
_T = SITE['terrain']
_TH = np.array(_T['h'])

FP = {k: orient(Polygon(np.array(v) - [OX, OY]), 1.0) for k, v in SITE['footprints'].items()}
ORDER = ['D', 'K', 'B', 'A', 'M']
NODE = {k: 'Atlant_' + k for k in ORDER}
UNION = orient(unary_union(list(FP.values())), 1.0)
HULL = UNION.convex_hull


def _convex_vertices():
    ring = np.array(UNION.exterior.coords)[:-1]
    out = set()
    for i in range(len(ring)):
        p, c, q = ring[i - 1], ring[i], ring[(i + 1) % len(ring)]
        d1, d2 = unit(c - p), unit(q - c)
        if d1[0] * d2[1] - d1[1] * d2[0] > 0.5:          # левый поворот ~90° у контура против часовой
            out.add((round(c[0], 2), round(c[1], 2)))
    return out


CONVEX = _convex_vertices()


class Edge:
    def __init__(self, k, i, a, b):
        self.k, self.i, self.key = k, i, '%s%d' % (k, i)
        self.a, self.b = np.asarray(a, float), np.asarray(b, float)
        self.L = float(np.linalg.norm(self.b - self.a))
        self.u = (self.b - self.a) / self.L
        self.n = np.array([self.u[1], -self.u[0]])       # наружу (контур против часовой)
        self.az = math.degrees(math.atan2(self.n[0], self.n[1])) % 360
        self.a_convex = (round(a[0], 2), round(a[1], 2)) in CONVEX
        self.b_convex = (round(b[0], 2), round(b[1], 2)) in CONVEX

    def p(self, s, d=0.0):
        return self.a + self.u * s + self.n * d


def classify():
    """Рёбра корпусов: shared — граница с соседним корпусом (стен нет), court — во двор, иначе улица:
    end — короткий глухой торец, north — северный фасад на внутриквартальный проезд, shop — восток и юг
    (подиум магазинов)."""
    edges = []
    for k in ORDER:
        c = np.array(FP[k].exterior.coords)
        for i in range(len(c) - 1):
            e = Edge(k, i, c[i], c[i + 1])
            seg = np.array([e.a, e.b])
            shared = any(Polygon(np.vstack([seg + e.n * 0.3, seg[::-1] - e.n * 0.3])).intersection(
                q.exterior).length > 0.5 * e.L for kk, q in FP.items() if kk != k)
            mid = (e.a + e.b) / 2 + e.n * 6.0
            if shared:
                e.role = 'shared'
            elif HULL.contains(Point(mid)):
                e.role = 'court'
            elif e.L < 18.0:
                e.role = 'end'
            elif abs(((e.az - 20 + 180) % 360) - 180) < 45:
                e.role = 'north'
            else:
                e.role = 'shop'
            edges.append(e)
    return edges


EDGES = classify()


def ground(x, y):
    """Отметка рельефа сцены в осях модели."""
    r = np.clip((np.asarray(y) + OY - _T['y0']) / _T['step'], 0, _TH.shape[0] - 1.001)
    c = np.clip((np.asarray(x) + OX - _T['x0']) / _T['step'], 0, _TH.shape[1] - 1.001)
    r0, c0 = np.floor(r).astype(int), np.floor(c).astype(int)
    fr, fc = r - r0, c - c0
    h = (_TH[r0, c0] * (1 - fr) * (1 - fc) + _TH[r0, c0 + 1] * (1 - fr) * fc + _TH[r0 + 1, c0] * fr * (1 - fc)
         + _TH[r0 + 1, c0 + 1] * fr * fc)
    return h - OZ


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


def brick(wm, hm, base, joint, var=0.07, seed=1, course=0.0775, blen=0.25, mj=0.011):
    """Кирпичная кладка (тайлится по ширине 2 м и высоте этажа 3.1 м). Ряды отсчитываются от низа клетки."""
    W, Hh = px(wm), px(hm)
    y = (np.arange(Hh) + 0.5) / PPM
    x = (np.arange(W) + 0.5) / PPM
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
    img *= (1 + 0.05 * value_noise(W, Hh, 18, seed))[..., None]
    img = np.where(jm[..., None], np.asarray(joint, np.float32)[None, None, :] * (1 + 0.03 * (rnd[..., None] - .5)),
                   img)
    return img


CREAM, CREAM_J = (234, 206, 178), (240, 226, 208)
BROWN, BROWN_J = (106, 70, 53), (74, 52, 43)
DARK, DARK_J = (78, 52, 43), (58, 42, 36)
WOOD = (164, 94, 44)
IRON = (26, 24, 24)
FRAME_DARK = (60, 38, 33)


def to_img(a):
    return Image.fromarray(np.clip(a, 0, 255).astype(np.uint8))


def glass_fill(a, x0, y0, x1, y1, kind, seed):
    """Заполнение стекла окна в массиве a (y вниз): отражение неба, шторы, жалюзи или тёмная комната."""
    x0, y0, x1, y1 = (int(round(v)) for v in (x0, y0, x1, y1))
    if x1 <= x0 or y1 <= y0:
        return
    h, w = y1 - y0, x1 - x0
    t = np.linspace(0, 1, h)[:, None]
    rng = np.random.default_rng(seed)
    sky = np.array([142, 152, 162]) * (1 - t[..., None]) + np.array([58, 64, 72]) * t[..., None]
    sky = np.broadcast_to(sky, (h, w, 3)).copy()
    xs = np.arange(w)[None, :]
    sky *= (1 + 0.10 * np.sin(xs / max(w, 1) * 3.1 + rng.random() * 6))[..., None]
    if kind == 'curtain':
        cov = rng.uniform(0.35, 0.8)
        cw = int(w * cov / 2)
        folds = 0.93 + 0.07 * np.sin(np.arange(w) / max(1, PPM * 0.06) * 2 * np.pi)
        cur = np.array([226, 214, 192]) * folds[None, :, None]
        m = (xs < cw) | (xs >= w - cw)
        sky = np.where(m[..., None], cur * 0.92 + sky * 0.08, sky)
    elif kind == 'blind':
        lv = rng.uniform(0.3, 0.9)
        yy = np.arange(h)[:, None]
        slat = 0.82 + 0.18 * ((yy % max(2, px(0.04))) < max(1, px(0.025)))
        bl = np.array([214, 206, 190]) * slat[..., None]
        m = np.broadcast_to(yy < h * lv, (h, w))
        sky = np.where(m[..., None], bl, sky)
    elif kind == 'dark':
        sky = sky * 0.45 + np.array([30, 28, 26]) * 0.55
    elif kind == 'warm':
        sky = sky * 0.4 + np.array([214, 186, 140]) * 0.6
    a[y0:y1, x0:x1] = sky


KINDS = ['curtain', 'sky', 'blind', 'curtain', 'dark', 'curtain']


def window_cell(base, joint, v, seed):
    """Простенок 2.4 м × этаж с окном 1.5 × 1.7 м в деревянной раме (вариант v — что за стеклом)."""
    wm, hm = 2.4, FH
    a = brick(wm, hm, base, joint, seed=seed)
    X0, X1 = px(0.45), px(1.95)
    Y0, Y1 = px(hm - 2.6), px(hm - 0.9)
    a[Y0 - px(0.05):Y1, X0 - px(0.04):X1 + px(0.04)] *= 0.55            # откос (тень)
    a[Y0:Y1, X0:X1] = WOOD
    f = px(0.06)
    glass_fill(a, X0 + f, Y0 + f, (X0 + X1) // 2 - f // 2, Y1 - f, KINDS[v], seed + 1)
    glass_fill(a, (X0 + X1) // 2 + f // 2, Y0 + f, X1 - f, Y1 - f, KINDS[(v + 2) % 6], seed + 2)
    a[Y1:Y1 + px(0.05), X0 - px(0.06):X1 + px(0.06)] = (196, 192, 186)  # отлив
    return to_img(a)


def bay_cell(v, seed):
    """Створка эркера 1.4 × 2.85 м: деревянная рама, фрамуга, кованое ограждение внизу."""
    wm, hm = 1.4, FH - 0.25
    W, Hh = px(wm), px(hm)
    a = np.ones((Hh, W, 3), np.float32) * np.array(WOOD, np.float32)
    a *= (1 + 0.06 * value_noise(W, Hh, 10, seed))[..., None]
    f = px(0.075)
    ytr = px(hm - 2.25)
    xm = W // 2
    for x0, x1, k in ((f, xm - f // 2, v), (xm + f // 2, W - f, (v + 3) % 6)):
        glass_fill(a, x0, f, x1, ytr - f // 2, 'sky' if (v + x0) % 2 else 'dark', seed + x0)
        glass_fill(a, x0, ytr + f // 2, x1, Hh - f, KINDS[k], seed + 1 + x0)
    im = to_img(a)
    d = ImageDraw.Draw(im)
    y_top, y_bot = px(hm - 1.0), px(hm - 0.1)
    d.rectangle([0, y_top, W, y_top + px(0.04)], fill=IRON)
    d.rectangle([0, y_bot, W, y_bot + px(0.03)], fill=IRON)
    d.rectangle([0, y_top + px(0.12), W, y_top + px(0.135)], fill=IRON)
    step = px(0.11)
    for x in range(step // 2, W, step):
        d.line([x, y_top, x, y_bot], fill=IRON, width=max(1, px(0.012)))
    r = px(0.09)
    yc = (y_top + y_bot) // 2 + px(0.05)
    for x in range(step, W, step * 2):
        d.ellipse([x - r, yc - r, x + r, yc + r], outline=IRON, width=max(1, px(0.012)))
        d.ellipse([x - r // 2, yc - r - px(0.2), x + r // 2, yc - r], outline=IRON, width=max(1, px(0.01)))
    return im


def mirror_cell(v, seed, hm=FH):
    """Витраж 2.4 м × этаж: зеркальное сиреневое стекло, коричневые импосты, внизу глухая полоса перекрытия;
    v = 1, 2 — открывающаяся створка (на фото видна тёмной рамкой) в левой или правой секции."""
    wm = 2.4
    W, Hh = px(wm), px(hm)
    t = np.linspace(0, 1, Hh)[:, None, None]
    base = np.array([172, 160, 170]) * (1 - t) + np.array([118, 110, 122]) * t
    a = np.broadcast_to(base, (Hh, W, 3)).astype(np.float32).copy()
    a *= (1 + 0.04 * value_noise(W, Hh, 6, seed))[..., None]
    for k, (x0, x1) in enumerate(((0, px(1.2)), (px(1.2), W))):
        a[:, x0:x1] *= 0.94 + 0.12 * hash2(seed, k, 3)
    im = to_img(a)
    d = ImageDraw.Draw(im)
    m = px(0.025)
    for x in (0, px(1.2), W):
        d.rectangle([x - m, 0, x + m, Hh], fill=FRAME_DARK)
    if hm >= 2.0:
        d.rectangle([0, Hh - px(0.14), W, Hh], fill=FRAME_DARK)             # перекрытие
        d.rectangle([0, Hh - px(1.0), W, Hh - px(1.0) + px(0.04)], fill=FRAME_DARK)
        if v in (1, 2):
            x0 = px(0.33) + (v - 1) * px(1.2)
            d.rectangle([x0, Hh - px(2.4), x0 + px(0.55), Hh - px(1.25)], outline=FRAME_DARK, width=px(0.045))
    else:
        d.rectangle([0, Hh - px(0.08), W, Hh], fill=FRAME_DARK)
    return im


def shop_cell(v, seed):
    """Витрина подиума 2.0 × 3.25 м: тёмно-коричневый профиль, тёмное стекло; v = 2 — дверь."""
    wm, hm = 2.0, Z_POD - 1.15
    W, Hh = px(wm), px(hm)
    a = np.ones((Hh, W, 3), np.float32) * np.array(FRAME_DARK, np.float32)
    f = px(0.05)
    ytr = px(hm - 2.6)
    for (y0, y1) in ((f, ytr - f // 2), (ytr + f // 2, Hh - px(0.12))):
        glass_fill(a, f, y0, W - f, y1, 'dark', seed + y0)
    if v == 2:
        a[ytr:Hh - px(0.12), W // 2 - f // 2:W // 2 + f // 2] = FRAME_DARK
        a[px(hm - 1.15):px(hm - 0.95), W // 2 - px(0.12):W // 2 - px(0.08)] = (200, 200, 196)
        a[px(hm - 1.15):px(hm - 0.95), W // 2 + px(0.08):W // 2 + px(0.12)] = (200, 200, 196)
    return to_img(a)


def fascia_cell():
    wm, hm = 2.0, 1.15
    W, Hh = px(wm), px(hm)
    a = np.ones((Hh, W, 3), np.float32) * np.array([74, 40, 34], np.float32)
    a *= (1 + 0.03 * value_noise(W, Hh, 6, 77))[..., None]
    a[:, :2] *= 0.75
    a[:px(0.04)] *= 1.15
    a[-px(0.04):] *= 0.7
    return to_img(a)


def sign_cell(text, wm=9.6):
    """Вывеска на фризе подиума: светло-голубой курсив по коричневому (как на фото у ЮВ угла)."""
    hm = 1.15
    base = np.asarray(fascia_cell(), np.float32)
    a = np.tile(base, (1, int(math.ceil(wm / 2.0)), 1))[:, :px(wm)]
    im = to_img(a)
    d = ImageDraw.Draw(im)
    size = px(0.9)
    fnt = ImageFont.truetype(FONT_BI, size)
    bb = d.textbbox((0, 0), text, font=fnt)
    tw, th = bb[2] - bb[0], bb[3] - bb[1]
    while tw > px(wm) * 0.94 or th > px(hm) * 0.72:
        size = int(size * 0.92)
        fnt = ImageFont.truetype(FONT_BI, size)
        bb = d.textbbox((0, 0), text, font=fnt)
        tw, th = bb[2] - bb[0], bb[3] - bb[1]
    x, y = (px(wm) - tw) // 2 - bb[0], (px(hm) - th) // 2 - bb[1]
    d.text((x + 3, y + 3), text, font=fnt, fill=(30, 50, 80))
    d.text((x, y), text, font=fnt, fill=(70, 172, 236))
    return im


def frieze_cell():
    """Фриз парапета 2 × 1.2 м: коричневый кирпич с двумя светлыми полосами."""
    a = brick(2.0, PAR, BROWN, BROWN_J, seed=41, course=0.075)
    for z0, z1 in ((0.30, 0.40), (0.74, 0.84)):
        a[px(PAR - z1):px(PAR - z0)] = np.array(CREAM, np.float32) * 0.95
        a[px(PAR - z0) - 2:px(PAR - z0)] *= 0.8
    return to_img(a)


def rust_cell():
    """Рустованная пилястра (нижние этажи): светлый кирпич с горизонтальными швами через 4 ряда."""
    a = brick(2.0, FH, CREAM, CREAM_J, seed=12)
    for k in range(10):
        y = px(FH - k * 0.31)
        a[max(0, y - px(0.025)):y] = np.array([148, 132, 118], np.float32)
        a[y:y + 2] *= 1.06
    return to_img(a)


def gate_cell(v):
    """Первый этаж во дворе 3.6 × 4.5 м: тёмный кирпич, рольставня гаража/кладовой (v — цвет)."""
    wm, hm = 3.6, Z_G
    a = brick(wm, hm, DARK, DARK_J, seed=60 + v)
    X0, X1, Yt = px(0.3), px(3.3), px(hm - 3.0)
    col = np.array([(104, 74, 60), (112, 100, 92)][v % 2], np.float32)
    yy = np.arange(px(hm) - Yt)[:, None]
    slat = 0.86 + 0.14 * ((yy % max(2, px(0.075))) > 1)
    a[Yt:, X0:X1] = col * slat[..., None]
    a[Yt - px(0.25):Yt, X0 - px(0.05):X1 + px(0.05)] = col * 0.8
    return to_img(a)


def lobby_cell():
    """Вход в подъезд со двора 3.6 × 4.5 м: витраж с двустворчатой дверью."""
    wm, hm = 3.6, Z_G
    a = brick(wm, hm, DARK, DARK_J, seed=70)
    X0, X1, Yt = px(0.5), px(3.1), px(hm - 3.2)
    a[Yt:, X0:X1] = FRAME_DARK
    f = px(0.06)
    ytr = px(hm - 2.4)
    glass_fill(a, X0 + f, Yt + f, X1 - f, ytr - f, 'warm', 71)
    for x0, x1 in ((X0 + f, px(1.1)), (px(1.1) + f, px(1.8) - f // 2), (px(1.8) + f // 2, px(2.5) - f),
                   (px(2.5), X1 - f)):
        glass_fill(a, x0, ytr + f, x1, px(hm) - f, 'warm', 72 + x0)
    a[px(hm - 1.2):px(hm - 0.9), px(1.72):px(1.76)] = (210, 210, 205)
    a[px(hm - 1.2):px(hm - 0.9), px(1.84):px(1.88)] = (210, 210, 205)
    return to_img(a)


# ---- атласы
class Atlas:
    def __init__(self, name, W, Hh, pad=8):
        self.name, self.W, self.H, self.pad = name, W, Hh, pad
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
        self.H = -(-self.used // 16) * 16          # обрезка по занятой высоте (WebGL2: mip-уровни и для NPOT)
        self.img = Image.fromarray(canvas[:self.H])

    def uv(self, key, fu, fv):
        x, y, w, h = self.cells[key]['rect']
        return ((x + fu * w) / self.W, (y + fv * h) / self.H)


MATTE = Atlas('matte', 2048, 4096)
GLASS = Atlas('glass', 2048, 2048)
CELLS = {}


def build_atlases():
    MATTE.add('cream', to_img(brick(2.0, FH, CREAM, CREAM_J, seed=11)), 2.0, FH)
    MATTE.add('cream_rust', rust_cell(), 2.0, FH)
    MATTE.add('brown', to_img(brick(2.0, FH, BROWN, BROWN_J, seed=21)), 2.0, FH)
    MATTE.add('dark', to_img(brick(2.0, FH, DARK, DARK_J, seed=31)), 2.0, FH)
    for v in range(4):
        MATTE.add('brown_win%d' % v, window_cell(BROWN, BROWN_J, v, 100 + v), 2.4, FH)
        MATTE.add('cream_win%d' % v, window_cell(CREAM, CREAM_J, v + 1, 200 + v), 2.4, FH)
        MATTE.add('bay%d' % v, bay_cell(v, 300 + v), 1.4, FH - 0.25)
    MATTE.add('frieze', frieze_cell(), 2.0, PAR)
    MATTE.add('gate0', gate_cell(0), 3.6, Z_G)
    MATTE.add('gate1', gate_cell(1), 3.6, Z_G)
    MATTE.add('lobby', lobby_cell(), 3.6, Z_G)
    MATTE.add('fascia', fascia_cell(), 2.0, 1.15)
    MATTE.add('sign_dent', sign_cell('Стоматологія'), 9.6, 1.15)
    for v in range(3):
        GLASS.add('mirror%d' % v, mirror_cell(v, 400 + v), 2.4, FH)
        GLASS.add('shop%d' % v, shop_cell(v, 500 + v), 2.0, Z_POD - 1.15)
    GLASS.add('mirror_top', mirror_cell(0, 410, hm=G_TOP - H), 2.4, G_TOP - H)
    for A in (MATTE, GLASS):
        A.pack()
        CELLS.update(A.cells)


# ============================================================================ геометрия
class Group:
    """Треугольники одного узла glTF по материалам (координаты Z-up)."""

    def __init__(self, name):
        self.name = name
        self.prims = {}

    def tri(self, m, P, uv, col):
        e = self.prims.setdefault(m, [[], [], [], []])
        P = np.asarray(P, float)
        n = np.cross(P[1] - P[0], P[2] - P[0])
        ln = np.linalg.norm(n)
        if ln < 1e-10:
            return
        e[0].append(P)
        e[1].append(np.repeat((n / ln)[None], 3, 0))
        e[2].append(np.asarray(uv, float))
        e[3].append(np.repeat(np.asarray(col, float)[None], 3, 0))

    def quad(self, m, P, uv, col=(1, 1, 1)):
        """Четырёхугольник, обход против часовой стрелки при взгляде с лицевой стороны."""
        self.tri(m, [P[0], P[1], P[2]], [uv[0], uv[1], uv[2]], col)
        self.tri(m, [P[0], P[2], P[3]], [uv[0], uv[2], uv[3]], col)


NOUV = [(0, 0)] * 4


def v3(p2, z):
    return np.array([p2[0], p2[1], z], float)


def face(g, cell, p0, p1, z0, z1, mode='tile', zref=Z_G, pick=None, n=None):
    """Стена-полоса от p0 (слева, если смотреть снаружи) до p1 (справа), z0..z1, с клеткой атласа.
    mode 'tile' — клетка повторяется с её реальным размером (сетка по высоте от zref, по длине от p0);
    'fit' — n повторов по длине (по умолчанию round(L / ширина клетки)), по высоте клетка растягивается на z0..z1.
    pick(i) — имя клетки для i-го повтора (варианты окон и створок)."""
    p0, p1 = np.asarray(p0, float), np.asarray(p1, float)
    L = float(np.linalg.norm(p1 - p0))
    if L < 0.02 or z1 - z0 < 0.01:
        return
    u = (p1 - p0) / L
    c0 = CELLS[cell if isinstance(cell, str) else pick(0)]
    cw, ch = c0['w'], c0['h']

    def put(name, sa, sb, za, zb, fu0, fu1, fv0, fv1):
        A = MATTE if CELLS[name]['atlas'] == 'matte' else GLASS
        P = [v3(p0 + u * sa, za), v3(p0 + u * sb, za), v3(p0 + u * sb, zb), v3(p0 + u * sa, zb)]
        uv = [A.uv(name, fu0, fv1), A.uv(name, fu1, fv1), A.uv(name, fu1, fv0), A.uv(name, fu0, fv0)]
        g.quad(A.name, P, uv)

    if mode == 'fit':
        n = n or max(1, int(round(L / cw)))
        for i in range(n):
            name = pick(i) if pick else cell
            put(name, L * i / n, L * (i + 1) / n, z0, z1, 0, 1, 0, 1)
        return
    ks = range(int(math.floor(0 / cw)), int(math.ceil(L / cw - 1e-6)))
    kz = range(int(math.floor((z0 - zref) / ch + 1e-6)), int(math.ceil((z1 - zref) / ch - 1e-6)))
    for i in ks:
        sa, sb = max(0.0, i * cw), min(L, (i + 1) * cw)
        if sb - sa < 1e-4:
            continue
        for j in kz:
            za, zb = max(z0, zref + j * ch), min(z1, zref + (j + 1) * ch)
            if zb - za < 1e-4:
                continue
            top = zref + (j + 1) * ch
            name = pick(i) if pick else cell
            put(name, sa, sb, za, zb, sa / cw - i, sb / cw - i, (top - zb) / ch, (top - za) / ch)


def tface(g, col, p0, p1, z0, z1):
    """Однотонная вертикальная полоса (материал trim, цвет в вершинах)."""
    g.quad('trim', [v3(p0, z0), v3(p1, z0), v3(p1, z1), v3(p0, z1)], NOUV, lin(col))


def flat(g, m, poly, z, up=True, col=(1, 1, 1), uvf=None):
    polys = [poly] if poly.geom_type == 'Polygon' else list(poly.geoms)
    for P in polys:
        P = orient(P, 1.0)
        rings = [np.array(P.exterior.coords)[:-1]] + [np.array(r.coords)[:-1] for r in P.interiors]
        verts = np.vstack(rings)
        ends = np.cumsum([len(r) for r in rings]).astype(np.uint32)
        idx = np.asarray(earcut.triangulate_float64(verts, ends)).reshape(-1, 3)
        for a, b, c in idx:
            pa, pb, pc = verts[a], verts[b], verts[c]
            ccw = (pb[0] - pa[0]) * (pc[1] - pa[1]) - (pb[1] - pa[1]) * (pc[0] - pa[0]) > 0
            tri = [pa, pb, pc] if ccw == up else [pa, pc, pb]
            uv = [uvf(p) for p in tri] if uvf else [(0, 0)] * 3
            g.tri(m, [v3(p, z) for p in tri], uv, lin(col) if m == 'trim' else col)


def prism(g, plan, z0, z1, col, top=True, bottom=False, sides=True):
    """Однотонная призма по плану (2D-точки в осях карты)."""
    P = orient(Polygon(plan), 1.0)
    ring = np.array(P.exterior.coords)[:-1]
    if sides:
        for i in range(len(ring)):
            tface(g, col, ring[i], ring[(i + 1) % len(ring)], z0, z1)
    if top:
        flat(g, 'trim', P, z1, True, col)
    if bottom:
        flat(g, 'trim', P, z0, False, col)


def tex_prism(g, plan, z0, z1, cell, zref, top_col):
    P = orient(Polygon(plan), 1.0)
    ring = np.array(P.exterior.coords)[:-1]
    for i in range(len(ring)):
        face(g, cell, ring[i], ring[(i + 1) % len(ring)], z0, z1, 'tile', zref=zref)
    flat(g, 'trim', P, z1, True, top_col)


# ---- цвета однотонных деталей (sRGB)
C_SLAB = (88, 58, 45)       # плиты эркеров, карнизы
C_CAP = (80, 52, 42)        # колпаки пилястр, парапет
C_PLINTH = (72, 64, 60)     # цоколь
C_ROOF = (116, 114, 110)
C_PAR_IN = (136, 130, 124)
C_AC = (228, 228, 224)
C_POD = (64, 60, 58)        # кровля подиума
C_BELT = (84, 56, 44)


# ---- состав фасадов (оценка по фото): тип модуля и ширина, None — делят остаток поровну
#  P — светлая пилястра, E — эркер, G — зеркальный витраж, B / C — коричневый / светлый простенок с окнами,
#  W — глухая светлая стена
LAYOUT = {
    'shop':  [('P', 1.4), ('E', 3.6), ('B', None), ('G', 6.4), ('P', 1.4), ('E', 4.6), ('B', None), ('E', 3.6),
              ('P', 1.4)],
    'north': [('P', 1.4), ('E', 3.8), ('B', None), ('G', 6.0), ('B', None), ('E', 3.8), ('P', 1.4)],
    'court': [('P', 1.2), ('E', 3.6), ('C', None), ('E', 4.4), ('B', 1.8), ('E', 4.4), ('C', None), ('E', 3.6),
              ('P', 1.2)],
    'court_g': [('P', 1.2), ('E', 3.6), ('B', None), ('G', 6.0), ('B', None), ('E', 4.4), ('C', None), ('E', 3.6),
                ('P', 1.2)],
    'court_short': [('P', 1.0), ('E', 3.6), ('C', None), ('E', 3.6), ('P', 1.0)],
    'end': [('P', 1.4), ('W', None), ('P', 1.4)],
}
COURT_GLASS = 'B0'          # во дворе один витраж — на восточном корпусе (фото «внутри двора»)
SIGN_EDGE = 'A1'            # вывеска «Стоматологія» — южный фасад у ЮВ угла (фото «вид с юга»)


def layout(e):
    if e.role == 'court':
        lay = LAYOUT['court_g' if e.key == COURT_GLASS else ('court' if e.L > 20 else 'court_short')]
    else:
        lay = LAYOUT[e.role]
    if int(hash2(ord(e.k), e.i, 5) * 2) and e.role in ('shop', 'court', 'north'):
        lay = lay[::-1]
    fixed = sum(w for _, w in lay if w)
    nflex = sum(1 for _, w in lay if not w)
    rest = e.L - fixed
    if nflex and rest / nflex >= 0.9:
        mods = [(t, w if w else rest / nflex) for t, w in lay]
    else:                                     # коротко: без гибких простенков, ширины пропорционально
        lay = [(t, w) for t, w in lay if w]
        k = e.L / sum(w for _, w in lay)
        mods = [(t, w * k) for t, w in lay]
    out, s = [], 0.0
    for t, w in mods:
        out.append((t, s, s + w))
        s += w
    return out


def floor_z(f):
    return Z_G + (f - 1) * FH


def pick_var(prefix, nvar, *key):
    return lambda i: '%s%d' % (prefix, int(hash2(int(key[0] * 1000 + i), int(key[1]), key[2]) * nvar))


def build_pilaster(g, e, s0, s1, zb):
    d = 0.3
    if s1 >= e.L - 1e-6 and e.b_convex:
        s1 = e.L + d                           # закрывает выпуклый угол (соседняя пилястра начинается от угла)
    q0, q1, q2, q3 = e.p(s0), e.p(s0, d), e.p(s1, d), e.p(s1)
    bands = [(zb, Z_G, 'dark'), (Z_G, Z_G + 2 * FH, 'cream_rust'), (Z_G + 2 * FH, P_TOP, 'cream')]
    for z0, z1, cell in bands:
        z0 = max(z0, zb)
        if z1 <= z0:
            continue
        for a, b in ((q0, q1), (q1, q2), (q2, q3)):
            face(g, cell, a, b, z0, z1)
    # колпаки: тяга на уровне верха парапета и венчающая плита
    for z0, z1, ex in ((H + PAR, H + PAR + 0.12, 0.05), (P_TOP, P_TOP + 0.16, 0.07)):
        prism(g, [e.p(s0 - ex), e.p(s0 - ex, d + ex), e.p(s1 + ex, d + ex), e.p(s1 + ex)], z0, z1, C_CAP,
              bottom=True)


def build_bay(g, e, s0, s1, zb, mk):
    """Эркер: трапеция в плане (вынос 0.8 м, скосы 0.6 м), на каждом этаже плита и остекление со створками."""
    d, c = 0.8, 0.6
    pts = [e.p(s0), e.p(s0 + c, d), e.p(s1 - c, d), e.p(s1)]
    ex = 0.07
    slab = [e.p(s0 - ex), e.p(s0 + c - ex * 0.4, d + ex), e.p(s1 - c + ex * 0.4, d + ex), e.p(s1 + ex)]
    for f in range(1, NF + 1):
        z = floor_z(f)
        prism(g, slab, z, z + 0.25, C_SLAB, bottom=(f == 1))
        for j in range(3):
            face(g, 'bay0', pts[j], pts[j + 1], z + 0.25, z + FH, 'fit',
                 pick=pick_var('bay', 4, mk + j, f, 7))
    prism(g, slab, H, H + 0.3, C_SLAB)


def build_glass(g, e, s0, s1, zb, mk):
    """Зеркальный витраж: трапеция в плане (вынос 0.6 м, скосы 0.8 м) от первого жилого этажа до H + 1 м."""
    d, c = 0.6, 0.8
    pts = [e.p(s0), e.p(s0 + c, d), e.p(s1 - c, d), e.p(s1)]
    for f in range(1, NF + 1):
        z = floor_z(f)
        for j in range(3):
            face(g, 'mirror0', pts[j], pts[j + 1], z, z + FH, 'fit', pick=pick_var('mirror', 3, mk + j, f, 9))
    for j in range(3):
        face(g, 'mirror_top', pts[j], pts[j + 1], H, G_TOP, 'fit')
    flat(g, 'trim', Polygon(pts), Z_G, False, C_SLAB)
    ex = 0.06
    prism(g, [e.p(s0 - ex), e.p(s0 + c - ex * 0.4, d + ex), e.p(s1 - c + ex * 0.4, d + ex), e.p(s1 + ex)],
          G_TOP, G_TOP + 0.15, C_CAP, bottom=True)


def build_flush(g, e, s0, s1, typ, mk, rng):
    """Простенок в плоскости фасада: B / C — кирпич с окнами (и наружные блоки кондиционеров), W — глухой."""
    p0, p1 = e.p(s0), e.p(s1)
    w = s1 - s0
    for f in range(1, NF + 1):
        z = floor_z(f)
        if typ == 'W':
            face(g, 'cream_rust' if f <= 2 else 'cream', p0, p1, z, z + FH)
            continue
        pre = 'brown_win' if typ == 'B' else 'cream_win'
        nwin = max(1, int(round(w / 2.4)))
        face(g, pre + '0', p0, p1, z, z + FH, 'fit', n=nwin, pick=pick_var(pre, 4, mk, f, 11))
        for i in range(nwin):
            if rng.random() < 0.4:
                ws = w / nwin
                side = 1 if rng.random() < 0.5 else -1
                sc = s0 + ws * (i + 0.5) + side * 0.3 * ws / 2.4     # под окном, со сдвигом к краю
                zc = z + 0.18
                a, b = sc - 0.42, sc + 0.42
                prism(g, [e.p(a, 0.02), e.p(a, 0.3), e.p(b, 0.3), e.p(b, 0.02)], zc, zc + 0.58, C_AC)


def build_edge(g, e, rng):
    if e.role == 'shared':
        return
    mods = layout(e)
    podium = e.role == 'shop'
    mk = int(hash2(ord(e.k), e.i, 1) * 1000)
    for m, (typ, s0, s1) in enumerate(mods):
        if typ == 'P':
            build_pilaster(g, e, s0, s1, Z_POD if podium else 0.0)
        elif typ == 'E':
            build_bay(g, e, s0, s1, 0, mk + m * 10)
        elif typ == 'G':
            build_glass(g, e, s0, s1, 0, mk + m * 10)
        else:
            build_flush(g, e, s0, s1, typ, mk + m * 10, rng)
    # парапет: фриз снаружи, внутренняя сторона и покрытие
    face(g, 'frieze', e.a, e.b, H, H + PAR, zref=H)
    ia, ib = e.p(0, -0.3), e.p(e.L, -0.3)
    tface(g, C_PAR_IN, ib, ia, H, H + PAR)
    prism(g, [e.p(0, 0.05), e.p(e.L, 0.05), e.p(e.L, -0.35), e.p(0, -0.35)], H + PAR, H + PAR + 0.08, C_CAP)
    # первый этаж
    if podium:
        face(g, 'dark', e.a, e.b, Z_POD - 0.3, Z_G)          # над кровлей подиума до первого жилого этажа
        return
    if e.role == 'north':
        face(g, 'shop0', e.a, e.b, 0.0, Z_POD - 1.15, 'fit', pick=pick_var('shop', 2, mk, 0, 13))
        face(g, 'fascia', e.a, e.b, Z_POD - 1.15, Z_G, zref=Z_POD - 1.15)
    else:
        n = max(1, int(round(e.L / 3.6)))
        lob = n // 2 if (e.role == 'court' and e.L > 20) else -1

        def gcell(i):
            if i == lob:
                return 'lobby'
            if e.role == 'end':
                return 'gate0' if i == n // 2 else 'dark'
            return 'gate%d' % int(hash2(mk, i, 17) * 2)
        for i in range(n):
            name = gcell(i)
            pa, pb = e.p(e.L * i / n), e.p(e.L * (i + 1) / n)
            face(g, name, pa, pb, 0.0, Z_G, 'tile' if name == 'dark' else 'fit', n=1)
        if lob >= 0:
            sc = e.L * (lob + 0.5) / n
            prism(g, [e.p(sc - 2.0, 0), e.p(sc - 2.0, 1.4), e.p(sc + 2.0, 1.4), e.p(sc + 2.0, 0)], 3.35, 3.55,
                  C_BELT, bottom=True)
    # пояс над первым этажом и цоколь
    prism(g, [e.p(0, 0), e.p(0, 0.16), e.p(e.L, 0.16), e.p(e.L, 0)], Z_G - 0.12, Z_G + 0.06, C_BELT, bottom=True)
    tface(g, C_PLINTH, e.a, e.b, Z_PL, 0.0)


def mitre(n1, n2, d):
    return d * (n1 + n2) / (1 + n1 @ n2)


def build_podium(groups):
    """Стеклянный подиум магазинов вдоль улицы (восток и юг): цепочки смежных уличных рёбер со скосом на углах."""
    shop = [e for e in EDGES if e.role == 'shop']
    nxt = {e.key: next((q for q in shop if np.linalg.norm(q.a - e.b) < 0.05), None) for e in shop}
    prv = {e.key: next((q for q in shop if np.linalg.norm(q.b - e.a) < 0.05), None) for e in shop}
    for e in shop:
        g = groups[NODE[e.k]]
        pe, ne = prv[e.key], nxt[e.key]
        oa = mitre(pe.n, e.n, POD_D) if pe else e.n * POD_D
        ob = mitre(e.n, ne.n, POD_D) if ne else e.n * POD_D
        A, B = e.a + oa, e.b + ob
        mk = int(hash2(ord(e.k), e.i, 21) * 1000)
        zf = Z_POD - 1.15
        face(g, 'shop0', A, B, 0.0, zf, 'fit', pick=lambda i, mk=mk: 'shop%d' % (2 if i % 7 == 3 else
                                                                                     int(hash2(mk, i, 23) * 2)))
        if e.key == SIGN_EDGE:
            L = float(np.linalg.norm(B - A))
            u = (B - A) / L
            s1 = L - 2.6
            s0 = s1 - 9.6
            face(g, 'fascia', A, A + u * s0, zf, Z_POD, zref=zf)
            face(g, 'sign_dent', A + u * s0, A + u * s1, zf, Z_POD, 'fit', n=1)
            face(g, 'fascia', A + u * s1, B, zf, Z_POD, zref=zf)
        else:
            face(g, 'fascia', A, B, zf, Z_POD, zref=zf)
        tface(g, C_PLINTH, A, B, Z_PL, 0.0)
        flat(g, 'trim', Polygon([e.a, e.b, B, A]), Z_POD, True, C_POD)
        prism(g, [A, B, B + e.n * 0.08, A + e.n * 0.08], Z_POD - 0.02, Z_POD + 0.1, C_CAP)
        if not pe:                           # торцы цепочки
            face(g, 'shop0', e.a, A, 0.0, zf, 'fit', pick=lambda i: 'shop0')
            face(g, 'fascia', e.a, A, zf, Z_POD, zref=zf)
            tface(g, C_PLINTH, e.a, A, Z_PL, 0.0)
        if not ne:
            face(g, 'shop0', B, e.b, 0.0, zf, 'fit', pick=lambda i: 'shop0')
            face(g, 'fascia', B, e.b, zf, Z_POD, zref=zf)
            tface(g, C_PLINTH, B, e.b, Z_PL, 0.0)


def axes():
    """Оси сетки ЖК (рёбра контуров повёрнуты на ~20° от севера)."""
    e = next(e for e in EDGES if e.role == 'north')
    return -e.u, e.n          # ex — на восток-юго-восток, ey — на север-северо-восток


def build_roofs(groups):
    ex, ey = axes()
    for k in ORDER:
        g = groups[NODE[k]]
        flat(g, 'trim', FP[k], H, True, C_ROOF)
        # машинное помещение лифтов / выход на кровлю
        c = np.array(FP[k].buffer(-4.0).representative_point().coords[0])
        w, h = 3.0, 2.0
        plan = [c - ex * w - ey * h, c + ex * w - ey * h, c + ex * w + ey * h, c - ex * w + ey * h]
        tex_prism(g, plan, H, H + 3.0, 'brown', H, C_CAP)
    # ступенчатые коричневые надстройки с полосами на выпуклых углах
    ring = np.array(UNION.exterior.coords)[:-1]
    for i in range(len(ring)):
        c = ring[i]
        if (round(c[0], 2), round(c[1], 2)) not in CONVEX:
            continue
        ui, uo = unit(c - ring[i - 1]), unit(ring[(i + 1) % len(ring)] - c)
        k = next(k for k in ORDER if np.min(np.linalg.norm(np.array(FP[k].exterior.coords) - c, axis=1)) < 0.05)
        g = groups[NODE[k]]
        for z0, s in ((H + PAR, 4.6), (H + PAR + 1.2, 2.8)):
            plan = [c, c - ui * s, c - ui * s + uo * s, c + uo * s]
            tex_prism(g, plan, z0, z0 + 1.2, 'frieze', H, C_CAP)


def build_ground(g):
    """Рельеф вокруг (для отдельного просмотра; на карте узел Ground скрывается)."""
    xs = _T['x0'] + np.arange(_TH.shape[1]) * _T['step'] - OX
    ys = _T['y0'] + np.arange(_TH.shape[0]) * _T['step'] - OY
    Z = _TH - OZ - 0.03
    col = lin((128, 126, 122))
    for j in range(len(ys) - 1):
        for i in range(len(xs) - 1):
            P = [(xs[i], ys[j], Z[j, i]), (xs[i + 1], ys[j], Z[j, i + 1]), (xs[i + 1], ys[j + 1], Z[j + 1, i + 1]),
                 (xs[i], ys[j + 1], Z[j + 1, i])]
            g.quad('trim', P, NOUV, col)


# ============================================================================ экспорт glTF
MATS = {
    'matte': dict(atlas=MATTE, rough=0.86, metal=0.0),
    'glass': dict(atlas=GLASS, rough=0.14, metal=0.3),
    'trim': dict(color=(255, 255, 255), rough=0.75, metal=0.0, vcol=True),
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
            img = d['atlas'].img
            img.save(buf, 'JPEG', quality=90, optimize=True)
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
    gltf = {"asset": {"version": "2.0", "generator": "build_athlant.py"},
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
    rng = np.random.default_rng(3636)
    groups = {NODE[k]: Group(NODE[k]) for k in ORDER}
    groups['Ground'] = Group('Ground')
    for e in EDGES:
        build_edge(groups[NODE[e.k]], e, rng)
    build_podium(groups)
    build_roofs(groups)
    build_ground(groups['Ground'])
    order = [NODE[k] for k in ORDER] + ['Ground']
    size = write_glb([groups[k] for k in order], OUT, {
        "units": "m", "up": "Y", "north": "-Z",
        "origin": "центр контура 36-Д OSM way/1479977683 и минимальная отметка рельефа под ним (см. site.json)",
        "site_origin_scene_m": SITE['origin'],
        "parts": {NODE[k]: SITE['osm'][k] for k in ORDER if k != 'D'},
        "optional": "Ground — рельеф участка из site.json, для отдельного просмотра; на карте скрыт",
    })
    tris = sum(len(gr.prims[m][0]) for k, gr in groups.items() for m in gr.prims if k != 'Ground')
    print('%s: %.0f KB, %d треугольников без Ground; атласы: matte %d/%d px, glass %d/%d px по высоте' % (
        OUT.name, size / 1024, tris, MATTE.used, MATTE.H, GLASS.used, GLASS.H))
    for e in EDGES:
        if e.role != 'shared':
            print('  %-3s %-6s L=%5.1f  %s' % (e.key, e.role, e.L, ' '.join('%s%.1f' % (t, b - a)
                                                                        for t, a, b in layout(e))))
    if '--textures' in sys.argv:
        (HERE / 'preview').mkdir(exist_ok=True)
        MATTE.img.save(HERE / 'preview' / 'atlas_matte.jpg', quality=90)
        GLASS.img.save(HERE / 'preview' / 'atlas_glass.jpg', quality=90)


if __name__ == '__main__':
    main()
