"""
Генератор 3D-модели пожарной части (ДСНС, адрес OSM «2», бульв. Батальйону «Дніпро» у вул. Старокозацької, Дніпро):
двухэтажное депо с башней, два одноэтажных гаражных крыла по бокам и два корпуса во дворе сзади.

Запуск:  python build_firestation.py   ->  firestation.glb (glTF 2.0, метры, Y вверх, текстуры внутри)
         --textures  дополнительно сохраняет атлас и текстуры кровель в preview/
Нужны: numpy, pillow, shapely, mapbox_earcut. Данные карты — только site.json (см. extract_site.py).

Координаты при построении — как у карты: x восток, y север, z вверх; начало — центр контура главного корпуса OSM
(way/89596718), z = 0 — минимальная отметка рельефа под ним (юго-западный угол, со двора). Экспорт (x, y, z) -> (x, z, -y).

Главный корпус и крылья строятся в осях фасада: s — вдоль главного (восточного) фасада от южного угла на север-
северо-восток (азимут ~19°), d — вглубь, на запад-северо-запад. Фасад смотрит на восток-юго-восток (азимут ~109°),
на проезд «бульвар Батальйону «Дніпро»».

Что по фото (buildings/firestation/1–5.png):
  * главный корпус (фото 1–3): два этажа, крашеный кремовый кирпич, цоколь терракотовый; по центру розовый ризалит
    с входом, арочным окном и фигурным щипцом; по сторонам — по три арочных ворот депо (коричневые створки,
    остеклённая фрамуга, эмблемы ДСНС на квадратных табличках, кирпичные архивольты, фонари), над ними пары окон
    с кирпичными сандриками, шахматный пояс между этажами, карниз с сухариками; кровля вальмовая, серый
    асбестоцементный шифер (фото 3); у северного угла — мемориальная доска с барельефом;
  * башня над ризалитом (фото 1–3): квадратная со срезанными углами, два яруса с поясом; на фасаде — эмблема
    и красный транспарант «ЗАПОБІГТИ. ВРЯТУВАТИ. ДОПОМОГТИ.», на северной грани — эмблема и «101», на южной —
    круглое окно; низкая шатровая кровля, антенна; флагшток у ризалита;
  * крылья (фото 1–3): одноэтажные, красная металлочерепица, вальмы; южное — двое прямоугольных ворот, северное
    (музей, tourism=museum в OSM) — ворота, белая дверь, окно и таблички; кирпичный карниз с сухариками;
  * корпуса сзади (фото 3, 4, 5): низкий корпус с плоской кровлей и лентой окон (way/89596717) и двухэтажный
    серый бетонный корпус на Старокозацьку, 69 (way/89596841): пилястры, окна в белых рамах, вход с козырьком
    и «69», плакат с пожарным на торце во двор, мачта связи, солнечные панели на кровле.
Оценки (нет в OSM и чертежей): высоты этажей и башни, уклоны кровель, задние фасады (на фото не видны), высота
корпусов сзади, их окна на невидимых фасадах, высота мачты.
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
from shapely.geometry import LineString, Polygon, box
from shapely.geometry.polygon import orient

HERE = Path(__file__).parent
OUT = HERE / 'firestation.glb'
SITE = json.loads((HERE / 'site.json').read_text(encoding='utf-8'))
OX, OY, OZ = SITE['origin']['x'], SITE['origin']['y'], SITE['origin']['z']
ROOT = 'Fire_Station'
PPM = 80                     # пикселей на метр в атласе
FONT_B = 'C:/Windows/Fonts/arialbd.ttf'

# ---- высоты (оценка по фото: ворота ~3.9 м, карниз ~9.6 м над проездом, верх башни ~16 м)
F1, F2 = 5.0, 4.6            # этажи главного корпуса: депо (с поясом) и второй (с карнизом)
PITCH_M = math.tan(math.radians(22))   # шифер главного корпуса
PITCH_W = math.tan(math.radians(27))   # металлочерепица крыльев
WING_H = 4.9                 # карниз крыльев над полом
RW, RP = 6.4, 0.35           # ризалит: ширина и вынос
BAY = 4.9                    # шаг ворот
TW, TCH = 5.0, 0.55          # башня: сторона и срез углов
T_SET = 0.9                  # башня отступает от линии фасада
T1, T2 = 12.6, 16.6          # пояс и верх башни над полом
REAR_FH, REAR_N = 3.5, 2     # низкий корпус сзади: 2 ряда по 3.5 м (оценка)
B69_FH, B69_PAR = 3.6, 1.2   # корпус Старокозацька, 69: этаж и парапет


def unit(v):
    v = np.asarray(v, float)
    return v / max(np.linalg.norm(v), 1e-12)


def lin(c):
    """sRGB 0..255 -> линейный 0..1."""
    c = np.asarray(c, float) / 255.0
    return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)


# ============================================================================ оси фасада и контуры
_O = np.array([OX, OY])
_FP = np.array(SITE['footprint'])[:-1] - _O
_e = max(range(len(_FP)), key=lambda i: np.linalg.norm(_FP[(i + 1) % len(_FP)] - _FP[i]))
_a, _b = _FP[_e], _FP[(_e + 1) % len(_FP)]
SE, NE = (_a, _b) if _a[1] < _b[1] else (_b, _a)          # концы главного фасада (южный, северный)
L = float(np.linalg.norm(NE - SE))                        # длина главного фасада
EA = unit(NE - SE)                                        # s — вдоль фасада на ССВ
EN = np.array([EA[1], -EA[0]])                            # наружу от фасада (ВЮВ)


def P(s, d):
    """Точка (s, d) фасадных осей -> оси модели (x, y)."""
    return SE + EA * s - EN * d


def SD(p):
    q = np.asarray(p, float) - SE
    return float(q @ EA), float(-(q @ EN))


def poly_xy(key):
    return np.array(SITE['parts'][key])[:-1] - _O


_T = SITE['terrain']
_TH = np.array(_T['h'])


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
    q = np.asarray(a)[None] * (1 - t) + np.asarray(b)[None] * t
    return ground(q[:, 0], q[:, 1])


# уровни полов: по проезду перед воротами (фасад), для корпусов сзади — по входу
ZF = float(edge_ground(SE, NE).mean())                    # пол депо = отметка проезда
ZFW_S = float(edge_ground(P(-11.4, 0), SE).mean())
ZFW_N = float(edge_ground(NE, P(L + 11.3, 0)).mean())
ZE = ZF + F1 + F2                                         # верх карниза главного корпуса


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


def brick(wm, hm, base, joint, var=0.05, seed=1, course=0.077, blen=0.25, mj=0.012, dirt=0.05):
    """Кирпичная кладка (крашеная — малый разброс тона); тайлится по ширине и высоте клетки."""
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
    img *= (1 + dirt * value_noise(W_, H_, 14, seed))[..., None]
    img = np.where(jm[..., None], np.asarray(joint, np.float32)[None, None, :], img)
    return img


def render(wm, hm, a=None, fill=None):
    if a is None:
        a = np.ones((px(hm), px(wm), 3), np.float32) * np.array(fill, np.float32)
    return Canvas(wm, hm, Image.fromarray(np.clip(a, 0, 255).astype(np.uint8)))


class Canvas:
    """Клетка атласа: рисование в метрах (x слева, z снизу)."""

    def __init__(self, wm, hm, img):
        self.wm, self.hm, self.img = wm, hm, img
        self.d = ImageDraw.Draw(img)

    def X(self, x):
        return x * PPM

    def Y(self, z):
        return (self.hm - z) * PPM

    def rect(self, x0, z0, x1, z1, fill):
        X0, X1, Y0, Y1 = self.X(x0), self.X(x1) - 1, self.Y(z1), self.Y(z0) - 1
        if X1 < X0 or Y1 < Y0:
            return
        self.d.rectangle([X0, Y0, X1, Y1], fill=tuple(int(v) for v in fill))

    def poly(self, pts, fill, outline=None):
        self.d.polygon([(self.X(x), self.Y(z)) for x, z in pts], fill=tuple(int(v) for v in fill),
                       outline=outline and tuple(int(v) for v in outline))

    def ell(self, cx, cz, r, fill, rz=None):
        rz = r if rz is None else rz
        self.d.ellipse([self.X(cx - r), self.Y(cz + rz), self.X(cx + r), self.Y(cz - rz)], fill=tuple(int(v) for v in fill))

    def line(self, pts, fill, w=1):
        self.d.line([(self.X(x), self.Y(z)) for x, z in pts], fill=tuple(int(v) for v in fill), width=w)

    def relief(self, x0, z0, x1, z1, col, k=0.72):
        """Выступающая кирпичная деталь: светлая грань, тень снизу и справа."""
        self.rect(x0, z0, x1, z1, col)
        dk = tuple(int(c * k) for c in col)
        hi = tuple(min(255, int(c * 1.06)) for c in col)
        self.rect(x0, z0, x1, z0 + 0.03, dk)
        self.rect(x1 - 0.025, z0, x1, z1, dk)
        self.rect(x0, z1 - 0.015, x1, z1, hi)

    def text(self, cx, cz, s, size_m, fill, bold=True):
        try:
            fnt = ImageFont.truetype(FONT_B, max(6, int(size_m * PPM)))
        except OSError:
            fnt = ImageFont.load_default(max(6, int(size_m * PPM)))
        self.d.text((self.X(cx), self.Y(cz)), s, font=fnt, fill=tuple(int(v) for v in fill), anchor='mm')


# ---- палитра (sRGB, по фото)
CREAM, CREAM_J = (226, 211, 182), (196, 182, 156)      # крашеный кирпич главного корпуса и крыльев
CREAM_HI = (234, 222, 196)                              # выступающие детали (архивольты, сандрики)
SALMON, SALMON_J = (222, 168, 138), (196, 144, 118)    # ризалит и щипец
PLINTH = (164, 84, 64)                                  # терракотовый цоколь
GATE, GATE_DK = (96, 44, 40), (62, 30, 28)             # коричневые створки ворот
PVC = (236, 236, 232)                                   # белые рамы
GREY69, GREY69_D = (132, 134, 132), (104, 106, 104)    # бетон корпуса 69
REAR_C = (188, 188, 182)                                # штукатурка низкого корпуса


def glass(cv, x0, z0, x1, z1, seed, kind=None, dark=False):
    """Стекло: отражение неба, шторы или тёмная комната."""
    rng = np.random.default_rng(seed)
    kind = kind or ['sky', 'curtain', 'sky', 'dark', 'curtain'][seed % 5]
    X0, Y0, X1, Y1 = int(cv.X(x0)), int(cv.Y(z1)), int(cv.X(x1)), int(cv.Y(z0))
    if X1 <= X0 or Y1 <= Y0:
        return
    h, w = Y1 - Y0, X1 - X0
    t = np.linspace(0, 1, h)[:, None, None]
    top, bot = ((92, 104, 116), (40, 46, 54)) if dark else ((150, 166, 182), (62, 74, 88))
    a = np.array(top) * (1 - t) + np.array(bot) * t
    a = np.broadcast_to(a, (h, w, 3)).copy()
    a *= (1 + 0.1 * np.sin(np.arange(w) / max(w, 1) * 2.4 + rng.random() * 6))[None, :, None]
    if kind == 'curtain':
        a = a * 0.45 + np.array([214, 206, 188]) * 0.55
    elif kind == 'dark':
        a = a * 0.5 + np.array([24, 26, 30]) * 0.5
    cv.img.paste(Image.fromarray(np.clip(a, 0, 255).astype(np.uint8)), (X0, Y0))


def pvc_window(cv, x0, z0, w, h, seed, transom=0.55):
    """Белое окно ПВХ: рама, импост, фрамуга."""
    cv.rect(x0 - 0.02, z0 - 0.02, x0 + w + 0.02, z0 + h + 0.02, (70, 66, 60))
    cv.rect(x0, z0, x0 + w, z0 + h, PVC)
    f = 0.06
    zt = z0 + h - transom
    glass(cv, x0 + f, z0 + f, x0 + w / 2 - f / 2, zt - f / 2, seed)
    glass(cv, x0 + w / 2 + f / 2, z0 + f, x0 + w - f, zt - f / 2, seed + 1)
    glass(cv, x0 + f, zt + f / 2, x0 + w - f, z0 + h - f, seed + 2, 'sky')


def emblem_plate(cv, cx, cz, r):
    """Табличка на воротах: белый квадрат, красная восьмиконечная звезда, синий центр (эмблема ДСНС, обобщённо)."""
    cv.rect(cx - r, cz - r, cx + r, cz + r, (238, 236, 232))
    for a0 in (0.0, math.pi / 4):
        pts = [(cx + 0.78 * r * math.cos(a0 + k * math.pi / 2) * (1 if k % 2 == 0 else 1),
                cz + 0.78 * r * math.sin(a0 + k * math.pi / 2)) for k in range(4)]
        cv.poly(pts, (196, 40, 40))
    cv.ell(cx, cz, 0.3 * r, (40, 70, 150))
    cv.ell(cx, cz, 0.14 * r, (230, 190, 60))


def round_emblem(cv, cx, cz, r):
    """Круглая эмблема на башне: белое кольцо, красный обод, синий круг с красной полосой."""
    cv.ell(cx, cz, r, (236, 234, 228))
    cv.ell(cx, cz, 0.86 * r, (190, 36, 36))
    cv.ell(cx, cz, 0.66 * r, (34, 60, 140))
    cv.d.line([(cv.X(cx - 0.45 * r), cv.Y(cz + 0.45 * r)), (cv.X(cx + 0.45 * r), cv.Y(cz - 0.45 * r))],
              fill=(200, 40, 40), width=max(2, px(0.18 * r)))


def checker_band(cv, x0, x1, z0, col, k=0.78, sq=0.077):
    """Шахматный кирпичный пояс (два ряда)."""
    n = int((x1 - x0) / sq)
    for r in range(2):
        for i in range(n):
            if (i + r) % 2 == 0:
                cv.rect(x0 + i * sq, z0 + r * sq, x0 + (i + 1) * sq, z0 + (r + 1) * sq, tuple(c * k for c in col))


def dentils(cv, x0, x1, z0, h, col, step=0.25, wfr=0.5, k=0.7):
    """Ряд сухариков: выступающие кубики с тенью."""
    cv.rect(x0, z0, x1, z0 + h, tuple(c * k for c in col))
    x = x0 - (x0 % step)
    while x < x1:
        cv.relief(max(x0, x), z0 + 0.02, min(x1, x + step * wfr), z0 + h, col)
        x += step


def cornice_main(cv, col, jcol):
    """Карниз главного корпуса (верх клетки второго этажа, ~1.0 м): фриз, два ряда сухариков, полка."""
    hm, w = cv.hm, cv.wm
    z = hm - 1.0
    cv.relief(0, z, w, z + 0.12, col)
    dentils(cv, 0, w, z + 0.18, 0.12, col, 0.25)
    cv.rect(0, z + 0.34, w, z + 0.44, tuple(c * 0.8 for c in col))
    dentils(cv, 0, w, z + 0.46, 0.16, col, 0.18, 0.55)
    cv.relief(0, z + 0.66, w, z + 0.86, col)
    cv.relief(0, z + 0.86, w, hm, tuple(min(255, c * 1.03) for c in col))


def belt_main(cv, col):
    """Пояс между этажами (верх клетки депо): шахматка и полка."""
    w, hm = cv.wm, cv.hm
    cv.relief(0, hm - 0.62, w, hm - 0.5, col)
    checker_band(cv, 0, w, hm - 0.45, col)
    cv.relief(0, hm - 0.22, w, hm - 0.08, col)


def plinth(cv, h=0.8, col=PLINTH):
    cv.rect(0, 0, cv.wm, h, col)
    cv.rect(0, h - 0.04, cv.wm, h, tuple(c * 0.8 for c in col))


def base(wm, hm, col=CREAM, jcol=CREAM_J, seed=1, dirt=0.05):
    return render(wm, hm, brick(wm, hm, col, jcol, seed=seed, dirt=dirt))


# ---------------------------------------------------------------------------- главный корпус
def cell_gate(seed):
    """Пролёт депо BAY × F1: арочные ворота 3.5 × 3.65 (+стрела 0.45), архивольт, фонарь, цоколь, пояс."""
    cv = base(BAY, F1, seed=seed)
    plinth(cv)
    cx, w, hs, rise = BAY / 2, 3.5, 3.65, 0.45
    R = (w * w / 4 + rise * rise) / (2 * rise)
    zc = hs + rise - R
    arc = lambda rr, n=40: [(cx + rr * math.cos(a), zc + rr * math.sin(a))
                            for a in np.linspace(math.asin((hs - zc) / rr) if rr > 0 else 0,
                                                 math.pi - math.asin((hs - zc) / rr), n)]
    # архивольт — кольцо шире проёма
    Ro = R + 0.32
    outer = [(cx + Ro * math.cos(a), zc + Ro * math.sin(a))
             for a in np.linspace(math.asin((hs - 0.1 - zc) / Ro), math.pi - math.asin((hs - 0.1 - zc) / Ro), 40)]
    cv.poly(outer + [(cx - w / 2 - 0.32, hs - 0.1)][::-1], tuple(c * 0.75 for c in CREAM))
    cv.poly([(x, z + 0.03) for x, z in outer], CREAM_HI)
    cv.relief(cx - w / 2 - 0.42, hs - 0.18, cx - w / 2 + 0.02, hs - 0.02, CREAM_HI)       # импосты
    cv.relief(cx + w / 2 - 0.02, hs - 0.18, cx + w / 2 + 0.42, hs - 0.02, CREAM_HI)
    # проём
    gate = [(cx + w / 2, 0.0)] + arc(R)[::1] + [(cx - w / 2, 0.0)]
    cv.poly([(cx - w / 2 - 0.04, 0)] + [(x, z + 0.04) for x, z in arc(R + 0.04)] + [(cx + w / 2 + 0.04, 0)],
            (60, 40, 36))
    cv.poly(gate, GATE)
    # фрамуга: ряд стёкол под аркой
    zb = hs - 0.55
    cv.rect(cx - w / 2 + 0.08, zb, cx + w / 2 - 0.08, hs - 0.05, GATE_DK)
    for k in range(6):
        x0 = cx - w / 2 + 0.14 + k * (w - 0.28) / 6
        glass(cv, x0 + 0.03, zb + 0.08, x0 + (w - 0.28) / 6 - 0.05, hs - 0.12, seed + k, 'dark', dark=True)
    # створки: доски, стык посередине, петли, эмблемы
    for k in range(1, 12):
        x = cx - w / 2 + k * w / 12
        cv.line([(x, 0.05), (x, zb - 0.02)], tuple(c * 0.86 for c in GATE))
    cv.rect(cx - 0.03, 0, cx + 0.03, zb, GATE_DK)
    for z in (0.5, 1.6, 2.7):
        cv.rect(cx - w / 2, z, cx - w / 2 + 0.25, z + 0.06, (50, 30, 28))
        cv.rect(cx + w / 2 - 0.25, z, cx + w / 2, z + 0.06, (50, 30, 28))
    for sx in (-0.85, 0.85):
        emblem_plate(cv, cx + sx, 1.75, 0.2)
    # фонарь над замком арки
    cv.rect(cx - 0.08, hs + rise + 0.42, cx + 0.08, hs + rise + 0.66, (40, 40, 40))
    cv.rect(cx - 0.05, hs + rise + 0.46, cx + 0.05, hs + rise + 0.6, (230, 226, 200))
    belt_main(cv, CREAM)
    return cv.img


def win_pair(cv, cx, zs, seed, col=CREAM):
    """Пара окон второго этажа в рамке с сандриками (фото 1): окно 1.0 × 2.0, между окнами 0.55."""
    ww, wh, gap = 1.0, 2.0, 0.55
    # рельефная рамка вокруг пары
    x0, x1 = cx - ww - gap / 2 - 0.35, cx + ww + gap / 2 + 0.35
    cv.relief(x0, zs - 0.45, x1, zs - 0.35, col)
    cv.relief(x0, zs - 0.35, x0 + 0.1, zs + wh + 0.75, col)
    cv.relief(x1 - 0.1, zs - 0.35, x1, zs + wh + 0.75, col)
    for sx in (-1, 1):
        wx = cx + sx * (gap / 2 + ww / 2) - ww / 2
        # подоконная полка на сухариках
        cv.relief(wx - 0.12, zs - 0.12, wx + ww + 0.12, zs, CREAM_HI)
        dentils(cv, wx - 0.05, wx + ww + 0.05, zs - 0.28, 0.14, col, 0.16)
        # сандрик: полка и три «уха»
        cv.relief(wx - 0.18, zs + wh + 0.06, wx + ww + 0.18, zs + wh + 0.22, CREAM_HI)
        for k, xk in enumerate((wx - 0.16, wx + ww / 2 - 0.12, wx + ww - 0.08)):
            cv.relief(xk, zs + wh + 0.22, xk + 0.24, zs + wh + 0.44, CREAM_HI)
        # «точки» — вертикальные ряды выступающих кирпичиков по сторонам
        for k in range(4):
            z = zs + 0.25 + k * 0.42
            cv.relief(wx - 0.24, z, wx - 0.14, z + 0.1, CREAM_HI)
            cv.relief(wx + ww + 0.14, z, wx + ww + 0.24, z + 0.1, CREAM_HI)
        cv.rect(wx - 0.05, zs, wx + ww + 0.05, zs + wh + 0.05, tuple(c * 0.55 for c in col))
        pvc_window(cv, wx, zs, ww, wh, seed + 3 * sx, transom=0.55)


def cell_upper(seed):
    """Пролёт второго этажа BAY × F2: пара окон, карниз."""
    cv = base(BAY, F2, seed=seed)
    win_pair(cv, BAY / 2, 0.7, seed)
    cornice_main(cv, CREAM, CREAM_J)
    return cv.img


def cell_plain_g(w=2.0, seed=5):
    cv = base(w, F1, seed=seed)
    plinth(cv)
    belt_main(cv, CREAM)
    return cv.img


def cell_plain_u(w=2.0, seed=6):
    cv = base(w, F2, seed=seed)
    cornice_main(cv, CREAM, CREAM_J)
    return cv.img


def cell_pil(h, ground_, seed):
    """Угловая пилястра 0.8 м: гладкий выступ."""
    cv = base(0.8, h, seed=seed)
    cv.relief(0.05, 0.8 if ground_ else 0, 0.75, h - (0.62 if ground_ else 1.0), CREAM_HI, k=0.8)
    if ground_:
        plinth(cv)
        belt_main(cv, CREAM)
    else:
        cornice_main(cv, CREAM, CREAM_J)
    return cv.img


def cell_plaque():
    """Конец северной половины у угла (1.69 м): мемориальная доска с барельефом (фото 1)."""
    cv = base(1.69, F1, seed=9)
    plinth(cv)
    cv.rect(0.12, 2.2, 1.6, 3.15, (52, 54, 52))
    cv.rect(0.16, 2.24, 1.56, 3.11, (70, 72, 68))
    for k in range(5):
        cv.rect(0.24, 2.9 - k * 0.11, 0.82, 2.93 - k * 0.11, (120, 122, 116))
    cv.ell(1.2, 2.68, 0.26, (94, 94, 88), 0.34)
    cv.ell(1.2, 2.7, 0.15, (112, 112, 104), 0.2)
    belt_main(cv, CREAM)
    return cv.img


def cell_rear_g(seed):
    """Задний фасад, первый этаж (на фото не виден — оценка): кирпич, окно 1.2 × 1.6."""
    cv = base(3.0, F1, seed=seed)
    plinth(cv)
    cv.relief(0.78, 3.85, 2.22, 4.0, CREAM_HI)
    cv.rect(0.86, 2.2, 2.14, 3.85, (80, 74, 66))
    pvc_window(cv, 0.9, 2.24, 1.2, 1.57, seed, 0.45)
    belt_main(cv, CREAM)
    return cv.img


# ---------------------------------------------------------------------------- ризалит и башня
def cell_ris_g():
    cv = base(RW, F1, SALMON, SALMON_J, seed=31)
    plinth(cv)
    for x0 in (0.0, RW - 0.7):
        cv.relief(x0 + 0.05, 0.8, x0 + 0.65, F1 - 0.62, tuple(min(255, c * 1.04) for c in SALMON), 0.8)
    cx = RW / 2
    cv.relief(cx - 1.15, 0.8, cx + 1.15, 3.55, tuple(min(255, c * 1.04) for c in SALMON), 0.8)
    cv.rect(cx - 0.9, 0.55, cx + 0.9, 3.2, (84, 76, 70))
    cv.rect(cx - 0.85, 0.55, cx + 0.85, 3.15, PVC)                  # белая двустворчатая дверь с фрамугой
    for sx in (-1, 1):
        x0 = cx - 0.78 if sx < 0 else cx + 0.04
        glass(cv, x0, 1.3, x0 + 0.74, 2.45, 7 + sx, 'dark', dark=True)
        cv.rect(x0, 0.62, x0 + 0.74, 1.25, (226, 226, 222))
    glass(cv, cx - 0.78, 2.55, cx + 0.78, 3.08, 11, 'sky')
    cv.rect(cx - 0.55, 3.62, cx + 0.55, 4.12, (214, 206, 190))      # табличка с датой над входом
    cv.rect(cx - 0.5, 3.67, cx + 0.5, 4.07, (190, 180, 162))
    cv.text(cx, 3.87, '18·9·', 0.26, (90, 70, 60))
    belt_main(cv, SALMON)
    return cv.img


def cell_ris_u():
    cv = base(RW, F2, SALMON, SALMON_J, seed=32)
    hi = tuple(min(255, c * 1.05) for c in SALMON)
    for x0 in (0.0, RW - 0.7):
        cv.relief(x0 + 0.05, 0, x0 + 0.65, F2 - 1.0, hi, 0.8)
    cx, w, zs, h = RW / 2, 1.3, 0.95, 2.0
    # архивольт полукруглый и замковый камень
    cv.poly([(cx + (w / 2 + 0.3) * math.cos(a), zs + h + (w / 2 + 0.3) * math.sin(a))
             for a in np.linspace(0, math.pi, 30)], tuple(c * 0.78 for c in SALMON))
    cv.poly([(cx + (w / 2 + 0.26) * math.cos(a), zs + h + 0.03 + (w / 2 + 0.26) * math.sin(a))
             for a in np.linspace(0, math.pi, 30)], hi)
    cv.relief(cx - 0.12, zs + h + w / 2 + 0.05, cx + 0.12, zs + h + w / 2 + 0.38, (238, 196, 170))
    cv.poly([(cx + w / 2 * math.cos(a), zs + h + w / 2 * math.sin(a)) for a in np.linspace(0, math.pi, 30)]
            + [(cx - w / 2, zs), (cx + w / 2, zs)][::-1], (70, 64, 60))
    pvc_window(cv, cx - w / 2 + 0.05, zs + 0.05, w - 0.1, h, 41, 0.5)
    cv.poly([(cx + (w / 2 - 0.05) * math.cos(a), zs + h + 0.05 + (w / 2 - 0.1) * math.sin(a))
             for a in np.linspace(0, math.pi, 30)], PVC)
    glass(cv, cx - 0.5, zs + h + 0.1, cx + 0.5, zs + h + 0.48, 44, 'sky')
    cv.relief(cx - 1.0, zs - 0.15, cx + 1.0, zs, hi)                 # балконная полка под окном
    cornice_main(cv, SALMON, SALMON_J)
    return cv.img


GAB_H = 2.9                  # щипец ризалита над карнизом


def cell_ris_gab():
    """Фигурный щипец: арка-«кокошник» с нишей и круглым окошком."""
    cv = base(RW, GAB_H, SALMON, SALMON_J, seed=33)
    hi = tuple(min(255, c * 1.05) for c in SALMON)
    cx = RW / 2
    cv.poly([(cx + 2.1 * math.cos(a), 0.3 + 1.9 * math.sin(a)) for a in np.linspace(0, math.pi, 40)], hi)
    cv.poly([(cx + 1.75 * math.cos(a), 0.3 + 1.6 * math.sin(a)) for a in np.linspace(0, math.pi, 40)],
            tuple(c * 0.86 for c in SALMON))
    cv.ell(cx, 0.95, 0.38, (236, 228, 214))
    cv.ell(cx, 0.95, 0.3, (64, 70, 80))
    cv.relief(0, 0, RW, 0.3, hi)
    return cv.img


def tower_base(h, seed):
    return base(TW - 2 * TCH, h, seed=seed)


def cell_tower_lo(seed):
    cv = tower_base(T1 - (ZE - ZF) + 0.8, seed)
    w = cv.wm
    cv.relief(0.35, 0.0, w - 0.35, cv.hm - 0.15, tuple(c * 0.92 for c in CREAM), 1.1)
    return cv.img


def cell_tower_hi(face):
    hm = T2 - T1
    cv = tower_base(hm, 60 + len(face))
    w = cv.wm
    cx = w / 2
    cv.relief(0, hm - 0.18, w, hm, CREAM_HI)
    if face == 'E':          # эмблема и транспарант (фото 1–3)
        round_emblem(cv, cx, hm - 1.15, 0.5)
        cv.rect(cx - 1.55, 0.55, cx + 1.55, 1.75, (150, 24, 28))
        cv.rect(cx - 1.48, 0.62, cx + 1.48, 1.68, (184, 32, 36))
        cv.text(cx, 1.38, 'ЗАПОБІГТИ. ВРЯТУВАТИ.', 0.3, (246, 240, 232))
        cv.text(cx, 0.92, 'ДОПОМОГТИ.', 0.3, (246, 240, 232))
    elif face == 'N':        # эмблема и «101» (фото 1)
        cv.relief(0.35, hm - 2.2, 0.75, hm - 0.5, CREAM_HI)
        round_emblem(cv, cx + 0.5, hm - 1.2, 0.48)
        cv.text(cx + 0.35, 0.9, '101', 1.15, (176, 30, 34))
    elif face == 'S':        # круглое окно (фото 2)
        cv.relief(cx - 0.35, hm - 1.35, cx + 0.35, hm - 0.45, CREAM_HI)
        cv.ell(cx, 1.55, 0.62, CREAM_HI)
        cv.ell(cx, 1.55, 0.44, (64, 70, 82))
        cv.d.line([(cv.X(cx - 0.44), cv.Y(1.55)), (cv.X(cx + 0.44), cv.Y(1.55))], fill=(220, 220, 214), width=3)
        cv.d.line([(cv.X(cx), cv.Y(1.99)), (cv.X(cx), cv.Y(1.11))], fill=(220, 220, 214), width=3)
    else:                    # западная грань на фото не видна — филёнка
        cv.relief(0.4, 0.35, w - 0.4, hm - 0.5, tuple(c * 0.93 for c in CREAM), 1.1)
    return cv.img


def cell_tower_ch(seed):
    cv = render(0.8, T2 - (ZE - ZF) + 0.8, brick(0.8, T2 - (ZE - ZF) + 0.8, CREAM, CREAM_J, seed=seed))
    return cv.img


# ---------------------------------------------------------------------------- крылья
WB = 5.7                     # пролёт крыла


def wing_cornice(cv):
    """Карниз крыла: полка и два ряда сухариков (фото 2)."""
    hm, w = cv.hm, cv.wm
    dentils(cv, 0, w, hm - 0.62, 0.14, CREAM, 0.22)
    cv.relief(0, hm - 0.46, w, hm - 0.38, CREAM_HI)
    dentils(cv, 0, w, hm - 0.36, 0.2, CREAM, 0.3, 0.6)
    cv.relief(0, hm - 0.16, w, hm, CREAM_HI)


def wing_base(w, seed):
    cv = base(w, WING_H, seed=seed, dirt=0.06)
    plinth(cv, 0.7)
    return cv


def gate_rect(cv, cx, w, h, seed):
    """Прямоугольные ворота крыла: две створки, верхний ряд стёкол, филёнки, эмблемы (фото 1, 2)."""
    cv.rect(cx - w / 2 - 0.06, 0, cx + w / 2 + 0.06, h + 0.06, (60, 40, 36))
    cv.rect(cx - w / 2, 0, cx + w / 2, h, GATE)
    zg = h - 0.65
    for k in range(8):
        x0 = cx - w / 2 + 0.1 + k * (w - 0.2) / 8
        glass(cv, x0 + 0.04, zg + 0.06, x0 + (w - 0.2) / 8 - 0.04, h - 0.08, seed + k,
              'sky' if k % 3 else 'dark', dark=True)
    for z in (0.9, 1.8, 2.7):
        cv.rect(cx - w / 2 + 0.05, z, cx + w / 2 - 0.05, z + 0.03, GATE_DK)
    cv.rect(cx - 0.03, 0, cx + 0.03, h, GATE_DK)
    for sx in (-0.8, 0.8):
        emblem_plate(cv, cx + sx, 1.5, 0.2)
    cv.rect(cx - 1.2, 0.45, cx - 0.5, 0.6, (120, 50, 44))


def cell_wing_gate(seed):
    cv = wing_base(WB, seed)
    gate_rect(cv, WB / 2, 3.7, 3.75, seed)
    wing_cornice(cv)
    return cv.img


def cell_wing_door():
    """Северное крыло (музей): белая дверь с фрамугой, таблички, окно (фото 1, 3)."""
    cv = wing_base(WB, 71)
    cv.rect(0.7, 0.35, 2.3, 3.15, (84, 80, 74))
    cv.rect(0.75, 0.35, 2.25, 3.1, PVC)
    glass(cv, 0.83, 0.5, 1.46, 2.35, 3, 'dark', dark=True)
    glass(cv, 1.54, 0.5, 2.17, 2.35, 4, 'dark', dark=True)
    glass(cv, 0.83, 2.45, 2.17, 3.02, 5, 'sky')
    cv.rect(0.5, 0.2, 2.5, 0.35, (200, 196, 190))                   # крыльцо
    cv.rect(2.7, 1.5, 3.3, 2.2, (40, 90, 160))                      # таблички
    cv.rect(3.4, 1.55, 3.9, 2.15, (236, 236, 232))
    cv.rect(2.7, 2.3, 3.9, 2.55, (210, 206, 196))
    pvc_window(cv, 4.3, 1.2, 1.1, 1.5, 7, 0.4)
    cv.relief(4.18, 1.08, 5.52, 1.2, CREAM_HI)
    wing_cornice(cv)
    return cv.img


def cell_wing_plain(seed):
    cv = wing_base(2.0, seed)
    wing_cornice(cv)
    return cv.img


def cell_wing_win(seed):
    """Боковые и задние стены крыльев: маленькое окно с решёткой (фото 2)."""
    cv = wing_base(2.4, seed)
    cv.rect(0.75, 1.9, 1.65, 2.95, (70, 66, 60))
    glass(cv, 0.8, 1.95, 1.6, 2.9, seed, 'dark', dark=True)
    for k in range(1, 5):
        cv.line([(0.8 + k * 0.16, 1.95), (0.8 + k * 0.16, 2.9)], (40, 40, 40), 2)
    cv.relief(0.68, 1.8, 1.72, 1.9, CREAM_HI)
    wing_cornice(cv)
    return cv.img


# ---------------------------------------------------------------------------- корпуса сзади
def cell_rear(row, seed):
    """Низкий корпус (фото 3): светлая штукатурка, пилястры; верхний ряд — пары окон, нижний — оценка."""
    wm, hm = 3.6, REAR_FH
    a = np.ones((px(hm), px(wm), 3), np.float32) * np.array(REAR_C, np.float32)
    a *= (1 + 0.06 * value_noise(px(wm), px(hm), 10, seed))[..., None]
    cv = render(wm, hm, a)
    cv.relief(0, 0, 0.3, hm, tuple(c * 1.02 for c in REAR_C), 0.78)
    if row == 'U':
        for x0 in (0.65, 1.95):
            cv.rect(x0 - 0.04, 0.9, x0 + 1.04, 2.9, (90, 90, 88))
            pvc_window(cv, x0, 0.94, 1.0, 1.92, seed + int(x0 * 10), 0.6)
        cv.rect(0, hm - 0.3, wm, hm, tuple(c * 0.9 for c in REAR_C))
    elif row == 'L':
        cv.rect(1.2, 1.9, 2.4, 2.8, (90, 90, 88))
        glass(cv, 1.25, 1.95, 2.35, 2.75, seed, 'dark', dark=True)
        cv.rect(0, 0, wm, 0.35, tuple(c * 0.75 for c in REAR_C))
    elif row == 'G':         # ворота гаража
        cv.rect(0.55, 0, 3.35, 3.1, (96, 98, 96))
        for k in range(12):
            cv.rect(0.6, 0.1 + k * 0.25, 3.3, 0.12 + k * 0.25, (120, 122, 120))
    return cv.img


def concrete(wm, hm, seed, col=GREY69):
    a = np.ones((px(hm), px(wm), 3), np.float32) * np.array(col, np.float32)
    a *= (1 + 0.07 * value_noise(px(wm), px(hm), 9, seed))[..., None]
    # потёки под швами
    streak = value_noise(px(wm), 4, 30, seed + 1)[0] * 0.08
    a *= (1 - np.clip(streak, 0, None))[None, :, None]
    return render(wm, hm, a)


def cell_69(kind, seed):
    """Корпус Старокозацька, 69 (фото 4, 5): серые бетонные панели, пилястры с шагом 1.5 м, окна в белых рамах."""
    wm, hm = 1.5, B69_FH
    cv = concrete(wm, hm, seed)
    cv.rect(0, hm - 0.06, wm, hm, GREY69_D)                          # шов по перекрытию
    if kind == 'w':
        cv.rect(0.24, 0.92, 1.38, 3.0, (70, 72, 72))
        pvc_window(cv, 0.28, 0.96, 1.06, 2.0, seed, 0.55)
        cv.rect(0.22, 0.86, 1.4, 0.92, (170, 170, 166))
    elif kind == 'b':        # нижний этаж ниже пола — цоколь с окошком
        cv.rect(0.35, 2.2, 1.25, 2.95, (70, 72, 72))
        glass(cv, 0.4, 2.25, 1.2, 2.9, seed, 'dark', dark=True)
    cv.relief(0, 0, 0.2, hm, tuple(c * 1.06 for c in GREY69), 0.7)   # пилястра
    return cv.img


def cell_69_top(seed):
    cv = concrete(3.0, B69_PAR, seed)
    cv.rect(0, 0, 3.0, 0.08, GREY69_D)
    cv.rect(0, B69_PAR - 0.1, 3.0, B69_PAR, (150, 152, 150))
    return cv.img


def cell_69_door():
    """Вход корпуса 69 (фото 4): стеклянная дверь и окна под козырьком, табличка «69»."""
    wm, hm = 4.5, B69_FH
    cv = concrete(wm, hm, 81)
    for x0 in (0.3, 3.1):
        cv.rect(x0, 0.9, x0 + 1.1, 2.9, (70, 72, 72))
        pvc_window(cv, x0 + 0.04, 0.94, 1.02, 1.92, 90 + int(x0), 0.5)
    cv.rect(1.7, 0.0, 2.8, 2.7, (60, 64, 66))
    glass(cv, 1.78, 0.08, 2.22, 2.62, 3, 'dark', dark=True)
    glass(cv, 2.28, 0.08, 2.72, 2.62, 4, 'dark', dark=True)
    cv.rect(3.95, 2.35, 4.35, 2.8, (238, 238, 234))
    cv.text(4.15, 2.5, '69', 0.2, (30, 30, 30))
    return cv.img


def cell_69_fin():
    """Лестничная клетка с вертикальными рёбрами (фото 3, южный край торца во двор)."""
    wm, hm = 3.0, B69_FH
    cv = concrete(wm, hm, 83)
    for k in range(10):
        x = 0.15 + k * 0.29
        cv.rect(x, 0, x + 0.12, hm, (158, 160, 158))
        cv.rect(x + 0.12, 0, x + 0.16, hm, (86, 88, 88))
    return cv.img


def cell_69_poster():
    """Плакат на торце во двор (фото 4): тёмный фон, пожарный в каске, огонь (обобщённо, без текста)."""
    wm, hm = 4.0, 5.0
    a = np.zeros((px(hm), px(wm), 3), np.float32)
    t = np.linspace(0, 1, px(hm))[:, None, None]
    a[:] = np.array([48, 40, 38]) * (1 - t) + np.array([120, 60, 30]) * t
    a *= (1 + 0.25 * value_noise(px(wm), px(hm), 12, 7))[..., None]
    cv = render(wm, hm, a)
    cv.ell(1.6, 3.4, 0.55, (200, 170, 60), 0.4)                      # каска
    cv.ell(1.6, 2.85, 0.42, (214, 170, 140), 0.5)                    # лицо
    cv.poly([(0.7, 0.6), (2.6, 0.6), (2.3, 2.3), (1.0, 2.3)], (60, 60, 64))
    cv.poly([(2.8, 0.5), (3.4, 1.4), (3.2, 2.6), (3.6, 3.6), (3.0, 2.8), (2.9, 1.6)], (230, 120, 40))
    cv.rect(0.2, 4.3, 3.8, 4.7, (210, 60, 40))
    cv.rect(0.05, 0.05, 3.95, 0.12, (30, 30, 30))
    return cv.img


# ---------------------------------------------------------------------------- атлас и кровли
class Atlas:
    def __init__(self, name, W_, H_, pad=6):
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
            arr = np.pad(np.asarray(img.convert('RGB')), ((p, p), (p, p), (0, 0)), mode='edge')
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


MATTE = Atlas('matte', 2048, 4096)
CELLS = {}
ATLAS = {'matte': MATTE}


def build_atlas():
    M = MATTE
    for v in range(2):
        M.add('mG%d' % v, cell_gate(100 + v), BAY, F1)
        M.add('mU%d' % v, cell_upper(110 + v), BAY, F2)
        M.add('mR%d' % v, cell_rear_g(120 + v), 3.0, F1)
    M.add('mGp', cell_plain_g(), 2.0, F1)
    M.add('mUp', cell_plain_u(), 2.0, F2)
    M.add('pilG', cell_pil(F1, True, 7), 0.8, F1)
    M.add('pilU', cell_pil(F2, False, 8), 0.8, F2)
    M.add('mGq', cell_plaque(), 1.69, F1)
    M.add('rG', cell_ris_g(), RW, F1)
    M.add('rU', cell_ris_u(), RW, F2)
    M.add('rGab', cell_ris_gab(), RW, GAB_H)
    M.add('rSg', to_pil(brick(2.0, F1, SALMON, SALMON_J, seed=34)), 2.0, F1)
    M.add('tLo', cell_tower_lo(51), TW - 2 * TCH, T1 - (ZE - ZF) + 0.8)
    for f in 'ENSW':
        M.add('t' + f, cell_tower_hi(f), TW - 2 * TCH, T2 - T1)
    M.add('tC', cell_tower_ch(55), 0.8, T2 - (ZE - ZF) + 0.8)
    for v in range(2):
        M.add('wG%d' % v, cell_wing_gate(130 + v), WB, WING_H)
        M.add('wW%d' % v, cell_wing_win(140 + v), 2.4, WING_H)
    M.add('wD', cell_wing_door(), WB, WING_H)
    M.add('wP', cell_wing_plain(150), 2.0, WING_H)
    for v in range(2):
        M.add('rbU%d' % v, cell_rear('U', 160 + v), 3.6, REAR_FH)
        M.add('rbL%d' % v, cell_rear('L', 170 + v), 3.6, REAR_FH)
    M.add('rbG', cell_rear('G', 175), 3.6, REAR_FH)
    M.add('rbP', cell_rear('P', 176), 3.6, REAR_FH)
    for v in range(3):
        M.add('69w%d' % v, cell_69('w', 180 + v), 1.5, B69_FH)
    M.add('69p', cell_69('p', 185), 1.5, B69_FH)
    M.add('69b', cell_69('b', 186), 1.5, B69_FH)
    M.add('69top', cell_69_top(187), 3.0, B69_PAR)
    M.add('69door', cell_69_door(), 4.5, B69_FH)
    M.add('69fin', cell_69_fin(), 3.0, B69_FH)
    M.add('69poster', cell_69_poster(), 4.0, 5.0)
    M.pack()
    CELLS.update(M.cells)


def to_pil(a):
    return Image.fromarray(np.clip(a, 0, 255).astype(np.uint8))


def tex_slate():
    """Волнистый асбестоцементный шифер (фото 3): серый, волна 0.15 м вдоль ската, листы 1.2 × 1.75 м.
    Текстура 2.4 × 3.5 м (u — вдоль карниза, v — вниз по скату)."""
    wm, hm, pp = 2.4, 3.5, 200
    W_, H_ = int(wm * pp), int(hm * pp)
    x = (np.arange(W_) + 0.5) / pp
    y = (np.arange(H_) + 0.5) / pp
    wave = 0.5 + 0.5 * np.sin(x / 0.15 * 2 * math.pi)
    a = np.ones((H_, W_, 3), np.float32) * np.array([148, 150, 146], np.float32)
    a *= (0.82 + 0.26 * wave)[None, :, None]
    a *= (1 + 0.10 * value_noise(W_, H_, 40, 3))[..., None]
    a *= (1 + 0.05 * value_noise(W_, H_, 8, 4))[..., None]
    for yk in (1.75, 3.5):                               # нахлёст листов
        r = int(yk * pp) - 1
        a[max(0, r - 5):r] *= 0.7
    for xk in (1.2, 2.4):
        c = int(xk * pp) - 1
        a[:, max(0, c - 3):c] *= 0.85
    lich = value_noise(W_, H_, 24, 9)
    a = np.where((lich > 0.18)[..., None], a * 0.85 + np.array([120, 116, 80]) * 0.15, a)
    return to_pil(a), (wm, hm)


def tex_mtile():
    """Красная металлочерепица (фото 1–3): ступень 0.35 м по скату, волна 0.18 м вдоль карниза.
    Текстура 1.1 × 1.4 м."""
    wm, hm, pp = 1.1, 1.4, 256
    W_, H_ = int(wm * pp), int(hm * pp)
    x = (np.arange(W_) + 0.5) / pp
    y = (np.arange(H_) + 0.5) / pp
    wave = np.cos(x / 0.1833 * 2 * math.pi)
    fy = (y % 0.35) / 0.35
    step = np.where(fy < 0.08, 0.55 + fy / 0.08 * 0.35, 0.9 + 0.2 * (fy - 0.08))
    a = np.ones((H_, W_, 3), np.float32) * np.array([150, 54, 42], np.float32)
    a *= step[:, None, None] * (0.9 + 0.13 * wave)[None, :, None]
    a *= (1 + 0.04 * value_noise(W_, H_, 16, 5))[..., None]
    return to_pil(a), (wm, hm)


TEX = {}


# ============================================================================ геометрия
class Group:
    """Треугольники одного узла glTF по материалам (координаты Z-up)."""

    def __init__(self, name):
        self.name = name
        self.prims = {}

    def tri(self, m, Pt, uv, col):
        e = self.prims.setdefault(m, [[], [], [], []])
        Pt = np.asarray(Pt, float)
        n = np.cross(Pt[1] - Pt[0], Pt[2] - Pt[0])
        ln = np.linalg.norm(n)
        if ln < 1e-10:
            return
        e[0].append(Pt)
        e[1].append(np.repeat((n / ln)[None], 3, 0))
        e[2].append(np.asarray(uv, float))
        e[3].append(np.repeat(np.asarray(col, float)[None], 3, 0))

    def quad(self, m, Pt, uv, col=(1, 1, 1)):
        self.tri(m, [Pt[0], Pt[1], Pt[2]], [uv[0], uv[1], uv[2]], col)
        self.tri(m, [Pt[0], Pt[2], Pt[3]], [uv[0], uv[2], uv[3]], col)


NOUV = [(0, 0)] * 4


def v3(p2, z):
    return np.array([p2[0], p2[1], z], float)


def rect(g, name, p0, p1, s0, s1, z0, z1, u0=0.0, u1=1.0, v0=0.0, v1=1.0):
    """Клетка атласа name на участке s0..s1, z0..z1 стены p0 -> p1 (снаружи p0 слева); u0..u1, v0..v1 — доля
    клетки (v0 — верх)."""
    p0, p1 = np.asarray(p0, float), np.asarray(p1, float)
    u = unit(p1 - p0)
    A = ATLAS[CELLS[name]['atlas']]
    q = [v3(p0 + u * s0, z0), v3(p0 + u * s1, z0), v3(p0 + u * s1, z1), v3(p0 + u * s0, z1)]
    t = [A.uv(name, u0, v1), A.uv(name, u1, v1), A.uv(name, u1, v0), A.uv(name, u0, v0)]
    g.quad(A.name, q, t)


def wall(g, p0, p1, zb, zt, pick, ch, zref, cw=None, n=None):
    """Стена от p0 (слева снаружи) до p1, низ zb, верх zt. Клетки по высоте — ряды ch от zref; по длине —
    n равных (fit) или ширины cw (tile, от p0). pick(i, j, s_mid) — имя клетки (None — пропуск)."""
    p0, p1 = np.asarray(p0, float), np.asarray(p1, float)
    Lw = float(np.linalg.norm(p1 - p0))
    if Lw < 0.02:
        return
    if n:
        cols = [(Lw * i / n, Lw * (i + 1) / n, Lw / n) for i in range(n)]
    else:
        nc = int(math.ceil(Lw / cw - 1e-6))
        cols = [(i * cw, min(Lw, (i + 1) * cw), cw) for i in range(nc)]
    j0 = int(math.floor((zb - zref) / ch + 1e-6))
    j1 = int(math.ceil((zt - zref) / ch - 1e-6))
    for i, (sa, sb, sw) in enumerate(cols):
        for j in range(j0, j1):
            za, zz = zref + j * ch, zref + (j + 1) * ch
            lo, hi = max(za, zb), min(zz, zt)
            if hi - lo < 1e-3:
                continue
            name = pick(i, j, (sa + sb) / 2)
            if name is None:
                continue
            rect(g, name, p0, p1, sa, sb, lo, hi, 0.0, (sb - sa) / sw, (zz - hi) / ch, (zz - lo) / ch)


def tface(g, col, p0, p1, z0, z1, zt1=None):
    """Однотонная вертикальная полоса (материал trim), верх может быть наклонным (z1 у p0, zt1 у p1)."""
    zt1 = z1 if zt1 is None else zt1
    g.quad('trim', [v3(p0, z0), v3(p1, z0), v3(p1, zt1), v3(p0, z1)], NOUV, lin(col))


def tri_poly(Pp):
    Pp = orient(Pp, 1.0)
    rings = [np.array(Pp.exterior.coords)[:-1]] + [np.array(r.coords)[:-1] for r in Pp.interiors]
    verts = np.vstack(rings)
    ends = np.cumsum([len(r) for r in rings]).astype(np.uint32)
    idx = np.asarray(earcut.triangulate_float64(verts, ends)).reshape(-1, 3)
    out = []
    for a, b, c in idx:
        pa, pb, pc = verts[a], verts[b], verts[c]
        ccw = (pb[0] - pa[0]) * (pc[1] - pa[1]) - (pb[1] - pa[1]) * (pc[0] - pa[0]) > 0
        out.append([pa, pb, pc] if ccw else [pa, pc, pb])
    return out


def polys(geom):
    if geom.geom_type == 'Polygon':
        return [geom]
    return [q for q in getattr(geom, 'geoms', []) if q.geom_type == 'Polygon']


def flat(g, poly, zf, col, up=True):
    """Плоская (или наклонная: zf — функция (x, y)) однотонная грань по многоугольнику shapely."""
    for Pp in polys(poly):
        if Pp.area < 1e-3:
            continue
        for tri in tri_poly(Pp):
            if not up:
                tri = tri[::-1]
            zz = [zf(*p) if callable(zf) else zf for p in tri]
            g.tri('trim', [v3(p, z) for p, z in zip(tri, zz)], [(0, 0)] * 3, lin(col))


def prism(g, plan, z0, z1, col, top=True, bottom=False):
    Pp = orient(Polygon(plan), 1.0)
    ring = np.array(Pp.exterior.coords)[:-1]
    for i in range(len(ring)):
        tface(g, col, ring[i], ring[(i + 1) % len(ring)], z0, z1)
    if top:
        flat(g, Pp, z1, col)
    if bottom:
        flat(g, Pp, z0, col, up=False)


def bar(g, a, b, z, w, h, col):
    """Брус вдоль a-b: z — низ, w — ширина, h — высота."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    if np.linalg.norm(b - a) < 1e-3:
        return
    d = unit(b - a)
    nn = np.array([d[1], -d[0]]) * w / 2
    prism(g, [a - nn, b - nn, b + nn, a + nn], z, z + h, col, bottom=True)


def post(g, p, z0, z1, w, col, n=6):
    """Круглая стойка (многогранник)."""
    p = np.asarray(p, float)
    ring = [p + w / 2 * np.array([math.cos(2 * math.pi * k / n), math.sin(2 * math.pi * k / n)]) for k in range(n)]
    prism(g, ring, z0, z1, col)


def beam3(g, a, b, w, col):
    """Тонкий брус между точками a, b в пространстве (решётка мачты): четырёхгранник."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    d = unit(b - a)
    t1 = unit(np.cross(d, [0, 0, 1]) if abs(d[2]) < 0.9 else np.cross(d, [1, 0, 0])) * w / 2
    t2 = np.cross(d, t1)
    c = lin(col)
    for k in range(4):
        o1 = [t1, t2, -t1, -t2][k]
        o2 = [t1, t2, -t1, -t2][(k + 1) % 4]
        g.quad('trim', [a + o1, a + o2, b + o2, b + o1], NOUV, c)


# ---------------------------------------------------------------------------- вальмовая кровля
def hip_roof(g, mat, rect_sd, eave, t, ov, zoff=0.0):
    """Вальмовая кровля над прямоугольником rect_sd = (s0, s1, d0, d1) фасадных осей: z = eave + t·(расстояние до
    ближайшей стены) — грани равного уклона (вальмы и скаты). ov = (s0, s1, d0, d1) — свесы; тайлящаяся текстура
    mat: u — вдоль карниза, v — вниз по скату."""
    s0, s1, d0, d1 = rect_sd
    sides = [(np.array([1.0, 0.0]), -s0), (np.array([-1.0, 0.0]), s1),
             (np.array([0.0, 1.0]), -d0), (np.array([0.0, -1.0]), d1)]   # dist_i(q) = n·q + c (внутрь)
    ext = box(s0 - ov[0], d0 - ov[2], s1 + ov[1], d1 + ov[3])
    big = 1e3
    tw, th = TEX[mat][1]
    cosa = 1 / math.sqrt(1 + t * t)
    for i, (ni, ci) in enumerate(sides):
        reg = ext
        for j, (nj, cj) in enumerate(sides):
            if j == i:
                continue
            # dist_i <= dist_j  <=>  (ni - nj)·q <= cj - ci
            k = ni - nj
            if np.linalg.norm(k) < 1e-9:
                continue
            kk = unit(k)
            off = (cj - ci) / np.linalg.norm(k)
            c0 = kk * off
            tang = np.array([-kk[1], kk[0]])
            half = Polygon([c0 + tang * big, c0 - tang * big, c0 - tang * big - kk * big, c0 + tang * big - kk * big])
            reg = reg.intersection(half)
        for Pp in polys(reg):
            if Pp.area < 1e-4:
                continue
            eu = np.array([ni[1], -ni[0]])                 # вдоль карниза
            for tri in tri_poly(Pp):
                pts, uvs = [], []
                for q in tri:
                    di = float(ni @ q + ci)
                    pts.append(v3(P(*q), eave + t * di + zoff))
                    uvs.append((float(eu @ q) / tw, -di / cosa / th))
                g.tri(mat, pts, uvs, (1, 1, 1))
    # подшивка свеса снизу (тёмная)
    core = box(s0, d0, s1, d1)
    soff = ext.difference(core)
    for Pp in polys(soff):
        for tri in tri_poly(Pp):
            zz = [eave + t * min(float(n @ q + c) for n, c in sides) + zoff - 0.04 for q in tri]
            g.tri('trim', [v3(P(*q), z) for q, z in zip(tri[::-1], zz[::-1])], [(0, 0)] * 3, lin((90, 84, 76)))


# ---------------------------------------------------------------------------- главный корпус
C_PIPE = (104, 56, 44)       # водосточные трубы
C_CAP = (120, 118, 112)
C_BITUMEN = (82, 82, 80)


def front_layout():
    """Раскладка главного фасада по s: (s0, s1, ground_cell, upper_cell) — южная половина, ризалит, северная."""
    half = (L - RW) / 2
    end = half - 3 * BAY
    segs = []
    # южная половина: пилястра, гладкий кусок, три пролёта
    segs.append((0.0, 0.8, 'pilG', 'pilU'))
    segs.append((0.8, end, 'mGp', 'mUp'))
    for k in range(3):
        segs.append((end + k * BAY, end + (k + 1) * BAY, 'mG%d' % (k % 2), 'mU%d' % ((k + 1) % 2)))
    rs0 = half
    segs.append((rs0, rs0 + RW, None, None))               # ризалит — отдельно
    for k in range(3):
        a = rs0 + RW + k * BAY
        segs.append((a, a + BAY, 'mG%d' % ((k + 1) % 2), 'mU%d' % (k % 2)))
    a = rs0 + RW + 3 * BAY
    segs.append((a, L, 'mGq', None))
    segs.append((a, L - 0.8, None, 'mUp'))
    segs.append((L - 0.8, L, None, 'pilU'))
    return segs, rs0


def build_main(g):
    fp = _FP
    segs, rs0 = front_layout()
    p0, p1 = P(0, 0), P(L, 0)
    zg = float(edge_ground(p0, p1).min()) - 0.3
    for s0, s1, cg, cu in segs:
        if cg:
            w_ = CELLS[cg]['w']
            rect(g, cg, p0, p1, s0, s1, ZF, ZF + F1, 0, min(1.0, (s1 - s0) / w_))
        if cu:
            w_ = CELLS[cu]['w']
            rect(g, cu, p0, p1, s0, s1, ZF + F1, ZE, 0, min(1.0, (s1 - s0) / w_))
    tface(g, PLINTH, p0, p1, zg, ZF)
    # остальные стены главного корпуса (по контуру OSM): торцы — гладкие, задние — окна (оценка)
    n = len(fp)
    for i in range(n):
        a, b = fp[i], fp[(i + 1) % n]
        sa, da = SD(a)
        sb, db = SD(b)
        Lw = float(np.linalg.norm(b - a))
        if max(abs(da), abs(db)) < 0.05 and Lw > 30:
            continue                                       # главный фасад — выше
        zb = float(edge_ground(a, b).min()) - 0.3
        tface(g, PLINTH, a, b, zb, ZF)
        is_end = abs(sa - sb) < 0.05 and (abs(sa) < 0.1 or abs(sa - L) < 0.1)
        rear = not is_end and Lw > 4.0
        if rear:
            nn = max(1, int(round(Lw / 3.0)))
            wall(g, a, b, ZF, ZF + F1, lambda i_, j, s: 'mR%d' % (i_ % 2), F1, ZF, n=nn)
            nu = max(1, int(round(Lw / BAY)))
            wall(g, a, b, ZF + F1, ZE, lambda i_, j, s: 'mU%d' % (i_ % 2), F2, ZF + F1, n=nu)
        else:
            wall(g, a, b, ZF, ZF + F1, lambda i_, j, s: 'mGp', F1, ZF, cw=2.0)
            wall(g, a, b, ZF + F1, ZE, lambda i_, j, s: 'mUp', F2, ZF + F1, cw=2.0)
    build_risalit(g, rs0)
    build_tower(g)
    # кровля: вальма над основным объёмом и «крестовые» вальмы над выступами назад (на 2 см ниже — без мерцания)
    dmin = 16.46
    hip_roof(g, 'slate', (0.0, L, 0.0, dmin), ZE, PITCH_M, (0.45, 0.45, 0.45, 0.45))
    rear_dep = []
    for i in range(n):
        a, b = SD(fp[i]), SD(fp[(i + 1) % n])
        if abs(a[1] - b[1]) < 0.05 and a[1] > dmin + 0.5:
            rear_dep.append((min(a[0], b[0]), max(a[0], b[0]), a[1]))
    for s0, s1, d1 in rear_dep:
        w = s1 - s0
        ov = (0.45 if s0 < 0.1 else 0.3, 0.45 if s1 > L - 0.1 else 0.3, 0.0, 0.45)
        hip_roof(g, 'slate', (s0, s1, dmin - w / 2 - 0.5, d1), ZE, PITCH_M, ov, zoff=-0.02)
    # водостоки: у углов и по краям ризалита
    for s in (0.25, L - 0.25, rs0 - 0.2, rs0 + RW + 0.2):
        q = P(s, -0.15)
        post(g, q, zg, ZE - 0.1, 0.11, C_PIPE)
    # флагшток у северного края ризалита (фото 1–3)
    fpole = P(rs0 + RW + 0.6, -1.6)
    post(g, fpole, float(ground(*fpole)) - 0.2, ZF + 12.5, 0.08, (210, 210, 206), 8)
    fl0 = fpole + EA * 0.05
    for k, col in enumerate(((40, 90, 200), (250, 210, 40))):
        zt = ZF + 12.3 - k * 0.5
        q = [v3(fl0, zt - 0.5), v3(fl0 + EA * 1.5, zt - 0.5), v3(fl0 + EA * 1.5, zt), v3(fl0, zt)]
        g.quad('trim', q, NOUV, lin(col))
        g.quad('trim', q[::-1], NOUV, lin(col))


def build_risalit(g, rs0):
    a, b = P(rs0, -RP), P(rs0 + RW, -RP)
    zg = float(edge_ground(a, b).min()) - 0.3
    rect(g, 'rG', a, b, 0, RW, ZF, ZF + F1)
    rect(g, 'rU', a, b, 0, RW, ZF + F1, ZE)
    tface(g, PLINTH, a, b, zg, ZF)
    for p, q in ((P(rs0, 0), a), (b, P(rs0 + RW, 0))):      # боковые щёки выноса
        tface(g, PLINTH, p, q, zg, ZF)
        rect(g, 'rSg', p, q, 0, RP, ZF, ZE, 0, RP / 2.0, 0, 1)
    # щипец: фигурная стенка над карнизом (лицо — клетка атласа, тыл и верх — однотонные)
    t = 0.35
    prof = [(0.0, 0.0), (0.0, 0.9)] + [(RW / 2 + (RW / 2) * math.cos(aa), 0.9 + (GAB_H - 0.9) * math.sin(aa))
                                        for aa in np.linspace(math.pi, 0, 24)] + [(RW, 0.9), (RW, 0.0)]
    A = MATTE
    u = EA
    back = -EN * t
    tris = tri_poly(Polygon([(s, z) for s, z in prof]))
    for tri in tris:
        pts = [v3(a + u * s, ZE + z) for s, z in tri]
        uvs = [A.uv('rGab', s / RW, 1 - z / GAB_H) for s, z in tri]
        # tri_poly даёт ccw в (s, z); лицо смотрит наружу (+EN): порядок (s, z) ccw -> нормаль = u × z = EN
        g.tri('matte', pts, uvs, (1, 1, 1))
        g.tri('trim', [v3(a + back + u * s, ZE + z) for s, z in tri[::-1]], [(0, 0)] * 3, lin(SALMON))
    for k in range(len(prof) - 1):
        (sa, za), (sb, zb) = prof[k], prof[k + 1]
        pa, pb = a + u * sa, a + u * sb
        g.quad('trim', [v3(pa + back, ZE + za), v3(pb + back, ZE + zb), v3(pb, ZE + zb), v3(pa, ZE + za)][::-1],
               NOUV, lin((176, 170, 164)))


def tower_plan(off=0.0):
    s0, s1 = L / 2 - TW / 2 - off, L / 2 + TW / 2 + off
    d0, d1 = T_SET - off, T_SET + TW + off
    c = TCH
    return [(s0 + c, d0), (s1 - c, d0), (s1, d0 + c), (s1, d1 - c), (s1 - c, d1), (s0 + c, d1), (s0, d1 - c),
            (s0, d0 + c)]


def build_tower(g):
    """Башня: восемь граней (четыре широкие и срезанные углы), ярус до пояса, верхний ярус, карниз, шатёр, антенна.
    Контур по часовой в (s, d) = против часовой в (x, y)."""
    zb = ZE - 0.8
    # (s, d) -> xy сохраняет ориентацию: контур против часовой, снаружи справа по обходу
    ring = [P(*q) for q in tower_plan()]
    for k in range(8):
        a, b = ring[k], ring[(k + 1) % 8]
        Lw = float(np.linalg.norm(b - a))
        sa, da = SD(a)
        sb, db = SD(b)
        mid = ((sa + sb) / 2, (da + db) / 2)
        if Lw > 2.0:
            if abs(da - db) < 0.05:
                f = 'E' if mid[1] < T_SET + 1 else 'W'
            else:
                f = 'N' if mid[0] > L / 2 else 'S'
            rect(g, 'tLo', a, b, 0, Lw, zb, ZF + T1)
            rect(g, 't' + f, a, b, 0, Lw, ZF + T1, ZF + T2)
        else:
            rect(g, 'tC', a, b, 0, Lw, zb, ZF + T2)
    # пояс и верхний карниз — выступающие кольца
    for z0, z1, off in ((ZF + T1 - 0.12, ZF + T1 + 0.18, 0.12), (ZF + T2, ZF + T2 + 0.22, 0.18),
                        (ZF + T2 + 0.22, ZF + T2 + 0.45, 0.32)):
        prism(g, [P(*q) for q in tower_plan(off)], z0, z1, CREAM_HI, bottom=True)
    # низкий шатёр (коричневый, фото 3) и антенна
    top = ZF + T2 + 0.45
    rp = [P(*q) for q in tower_plan(0.32)]
    apex = v3(P(L / 2, T_SET + TW / 2), top + 1.1)
    for k in range(8):
        a, b = rp[k], rp[(k + 1) % 8]
        tri = [v3(a, top), v3(b, top), apex]
        n = np.cross(tri[1] - tri[0], tri[2] - tri[0])
        if n[2] < 0:
            tri = tri[::-1]
        g.tri('trim', tri, [(0, 0)] * 3, lin((110, 74, 58)))
    c = P(L / 2, T_SET + TW / 2)
    post(g, c, top + 1.0, top + 5.5, 0.07, (60, 60, 60))
    beam3(g, v3(c, top + 4.0), v3(c + EA * 0.6, top + 4.0), 0.04, (60, 60, 60))


# ---------------------------------------------------------------------------- крылья
def build_wing(g, key, zf, south):
    """Крыло: по контуру OSM; общая с главным корпусом стена не строится; фасад — ворота (и дверь у музея)."""
    pts = poly_xy(key)
    pg = orient(Polygon(pts), 1.0)
    ring = np.array(pg.exterior.coords)[:-1]
    main_pg = Polygon(_FP)
    n = len(ring)
    for i in range(n):
        a, b = ring[i], ring[(i + 1) % n]
        mid = LineString([a, b]).interpolate(0.5, normalized=True)
        if main_pg.buffer(0.2).contains(mid):
            continue
        sa, da = SD(a)
        sb, db = SD(b)
        Lw = float(np.linalg.norm(b - a))
        zb = float(edge_ground(a, b).min()) - 0.3
        tface(g, PLINTH, a, b, zb, zf)
        if max(abs(da), abs(db)) < 0.1:                   # фасад с воротами
            if south:
                pick = lambda i_, j, s: 'wG%d' % (i_ % 2)
            else:                                          # от главного корпуса: ворота, дверь музея
                near_main_first = abs(sa - L) < abs(sb - L)
                pick = (lambda i_, j, s: 'wG0' if i_ == 0 else 'wD') if near_main_first else \
                    (lambda i_, j, s: 'wD' if i_ == 0 else 'wG0')
            wall(g, a, b, zf, zf + WING_H, pick, WING_H, zf, n=2)
        else:
            nn = max(1, int(round(Lw / 2.4)))
            wall(g, a, b, zf, zf + WING_H, lambda i_, j, s: ('wW%d' % (i_ % 2)) if i_ % 3 == 1 else 'wP',
                 WING_H, zf, n=nn)
    s_ = [SD(p)[0] for p in ring]
    d_ = [SD(p)[1] for p in ring]
    s0, s1, d0, d1 = min(s_), max(s_), min(d_), max(d_)
    ov = (0.35, 0.0, 0.35, 0.35) if not south else (0.35, 0.0, 0.35, 0.35)
    if south:
        ov = (0.35, 0.0, 0.35, 0.35)
    else:
        ov = (0.0, 0.35, 0.35, 0.35)
    hip_roof(g, 'mtile', (s0, s1, d0, d1), zf + WING_H, PITCH_W, ov)
    # водосток на внешнем переднем углу
    se = P(s0 + 0.2, -0.15) if south else P(s1 - 0.2, -0.15)
    post(g, se, zf - 0.3, zf + WING_H - 0.1, 0.11, C_PIPE)


# ---------------------------------------------------------------------------- корпуса сзади
def edges_of(key):
    pg = orient(Polygon(poly_xy(key)), 1.0).simplify(0.05)
    ring = np.array(pg.exterior.coords)[:-1]
    return pg, [(ring[i], ring[(i + 1) % len(ring)]) for i in range(len(ring))]


def shared(a, b, other):
    mid = (np.asarray(a) + np.asarray(b)) / 2
    return other.exterior.distance(LineString([mid, mid + 1e-3])) < 0.3


def roof_flat(g, pg, zt, par, seed):
    """Плоская кровля: рубероид, парапет с отливом (внутренняя сторона — однотонная)."""
    inner = pg.buffer(-0.3, join_style=2)
    flat(g, inner, zt - 0.5, C_BITUMEN)
    ring = np.array(pg.exterior.coords)[:-1]
    iring = np.array(orient(inner, 1.0).exterior.coords)[:-1]
    for k in range(len(iring)):
        a, b = iring[k], iring[(k + 1) % len(iring)]
        tface(g, (150, 150, 146), b, a, zt - 0.5, zt)
    prism(g, list(ring), zt, zt + 0.06, C_CAP, top=False)
    flat(g, pg.difference(inner), zt + 0.06, C_CAP)


def build_rear(g):
    """Низкий корпус way/89596717 (фото 3): два ряда по 3.5 м от уровня у восточного торца, плоская кровля."""
    pg, edges = edges_of('rear')
    other = Polygon(poly_xy('rear_nw'))
    east = min(edges, key=lambda e: SD((e[0] + e[1]) / 2)[1])
    zf = float(edge_ground(*east).max())
    zt = zf + REAR_FH * REAR_N
    for a, b in edges:
        if shared(a, b, other):
            continue
        zb = float(edge_ground(a, b).min()) - 0.3
        is_east = a is east[0]
        Lw = float(np.linalg.norm(b - a))
        nn = max(1, int(round(Lw / 3.6)))

        def pick(i, j, s, a=a, b=b, nn=nn, is_east=is_east):
            q = a + unit(b - a) * s
            gz = float(ground(*q))
            if j >= 1:
                return 'rbU%d' % (i % 2)
            if gz > zf + j * REAR_FH + 1.6:
                return 'rbP'
            if is_east and j == 0 and i in (2, nn - 3):
                return 'rbG'
            return 'rbL%d' % (i % 2)
        wall(g, a, b, zb, zt, pick, REAR_FH, zf, n=nn)
    roof_flat(g, pg, zt, 0.5, 1)
    # вытяжные трубы и дефлекторы (фото 3)
    c = np.array(pg.centroid.coords[0])
    for k, (ds, dd) in enumerate(((-6, 3), (-2, 3.5), (2, 3), (6, 4), (-4, -5), (5, -6))):
        q = c + EA * ds - EN * dd
        post(g, q, zt - 0.5, zt + 1.8 + 0.6 * (k % 3), 0.28, (150, 150, 150))
    for k in range(4):
        q = c + EA * (-8 + 5 * k) - EN * -8
        prism(g, [q + EA * -0.4 - EN * -0.4, q + EA * 0.4 - EN * -0.4, q + EA * 0.4 - EN * 0.4,
                  q + EA * -0.4 - EN * 0.4], zt - 0.5, zt + 0.5, (130, 130, 128))
    return zt


def build_69(g, rear_top):
    """Корпус Старокозацька, 69 (way/89596841; фото 4, 5): 2 этажа по 3.6 м и парапет; пол — у входа (СВ угол,
    крыльцо ~0.6 м над тротуаром). Рельеф карты к западу понижается на ~4 м: там открывается цокольный этаж."""
    pg, edges = edges_of('rear_nw')
    other = Polygon(poly_xy('rear'))
    ne = max(pg.exterior.coords[:-1], key=lambda p: SD(p)[0] - 0.5 * SD(p)[1])
    zf = float(ground(*ne)) + 0.6
    zt = zf + 2 * B69_FH
    for a, b in edges:
        sa, da = SD(a)
        sb, db = SD(b)
        Lw = float(np.linalg.norm(b - a))
        zb = float(edge_ground(a, b).min()) - 0.3
        north = min(sa, sb) > 50 and Lw > 40                 # на Старокозацьку (фото 5)
        east = max(da, db) < 34 and Lw > 20                  # во двор (фото 4: плакат; фото 3)
        if shared(a, b, other):
            zb = rear_top                                      # над низким корпусом
        nn = max(1, int(round(Lw / 1.5)))

        def pick(i, j, s, a=a, b=b, north=north, east=east, nn=nn, Lw=Lw):
            q = a + unit(b - a) * s
            gz = float(ground(*q))
            if j < 0:
                return '69b' if gz < zf + j * B69_FH + 1.6 else '69p'
            if north and i in (1, 2, 3) and j == 0:
                return None                                    # вход — отдельная клетка
            if east and i < 2:
                return None                                    # лестница с рёбрами — отдельно
            if east and s > Lw - 4.9 and j >= 0:
                return '69p'                                   # глухая стена под плакатом (фото 4)
            g_ = (i % 4 == 3) or (hash2(i // 4, j, 17) < (0.3 if j == 1 else 0.08))
            return '69p' if g_ else '69w%d' % int(hash2(i, j, 5) * 3)
        wall(g, a, b, zb, zt, pick, B69_FH, zf, n=nn)
        wall(g, a, b, zt, zt + B69_PAR, lambda i, j, s: '69top', B69_PAR, zt, cw=3.0)
        cw = Lw / nn
        if north:
            s0 = 1 * cw
            rect(g, '69door', a, b, s0, s0 + 3 * cw, zf, zf + B69_FH)
            # козырёк над входом на двух стойках, крыльцо с красным ограждением (фото 4)
            u = unit(b - a)
            out = np.array([u[1], -u[0]])
            c0, c1 = a + u * (s0 - 0.6), a + u * (s0 + 3 * cw + 0.6)
            prism(g, [c0, c1, c1 + out * 2.4, c0 + out * 2.4], zf + 3.0, zf + 3.35, (150, 150, 146), bottom=True)
            for cc in (c0 + out * 2.2 + u * 0.3, c1 + out * 2.2 - u * 0.3):
                post(g, cc, zf - 0.6, zf + 3.0, 0.22, (140, 140, 136))
            prism(g, [c0, c1, c1 + out * 2.4, c0 + out * 2.4], float(ground(*c0)) - 0.3, zf, (128, 128, 124))
            for p_, q_ in ((c0 + out * 2.35, c1 + out * 2.35), (c0 + out * 0.05, c0 + out * 2.35)):
                bar(g, p_, q_, zf + 0.9, 0.05, 0.05, (170, 40, 36))
                for k in range(int(np.linalg.norm(q_ - p_) / 1.2) + 1):
                    pk = p_ + unit(q_ - p_) * k * 1.2
                    bar(g, pk, pk + unit(q_ - p_) * 0.05, zf, 0.05, 0.9, (170, 40, 36))
        if east:
            rect(g, '69fin', a, b, 0, 2 * cw, zf, zf + B69_FH)
            rect(g, '69fin', a, b, 0, 2 * cw, zf + B69_FH, zt)
            off = np.array([unit(b - a)[1], -unit(b - a)[0]]) * 0.04       # плакат чуть перед стеной
            rect(g, '69poster', a + off, b + off, Lw - 4.6, Lw - 0.6, zf + 1.9, zf + 1.9 + 5.0)
    roof_flat(g, pg, zt + B69_PAR, 0.5, 2)
    # на кровле (фото 3): выход/венткамера, солнечные панели у северо-восточного угла, мачта связи (высота — оценка)
    zr = zt + B69_PAR - 0.5
    c = np.array(pg.centroid.coords[0])
    q = P(SD(c)[0] - 4.0, 38.0)
    prism(g, [q, q + EA * 2.2, q + EA * 2.2 - EN * 2.6, q - EN * 2.6], zr, zr + 2.3, (176, 176, 172))
    for k in range(3):
        q = P(52.5 - k * 1.2, 36.0 + k * 0.4)
        a_, b_ = q, q + EA * 1.0
        g.quad('trim', [v3(a_, zr + 0.5), v3(b_, zr + 0.5), v3(b_ - EN * 1.7, zr + 1.5), v3(a_ - EN * 1.7, zr + 1.5)],
               NOUV, lin((36, 48, 80)))
        g.quad('trim', [v3(a_ - EN * 1.7, zr + 1.5), v3(b_ - EN * 1.7, zr + 1.5), v3(b_, zr + 0.5), v3(a_, zr + 0.5)],
               NOUV, lin((120, 120, 120)))
    m = P(40.0, 44.0)
    hm = 18.0
    legs = [m + 0.6 * (EA * math.cos(a) - EN * math.sin(a)) for a in (0, 2.094, 4.189)]
    for k in range(3):
        beam3(g, v3(legs[k], zr), v3(legs[k], zr + hm), 0.06, (170, 170, 168))
    for z in np.arange(zr + 1.0, zr + hm, 1.5):
        for k in range(3):
            beam3(g, v3(legs[k], z), v3(legs[(k + 1) % 3], z + 0.75), 0.03, (170, 170, 168))
    post(g, m, zr + hm, zr + hm + 2.5, 0.06, (150, 150, 150))
    return zt + B69_PAR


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


# ============================================================================ экспорт glTF
MATS = {
    'matte': dict(atlas=MATTE, rough=0.88, metal=0.0),
    'slate': dict(tex='slate', rough=0.9, metal=0.0),
    'mtile': dict(tex='mtile', rough=0.45, metal=0.3),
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
        img = d['atlas'].img if 'atlas' in d else (TEX[d['tex']][0] if 'tex' in d else None)
        if img is not None:
            buf = io.BytesIO()
            img.save(buf, 'JPEG', quality=90, optimize=True)
            images.append({"bufferView": push(buf.getvalue()), "mimeType": "image/jpeg", "name": m})
            textures.append({"sampler": 0 if 'atlas' in d else 1, "source": len(images) - 1})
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
    gltf = {"asset": {"version": "2.0", "generator": "build_firestation.py"},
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
NODES = ['FS_Main', 'FS_Wing_S', 'FS_Wing_N', 'FS_Rear', 'FS_Rear_69', 'Ground']


def main():
    build_atlas()
    TEX['slate'] = tex_slate()
    TEX['mtile'] = tex_mtile()
    groups = {k: Group(k) for k in NODES}
    build_main(groups['FS_Main'])
    build_wing(groups['FS_Wing_S'], 'wing_s', ZFW_S, True)
    build_wing(groups['FS_Wing_N'], 'wing_n', ZFW_N, False)
    rt = build_rear(groups['FS_Rear'])
    t69 = build_69(groups['FS_Rear_69'], rt)
    build_ground(groups['Ground'])
    size = write_glb([groups[k] for k in NODES], OUT, {
        "units": "m", "up": "Y", "north": "-Z",
        "origin": "центр контура OSM way/89596718 и минимальная отметка рельефа под ним (см. site.json)",
        "site_origin_scene_m": SITE['origin'],
        "optional": "Ground — рельеф участка из site.json, для отдельного просмотра; на карте скрыт",
    })
    tris = sum(len(gr.prims[m][0]) for k, gr in groups.items() for m in gr.prims if k != 'Ground')
    zmax = max(np.concatenate(gr.prims[m][0]).reshape(-1, 3)[:, 2].max() for k, gr in groups.items()
               for m in gr.prims if k == 'FS_Main')
    print('%s: %.0f KB, %d треугольников без Ground; атлас %dx%d' % (OUT.name, size / 1024, tris, MATTE.W, MATTE.H))
    print('фасад L=%.2f (азимут нормали %.0f°); пол депо %.2f, карниз %.2f, верх башни с шатром %.2f (над z0); '
          'крылья: пол %.2f / %.2f; низкий корпус сзади: верх %.2f; корпус 69: верх %.2f' % (
              L, math.degrees(math.atan2(EN[0], EN[1])) % 360, ZF, ZE, zmax, ZFW_S, ZFW_N, rt, t69))
    if '--textures' in sys.argv:
        (HERE / 'preview').mkdir(exist_ok=True)
        MATTE.img.save(HERE / 'preview' / 'atlas_matte.jpg', quality=90)
        TEX['slate'][0].save(HERE / 'preview' / 'tex_slate.jpg', quality=90)
        TEX['mtile'][0].save(HERE / 'preview' / 'tex_mtile.jpg', quality=90)


if __name__ == '__main__':
    main()
