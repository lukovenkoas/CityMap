"""
Генератор 3D-модели комплекса «Амстердам» (Дніпро, у парка Шевченко; OSM way/151360605).

Запуск:  python build_amsterdam.py   ->  amsterdam.glb (glTF 2.0, метры, Y вверх, текстуры внутри)
         --textures  дополнительно сохраняет атласы и тайлы в preview/
Нужны: numpy, pillow, shapely, mapbox_earcut. Данные карты — только site.json (см. extract_site.py).

Координаты при построении — как у карты: x восток, y север, z вверх; начало — центр контура OSM way/151360605,
z = 0 — минимальная отметка рельефа под его вершинами. Экспорт (x, y, z) -> (x, z, -y).

Комплекс стоит на склоне от плато парка Шевченко к Січеславській набережній и резко отличается от соседних
современных домов «псевдосредневековым» (голландским) обликом: красный кирпич, ряд узких домов-«щипцов» с крутыми
двускатными кровлями из тёмного фальцевого металла, между ними — утопленные стеклянные эркеры со стеклянными
щипцами и чёрными балконами, на углу — квадратная башня со шпилем.

В модели три узла (в OSM — три контура):
  * Amsterdam — way/151360605 «Амстердам» (addr 15): буква «Г», длинное крыло 79.7 × 18.7 м фасадом на север к
    реке (азимут нормали 24°), короткое 39.7 × 20.0 м фасадом на запад; башня — на северо-западном углу;
  * Amsterdam_2 — way/228895352 «Амстердам 2» (addr 13): второй ряд домов-щипцов выше по склону, 57.3 × 20.3 м;
  * Amsterdam_Office — way/151360601 (Січеславська Набережна, 53): трёхэтажный кирпичный подиум-«шеврон» вдоль
    набережной: блоки с окнами, стеклянные лестничные вставки, над ними на кровле стеклянные павильоны, сквозной
    проезд в западном крыле.

Что по фото (buildings/amsterdam/*.jpg):
  * 1.jpg — с набережной (с севера, снизу): северный фасад — чередование кирпичных щипцов (2 окна в ряд, у
    некоторых окно/балкон в чердачном треугольнике) и стеклянных эркеров со стеклянным щипцом; башня справа
    (запад) со шпилем высотой примерно в ширину башни; впереди подиум: верхний этаж — широкие окна, ниже два
    этажа узких высоких окон, стеклянные вставки со стеклянными коробами на кровле;
  * 2.jpg, 5.jpg — с дрона с севера/северо-запада: подиум-шеврон, три блока и стеклянные вставки западного крыла,
    сквозной проезд на два этажа, стеклянные павильоны над вставками; за ним Г-корпус, башня на углу;
  * 4.jpg — с северо-запада: башня на углу, налево уходит северный фасад (ряд параллельных кровель поперёк
    фасада), направо западный фасад: стеклянный эркер, два щипца с балконами в чердаке, эркер, щипец.
    Ряды окон по всему фасаду на одной высоте (этажи сквозные), земля поднимается к югу; под первым рядом
    окон — глухой цоколь (~1.5 этажа у башни);
  * 3.jpg — с востока: торец длинного крыла — глухая кирпичная стена под карнизом (кровля поперёк фасада),
    фасад вдоль реки ступенями уходит вниз к башне;
  * 6.jpg — сверху с юга (2011, стройка «Амстердам 2»): два ряда домов-щипцов, башня на западном конце.
Из открытых источников: SkyscraperPage — «Amsterdam», 15 Shaumian St., 2004–2007, 7 этажей (в OSM
building:levels=4 — по фото явно больше). Всё остальное — оценка по фото (см. README).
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
from shapely.geometry import Point, Polygon
from shapely.geometry.polygon import orient

HERE = Path(__file__).parent
OUT = HERE / 'amsterdam.glb'
SITE = json.loads((HERE / 'site.json').read_text(encoding='utf-8'))

ROOT = 'ZhK_Amsterdam'
NODE = 'Amsterdam'
NODE2 = 'Amsterdam_2'
NODEP = 'Amsterdam_Office'
OX, OY, OZ = SITE['origin']['x'], SITE['origin']['y'], SITE['origin']['z']
_O = np.array([OX, OY])

# ---- размеры (оценка по фото)
CRS = 0.08               # кирпичный ряд (кирпич 65 мм + шов); этажи и отметки кратны ему — ряды сходятся
BRP = 0.256              # шаг кирпича по длине
FH = 3.20                # этаж жилых корпусов
F0 = 4.80                # пол 1-го жилого этажа «Амстердама» над z0 (цоколь ~1.5 этажа у башни, фото 4)
NF = 6                   # полных этажей под карнизом + мансарда в щипце = 7 (SkyscraperPage)
KNEE = 0.32              # карниз над потолком последнего этажа
PITCH = math.radians(55)  # крутизна кровель щипцов (фото 1)
OV = 0.35                # свес кровли по карнизу
OG = 0.25                # свес кровли над щипцом
REC = 1.2                # глубина утопленных стеклянных эркеров
BD = 1.0                 # вынос балконов эркеров
CW = 2.56                # ширина клетки окна (10 кирпичей)
PPM = 100                # пикселей на метр в атласах
TB = 6.4                 # тайл кирпича, м (80 рядов × 25 кирпичей)
TR = 3.0                 # тайл фальцевой кровли, м
# подиум
PG1, PG2 = 4.0, 3.6      # первый и верхние этажи подиума
PAR = 0.96               # парапет подиума
JW = 3.4                 # ширина стеклянной лестничной вставки
# «Амстердам 2»
NF2 = 3                  # этажей (building:levels=3 в OSM) + мансарда
SOC2 = 0.48              # цоколь


def unit(v):
    v = np.asarray(v, float)
    return v / max(np.linalg.norm(v), 1e-12)


def lin(c):
    """sRGB 0..255 -> линейный 0..1."""
    c = np.asarray(c, float) / 255.0
    return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)


def loc(pts):
    return np.array(pts, float) - _O


def q(z, step=CRS * 2):
    """Отметка, кратная двум кирпичным рядам (перевязка на стыке клеток и стен совпадает)."""
    return round(z / step) * step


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


# ============================================================================ оси главного корпуса
_FP = loc(SITE['footprint'])[:-1]
_NV = len(_FP)
_iN = int(np.argmax(_FP[:, 1]))                  # северо-западный угол «Г» (самая северная вершина)
V0 = _FP[_iN]
_nb = [_FP[(_iN - 1) % _NV], _FP[(_iN + 1) % _NV]]
_E = max(_nb, key=lambda p: np.linalg.norm(p - V0))   # северо-восточный угол (конец длинного крыла)
_W = min(_nb, key=lambda p: np.linalg.norm(p - V0))   # юго-западный угол (конец короткого крыла)
EA = unit(_E - V0)                               # s — вдоль северного фасада на восток-юго-восток
EB = unit(_W - V0)                               # t — вдоль западного фасада на юг-юго-запад (внутрь корпуса)
assert abs(np.dot(EA, EB)) < 0.02, np.dot(EA, EB)
_ST = np.array([[np.dot(p - V0, EA), np.dot(p - V0, EB)] for p in _FP])
SL = float(np.dot(_E - V0, EA))                  # длина длинного крыла (~79.7)
TL = float(np.dot(_W - V0, EB))                  # длина короткого крыла (~39.7)
_inner = [st for st in _ST if 5 < st[0] < SL - 5 and 5 < st[1] < TL - 5]
assert len(_inner) == 1, _ST
WL = float(np.mean([_inner[0][1]] + [st[1] for st in _ST if st[0] > SL - 5 and st[1] > 5]))   # ширина длинного (~18.7)
WS = float(np.mean([_inner[0][0]] + [st[0] for st in _ST if st[1] > TL - 5 and st[0] > 5]))   # ширина короткого (~20.0)


def XY(s, t):
    return V0 + EA * s + EB * t


# ============================================================================ текстуры
C_BRICK = (172, 72, 51)      # красный кирпич (фото 1, 4 — с поправкой на закатный свет)
C_MORTAR = (158, 124, 110)
C_FRAME = (128, 132, 136)      # серые рамы окон
C_SILL = (156, 154, 150)     # отливы
C_CURT = (112, 116, 122)        # рамы витражей эркеров
C_METAL = (86, 90, 97)       # фальцевая кровля
C_DARK = (44, 45, 48)        # кованые ограждения, подшивка свесов
C_STEEL = (186, 190, 194)    # светлые рамы павильонов подиума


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


def brick(wm, hm, seed, base=C_BRICK, ppm=PPM, periodic=False):
    """Кирпичная кладка ложковой перевязкой; ряды считаются от низа клетки (низ клеток — на чётном ряду)."""
    rng = np.random.default_rng(seed)
    H_, W_ = int(round(hm * ppm)), int(round(wm * ppm))
    yy = (H_ - 0.5 - np.arange(H_))[:, None] / ppm             # высота от низа клетки, м
    xx = (np.arange(W_) + 0.5)[None, :] / ppm
    row = np.floor(yy / CRS).astype(int)
    xs = xx + (row % 2) * BRP / 2
    col = np.floor(xs / BRP).astype(int)
    nr, nc = int(round(TB / CRS)), int(round(TB / BRP))
    J = rng.normal(0, 1, (nr, nc))
    K = rng.uniform(0, 1, (nr, nc))
    j = J[row % nr, col % nc] if periodic else rng.normal(0, 1, (row.max() + 2, col.max() + 2))[row, col]
    k = K[row % nr, col % nc] if periodic else rng.uniform(0, 1, (row.max() + 2, col.max() + 2))[row, col]
    tone = 1 + 0.075 * j - 0.12 * (k > 0.94)                  # разброс кирпича, редкие тёмные (обжиг)
    a = np.array(base, np.float32)[None, None] * tone[..., None]
    mort = ((yy % CRS) < 0.0125) | ((xs % BRP) < 0.011)
    a = np.where(mort[..., None], np.array(C_MORTAR, np.float32)[None, None], a)
    a = a + rng.normal(0, 2.0, (H_, W_))[..., None]
    return a.astype(np.float32)


def glass(a, x0, y0, x1, y1, rng, kind=None, ppm=PPM):
    """Стекло: отражение неба сверху вниз, иногда шторы."""
    X0, Y0, X1, Y1 = [int(round(t * ppm)) for t in (x0, y0, x1, y1)]
    X0, Y0 = max(0, X0), max(0, Y0)
    h, w = Y1 - Y0, X1 - X0
    if h <= 0 or w <= 0:
        return
    kind = kind or rng.choice(['sky', 'sky', 'dark', 'curt', 'sky', 'dark', 'warm'])
    t = np.linspace(0, 1, h)[:, None, None]
    top, bot = {'sky': ((150, 168, 186), (84, 98, 116)), 'dark': ((92, 102, 114), (50, 56, 66)),
                'curt': ((178, 172, 160), (142, 136, 126)), 'warm': ((120, 116, 110), (70, 66, 62))}[kind]
    g = np.array(top, np.float32) * (1 - t) + np.array(bot, np.float32) * t
    g = np.broadcast_to(g, (h, w, 3)).copy() * rng.uniform(0.9, 1.08)
    if kind == 'curt':
        xx = np.arange(w)[None, :, None]
        g *= 1 + 0.05 * np.sin(xx / max(2.0, 0.12 * ppm) * 6.28)
    a[Y0:Y1, X0:X1] = g


# стёкла клеток для ночного режима: имя клетки -> [(x0, y0, x1, y1) м внутри клетки]
GLASS = {}


def res_window(a, cx, y0, y1, ww, rng, key, door=False):
    """Окно жилого корпуса: перемычка из тычкового ряда, серая рама, переплёт крестом (фото 1, 4), отлив."""
    x0, x1 = cx - ww / 2, cx + ww / 2
    rect(a, x0 - 0.13, y0 - 0.24, x1 + 0.13, y0, (118, 48, 36), 0.55)           # перемычка (тёмнее)
    rect(a, x0 - 0.06, y0 - 0.04, x1 + 0.06, y1 + 0.02, (60, 40, 36), 0.45)     # тень откоса
    fw = 0.07
    rect(a, x0, y0, x1, y1, C_FRAME)
    glass(a, x0 + fw, y0 + fw, x1 - fw, y1 - fw, rng)
    rect(a, (x0 + x1) / 2 - 0.03, y0, (x0 + x1) / 2 + 0.03, y1, C_FRAME)          # импост
    ty = y0 + (y1 - y0) * (0.38 if not door else 0.3)
    rect(a, x0, ty - 0.03, x1, ty + 0.03, C_FRAME)                                # горбыльок
    if door:
        rect(a, x0 + fw, y1 - 1.0, x1 - fw, y1 - 0.95, C_FRAME)
    else:
        rect(a, x0 - 0.05, y1, x1 + 0.05, y1 + 0.06, C_SILL)                     # отлив
    GLASS.setdefault(key, []).append((x0 + fw, y0 + fw, x1 - fw, y1 - fw))


def iron(a, x0, y0, x1, y1):
    """Кованая решётка французского балкона (фото 1, 4): поручень, низ и частые стойки с ромбом."""
    rect(a, x0, y0, x1, y0 + 0.05, C_DARK)
    rect(a, x0, y1 - 0.05, x1, y1, C_DARK)
    rect(a, x0, (y0 + y1) / 2 - 0.02, x1, (y0 + y1) / 2 + 0.02, C_DARK)
    for x in np.arange(x0 + 0.06, x1, 0.11):
        rect(a, x, y0, x + 0.022, y1, C_DARK)


def t_res(key, seed, kind='w'):
    """Клетка жилого этажа CW × FH: w — окно, d — дверь с французским балконом (решётка — в текстуре)."""
    rng = np.random.default_rng(seed)
    a = brick(CW, FH, seed)
    if kind == 'w':
        res_window(a, CW / 2, 0.86, 2.36, 1.26, rng, key)
    else:
        res_window(a, CW / 2, 0.62, FH - 0.02, 1.02, rng, key, door=True)
        iron(a, CW / 2 - 0.62, FH - 1.05, CW / 2 + 0.62, FH - 0.08)
        rect(a, CW / 2 - 0.66, FH - 0.08, CW / 2 + 0.66, FH, (90, 90, 92))
    return to_img(a)


AW, AH = 1.792, 2.56     # клетка мансардного окна в щипце


def t_attic(key, seed, door=False):
    rng = np.random.default_rng(seed)
    a = brick(AW, AH, seed)
    if door:
        res_window(a, AW / 2, 0.30, AH - 0.02, 1.0, rng, key, door=True)
    else:
        res_window(a, AW / 2, 0.40, 1.92, 1.2, rng, key)
    return to_img(a)


def t_garage(key, seed):
    """Ворота паркинга в цоколе (фото 4, у башни и на западном фасаде)."""
    rng = np.random.default_rng(seed)
    a = brick(CW * 1.5, FH, seed)
    rect(a, 0.35, 0.55, CW * 1.5 - 0.35, FH, (70, 72, 76))
    for y in np.arange(0.62, FH, 0.2):
        rect(a, 0.4, y, CW * 1.5 - 0.4, y + 0.03, (52, 54, 58))
    rect(a, 0.2, 0.32, CW * 1.5 - 0.2, 0.55, (110, 46, 34))
    return to_img(a)


PNW, PWW = 1.92, 3.2     # клетки подиума: узкое окно (2 нижних этажа), широкое (верхний этаж)


def t_pod(key, seed, wide, h):
    """Окна подиума (фото 1, 5): внизу узкие высокие, наверху широкие с переплётом 2 × 2."""
    rng = np.random.default_rng(seed)
    w = PWW if wide else PNW
    a = brick(w, h, seed, base=(176, 76, 54))
    if wide:
        x0, x1, y0, y1 = 0.45, w - 0.45, 0.62, h - 0.9
    else:
        x0, x1, y0, y1 = 0.56, w - 0.56, 0.5, h - 0.45
    rect(a, x0 - 0.05, y0 - 0.05, x1 + 0.05, y1 + 0.03, (60, 40, 36), 0.45)
    rect(a, x0, y0, x1, y1, (210, 212, 212))
    fw = 0.06
    glass(a, x0 + fw, y0 + fw, x1 - fw, y1 - fw, rng, rng.choice(['sky', 'sky', 'dark']))
    if wide:
        rect(a, (x0 + x1) / 2 - 0.03, y0, (x0 + x1) / 2 + 0.03, y1, (210, 212, 212))
    rect(a, x0, y0 + (y1 - y0) * (0.45 if wide else 0.22) - 0.03, x1,
         y0 + (y1 - y0) * (0.45 if wide else 0.22) + 0.03, (210, 212, 212))
    rect(a, x0 - 0.05, y1, x1 + 0.05, y1 + 0.06, C_SILL)
    GLASS[key] = [(x0 + fw, y0 + fw, x1 - fw, y1 - fw)]
    return to_img(a)


ARW, ARH = 6.08, PG1 + PG2   # сквозной проезд на два этажа (фото 2, 5)


def t_arch(key, seed):
    a = brick(ARW, ARH, seed, base=(176, 76, 54))
    H_ = int(round((ARH - 0.5) * PPM))
    t = np.linspace(0, 1, H_)[:, None, None]
    g = np.array((40, 40, 42), np.float32) * (1 - t) + np.array((74, 72, 70), np.float32) * t
    a[int(0.5 * PPM):, int(0.3 * PPM):int((ARW - 0.3) * PPM)] = g
    rect(a, ARW / 2 - 1.2, ARH - 2.6, ARW / 2 + 1.2, ARH, (150, 146, 136))          # светлый двор в глубине
    return to_img(a)


EBW = 3.36               # клетка витража эркера


def t_curtain(key, seed):
    """Витраж утопленного эркера (фото 1, 4): серые рамы, импосты через треть, балконная дверь."""
    rng = np.random.default_rng(seed)
    a = canvas(EBW, FH, C_CURT)
    rect(a, 0, FH - 0.32, EBW, FH, (70, 72, 76))                                   # торец перекрытия
    xs = [0.06, EBW / 3, 2 * EBW / 3, EBW - 0.06]
    lst = []
    for i in range(3):
        x0, x1 = xs[i] + 0.05, xs[i + 1] - 0.05
        glass(a, x0, 0.06, x1, FH - 0.38, rng)
        lst.append((x0, 0.06, x1, FH - 0.38))
    rect(a, 0, 0.9, EBW, 0.96, C_CURT)
    GLASS[key] = lst
    return to_img(a)


def t_ctri(key, seed):
    """Стеклянный щипец эркера: стекло с наклонной и вертикальной разбивкой (треугольник вырезается UV)."""
    rng = np.random.default_rng(seed)
    h = EBW / 2 * math.tan(PITCH)
    a = canvas(EBW, h, C_CURT)
    glass(a, 0.05, 0.05, EBW - 0.05, h, rng, 'sky')
    for x in (EBW / 3, 2 * EBW / 3):
        rect(a, x - 0.04, 0, x + 0.04, h, C_CURT)
    for y in np.arange(h - 0.9, 0, -0.9):
        rect(a, 0, y - 0.03, EBW, y + 0.03, C_CURT)
    GLASS[key] = [(0.1, h * 0.45, EBW - 0.1, h - 0.05)]
    return to_img(a)


def t_joint(key, seed, h):
    """Стеклянная лестничная вставка подиума (фото 1, 5): тёмные рамы, частая разбивка."""
    rng = np.random.default_rng(seed)
    a = canvas(JW, h, (62, 64, 68))
    lst = []
    for x0 in (0.08, JW / 2 + 0.04):
        glass(a, x0, 0.08, x0 + JW / 2 - 0.12, h - 0.3, rng, rng.choice(['sky', 'dark']))
        lst.append((x0, 0.08, x0 + JW / 2 - 0.12, h - 0.3))
    rect(a, 0, h * 0.5, JW, h * 0.5 + 0.06, (62, 64, 68))
    GLASS[key] = lst
    return to_img(a)


PVW, PVH = 3.0, 2.8      # клетка стеклянного павильона на кровле подиума


def t_pav(key, seed):
    rng = np.random.default_rng(seed)
    a = canvas(PVW, PVH, C_STEEL)
    lst = []
    for x0 in (0.06, PVW / 2 + 0.03):
        glass(a, x0, 0.12, x0 + PVW / 2 - 0.09, PVH - 0.1, rng, 'sky')
        lst.append((x0, 0.12, x0 + PVW / 2 - 0.09, PVH - 0.1))
    rect(a, 0, 1.0, PVW, 1.05, C_STEEL)
    GLASS[key] = lst
    return to_img(a)


def t_roof(seed):
    """Тайл фальцевой кровли TR × TR м: фальцы через 0.5 м вдоль ската."""
    rng = np.random.default_rng(seed)
    n = 256
    a = np.ones((n, n, 3), np.float32) * np.array(C_METAL, np.float32)
    a *= (1 + 0.025 * rng.normal(0, 1, (1, n)))[..., None]
    a += rng.normal(0, 1.6, (n, n))[..., None]
    step = n / (TR / 0.5)
    for k in range(int(TR / 0.5)):
        x = int(round(k * step))
        a[:, x:x + 2] = np.array(C_METAL, np.float32) * 1.28
        a[:, (x + 2) % n:(x + 4) % n or n] = np.array(C_METAL, np.float32) * 0.78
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


FACADE = Atlas('facade', 2048, 2048)     # кирпич с окнами (матовый)
GLASSY = Atlas('glassy', 1024, 1024)     # витражи эркеров, стеклянные щипцы, вставки и павильоны подиума
CELLS = {}
ATLAS = {'facade': FACADE, 'glassy': GLASSY}
TILES = {}
NRV = 4                                  # вариантов жилого окна


def build_atlases():
    for v in range(NRV):
        FACADE.add('rw%d' % v, t_res('rw%d' % v, 100 + v, 'w'), CW, FH)
    for v in range(2):
        FACADE.add('rd%d' % v, t_res('rd%d' % v, 120 + v, 'd'), CW, FH)
        FACADE.add('aw%d' % v, t_attic('aw%d' % v, 140 + v), AW, AH)
        FACADE.add('ad%d' % v, t_attic('ad%d' % v, 150 + v, door=True), AW, AH)
        FACADE.add('pn%d' % v, t_pod('pn%d' % v, 200 + v, False, PG2), PNW, PG2)
        FACADE.add('pg%d' % v, t_pod('pg%d' % v, 210 + v, False, PG1), PNW, PG1)
        FACADE.add('pw%d' % v, t_pod('pw%d' % v, 220 + v, True, PG2), PWW, PG2)
        GLASSY.add('cw%d' % v, t_curtain('cw%d' % v, 300 + v), EBW, FH)
    FACADE.add('gar', t_garage('gar', 160), CW * 1.5, FH)
    FACADE.add('arch', t_arch('arch', 230), ARW, ARH)
    GLASSY.add('ctri', t_ctri('ctri', 320), EBW, EBW / 2 * math.tan(PITCH))
    GLASSY.add('pj1', t_joint('pj1', 330, PG1), JW, PG1)
    GLASSY.add('pj2', t_joint('pj2', 331, PG2), JW, PG2)
    GLASSY.add('pv', t_pav('pv', 340), PVW, PVH)
    for A in (FACADE, GLASSY):
        A.pack()
        CELLS.update(A.cells)
    TILES['brick'] = to_img(brick(TB, TB, 7, ppm=512 / TB, periodic=True))
    TILES['roof'] = t_roof(8)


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
WHITE = (1.0, 1.0, 1.0)


def v3(p2, z):
    return np.array([p2[0], p2[1], z], float)


def lr(a, b, n):
    """(левая, правая) точки стены с наружной нормалью n — как их видит смотрящий снаружи."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    r = np.array([-n[1], n[0]])
    return (a, b) if np.dot(b - a, r) >= 0 else (b, a)


def brick_quad(g, a, b, n, z0, z1, u0=0.0, m='brick', T=TB):
    """Кирпичная стена a-b (наружная нормаль n) от z0 до z1; u0 — смещение раскладки по длине."""
    if z1 - z0 < 1e-3:
        return
    a, b = lr(a, b, n)
    L = float(np.linalg.norm(b - a))
    nr = np.array([n[0], n[1], 0.0])
    g.quad(m, [v3(a, z0), v3(b, z0), v3(b, z1), v3(a, z1)],
           [(u0 / T, -z0 / T), ((u0 + L) / T, -z0 / T), ((u0 + L) / T, -z1 / T), (u0 / T, -z1 / T)], WHITE, nref=nr)


def brick_tri(g, a, b, n, z0, apex_z, u0=0.0):
    """Кирпичный треугольник щипца над a-b."""
    a, b = lr(a, b, n)
    L = float(np.linalg.norm(b - a))
    c = (a + b) / 2
    g.tri('brick', [v3(a, z0), v3(b, z0), v3(c, apex_z)],
          [(u0 / TB, -z0 / TB), ((u0 + L) / TB, -z0 / TB), ((u0 + L / 2) / TB, -apex_z / TB)], WHITE,
          nref=np.array([n[0], n[1], 0.0]))


def cell_quad(g, name, pa, pb, n, z0, z1, seed, off=0.0, fu=(0.0, 1.0)):
    A = ATLAS[CELLS[name]['atlas']]
    o = np.asarray(n, float) * off
    pa, pb = np.asarray(pa) + o, np.asarray(pb) + o
    g.quad(A.name, [v3(pa, z0), v3(pb, z0), v3(pb, z1), v3(pa, z1)],
           [A.uv(name, fu[0], 1), A.uv(name, fu[1], 1), A.uv(name, fu[1], 0), A.uv(name, fu[0], 0)],
           seed=seed, nref=np.array([n[0], n[1], 0.0]))


WIN_SEQ = [0]


def win_seed(i, j):
    """Номер клетки фасада (столбец i, ряд j текущей стены) — целое, точно представимое во float32."""
    return float((WIN_SEQ[0] * 1009 + i * 37 + j * 3) % 999983)


def spans_row(g, a, b, n, z0, z1, spans, k=0):
    """Ряд стены a-b (слева направо, как видно снаружи) от z0 до z1: spans = [(u0, u1, клетка|None)],
    промежутки и None — кирпич."""
    a, b = lr(a, b, n)
    L = float(np.linalg.norm(b - a))
    d = (b - a) / L
    u = 0.0
    for i, (u0, u1, name) in enumerate(sorted(spans, key=lambda s: s[0])):
        u0, u1 = max(0.0, u0), min(L, u1)
        if u1 - u0 < 1e-3:
            continue
        if u0 > u + 1e-3:
            brick_quad(g, a + d * u, a + d * u0, n, z0, z1, u0=u)
        if name is None:
            brick_quad(g, a + d * u0, a + d * u1, n, z0, z1, u0=u0)
        else:
            cell_quad(g, name, a + d * u0, a + d * u1, n, z0, z1, win_seed(i, k))
        u = u1
    if L > u + 1e-3:
        brick_quad(g, a + d * u, b, n, z0, z1, u0=u)


def flat(g, m, poly, zf_, up=True, col=(255, 255, 255)):
    """Плоская грань по многоугольнику shapely."""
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
                p0, p1 = r[i], r[(i + 1) % len(r)]
                d = unit(p1 - p0)
                g.quad(m, [v3(p0, z0), v3(p1, z0), v3(p1, z1), v3(p0, z1)], NOUV, lin(col),
                       nref=np.array([d[1], -d[0], 0]))
        flat(g, m, Pp, z1, True, top_col or col)
        if bot_col is not False:
            flat(g, m, Pp, z0, False, bot_col or col)


def box(g, c, u, v, hu, hv, z0, z1, col, top_col=None):
    """Прямоугольная коробка с центром c, полуразмерами hu, hv по осям u, v."""
    pts = [c - u * hu - v * hv, c + u * hu - v * hv, c + u * hu + v * hv, c - u * hu + v * hv]
    slab(g, Polygon(pts), z0, z1, col, top_col, bot_col=False)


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


def railing(g, pts, z, h=1.0):
    """Кованое ограждение по ломаной: полупрозрачная решётка (материал rail) и поручень."""
    pts = [np.asarray(p, float) for p in pts]
    for i in range(len(pts) - 1):
        a, b = pts[i], pts[i + 1]
        g.quad('rail', [v3(a, z), v3(b, z), v3(b, z + h), v3(a, z + h)], NOUV, lin(C_DARK))
        tube(g, v3(a, z + h), v3(b, z + h), 0.05, C_DARK)


# ============================================================================ дом-щипец
def section(g, o, u, v, w, d, f0, nf, kind='g', walls=None, seed=0, attic=True, chim=1, n_win=None,
            fh=FH, balc=True):
    """Секция с двускатной кровлей, конёк вдоль v. Начало o — левый передний угол (если смотреть на фасад v=0
    снаружи… направление u — вдоль переднего фасада); w — ширина (по u), d — глубина (по v).
    walls: {'front': 'win'|'blank', 'back': ..., 'left': ..., 'right': ...}; kind 'g' — кирпич, 'b' — стеклянный
    эркер (утоплен на REC, балконы). Возвращает отметки (карниз, конёк)."""
    walls = dict({'front': 'win', 'back': 'win', 'left': 'blank', 'right': 'blank'}, **(walls or {}))
    rng = np.random.default_rng(seed)
    o, u, v = np.asarray(o, float), unit(u), unit(v)
    if kind == 'b':
        o, d = o + v * REC, d - 2 * REC
    ze = f0 + nf * fh + KNEE
    rise = w / 2 * math.tan(PITCH)
    zr = ze + rise
    C = [o, o + u * w, o + u * w + v * d, o + v * d]          # перед-лево, перед-право, зад-право, зад-лево
    WIN_SEQ[0] += 1
    rows = [(k, f0 + (k - 1) * fh, f0 + k * fh) for k in range(1, nf + 1)]

    def gable_wall(a, b, n, mode, back):
        L = float(np.linalg.norm(b - a))
        zb = gmin(seg_pts(a, b)) - 0.6
        left, right = lr(a, b, n)
        dd = (right - left) / L
        if kind == 'b':
            brick_quad(g, left, right, n, zb, f0)
            for k, z0, z1 in rows:
                cell_quad(g, 'cw%d' % ((k + int(back)) % 2), left, right, n, z0, z1, win_seed(0, k))
            brick_quad(g, left, right, n, ze - KNEE, ze)
            A = GLASSY
            g.tri('glassy', [v3(left, ze), v3(right, ze), v3((left + right) / 2, zr)],
                  [A.uv('ctri', 0, 1), A.uv('ctri', 1, 1), A.uv('ctri', 0.5, 0)], WHITE, seed=win_seed(0, nf + 1),
                  nref=np.array([n[0], n[1], 0.0]))
            if balc:
                for k, z0, z1 in rows[1:]:
                    p0, p1 = left + dd * 0.04, right - dd * 0.04
                    q0, q1 = p0 + n * BD, p1 + n * BD
                    slab(g, Polygon([p0, p1, q1, q0]), z0 - 0.18, z0, (64, 66, 70))
                    railing(g, [p0, q0, q1, p1], z0)
            return
        brick_quad(g, left, right, n, zb, f0)
        if mode == 'win':
            nw = n_win or max(1, int(round(L / 3.3)))
            cx = [L * (i + 0.5) / nw for i in range(nw)]
            for k, z0, z1 in rows:
                sp = []
                for i, c in enumerate(cx):
                    r_ = rng.uniform()
                    nm = ('rd%d' % (i % 2)) if (r_ < 0.1 and k > 1) else 'rw%d' % rng.integers(NRV)
                    sp.append((c - CW / 2, c + CW / 2, nm))
                spans_row(g, left, right, n, z0, z1, sp, k)
        else:
            brick_quad(g, left, right, n, f0, f0 + nf * fh)
        brick_quad(g, left, right, n, f0 + nf * fh, ze)
        brick_tri(g, left, right, n, ze, zr)
        if attic and mode == 'win' and rise > AH + 0.6 and w > 4.5:
            door = rng.uniform() < 0.45
            c = (left + right) / 2
            nm = ('ad%d' if door else 'aw%d') % rng.integers(2)
            za = ze + 0.16
            cell_quad(g, nm, c - dd * AW / 2, c + dd * AW / 2, n, za, za + AH, win_seed(9, nf + 1), off=0.02)
            if door:
                p0, p1 = c - dd * 0.75, c + dd * 0.75
                q0, q1 = p0 + n * 0.55, p1 + n * 0.55
                slab(g, Polygon([p0, p1, q1, q0]), za + 0.12, za + 0.3, (64, 66, 70))
                railing(g, [p0, q0, q1, p1], za + 0.3)

    def eave_wall(a, b, n, mode):
        zb = gmin(seg_pts(a, b)) - 0.6
        left, right = lr(a, b, n)
        L = float(np.linalg.norm(right - left))
        brick_quad(g, left, right, n, zb, f0)
        if mode == 'win' and kind == 'g':
            nw = max(1, int(round(L / 3.3)))
            for k, z0, z1 in rows:
                spans_row(g, left, right, n, z0, z1,
                          [(L * (i + 0.5) / nw - CW / 2, L * (i + 0.5) / nw + CW / 2, 'rw%d' % rng.integers(NRV))
                           for i in range(nw)], k)
            brick_quad(g, left, right, n, f0 + nf * fh, ze)
        else:
            brick_quad(g, left, right, n, f0, ze)

    gable_wall(C[0], C[1], -v, walls['front'], False)
    gable_wall(C[2], C[3], v, walls['back'], True)
    eave_wall(C[3], C[0], -u, walls['left'])
    eave_wall(C[1], C[2], u, walls['right'])

    # кровля: два ската из фальцевого металла, снизу — тёмная подшивка свесов
    zl = ze - OV * math.tan(PITCH)
    for side in (-1, 1):
        ue = w / 2 + side * (w / 2 + OV)
        e0, e1 = o + u * ue - v * OG, o + u * ue + v * (d + OG)
        r0, r1 = o + u * (w / 2) - v * OG, o + u * (w / 2) + v * (d + OG)
        sl = math.hypot(w / 2 + OV, zr - zl)
        nr = np.array([*(u * side * math.sin(PITCH)), math.cos(PITCH)])
        L = d + 2 * OG
        g.quad('roof', [v3(e0, zl), v3(e1, zl), v3(r1, zr), v3(r0, zr)],
               [(0, sl / TR), (L / TR, sl / TR), (L / TR, 0), (0, 0)], WHITE, nref=nr)
        dz = 0.14
        g.quad('trim', [v3(e0, zl - dz), v3(e1, zl - dz), v3(r1, zr - dz), v3(r0, zr - dz)], NOUV, lin(C_DARK),
               nref=-nr)
        for vv, pe, pr in ((-1, e0, r0), (1, e1, r1)):          # торцы ската над щипцами
            g.quad('trim', [v3(pe, zl - dz), v3(pr, zr - dz), v3(pr, zr), v3(pe, zl)], NOUV, lin(C_DARK),
                   nref=np.array([*(v * vv), 0.0]))
        g.quad('trim', [v3(e0, zl - dz), v3(e1, zl - dz), v3(e1, zl), v3(e0, zl)], NOUV, lin(C_DARK),
               nref=np.array([*(u * side), 0.0]))
    tube(g, v3(o + u * (w / 2) - v * OG, zr + 0.04), v3(o + u * (w / 2) + v * (d + OG), zr + 0.04), 0.16, C_METAL)
    # дымники в тёмной металлической обшивке у щипцов (фото 1, 4)
    if kind == 'g':
        for j in range(chim):
            vc = d * (0.18 if j == 0 else 0.8)
            uc = w / 2 + (0.9 if (seed + j) % 2 else -0.9)
            zroof = ze + (w / 2 - abs(uc - w / 2)) * math.tan(PITCH)
            cc = o + u * uc + v * vc
            box(g, cc, u, v, 0.42, 0.55, zroof - 0.6, zr + 1.1, (66, 68, 72), top_col=(40, 40, 42))
    return ze, zr


# ============================================================================ «Амстердам»: раскладка секций
# северный фасад с запада на восток после башни: (тип, ширина, +этажей); фото 1 (справа налево) и 4
N_SEQ = [('g', 7.0, 0), ('b', 3.3, 0), ('g', 7.0, 0), ('g', 7.0, 0), ('b', 3.3, 0), ('g', 8.0, 1), ('g', 7.0, 0),
         ('b', 3.4, 0), ('g', 8.0, 1), ('g', 7.4, 1), ('b', 3.3, 0), ('g', None, 0)]
# западный фасад с севера на юг после башни (фото 4): эркер, два щипца с балконами в чердаке, эркер, щипцы
W_SEQ = [('b', 3.3, 0), ('g', 6.7, 0), ('g', 6.7, 0), ('b', 3.3, 0), ('g', 6.5, 0), ('g', None, 0)]
PROJ = [0.0, 0.3, 0.0, 0.0, 0.3, 0.0, 0.3, 0.0, 0.0, 0.3, 0.0, 0.0]   # лёгкий вынос щипцов из плоскости фасада
TW0, TW1 = -0.45, 7.1        # башня по s и по t (выступает из обоих фасадов)
TWH = 7                      # этажей башни (над цоколем)
SPIRE = 9.6                  # высота шпиля (чуть больше ширины башни, фото 1, 4)


def build_main(g):
    tops = []
    s = TW1
    for i, (kind, w, extra) in enumerate(N_SEQ):
        w = w if w is not None else SL - s
        p = PROJ[i % len(PROJ)] if kind == 'g' else 0.0
        walls = {'right': 'blank'}
        tops.append(section(g, XY(s, -p), EA, EB, w, WL + p, F0, NF + extra, kind,
                            walls, seed=10 + i, chim=2 if w > 7.5 else 1))
        s += w
    t = TW1
    for i, (kind, w, extra) in enumerate(W_SEQ):
        w = w if w is not None else TL - t
        t1 = t + w
        span = 8.4 if t1 < WL + 0.5 else WS                    # в углу — короткие кровли к северным щипцам
        last = i == len(W_SEQ) - 1
        p = 0.3 if (kind == 'g' and i % 2) else 0.0
        walls = {'back': 'win' if span == WS else 'blank', 'right': 'win' if last else 'blank'}
        # конёк — с запада на восток: u — на юг вдоль западного фасада, v — на восток
        tops.append(section(g, XY(-p, t), EB, EA, w, span + p, F0, NF + extra, kind, walls, seed=40 + i,
                            chim=1))
        t = t1
    build_tower(g)
    return tops


def build_tower(g):
    """Квадратная башня на северо-западном углу: окно в ряд на каждой грани, карниз, крутой шпиль (фото 1, 4)."""
    c = XY((TW0 + TW1) / 2, (TW0 + TW1) / 2)
    h = (TW1 - TW0) / 2
    zt = F0 + TWH * FH + 2.4      # над верхним рядом окон — глухой пояс (фото 4)
    WIN_SEQ[0] += 1
    rng = np.random.default_rng(77)
    for n in (-EA, EA, -EB, EB):
        e = np.array([-n[1], n[0]])
        a, b = c + n * h - e * h, c + n * h + e * h
        zb = gmin(seg_pts(a, b)) - 0.6
        left, right = lr(a, b, n)
        L = 2 * h
        brick_quad(g, left, right, n, zb, F0)
        for k in range(1, TWH + 1):
            spans_row(g, left, right, n, F0 + (k - 1) * FH, F0 + k * FH,
                      [(L / 2 - CW / 2, L / 2 + CW / 2, 'rw%d' % rng.integers(NRV))], k)
        brick_quad(g, left, right, n, F0 + TWH * FH, zt)
    # карниз и шпиль
    sq = Polygon([c - EA * (h + 0.3) - EB * (h + 0.3), c + EA * (h + 0.3) - EB * (h + 0.3),
                  c + EA * (h + 0.3) + EB * (h + 0.3), c - EA * (h + 0.3) + EB * (h + 0.3)])
    slab(g, sq, zt, zt + 0.32, C_DARK)
    hb = h + 0.45
    base = [c - EA * hb - EB * hb, c + EA * hb - EB * hb, c + EA * hb + EB * hb, c - EA * hb + EB * hb]
    z0 = zt + 0.32
    apex = v3(c, z0 + SPIRE)
    kick = 0.7                                                # подлом у основания шпиля
    mid = [c + (p - c) * 0.8 for p in base]
    zk = z0 + kick
    for i in range(4):
        p0, p1 = base[i], base[(i + 1) % 4]
        m0, m1 = mid[i], mid[(i + 1) % 4]
        nr = np.array([*unit((p0 + p1) / 2 - c), 0.4])
        g.quad('roof', [v3(p0, z0), v3(p1, z0), v3(m1, zk), v3(m0, zk)],
               [(0, 1.2 / TR), (2 * hb / TR, 1.2 / TR), (2 * hb * 0.9 / TR, 0), (0.1 * 2 * hb / TR, 0)], WHITE,
               nref=nr)
        sl = math.hypot(hb * 0.8, SPIRE - kick)
        g.tri('roof', [v3(m0, zk), v3(m1, zk), apex], [(0, sl / TR), (2 * hb * 0.8 / TR, sl / TR), (hb * 0.8 / TR, 0)],
              WHITE, nref=np.array([*unit((m0 + m1) / 2 - c), 0.2]))
    tube(g, apex - np.array([0, 0, 0.3]), apex + np.array([0, 0, 1.6]), 0.08, C_DARK)
    box(g, c, EA, EB, 0.12, 0.12, apex[2] + 0.5, apex[2] + 0.75, C_DARK)
    return zt + 0.32 + SPIRE + 1.6


# ============================================================================ «Амстердам 2»
_A2 = loc(SITE['parts']['A2']['pts'])[:-1]
_i2 = int(np.argmax(_A2[:, 1]))
A2_NW = _A2[_i2]
_nb2 = [_A2[(_i2 - 1) % 4], _A2[(_i2 + 1) % 4]]
A2_NE = max(_nb2, key=lambda p: np.linalg.norm(p - A2_NW))
A2_SW = min(_nb2, key=lambda p: np.linalg.norm(p - A2_NW))
EA2, EB2 = unit(A2_NE - A2_NW), unit(A2_SW - A2_NW)
A2L, A2D = float(np.linalg.norm(A2_NE - A2_NW)), float(np.linalg.norm(A2_SW - A2_NW))
A2_SEQ = [('g', 7.0), ('b', 3.3), ('g', 7.2), ('g', 7.0), ('b', 3.3), ('g', 7.4), ('g', 7.0), ('b', 3.3),
          ('g', 7.0), ('g', None)]


def build_a2(g):
    """Ряд домов-щипцов выше по склону (фото 6): 3 этажа + мансарда, дома ступенями по рельефу."""
    s, tops = 0.0, []
    for i, (kind, w) in enumerate(A2_SEQ):
        w = w if w is not None else A2L - s
        a, b = A2_NW + EA2 * s, A2_NW + EA2 * (s + w)
        f0 = q(gmin(seg_pts(a, b)) + SOC2)
        p = 0.3 if (kind == 'g' and i % 3 == 2) else 0.0
        walls = {'left': 'win' if i == 0 else 'blank', 'right': 'win' if i == len(A2_SEQ) - 1 else 'blank'}
        tops.append((f0,) + section(g, A2_NW + EA2 * s - EB2 * p, EA2, EB2, w, A2D + p, f0, NF2, kind, walls,
                                    seed=60 + i, chim=1))
        s += w
    return tops


# ============================================================================ подиум (офисы, набережная 53)
_PP = Polygon(loc(SITE['parts']['POD']['pts']))
_PP = orient(_PP.simplify(0.05), 1.0)
PR = np.array(_PP.exterior.coords)[:-1]
_north = [i for i in range(len(PR)) if unit(PR[(i + 1) % len(PR)] - PR[i])[0] < -0.5]   # рёбра фасада на север
PF0 = q(min(gmin(seg_pts(PR[i], PR[(i + 1) % len(PR)])) for i in _north) + 0.1)
PZR = PF0 + PG1 + 2 * PG2                  # кровля подиума
PZP = PZR + PAR                            # верх парапета


def pod_edges():
    for i in range(len(PR)):
        a, b = PR[i], PR[(i + 1) % len(PR)]
        d = unit(b - a)
        yield i, a, b, np.array([d[1], -d[0]]), float(np.linalg.norm(b - a))


def build_podium(g):
    """Три этажа: стены по контуру OSM, на длинных рёбрах — стеклянные вставки через ~20 м, над северными
    вставками — стеклянные павильоны на кровле; в западном крыле сквозной проезд (фото 2, 5)."""
    rows = [(1, PF0, PF0 + PG1, 'pg'), (2, PF0 + PG1, PF0 + PG1 + PG2, 'pn'), (3, PF0 + PG1 + PG2, PZR, 'pw')]
    arch_edge = max((e for e in pod_edges() if e[3][1] > 0.8 and e[3][0] < -0.1), key=lambda e: e[4])[0]
    pav = []
    for i, a, b, n, L in pod_edges():
        WIN_SEQ[0] += 1
        zb = gmin(seg_pts(a, b)) - 0.6
        nj = int(L // 20) if L >= 24 else 0
        joints = [L * (j + 1) / (nj + 1) for j in range(nj)]
        arch = (joints[0] + joints[1]) / 2 if (i == arch_edge and nj >= 2) else None
        brick_quad(g, a, b, n, zb, PF0)
        cuts = [0.0] + sum([[c - JW / 2, c + JW / 2] for c in joints], []) + [L]
        blocks = [(cuts[2 * k], cuts[2 * k + 1]) for k in range(len(cuts) // 2)]
        for k, z0, z1, pre in rows:
            sp = [(c - JW / 2, c + JW / 2, 'pj1' if k == 1 else 'pj2') for c in joints]
            hole = arch is not None and k < 3
            for u0, u1 in blocks:
                segs = [(u0, u1)]
                if hole and u0 < arch < u1:
                    segs = [(u0, arch - ARW / 2), (arch + ARW / 2, u1)]
                for s0, s1 in segs:
                    if s1 - s0 < 1.6:
                        continue
                    cw = PWW if pre == 'pw' else PNW
                    nc = max(1, int(round((s1 - s0 - 0.6) / cw)))
                    m0 = (s1 - s0 - nc * cw) / 2
                    for c in range(nc):
                        sp.append((s0 + m0 + c * cw, s0 + m0 + (c + 1) * cw, '%s%d' % (pre, (c + k) % 2)))
            if hole:
                _row_hole(g, a, b, n, z0, z1, sp, k, arch - ARW / 2, arch + ARW / 2)
            else:
                spans_row(g, a, b, n, z0, z1, sp, k)
        if arch is not None:                                   # проезд — одна клетка на два этажа
            spans_row(g, a, b, n, PF0, PF0 + PG1 + PG2, [(arch - ARW / 2, arch + ARW / 2, 'arch')], 9)
        brick_quad(g, a, b, n, PZR, PZP)                       # парапет
        for c in joints:
            if n[1] > 0.5:
                pav.append((a + (b - a) / L * c, n, unit(b - a)))
    # кровля, внутренняя грань парапета, покрытие парапета
    inner = _PP.buffer(-0.35, join_style=2)
    flat(g, 'trim', inner, PZR, True, (104, 106, 108))
    r = np.array(orient(inner, 1.0).exterior.coords)[:-1]
    for i in range(len(r)):
        p0, p1 = r[i], r[(i + 1) % len(r)]
        d = unit(p1 - p0)
        brick_quad(g, p0, p1, -np.array([d[1], -d[0]]), PZR, PZP)
    flat(g, 'trim', _PP.difference(inner), PZP, True, (150, 148, 144))
    # павильоны над стеклянными вставками (фото 2, 5)
    WIN_SEQ[0] += 1
    taken = []
    for j, (p, n, e) in enumerate(pav):
        c = p - n * 4.6
        hu, hv = 2.0 * PVW / 2 + 0.2, 4.0
        pg = Polygon([c - e * hu - n * hv, c + e * hu - n * hv, c + e * hu + n * hv, c - e * hu + n * hv])
        if not inner.buffer(-0.2).contains(pg):
            continue
        taken.append(pg)
        cs = [c - e * hu + n * hv, c + e * hu + n * hv, c + e * hu - n * hv, c - e * hu - n * hv]
        for k in range(4):
            a, b = cs[k], cs[(k + 1) % 4]
            nn = unit((a + b) / 2 - c)
            L = float(np.linalg.norm(b - a))
            nc = max(1, int(round(L / PVW)))
            spans_row(g, a, b, nn, PZR, PZR + PVH, [(L * x / nc, L * (x + 1) / nc, 'pv') for x in range(nc)], j)
        slab(g, pg.buffer(0.15, join_style=2), PZR + PVH, PZR + PVH + 0.22, C_STEEL, top_col=(122, 134, 146), bot_col=False)
    # вентиляционное оборудование на кровле (фото 4, 5 — по всей кровле, расстановка условная)
    rng = np.random.default_rng(5)
    free = inner.buffer(-2.5)
    placed = 0
    while placed < 26:
        x, y = rng.uniform(free.bounds[0], free.bounds[2]), rng.uniform(free.bounds[1], free.bounds[3])
        pt = Point(x, y)
        if not free.contains(pt) or any(t.buffer(1.5).contains(pt) for t in taken):
            continue
        e = unit(PR[(arch_edge + 1) % len(PR)] - PR[arch_edge]) if rng.uniform() < 0.5 else unit(PR[_north[0] + 1] - PR[_north[0]])
        nn = np.array([-e[1], e[0]])
        hu, hv, hh = rng.uniform(0.5, 1.4), rng.uniform(0.5, 1.0), rng.uniform(0.9, 1.8)
        box(g, np.array([x, y]), e, nn, hu, hv, PZR, PZR + hh, (168, 170, 172), top_col=(142, 144, 146))
        taken.append(pt.buffer(max(hu, hv)))
        placed += 1


def _row_hole(g, a, b, n, z0, z1, sp, k, h0, h1):
    """Ряд стены с пропуском h0..h1 (там клетка на несколько рядов): строится двумя кусками."""
    left, right = lr(a, b, n)
    L = float(np.linalg.norm(right - left))
    d = (right - left) / L
    spans_row(g, left, left + d * h0, n, z0, z1, [x for x in sp if x[1] <= h0 + 1e-6], k)
    spans_row(g, left + d * h1, right, n, z0, z1, [(x[0] - h1, x[1] - h1, x[2]) for x in sp if x[0] >= h1 - 1e-6], k)


# ============================================================================ рельеф
def build_ground(g):
    """Рельеф вокруг (для отдельного просмотра; на карте узел Ground скрывается). Шаг 4 м."""
    xs = _T['x0'] + np.arange(_TH.shape[1]) * _T['step'] - OX
    ys = _T['y0'] + np.arange(_TH.shape[0]) * _T['step'] - OY
    Z = _TH - OZ - 0.03
    col = lin((118, 128, 98))
    for j in range(0, len(ys) - 2, 2):
        for i in range(0, len(xs) - 2, 2):
            Pq = [(xs[i], ys[j], Z[j, i]), (xs[i + 2], ys[j], Z[j, i + 2]), (xs[i + 2], ys[j + 2], Z[j + 2, i + 2]),
                  (xs[i], ys[j + 2], Z[j + 2, i])]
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
    'facade': dict(atlas=FACADE, rough=0.85, metal=0.0),
    'glassy': dict(atlas=GLASSY, rough=0.25, metal=0.4),
    'brick': dict(tile='brick', rough=0.9, metal=0.0),
    'roof': dict(tile='roof', rough=0.45, metal=0.55),
    'trim': dict(color=(255, 255, 255), rough=0.7, metal=0.0, vcol=True),
    'rail': dict(color=(255, 255, 255), rough=0.5, metal=0.5, vcol=True, alpha=0.55),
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
        if 'atlas' in d or 'tile' in d:
            img = d['atlas'].img if 'atlas' in d else TILES[d['tile']]
            buf = io.BytesIO()
            img.save(buf, 'JPEG', quality=90, optimize=True)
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
    gltf = {"asset": {"version": "2.0", "generator": "build_amsterdam.py"},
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
    build_atlases()
    order = [NODE, NODE2, NODEP, 'Ground']
    groups = {k: Group(k) for k in order}
    tops = build_main(groups[NODE])
    tops2 = build_a2(groups[NODE2])
    build_podium(groups[NODEP])
    build_ground(groups['Ground'])
    size = write_glb([groups[k] for k in order], OUT, {
        "units": "m", "up": "Y", "north": "-Z",
        "origin": "центр контура OSM way/151360605 и минимальная отметка рельефа под его вершинами (см. site.json)",
        "site_origin_scene_m": SITE['origin'],
        "optional": "Ground — рельеф участка из site.json, для отдельного просмотра; на карте скрыт",
        "night": {"window_uv": night_rects(), "window_kind": "res", "window_attr": True},
    })
    z1, z2, zp = zmax(groups[NODE]), zmax(groups[NODE2]), zmax(groups[NODEP])
    b2 = min(t[0] for t in tops2) - SOC2
    print('%s: %.0f KB; треугольников: %s; атласы: facade %dx%d, glassy %dx%d; окон в атласах: %s' % (
        OUT.name, size / 1024, {k: groups[k].ntris() for k in order}, FACADE.W, FACADE.H, GLASSY.W, GLASSY.H,
        {k: len(v) for k, v in night_rects().items()}))
    print('«Амстердам»: %.1f × %.1f и %.1f × %.1f м; пол 1-го эт. %.2f, карниз %.1f, коньки до %.1f, шпиль %.1f м '
          'над z0 (рельеф под контуром %.2f..%.2f)' % (SL, WL, TL, WS, F0, F0 + NF * FH + KNEE,
                                                        max(t[1] for t in tops), z1, gmin(_FP), gmax(_FP)))
    print('«Амстердам 2»: %.1f × %.1f м; полы 1-го эт. %s; верх %.1f над z0 (%.1f над низом)' % (
        A2L, A2D, ' '.join('%.2f' % t[0] for t in tops2), z2, z2 - b2))
    print('подиум: пол %.2f, кровля %.2f, парапет %.2f над z0 (верх с павильонами %.1f, %.1f над полом)' % (
        PF0, PZR, PZP, zp, zp - PF0))
    if '--textures' in sys.argv:
        (HERE / 'preview').mkdir(exist_ok=True)
        FACADE.img.save(HERE / 'preview' / 'atlas_facade.jpg', quality=90)
        GLASSY.img.save(HERE / 'preview' / 'atlas_glassy.jpg', quality=90)
        for k, im in TILES.items():
            im.save(HERE / 'preview' / ('tile_%s.jpg' % k), quality=90)


if __name__ == '__main__':
    main()
