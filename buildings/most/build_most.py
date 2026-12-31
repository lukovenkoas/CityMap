"""
Генератор 3D-модели комплекса «Мост-Сити» (вул. Королеви Єлизавети ІІ, 2, Дніпро): ТРЦ «Мост-Сіті центр» со
стеклянной пирамидой и кубом «МОСТ» на крыше и две круглые башни на кольцевых паркингах — южная (бизнес-центр
с вывеской «РАДАБАНК») и северная (ЖК «Мост-сіті»).

Запуск:  python build_most.py   ->  most.glb (glTF 2.0, метры, Y вверх, текстуры внутри)
         --textures  дополнительно сохраняет атласы в preview/
Нужны: numpy, pillow, shapely, mapbox_earcut. Данные карты — только site.json (см. extract_site.py).

Координаты при построении — как у карты: x восток, y север, z вверх; начало — центр контура ТРЦ (way/1331908773),
z = 0 — минимальная отметка рельефа под ним. Экспорт (x, y, z) -> (x, z, -y).

План (OSM): ТРЦ — трапеция ~135 × 200 м между улицами Харківська (запад), Королеви Єлизавети ІІ (юг) и Михайла
Коцюбинського (восток), разбит на 12 частей building:part по этажности (6/7/8 эт.); западный и южный фасады —
«пилой» уступов по 4–8 м. На юго-западном углу — консоль (min_level 2) над главным входом на двух колоннах, во
дворе с востока — проезд с мостиком над ним (5 эт., min_level 2). На крыше — восьмиугольная стеклянная пирамида
(roof:shape=pyramidal, roof:material=glass) и куб «МОСТ» (11 эт.). Башни — круги Ø 36.7 и 38.4 м у северного и
юго-восточного углов, у каждой — квадратное ядро-«пластина» 9 × 9 м (28 эт.).

Что по фото (buildings/most/*.jpg|png|webp):
  * фасады ТРЦ — светлые серо-бежевые каменные плиты, низ на два этажа — тёмно-серый кирпич; по улицам —
    витрины магазинов с вывесками, выступающие короба рекламных щитов, вертикальные «плавники» из зеленоватого
    стекла («вид с запада», «вид с юга»);
  * юго-западный угол («вид с юго-запада 3») — консоль над утопленным входом с колонной, на южной грани
    огромные белые буквы «МОСТ» и «СИТИ ЦЕНТР», на западной — стеклянный витраж с вывеской ресторана;
  * северный фасад («вид с севера») — ленты окон, вывески магазинов на облицовке, тёмный первый этаж;
  * восточный корпус — открытый верхний этаж паркинга, ряд щитов, скруглённый мостик в ребристом металле
    («вид с юго-востока», «1»); на его крыше — открытая парковка («вид сверху»);
  * пирамида — белая решётка со стеклом, на ней куб из ребристого металла с буквами «МОСТ» и «СИТИ ЦЕНТР»
    и рамой с прожекторами наверху («крыша»);
  * башни — нижние этажи паркинга: белые скруглённые кольца-пояса с тёмными проёмами, над ними технический
    пояс с щелями и стеклянные этажи с серебристыми поясами; квадратная «пластина» ядра выше крыши. Южная —
    барабан с вывеской «РАДАБАНК» наверху, северная — решётчатая корона и колонна круглых балконов.
Оценки (нет в OSM и чертежей): высота этажа ТРЦ 3.8 м (этажность — OSM), отметка пола ТРЦ — средняя по
периметру (рельеф идёт под уклон ~5 м с юга на север), состав колец и этажей башен (счёт по фото), высоты башен
(северная — крыша ~99 м по открытым источникам, южная ~82 м по фото), расположение витрин и щитов, тексты щитов.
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
from shapely.geometry import Point, Polygon, box
from shapely.geometry.polygon import orient
from shapely.ops import unary_union

HERE = Path(__file__).parent
OUT = HERE / 'most.glb'
SITE = json.loads((HERE / 'site.json').read_text(encoding='utf-8'))
OX, OY, OZ = SITE['origin']['x'], SITE['origin']['y'], SITE['origin']['z']
_O = np.array([OX, OY])
ROOT = 'Most_City'
FONT_B = 'C:/Windows/Fonts/arialbd.ttf'
FONT_R = 'C:/Windows/Fonts/arial.ttf'

# ---- высоты и ритм (оценка; этажность частей — OSM)
LH = 3.8                     # этаж ТРЦ
PAR = 0.9                    # парапет
ZB = -1.5                    # низ стен (под землёй; рельеф под контуром 0..~6 м)
BRICK_H = 9.2                # кирпичный низ фасадов над землёй (фото «вид с запада», «вид с юга»)
BOX_H = 8.5                  # куб «МОСТ» (верх — 11 эт. OSM, высота по фото «крыша»)
PYR_K = None                 # масштаб верхнего кольца пирамиды (подбирается под куб)

TOWER = {
    # gf — первый этаж, nr × rh — кольца паркинга, tech — технический пояс, nf × fh — стеклянные этажи,
    # top — венчание над последним этажом; core — превышение «пластины» ядра над крышей
    'north': dict(node='Tower_North', gf=5.0, nr=5, rh=3.2, tech=3.0, nf=20, fh=3.6, top=3.0, core=2.0,
                  crown='lattice', crown_h=5.5, balcony_az=25.0, glass='n'),
    'south': dict(node='Tower_South', gf=5.0, nr=6, rh=3.1, tech=3.4, nf=12, fh=3.8, top=9.4, core=3.5,
                  crown='drum', fin_az=255.0, glass='s'),
}
R_GLASS = 1.6                # стеклянный ствол уже колец паркинга (фото «вид с юго-востока»)
SEG = 1.6                    # длина сегмента окружности башни (≈ ширина панели витража)

STONE = (196, 189, 178)       # облицовка ТРЦ (фото «вид с юго-запада 3», «вид с запада»)
STONE_J = (150, 144, 136)
BRICK = (104, 104, 107)       # тёмно-серый кирпич низа
SILVER = (208, 210, 212)      # кольца и пояса башен
SILVER_D = (150, 153, 158)
ALU = (120, 124, 128)         # рамы витрин
DARK = (52, 54, 58)
GREEN_GL = (158, 186, 176)    # стеклянные «плавники» (фото «вид с запада»)
ROOF = (146, 146, 144)
ASPHALT = (86, 88, 90)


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


def mul(c, k):
    return tuple(min(255, x * k) for x in c)


def site_poly(pts):
    return orient(Polygon(np.array(pts) - _O), 1.0)


# ============================================================================ рельеф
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


MALL = site_poly(SITE['footprint'])


def _zref():
    """Отметка пола ТРЦ: медиана рельефа в 2 м снаружи периметра (внутри контура DSM «видит» крышу)."""
    ring = MALL.exterior
    hs = []
    for d in np.arange(0, ring.length, 2.0):
        p = ring.interpolate(d)
        q = ring.interpolate(min(d + 0.5, ring.length))
        t = unit([q.x - p.x, q.y - p.y])
        n = np.array([t[1], -t[0]])
        hs.append(float(ground(p.x + n[0] * 2, p.y + n[1] * 2)))
    return float(np.median(hs))


ZREF = _zref()

# ============================================================================ текстуры
PPM = 64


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


def font(size, bold=True):
    return ImageFont.truetype(FONT_B if bold else FONT_R, max(6, int(size)))


def text_fit(im, rect, text, fill, bold=True, maxh=None, spacing=0):
    """Текст по центру прямоугольника rect = (x0, y0, x1, y1), подогнанный по ширине и высоте."""
    d = ImageDraw.Draw(im)
    x0, y0, x1, y1 = rect
    W_, H_ = x1 - x0, y1 - y0
    s = int(maxh or H_)
    while s > 6:
        f = font(s, bold)
        if spacing:
            w = sum(d.textlength(ch, font=f) for ch in text) + spacing * s * (len(text) - 1)
        else:
            w = d.textlength(text, font=f)
        bb = d.textbbox((0, 0), text, font=f)
        if w <= W_ and bb[3] - bb[1] <= H_:
            break
        s -= 1
    f = font(s, bold)
    bb = d.textbbox((0, 0), text, font=f)
    th = bb[3] - bb[1]
    y = y0 + (H_ - th) / 2 - bb[1]
    if spacing:
        w = sum(d.textlength(ch, font=f) for ch in text) + spacing * s * (len(text) - 1)
        x = x0 + (W_ - w) / 2
        for ch in text:
            d.text((x, y), ch, font=f, fill=fill)
            x += d.textlength(ch, font=f) + spacing * s
    else:
        w = d.textlength(text, font=f)
        d.text((x0 + (W_ - w) / 2, y), text, font=f, fill=fill)
    return s


def sky_glass(h, w, seed, kind='sky', top=(170, 188, 208), bot=(82, 98, 122)):
    """Отражающее стекло (небо), тёмная комната, тёплый свет или жалюзи."""
    rng = np.random.default_rng(seed)
    t = np.linspace(0, 1, max(h, 1))[:, None, None]
    a = np.array(top) * (1 - t) + np.array(bot) * t
    a = np.broadcast_to(a, (h, w, 3)).astype(np.float32).copy()
    a *= (1 + 0.10 * np.sin(np.arange(w) / max(w, 1) * 2.2 + rng.random() * 6))[None, :, None]
    a *= (1 + 0.06 * np.sin(np.arange(h) / max(h, 1) * 3.0 + rng.random() * 6))[:, None, None]
    if kind == 'dark':
        a = a * 0.75 + np.array([40, 46, 58]) * 0.25
    elif kind == 'warm':
        a = a * 0.6 + np.array([214, 180, 128]) * 0.4
    elif kind == 'blind':
        yy = np.arange(h)[:, None]
        sl = 0.85 + 0.15 * ((yy % 5) < 3)
        m = (yy < h * rng.uniform(0.3, 0.8))
        a = np.where(m[..., None], a * 0.35 + np.array([206, 200, 188]) * sl[..., None] * 0.65, a)
    return a


# ---- тайлящиеся
TILE = {'stone': (9.6, 6.0), 'brick': (2.4, 1.2)}
STONE_PPM = 100
PANEL = (1.2, 0.75)          # плита облицовки (фото «вид с запада»)


def stone_tile():
    """Облицовка ТРЦ: плиты 1.2 × 0.75 м, швы, разброс тона."""
    wm, hm = TILE['stone']
    W_, H_ = px(wm, STONE_PPM), px(hm, STONE_PPM)
    tw, th = PANEL
    x = (np.arange(W_) + 0.5) / STONE_PPM
    y = (np.arange(H_) + 0.5) / STONE_PPM            # от верха тайла вниз
    ci = np.floor(x / tw).astype(int)
    ri = np.floor(y / th).astype(int)
    tone = np.array([[hash2(i, j, 5) for i in ci] for j in ri], np.float32)
    a = np.ones((H_, W_, 3), np.float32) * np.array(STONE, np.float32)
    a *= (0.975 + 0.045 * tone)[..., None]
    a *= (1 + 0.025 * noise(W_, H_, 60, 5) + 0.006 * noise(W_, H_, 8, 6))[..., None]
    rng = np.random.default_rng(5)
    a *= (1 + 0.04 * (rng.random((H_, W_)) - 0.5))[..., None]
    jx = ((x % tw) < 0.014) | ((x % tw) > tw - 0.006)
    jy = ((y % th) < 0.014) | ((y % th) > th - 0.006)
    a[:, jx] = a[:, jx] * 0.35 + np.array(STONE_J) * 0.65
    a[jy, :] = a[jy, :] * 0.35 + np.array(STONE_J) * 0.65
    return a


def brick_tile():
    """Тёмно-серый кирпич 0.25 × 0.065 м, ложковая перевязка."""
    wm, hm = TILE['brick']
    ppm = 200
    W_, H_ = px(wm, ppm), px(hm, ppm)
    bw, bh = 0.25, 0.075
    x = (np.arange(W_) + 0.5) / ppm
    y = (np.arange(H_) + 0.5) / ppm
    ri = np.floor(y / bh).astype(int)
    a = np.ones((H_, W_, 3), np.float32) * np.array(BRICK, np.float32)
    shift = (ri % 2) * bw / 2
    xx = (x[None, :] + shift[:, None])
    ci = np.floor(xx / bw).astype(int)
    tone = np.vectorize(lambda i, j: hash2(i, j, 9))(ci, ri[:, None] + 0 * ci).astype(np.float32)
    a *= (0.88 + 0.22 * tone)[..., None]
    a *= (1 + 0.05 * noise(W_, H_, 30, 9))[..., None]
    mj = ((xx % bw) < 0.011) | (((y % bh) < 0.011)[:, None])
    a[mj] = np.array((138, 138, 136), np.float32)
    return a


STONE_ARR = None


def stone_patch(w, h, ppm):
    """Облицовка для клетки атласа. Клетка ставится по сетке плит (края — по швам), поэтому рисунок берётся с
    начала тайла: тон соседних плит на краю может не совпасть, но шов скрывает границу."""
    tw, th = TILE['stone']
    Hs, Ws = STONE_ARR.shape[:2]
    W_, H_ = px(w, ppm), px(h, ppm)
    s = (np.arange(W_) + 0.5) / ppm
    z = -(np.arange(H_) + 0.5) / ppm                # от верха клетки вниз
    cols = (np.floor((s / tw % 1) * Ws)).astype(int) % Ws
    rows = (np.floor((-z / th % 1) * Hs)).astype(int) % Hs
    return STONE_ARR[rows][:, cols].copy()


# ---- клетки «стекла»
def tw_cell(kind, v, seed):
    """Панель витража башни шириной SEG на этаж: внизу серебристый пояс, выше стекло с фрамугой."""
    fh = TOWER['north' if kind == 'n' else 'south']['fh']
    sp = 0.75 if kind == 'n' else 0.55
    W_, H_ = px(SEG), px(fh)
    a = np.ones((H_, W_, 3), np.float32) * np.array(SILVER, np.float32)
    a *= (1 + 0.03 * noise(W_, H_, 4, seed))[..., None]
    ys = H_ - px(sp)
    kinds = ['sky', 'sky', 'sky', 'blind', 'sky', 'dark'] if kind == 'n' else ['sky', 'sky', 'sky', 'sky', 'blind', 'dark']
    k = kinds[v % len(kinds)]
    top, bot = ((150, 172, 200), (64, 82, 110)) if kind == 'n' else ((164, 182, 204), (76, 92, 116))
    f = 3
    tr = px(0.75)
    a[f:tr - 1, f:W_ - f] = sky_glass(tr - 1 - f, W_ - 2 * f, seed, k, top, bot) * 0.92
    a[tr + 1:ys - 1, f:W_ - f] = sky_glass(ys - tr - 2, W_ - 2 * f, seed + 1, k, top, bot)
    a[:, :2] = SILVER_D
    a[:, W_ - 2:] = SILVER_D
    a[ys:ys + 2] = SILVER_D
    return to_img(a)


def shop_cell(v, seed):
    """Витрина магазина 5 × 4 м: алюминиевые рамы, освещённый зал, дверь."""
    W_, H_ = px(5.0), px(4.0)
    a = np.ones((H_, W_, 3), np.float32) * np.array(ALU, np.float32)
    rng = np.random.default_rng(seed)
    inner = np.array([(230, 214, 186), (226, 226, 220), (214, 196, 170), (236, 222, 200)][v % 4], np.float32)
    g = sky_glass(H_ - 8, W_ - 8, seed, 'sky', (150, 162, 172), (96, 104, 112)) * 0.45 + inner * 0.55
    # товар и манекены — мягкие пятна в нижней половине
    yy, xx = np.mgrid[0:H_ - 8, 0:W_ - 8]
    for _ in range(6):
        cx, cy = rng.integers(10, W_ - 18), rng.integers(H_ // 2, H_ - 20)
        rx, ry = rng.integers(10, 26), rng.integers(14, 40)
        m = ((xx - cx) / rx) ** 2 + ((yy - cy) / ry) ** 2 < 1
        col = np.array([rng.integers(80, 210) for _ in range(3)], np.float32)
        g[m] = g[m] * 0.55 + col * 0.45
    g[:px(0.5)] *= 0.8
    a[4:H_ - 4, 4:W_ - 4] = g
    for x in (W_ // 3, 2 * W_ // 3):
        a[:, x - 2:x + 2] = ALU
    a[px(1.0):px(1.0) + 3] = ALU                     # фрамуга
    if v % 2 == 0:                                   # дверь
        x0, x1 = W_ // 3 + 2, 2 * W_ // 3 - 2
        a[px(1.6):, x0:x1] = a[px(1.6):, x0:x1] * 0.7
        a[px(1.6):, (x0 + x1) // 2 - 1:(x0 + x1) // 2 + 1] = ALU
    return to_img(a)


def lobby_cell():
    """Тёмное остекление входной группы 6 × 5 м с дверями внизу."""
    W_, H_ = px(6.0), px(5.0)
    a = sky_glass(H_, W_, 31, 'dark', (120, 130, 142), (40, 44, 52))
    for x in range(0, W_, px(1.5)):
        a[:, x:x + 3] = DARK
    a[px(1.8):px(1.8) + 3] = DARK
    a[px(2.4):, px(2.2):px(3.8)] = a[px(2.4):, px(2.2):px(3.8)] * 0.6 + np.array([200, 176, 130]) * 0.4
    a[:, :3] = DARK
    a[:3] = DARK
    return to_img(a)


def ribbon_cell():
    """Лента окон 3 × 2.2 м: тёмно-синее стекло, импосты через 1.5 м."""
    W_, H_ = px(3.0), px(2.2)
    a = sky_glass(H_, W_, 41, 'sky', (120, 140, 166), (52, 64, 84))
    for x in (0, W_ // 2):
        a[:, x:x + 3] = ALU
    a[:3] = ALU
    a[H_ - 3:] = ALU
    a[px(0.7):px(0.7) + 2] = ALU
    return to_img(a)


def curtain_cell(v):
    """Витраж консоли 2 × 3.8 м: зеленоватое стекло, вертикальные импосты (фото «вид с юго-запада 3»)."""
    W_, H_ = px(2.0), px(3.8)
    a = sky_glass(H_, W_, 50 + v, 'sky' if v else 'dark', (176, 196, 196), (96, 116, 118))
    a[:, :3] = SILVER_D
    a[:, W_ // 2 - 1:W_ // 2 + 1] = SILVER_D
    a[H_ - 4:] = SILVER_D
    return to_img(a)


def pyr_cell():
    """Стекло пирамиды: голубоватые панели в белой решётке (фото «крыша»)."""
    W_ = H_ = 512
    a = sky_glass(H_, W_, 61, 'sky', (172, 196, 222), (104, 130, 162))
    n = 10
    for k in range(n + 1):
        p = int(k * (W_ - 6) / n)
        a[:, p:p + 6] = (236, 238, 238)
        a[p:p + 6, :] = (236, 238, 238)
    return to_img(a)


def tdoor_cell():
    """Остекление вестибюля башни 3 × 5 м."""
    W_, H_ = px(3.0), px(5.0)
    a = sky_glass(H_, W_, 71, 'dark', (130, 140, 150), (44, 48, 56))
    a[px(2.4):, px(0.6):px(2.4)] = a[px(2.4):, px(0.6):px(2.4)] * 0.6 + np.array([210, 186, 140]) * 0.4
    a[:, :3] = SILVER_D
    a[:, W_ // 2 - 1:W_ // 2 + 1] = SILVER_D
    a[px(2.2):px(2.2) + 3] = SILVER_D
    return to_img(a)


# ---- матовые клетки
def pk_cell(v):
    """Проём кольца паркинга (сегмент × 1.15 м): тёмный этаж, ограждение, колонна."""
    W_, H_ = px(SEG), px(1.15)
    t = np.linspace(0, 1, H_)[:, None, None]
    a = np.array((70, 72, 76)) * (1 - t) + np.array((30, 31, 34)) * t
    a = np.broadcast_to(a, (H_, W_, 3)).astype(np.float32).copy()
    a[H_ - px(0.45):H_ - px(0.45) + 3] = (170, 172, 174)
    for x in range(4, W_, 9):
        a[H_ - px(0.45):, x:x + 2] = (150, 152, 154)
    if v == 0:
        a[:, W_ // 2 - 5:W_ // 2 + 5] = (190, 192, 194)
    return to_img(a)


def tech_cell(slot):
    """Технический пояс башни (6 × 3.4 м): серебристые кассеты, длинная тёмная щель."""
    W_, H_ = px(6.0, 40), px(3.4, 40)
    a = np.ones((H_, W_, 3), np.float32) * np.array(SILVER, np.float32)
    a *= (1 + 0.03 * noise(W_, H_, 6, 81 + slot))[..., None]
    for x in range(0, W_, px(1.5, 40)):
        a[:, x:x + 1] = SILVER_D
    a[px(1.2, 40):px(1.2, 40) + 1] = SILVER_D
    if slot:
        a[px(1.6, 40):px(2.3, 40), px(0.7, 40):W_ - px(0.7, 40)] = (36, 38, 42)
    return to_img(a)


def tbase_cell(v):
    """Цоколь башни (сегмент × 5 м): тёмные каменные плиты."""
    W_, H_ = px(SEG, 50), px(5.0, 50)
    a = np.ones((H_, W_, 3), np.float32) * np.array((82, 82, 86), np.float32)
    a *= (1 + 0.05 * noise(W_, H_, 8, 90 + v))[..., None]
    for y in range(0, H_, px(0.6, 50)):
        a[y:y + 1] = (60, 60, 64)
    a[:, :1] = (60, 60, 64)
    return to_img(a)


def tlogo_cell():
    """Цоколь южной башни с логотипом-кубом и «МОСТ / бизнес центр» (фото «вид с юго-востока»), 12 × 5 м."""
    W_, H_ = px(12.0, 50), px(5.0, 50)
    a = np.ones((H_, W_, 3), np.float32) * np.array((86, 86, 90), np.float32)
    a *= (1 + 0.05 * noise(W_, H_, 10, 95))[..., None]
    for y in range(0, H_, px(0.075 * 4, 50)):
        a[y:y + 1] = (66, 66, 70)
    im = to_img(a)
    d = ImageDraw.Draw(im)
    cx, cy, r = px(2.6, 50), px(2.4, 50), px(1.4, 50)
    top = [(cx, cy - r), (cx + r, cy - r // 2), (cx, cy), (cx - r, cy - r // 2)]
    d.polygon(top, outline=(236, 236, 236), width=4)
    for k in range(5):
        o = k * r // 5
        d.line([(cx - r, cy - r // 2 + o + 4), (cx, cy + o + 4), (cx + r, cy - r // 2 + o + 4)],
               fill=(230, 230, 230), width=5)
    text_fit(im, (px(4.4, 50), px(1.2, 50), px(11.4, 50), px(2.9, 50)), 'МОСТ', (232, 232, 232), bold=False,
             spacing=0.15)
    text_fit(im, (px(4.4, 50), px(3.0, 50), px(11.4, 50), px(3.6, 50)), 'БИЗНЕС ЦЕНТР', (220, 220, 220), bold=False,
             spacing=0.3)
    return im


def park_cell():
    """Въезд в паркинг башни 6 × 5 м с надписью «ПАРКИНГ» (фото «вид с севера»)."""
    W_, H_ = px(6.0, 50), px(5.0, 50)
    a = np.ones((H_, W_, 3), np.float32) * np.array((34, 35, 38), np.float32)
    a[:px(1.0, 50)] = (70, 72, 76)
    im = to_img(a)
    text_fit(im, (px(0.6, 50), px(0.15, 50), px(5.4, 50), px(0.85, 50)), 'ПАРКИНГ', (236, 236, 236), spacing=0.1)
    return im


def louvre_cell():
    """Серебристые горизонтальные ламели венчания башни, 3 × 3 м."""
    W_, H_ = px(3.0, 50), px(3.0, 50)
    a = np.ones((H_, W_, 3), np.float32) * np.array(SILVER, np.float32)
    for y in range(0, H_, 8):
        a[y:y + 2] = SILVER_D
    a[:, :1] = SILVER_D
    return to_img(a)


RADA_W, RADA_H = 24.0, 3.6


def rada_cell():
    """Вывеска на барабане южной башни: синие буквы «РАДАБАНК» и круглый знак на ламелях (фото «1», «вид с
    высоты»). Знак упрощён."""
    W_, H_ = px(RADA_W, 50), px(RADA_H, 50)
    a = np.ones((H_, W_, 3), np.float32) * np.array(SILVER, np.float32)
    for y in range(0, H_, 8):
        a[y:y + 2] = SILVER_D
    im = to_img(a)
    d = ImageDraw.Draw(im)
    blue = (26, 70, 150)
    r = int(H_ * 0.36)
    cx, cy = px(1.6, 50), H_ // 2
    d.ellipse([cx - r, cy - r, cx + r, cy + r], fill=blue)
    d.arc([cx - r // 2, cy - r // 2, cx + r // 2, cy + r // 2], 200, 520, fill=(240, 240, 240), width=6)
    text_fit(im, (px(3.0, 50), int(H_ * 0.12), W_ - px(0.6, 50), int(H_ * 0.88)), 'РАДАБАНК', blue, spacing=0.06)
    return im


def core_cell(v):
    """«Пластина» ядра башни (9 × 3.6 м на этаж): светлые панели, колонка окон-лоджий."""
    W_, H_ = px(9.0, 36), px(3.6, 36)
    a = np.ones((H_, W_, 3), np.float32) * np.array((196, 198, 200), np.float32)
    a *= (1 + 0.03 * noise(W_, H_, 6, 100 + v))[..., None]
    x0, x1 = px(3.4, 36), px(5.6, 36)
    a[px(0.6, 36):px(3.0, 36), x0:x1] = sky_glass(px(2.4, 36), x1 - x0, 101 + v, ['dark', 'sky', 'blind'][v % 3],
                                                   (120, 132, 146), (48, 54, 62))
    a[px(2.6, 36):px(3.0, 36), x0 - 3:x1 + 3] = (226, 228, 230)
    a[H_ - 2:] = (160, 162, 166)
    for x in (px(0.6, 36), px(8.4, 36)):
        a[:, x:x + 1] = (170, 172, 176)
    return to_img(a)


def box_cell(side):
    """Грань куба на пирамиде: ребристый металл и белые буквы «МОСТ», ниже «СИТИ ЦЕНТР» (фото «крыша»)."""
    W_, H_ = px(side), px(BOX_H)
    a = np.ones((H_, W_, 3), np.float32) * np.array((146, 152, 160), np.float32)
    yy = np.arange(H_)
    a *= (1 + 0.10 * ((yy % px(0.3)) < px(0.12)))[:, None, None]
    a *= (1 + 0.03 * noise(W_, H_, 8, 111))[..., None]
    a[:px(0.5)] = (196, 198, 200)
    a[H_ - px(0.4):] = (196, 198, 200)
    im = to_img(a)
    text_fit(im, (int(W_ * 0.08), px(1.4), int(W_ * 0.92), px(5.9)), 'МОСТ', (240, 240, 238), bold=False, spacing=0.18)
    text_fit(im, (int(W_ * 0.12), px(6.3), int(W_ * 0.88), px(7.2)), 'СИТИ ЦЕНТР', (228, 228, 226), bold=False,
             spacing=0.9)
    return im


SIGN_W, SIGN_H = 19.2, 9.0   # белые буквы на южной грани консоли (кратно плитам облицовки)


def most_sign_cell():
    """«МОСТ» и «СИТИ ЦЕНТР» белыми буквами на облицовке (фото «вид с юго-запада 3»)."""
    ppm = 48
    a = stone_patch(SIGN_W, SIGN_H, ppm)
    im = to_img(a)
    W_, H_ = im.size
    sh = Image.new('RGB', im.size, (0, 0, 0))
    m = Image.new('L', im.size, 0)
    text_fit(m, (int(W_ * 0.04), int(H_ * 0.05), int(W_ * 0.78), int(H_ * 0.66)), 'МОСТ', 255, bold=False, spacing=0.12)
    text_fit(m, (int(W_ * 0.36), int(H_ * 0.72), int(W_ * 0.98), int(H_ * 0.93)), 'СИТИ  ЦЕНТР', 255, bold=False,
             spacing=0.55)
    shadow = Image.new('L', im.size, 0)
    shadow.paste(m, (5, 6))
    im.paste(Image.blend(im, sh, 0.35), (0, 0), shadow)
    im.paste((242, 242, 240), (0, 0), m)
    return im


BRANDS = [('McDonald\'s', None), ('COMFY', (16, 150, 80)), ('ZARA', (40, 40, 40)), ('ІНТЕРТОП', (36, 76, 168)),
          ('VARUS', (34, 70, 150))]
BR_W, BR_H = 28.8, 2.25      # полоса вывесок северного фасада (фото «вид с севера»), кратно плитам


def brands_cell():
    ppm = 48
    im = to_img(stone_patch(BR_W, BR_H, ppm))
    W_, H_ = im.size
    names = [b for b in BRANDS if b[1]]
    w = W_ / len(names)
    for k, (t, c) in enumerate(names):
        text_fit(im, (int(k * w + w * 0.1), int(H_ * 0.15), int((k + 1) * w - w * 0.1), int(H_ * 0.85)), t, c)
    return im


def mcd_cell():
    """Знак ресторана быстрого питания: жёлтая «M» на красном (упрощённо)."""
    W_, H_ = px(3.0, 50), px(3.2, 50)
    im = Image.new('RGB', (W_, H_), (196, 32, 30))
    text_fit(im, (8, 4, W_ - 8, H_ - 6), 'M', (250, 196, 20))
    return im


def sign_cell(text, k):
    """Вывеска магазина 5 × 0.8 м: название из OSM, цвет фона условный."""
    W_, H_ = px(5.0, 60), px(0.8, 60)
    pal = [((246, 246, 244), (30, 30, 30)), ((30, 32, 36), (240, 240, 240)), ((196, 30, 36), (250, 250, 250)),
           ((24, 70, 150), (250, 250, 250)), ((236, 236, 232), (180, 20, 60)), ((20, 120, 80), (250, 250, 250))]
    bg, fg = pal[int(hash2(k, len(text), 3) * len(pal)) % len(pal)]
    im = Image.new('RGB', (W_, H_), bg)
    text_fit(im, (10, 5, W_ - 10, H_ - 5), text, fg)
    return im


POSTERS = [('MOST FASHION', (168, 24, 98), (250, 250, 250)), ('SALE −50%', (200, 30, 36), (255, 236, 80)),
           ('НОВА КОЛЕКЦІЯ', (30, 40, 70), (240, 240, 240)), ('МОСТ КІНО', (20, 20, 24), (240, 196, 60)),
           ('КАВА', (110, 60, 40), (250, 236, 210)), ('SPORT', (20, 110, 170), (255, 255, 255))]


def poster_cell(k):
    """Рекламный щит 8 × 6 м: обобщённый плакат (тексты и картинки условные)."""
    W_, H_ = px(8.0, 36), px(6.0, 36)
    t, c1, c2 = POSTERS[k % len(POSTERS)]
    rng = np.random.default_rng(200 + k)
    yy, xx = np.mgrid[0:H_, 0:W_]
    a = np.array(c1, np.float32) * (0.75 + 0.35 * (xx / W_))[..., None]
    for _ in range(3):
        cx, cy, r = rng.integers(0, W_), rng.integers(0, H_), rng.integers(H_ // 4, H_ // 2)
        m = (xx - cx) ** 2 + (yy - cy) ** 2 < r * r
        a[m] = a[m] * 0.6 + np.array([rng.integers(120, 255) for _ in range(3)]) * 0.4
    im = to_img(a)
    text_fit(im, (int(W_ * 0.06), int(H_ * 0.62), int(W_ * 0.94), int(H_ * 0.9)), t, c2)
    return im


def portofino_cell():
    W_, H_ = px(7.0, 50), px(2.2, 50)
    im = Image.new('RGB', (W_, H_), (236, 226, 150))
    d = ImageDraw.Draw(im)
    d.rectangle([2, 2, W_ - 3, H_ - 3], outline=(40, 110, 60), width=4)
    text_fit(im, (12, 8, W_ - 12, int(H_ * 0.68)), 'ПОРТОФИНО', (24, 110, 50))
    text_fit(im, (30, int(H_ * 0.7), W_ - 30, H_ - 10), 'итальянский ресторанчик', (176, 30, 30))
    return im


def vent_cell():
    W_, H_ = px(2.0, 50), px(1.4, 50)
    a = np.ones((H_, W_, 3), np.float32) * np.array((96, 98, 100), np.float32)
    for y in range(4, H_, 9):
        a[y:y + 4] = (48, 50, 54)
    a[:, :3] = (150, 150, 150)
    a[:, W_ - 3:] = (150, 150, 150)
    return to_img(a)


def ribs_cell():
    """Ребристый металл скруглённого мостика (фото «вид с юго-востока», «1»), 3 × 3.8 м."""
    W_, H_ = px(3.0, 50), px(3.8, 50)
    a = np.ones((H_, W_, 3), np.float32) * np.array((176, 180, 186), np.float32)
    yy = np.arange(H_)
    a *= (0.86 + 0.2 * ((yy % 10) < 5))[:, None, None]
    a[H_ - 4:] = (120, 124, 130)
    return to_img(a)


def deck_cell():
    """Открытый верхний этаж паркинга восточного корпуса (3 × 2.6 м): тёмный проём, колонна, ограждение."""
    W_, H_ = px(3.0), px(2.6)
    t = np.linspace(0, 1, H_)[:, None, None]
    a = np.array((84, 86, 90)) * (1 - t) + np.array((40, 42, 46)) * t
    a = np.broadcast_to(a, (H_, W_, 3)).astype(np.float32).copy()
    a[:, :px(0.4)] = (178, 172, 162)
    a[H_ - px(1.05):H_ - px(1.05) + 4] = (190, 192, 194)
    for x in range(px(0.4), W_, 10):
        a[H_ - px(1.05):, x:x + 2] = (160, 162, 164)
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
MATTE = Atlas('matte', 2048, 4096)
ATL = {}
NTW = 6
NSHOP = 4
NPOST = len(POSTERS)
SIGNS = {}                   # название магазина -> клетка


def shop_names():
    """Названия магазинов первого этажа (level=0 или без уровня) из точек OSM в контуре ТРЦ."""
    out = []
    for s in SITE['shops']:
        if s.get('level') not in (None, '0'):
            continue
        n = s['name'].strip()
        if 2 <= len(n) <= 22:
            out.append((n, np.array(s['xy']) - _O))
    return out


def build_atlases(box_side):
    for v in range(NTW):
        GLASS.add('tw_n%d' % v, tw_cell('n', v, 10 + v))
        GLASS.add('tw_s%d' % v, tw_cell('s', v, 20 + v))
    for v in range(NSHOP):
        GLASS.add('shop%d' % v, shop_cell(v, 30 + v))
    GLASS.add('lobby', lobby_cell())
    GLASS.add('ribbon', ribbon_cell())
    for v in range(2):
        GLASS.add('curtain%d' % v, curtain_cell(v))
    GLASS.add('pyr', pyr_cell())
    GLASS.add('tdoor', tdoor_cell())
    for v in range(2):
        MATTE.add('pk%d' % v, pk_cell(v))
        MATTE.add('tech%d' % v, tech_cell(v))
        MATTE.add('tbase%d' % v, tbase_cell(v))
    MATTE.add('tlogo', tlogo_cell())
    MATTE.add('park', park_cell())
    MATTE.add('louvre', louvre_cell())
    MATTE.add('rada', rada_cell())
    for v in range(3):
        MATTE.add('core%d' % v, core_cell(v))
    MATTE.add('box', box_cell(box_side))
    MATTE.add('most_sign', most_sign_cell())
    MATTE.add('brands', brands_cell())
    MATTE.add('mcd', mcd_cell())
    for k in range(NPOST):
        MATTE.add('post%d' % k, poster_cell(k))
    MATTE.add('portofino', portofino_cell())
    MATTE.add('vent', vent_cell())
    MATTE.add('ribs', ribs_cell())
    MATTE.add('deck', deck_cell())
    for k, (n, _) in enumerate(shop_names()):
        if n not in SIGNS:
            SIGNS[n] = 'sg%d' % len(SIGNS)
            MATTE.add(SIGNS[n], sign_cell(n, k))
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
UP = np.array([0, 0, 1.0])


def v3(p2, z):
    return np.array([p2[0], p2[1], z], float)


class Frame:
    """Плоскость фасада: от p0 к p1 (p0 слева, если смотреть снаружи), n — наружу (контур против часовой).
    soff — сдвиг координаты s для тайлящихся текстур (непрерывность рисунка по контуру)."""

    def __init__(self, p0, p1, soff=0.0):
        self.p0 = np.asarray(p0, float)[:2]
        self.p1 = np.asarray(p1, float)[:2]
        self.L = float(np.linalg.norm(self.p1 - self.p0))
        self.d = (self.p1 - self.p0) / max(self.L, 1e-9)
        self.n = np.array([self.d[1], -self.d[0]])
        self.soff = soff

    def pt(self, s, z, off=0.0):
        p = self.p0 + self.d * s + self.n * off
        return np.array([p[0], p[1], z])

    def hint(self, k=1.0):
        return np.array([self.n[0] * k, self.n[1] * k, 0.0])


def tris2d(poly):
    """shapely (Multi)Polygon в плоскости -> треугольники против часовой."""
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


def cells_grid(g, F, s0, s1, z0, z1, cw, ch, cell_of, sref=None, zref=None, off=0.0):
    """Клетки cw × ch от (sref, zref), обрезанные по [s0, s1] × [z0, z1]; cell_of(i, j) -> ключ или None."""
    sref = s0 if sref is None else sref
    zref = z0 if zref is None else zref
    i0, i1 = int(math.floor((s0 - sref) / cw + 1e-6)), int(math.ceil((s1 - sref) / cw - 1e-6))
    j0, j1 = int(math.floor((z0 - zref) / ch + 1e-6)), int(math.ceil((z1 - zref) / ch - 1e-6))
    for i in range(i0, i1):
        sa, sz = sref + i * cw, sref + (i + 1) * cw
        a, b = max(sa, s0), min(sz, s1)
        if b - a < 1e-3:
            continue
        for j in range(j0, j1):
            za, zz = zref + j * ch, zref + (j + 1) * ch
            c, d = max(za, z0), min(zz, z1)
            if d - c < 1e-3:
                continue
            k = cell_of(i, j)
            if k:
                cell_rect(g, F, a, b, c, d, k, ((a - sa) / cw, (b - sa) / cw, (c - za) / ch, (d - za) / ch), off)


def tface(g, col, a, b, za, zb, hint=None):
    """Однотонная вертикальная грань a-b (материал trim)."""
    g.quad('trim', [v3(a, za), v3(b, za), v3(b, zb), v3(a, zb)], NOUV, lin(col), hint)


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
    c = np.array(Pp.centroid.coords[0])
    for i in range(len(ring)):
        a, b = ring[i], ring[(i + 1) % len(ring)]
        m = (a + b) / 2
        tface(g, col, a, b, z0, z1, np.array([*(m - c), 0.0]))
    if top:
        flat(g, 'trim', Pp, z1, True, col)
    if bottom:
        flat(g, 'trim', Pp, z0, False, col)


def obox(g, c, u, w, d, z0, z1, col, top=True, bottom=False):
    """Брус w × d (вдоль u и поперёк) с центром c."""
    u = unit(u)
    v = np.array([-u[1], u[0]])
    c = np.asarray(c, float)
    q = [c - u * w / 2 - v * d / 2, c + u * w / 2 - v * d / 2, c + u * w / 2 + v * d / 2, c - u * w / 2 + v * d / 2]
    prism(g, q, z0, z1, col, top, bottom)


def beam(g, p0, p1, w, h, col):
    """Брус w × h между точками p0 и p1 (наклонное ребро)."""
    p0, p1 = np.asarray(p0, float), np.asarray(p1, float)
    d = unit(p1 - p0)
    a = unit(np.cross(d, UP)) if abs(d[2]) < 0.99 else np.array([1.0, 0, 0])
    b = np.cross(a, d)
    cs = [(-1, -1), (1, -1), (1, 1), (-1, 1)]
    q0 = [p0 + a * w / 2 * i + b * h / 2 * j for i, j in cs]
    q1 = [p1 + a * w / 2 * i + b * h / 2 * j for i, j in cs]
    for k in range(4):
        m = (k + 1) % 4
        nrm = a * (cs[k][0] + cs[m][0]) + b * (cs[k][1] + cs[m][1])
        g.quad('trim', [q0[k], q0[m], q1[m], q1[k]], NOUV, lin(col), nrm)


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
        g.quad('trim', [F.pt(s0, z1, o1), F.pt(s1, z1, o1), F.pt(s1, z1, o0), F.pt(s0, z1, o0)], NOUV,
               lin(mul(col, 1.1)), UP)
    if bottom:
        g.quad('trim', [F.pt(s0, z0, o0), F.pt(s1, z0, o0), F.pt(s1, z0, o1), F.pt(s0, z0, o1)], NOUV,
               lin(mul(col, 0.7)), -UP)


def reveal(g, F, s0, s1, z0, z1, depth, col, sides=(True, True, True, True)):
    """Откосы проёма (левый, правый, низ, верх) глубиной depth внутрь стены."""
    sd = np.array([F.d[0], F.d[1], 0.0])
    L, R, B, T = sides
    if L:
        g.quad('trim', [F.pt(s0, z0, 0), F.pt(s0, z0, -depth), F.pt(s0, z1, -depth), F.pt(s0, z1, 0)], NOUV, lin(col), sd)
    if R:
        g.quad('trim', [F.pt(s1, z0, 0), F.pt(s1, z0, -depth), F.pt(s1, z1, -depth), F.pt(s1, z1, 0)], NOUV, lin(col), -sd)
    if B:
        g.quad('trim', [F.pt(s0, z0, 0), F.pt(s1, z0, 0), F.pt(s1, z0, -depth), F.pt(s0, z0, -depth)], NOUV,
               lin(mul(col, 1.08)), UP)
    if T:
        g.quad('trim', [F.pt(s0, z1, 0), F.pt(s1, z1, 0), F.pt(s1, z1, -depth), F.pt(s0, z1, -depth)], NOUV,
               lin(mul(col, 0.7)), -UP)


def cyl(g, c, r0, r1, z0, z1, col, n=16, top=False, a0=0.0, a1=2 * math.pi):
    """Усечённый конус (колонна) или его дуга a0..a1."""
    for k in range(n):
        t0, t1 = a0 + (a1 - a0) * k / n, a0 + (a1 - a0) * (k + 1) / n
        p = [np.array([c[0] + r0 * math.cos(t0), c[1] + r0 * math.sin(t0), z0]),
             np.array([c[0] + r0 * math.cos(t1), c[1] + r0 * math.sin(t1), z0]),
             np.array([c[0] + r1 * math.cos(t1), c[1] + r1 * math.sin(t1), z1]),
             np.array([c[0] + r1 * math.cos(t0), c[1] + r1 * math.sin(t0), z1])]
        am = (t0 + t1) / 2
        g.quad('trim', p, NOUV, lin(col), np.array([math.cos(am), math.sin(am), (r0 - r1) / max(z1 - z0, 1e-6)]))
        if top:
            g.tri('trim', [np.array([c[0], c[1], z1]), p[3], p[2]], [(0, 0)] * 3, lin(col), UP)


# ---- плоские стены с тайлящейся облицовкой
def wall(g, F, s0, s1, z0, z1, holes=(), zsplit=None, off=0.0):
    """Стена фасада: кирпич ниже zsplit, облицовка выше; holes — прямоугольники (s0, s1, z0, z1), вырезаемые
    под проёмы и клетки атласа."""
    if s1 - s0 < 1e-3 or z1 - z0 < 1e-3:
        return
    base = box(s0, z0, s1, z1)
    hs = [box(a, c, b, d) for a, b, c, d in holes if b - a > 1e-3 and d - c > 1e-3]
    if hs:
        base = base.difference(unary_union(hs))
    bands = [('stone', -1e9, 1e9)] if zsplit is None else [('brick', -1e9, zsplit), ('stone', zsplit, 1e9)]
    for m, lo, hi in bands:
        if min(z1, hi) - max(z0, lo) < 1e-3:
            continue
        part = base.intersection(box(s0 - 1, max(z0, lo), s1 + 1, min(z1, hi)))
        if part.is_empty:
            continue
        tw, th = TILE[m]
        face_poly(g, m, F, part, lambda s, z, tw=tw, th=th, so=F.soff: ((s + so) / tw, -z / th), off)


def opening(g, F, s0, s1, z0, z1, cell_of, cw, ch, depth=0.25, col=DARK, sref=None, zref=None):
    """Утопленный проём с клетками атласа и откосами (дыру в стене задаёт вызывающий через holes)."""
    cells_grid(g, F, s0, s1, z0, z1, cw, ch, cell_of, sref, zref, off=-depth)
    reveal(g, F, s0, s1, z0, z1, depth, col)
    return (s0, s1, z0, z1)


# ============================================================================ объёмы и что заслоняет фасады
class Vol:
    def __init__(self, name, poly, bot, top):
        self.name, self.poly, self.bot, self.top = name, poly, bot, top


VOLS = []


def sub_intervals(lo, hi, cov):
    out = [(lo, hi)]
    for a, b in sorted(cov):
        nxt = []
        for p, q in out:
            if b <= p or a >= q:
                nxt.append((p, q))
                continue
            if a > p:
                nxt.append((p, a))
            if b < q:
                nxt.append((b, q))
        out = nxt
    return [(p, q) for p, q in out if q - p > 0.05]


def exposure(F, own, zlo, zhi):
    """Открытые участки фасада F: [(s0, s1, [(z0, z1), ...])] — без частей, закрытых соседними объёмами."""
    strip = Polygon([F.pt(0, 0, 0.05)[:2], F.pt(F.L, 0, 0.05)[:2], F.pt(F.L, 0, 0.6)[:2], F.pt(0, 0, 0.6)[:2]])
    cuts = {0.0, F.L}
    hits = []
    for V in VOLS:
        if V.name == own:
            continue
        it = strip.intersection(V.poly)
        if it.is_empty or it.area < 1e-3:
            continue
        for q in getattr(it, 'geoms', [it]):
            if q.geom_type != 'Polygon' or q.area < 1e-3:
                continue
            ss = [(np.array(c) - F.p0) @ F.d for c in q.exterior.coords]
            a, b = max(0.0, min(ss)), min(F.L, max(ss))
            if b - a > 0.05:
                hits.append((a, b, V.bot, V.top))
                cuts |= {a, b}
    cuts = sorted(cuts)
    segs = []
    for a, b in zip(cuts[:-1], cuts[1:]):
        if b - a < 0.05:
            continue
        m = (a + b) / 2
        iv = sub_intervals(zlo, zhi, [(p, q) for (s, t, p, q) in hits if s <= m <= t])
        if segs and segs[-1][2] == iv and abs(segs[-1][1] - a) < 1e-6:
            segs[-1] = (segs[-1][0], b, iv)
        else:
            segs.append((a, b, iv))
    return segs


# ============================================================================ ТРЦ: части
class Part:
    def __init__(self, d):
        t = d['tags']
        self.osm = d['osm']
        self.id = int(d['osm'].split('/')[1])
        self.poly = site_poly(d['footprint'])
        lv = float(t.get('building:levels', 1))
        ml = float(t.get('building:min_level', 0))
        self.top = ZREF + lv * LH
        self.bot = ZREF + ml * LH if ml else ZB
        self.kind = 'mass'
        if self.poly.area < 5:
            self.kind = 'col'
        elif ml and lv <= 5:
            self.kind = 'bridge'
        elif ml:
            self.kind = 'over'
        elif t.get('roof:shape') == 'pyramidal':
            self.kind = 'pyr'
        elif lv >= 10:
            self.kind = 'box'
        self.parking = False


PARTS = [Part(d) for d in SITE['parts']]
for P_ in PARTS:
    if P_.kind == 'mass' and P_.top - ZREF < 6.5 * LH and P_.poly.area > 1200 and P_.poly.centroid.x > 20:
        P_.parking = True        # восточные корпуса: на крыше открытая парковка (фото «вид сверху», «1»)
_OV = [P_ for P_ in PARTS if P_.kind == 'over']
OVER = _OV[0] if _OV else None
PYR = next(P_ for P_ in PARTS if P_.kind == 'pyr')
BOX = next(P_ for P_ in PARTS if P_.kind == 'box')
BOX.bot = BOX.top - BOX_H

# двор-проезд с востока (между корпусами, под мостиком): фасады в нём — без витрин
_nb = [P_ for P_ in PARTS if P_.kind == 'bridge']
NOTCH = unary_union([P_.poly.buffer(12) for P_ in _nb]).intersection(MALL.buffer(1).envelope).difference(
    unary_union([P_.poly for P_ in PARTS if P_.kind == 'mass'])) if _nb else Polygon()


def zg_at(F, s0, s1, mode='min'):
    ss = np.linspace(s0, s1, max(2, int((s1 - s0) / 2) + 1))
    h = [float(ground(*F.pt(s, 0, 1.5)[:2])) for s in ss]
    return min(h) if mode == 'min' else float(np.mean(h))


def side_of(F):
    n = F.n
    if abs(n[0]) > abs(n[1]):
        return 'E' if n[0] > 0 else 'W'
    return 'N' if n[1] > 0 else 'S'


NEAR_SHOPS = None


def west_bays(g, F, s0, s1, zm, ztop, seed, used):
    holes = []
    L = s1 - s0
    n = max(1, int((L - 1.0) // 5.6))
    bw = (L - 1.0) / n
    for k in range(n):
        a = s0 + 0.5 + k * bw
        b = a + bw
        zl = zg_at(F, a, b)
        if zl + 5.2 > ztop:
            continue
        h = hash2(int(a * 10), seed, 1)
        if h < 0.14 and n > 1:
            c = (a + b) / 2
            holes.append(opening(g, F, c - 1.2, c + 1.2, zl, zl + 3.0, lambda i, j: 'tdoor', 2.4, 3.0, 0.2))
            continue
        holes.append(opening(g, F, a + 0.35, b - 0.35, zl, zl + 4.0, lambda i, j, v=int(h * 97) % NSHOP: 'shop%d' % v,
                             b - a - 0.7, 4.0, 0.25, ALU))
        # вывеска — ближайший магазин OSM первого этажа (ещё не использованный)
        cpt = F.pt((a + b) / 2, 0, -6)[:2]
        best = None
        for nm, xy in NEAR_SHOPS:
            d = float(np.linalg.norm(xy - cpt))
            if nm not in used and d < 16 and (best is None or d < best[0]):
                best = (d, nm)
        if best:
            used.add(best[1])
            fbox(g, F, a + 0.5, b - 0.5, zl + 4.2, zl + 5.0, 0.0, 0.3, (60, 60, 62), front=SIGNS[best[1]])
    return holes


def street(g, F, P_, s0, s1, za, zb, seg_id, ctx):
    """Фасад на улицу (от земли): состав по стороне света — по фото."""
    L = s1 - s0
    zm = zg_at(F, s0, s1, 'mean')
    zsplit = zm + BRICK_H
    holes = []
    side = side_of(F)
    mid = Point(*F.pt((s0 + s1) / 2, 0, 1.0)[:2])
    if NOTCH.contains(mid):
        side = 'yard'
    ztop = P_.top
    if L < 6.0:
        side = 'plain'
    c = (s0 + s1) / 2
    if side == 'W':
        holes += west_bays(g, F, s0, s1, zm, ztop, seg_id, ctx['used'])
        if L >= 14 and hash2(seg_id, 7) < 0.8 and ztop - zm > 18.5:
            w = min(10.0, L - 4.5)
            fbox(g, F, c - w / 2, c + w / 2, zm + 10.4, zm + 17.4, 0.0, 1.1, (88, 88, 90),
                 front='post%d' % (ctx['post'] % NPOST))
            ctx['post'] += 1
        if L >= 8 and ztop - zm > 16:
            fbox(g, F, s1 - 2.4, s1 - 0.9, zm + 6.2, zm + 15.6, 0.0, 0.9, GREEN_GL)
        if L >= 10 and ztop - zm > 21:
            holes.append(opening(g, F, s0 + 1.4, s0 + 3.4, zm + 19.0, zm + 20.4, lambda i, j: 'vent', 2.0, 1.4, 0.15))
    elif side == 'N':
        a, b = s0 + 0.18 * L, s1 - 0.18 * L
        holes.append(opening(g, F, a, b, zm, zm + 4.8, lambda i, j: 'lobby', 6.0, 5.0, 0.3, sref=a, zref=zm))
        fbox(g, F, s0 + 0.12 * L, s1 - 0.12 * L, zm + 4.9, zm + 5.3, 0.0, 1.4, SILVER_D)
        if ztop - zm > 9:
            holes.append(opening(g, F, s0 + 1.5, s1 - 1.5, zm + 6.6, zm + 8.8, lambda i, j: 'ribbon', 3.0, 2.2, 0.2))
        if L >= BR_W + 2 and ztop - zm > 12.5:
            tw, th = PANEL
            sa = math.ceil((c - BR_W / 2 + F.soff) / tw) * tw - F.soff
            if sa + BR_W > s1 - 0.5:
                sa -= tw
            zt = math.floor((zm + 12.0) / th) * th
            cell_rect(g, F, sa, sa + BR_W, zt - BR_H, zt, 'brands')
            holes.append((sa, sa + BR_W, zt - BR_H, zt))
        if ztop - zm > 16:
            holes.append(opening(g, F, s0 + 1.5, s1 - 1.5, zm + 13.0, zm + 15.0, lambda i, j: 'ribbon', 3.0, 2.2, 0.2))
        if ztop - zm > 21 and L > 12:
            fbox(g, F, s1 - 5.0, s1 - 2.0, zm + 16.4, zm + 19.6, 0.0, 0.3, (170, 30, 30), front='mcd')
    elif side == 'S':
        n = max(1, int(L // 7.0))
        bw = L / n
        for k in range(n):
            a, b = s0 + k * bw, s0 + (k + 1) * bw
            zl = zg_at(F, a, b)
            if hash2(int(a * 10), seg_id, 2) < 0.75 and b - a > 3:
                holes.append(opening(g, F, a + 0.6, b - 0.6, zl + 0.2, zl + 3.4, lambda i, j: None, 1, 1, 0.35))
                g.quad('trim', [F.pt(a + 0.6, zl + 0.2, -0.35), F.pt(b - 0.6, zl + 0.2, -0.35),
                                F.pt(b - 0.6, zl + 3.4, -0.35), F.pt(a + 0.6, zl + 3.4, -0.35)], NOUV,
                       lin((70, 70, 72)), F.hint())
        if L >= 15 and ztop - zm > 19 and not ctx.get('s_bb'):
            ctx['s_bb'] = True
            w = min(13.0, L - 3)
            fbox(g, F, c - w / 2, c + w / 2, zm + 9.6, zm + 17.8, 0.0, 1.8, (70, 70, 72), front='post1')
        elif L >= 8 and ztop - zm > 17:
            holes.append(opening(g, F, s0 + 1.0, s1 - 1.0, zm + 12.6, zm + 14.8, lambda i, j: 'ribbon', 3.0, 2.2, 0.2))
    elif side == 'E':
        for k in range(int(L // 24)):
            a = s0 + 12 + 24 * k
            zl = zg_at(F, a - 1.2, a + 1.2)
            holes.append(opening(g, F, a - 1.2, a + 1.2, zl, zl + 3.0, lambda i, j: 'tdoor', 2.4, 3.0, 0.2))
        if ztop - zm > 15:
            nb = int((L - 4) // 8.4)
            x0 = c - nb * 8.4 / 2
            for k in range(nb):
                fbox(g, F, x0 + k * 8.4 + 0.2, x0 + (k + 1) * 8.4 - 0.2, zm + 8.0, zm + 14.0, 0.0, 0.35, (70, 70, 72),
                     front='post%d' % ((ctx['post'] + k) % NPOST))
            ctx['post'] += nb
    elif side == 'yard':
        if L > 8:
            zl = zg_at(F, c - 1.2, c + 1.2)
            holes.append(opening(g, F, c - 1.2, c + 1.2, zl, zl + 3.0, lambda i, j: 'tdoor', 2.4, 3.0, 0.2))
    # открытый верхний этаж паркинга (восточный корпус, фото «вид с юго-востока», «1»)
    if P_.parking and side in ('E', 'S', 'N', 'plain') and zb >= ztop - 0.01 and L > 4:
        holes.append(opening(g, F, s0 + 0.4, s1 - 0.4, ztop - 3.4, ztop - 0.8, lambda i, j: 'deck', 3.0, 2.6, 0.7,
                             (150, 146, 140), sref=s0, zref=ztop - 3.4))
    wall(g, F, s0, s1, za, zb, holes, zsplit)


def overhang_face(g, F, P_, s0, s1, za, zb, ctx):
    """Грани консоли над главным входом (юго-западный угол, фото «вид с юго-запада 3»)."""
    L = s1 - s0
    side = side_of(F)
    holes = []
    c = (s0 + s1) / 2
    if side == 'S' and L > SIGN_W + 1:
        tw, th = PANEL
        sa = math.floor((c - SIGN_W / 2 + F.soff) / tw) * tw - F.soff
        sa = max(sa, s0 + 0.2)
        sa = math.ceil((sa + F.soff) / tw) * tw - F.soff
        zt = math.floor((P_.top - 0.6) / th) * th
        if sa + SIGN_W <= s1 and zt - SIGN_H > za:
            cell_rect(g, F, sa, sa + SIGN_W, zt - SIGN_H, zt, 'most_sign')
            holes.append((sa, sa + SIGN_W, zt - SIGN_H, zt))
    elif side == 'W' and L > 6:
        holes.append(opening(g, F, s0 + 1.2, s1 - 1.2, za + 1.0, P_.top - 1.6,
                             lambda i, j: 'curtain%d' % (int(hash2(i, j, 4) * 3) % 2), 2.0, 3.8, 0.3, SILVER_D))
        fbox(g, F, c - 3.5, c + 3.5, za + 5.0, za + 7.2, 0.0, 0.4, (60, 60, 62), front='portofino')
    wall(g, F, s0, s1, za, zb, holes)


def parapet(g, F, s0, s1, ztop):
    """Парапет над кровлей: верх (отлив) и внутренняя грань."""
    z1 = ztop + PAR
    g.quad('trim', [F.pt(s0, z1, 0.02), F.pt(s1, z1, 0.02), F.pt(s1, z1, -0.35), F.pt(s0, z1, -0.35)], NOUV,
           lin((178, 176, 172)), UP)
    Fi = Frame(F.pt(s1, 0, -0.35), F.pt(s0, 0, -0.35))
    g.quad('trim', [Fi.pt(0, ztop, 0), Fi.pt(Fi.L, ztop, 0), Fi.pt(Fi.L, z1, 0), Fi.pt(0, z1, 0)], NOUV,
           lin((160, 156, 150)), Fi.hint())


def build_part_walls(g, P_, ctx):
    ring = np.array(P_.poly.exterior.coords)
    soff = 0.0
    for i in range(len(ring) - 1):
        F = Frame(ring[i], ring[i + 1], soff)
        soff += F.L
        if F.L < 0.2:
            continue
        zhi = P_.top + PAR
        for s0, s1, ivs in exposure(F, P_.osm, P_.bot, zhi):
            for za, zb in ivs:
                seg_id = P_.id % 100000 * 100 + i
                top_reached = zb >= zhi - 1e-6
                if P_.kind == 'bridge':
                    cells_grid(g, F, s0, s1, za, min(zb, P_.top), 3.0, 3.8, lambda i_, j_: 'ribs', zref=P_.bot)
                    if top_reached:
                        wall(g, F, s0, s1, P_.top, zb)
                elif P_.kind == 'over' and za <= P_.bot + 1e-6:
                    overhang_face(g, F, P_, s0, s1, za, zb, ctx)
                elif za <= ZB + 1e-6 and zb >= P_.top - 1e-6:
                    street(g, F, P_, s0, s1, za, zb, seg_id, ctx)
                elif za <= ZB + 1e-6:
                    # под консолью: утопленный вход (тёмное остекление)
                    zl = zg_at(F, s0, s1)
                    holes = []
                    if zb - zl > 2.5 and s1 - s0 > 1.0:
                        holes.append(opening(g, F, s0 + 0.3, s1 - 0.3, zl, min(zb - 0.6, zl + 5.4),
                                             lambda i_, j_: 'lobby', 6.0, 5.0, 0.3, sref=s0, zref=zl))
                    wall(g, F, s0, s1, za, zb, holes, zl + BRICK_H)
                else:
                    holes = []
                    if s1 - s0 > 8 and zb - za > 3.0 and hash2(seg_id, int(s0), 5) < 0.35:
                        c = (s0 + s1) / 2
                        zc = (za + min(zb, P_.top)) / 2
                        holes.append(opening(g, F, c - 1.0, c + 1.0, zc - 0.7, zc + 0.7, lambda i_, j_: 'vent',
                                             2.0, 1.4, 0.15))
                    wall(g, F, s0, s1, za, zb, holes)
                if top_reached:
                    parapet(g, F, s0, s1, P_.top)


def roof_poly(P_):
    higher = [Q.poly for Q in PARTS if Q is not P_ and Q.kind in ('mass', 'over', 'pyr') and Q.top > P_.top + 0.01
              and Q.bot <= P_.top + 0.01]
    r = P_.poly
    if higher:
        r = r.difference(unary_union(higher).buffer(0.01))
    if P_ is not PYR:
        r = r.difference(PYR.poly)
    return r


def roof_parking(g, P_, r):
    """Открытая парковка на крыше: разметка и машины (фото «вид сверху»; расстановка условная)."""
    rr = r.buffer(-1.5)
    if rr.is_empty:
        return
    mrr = rr.minimum_rotated_rectangle
    q = np.array(mrr.exterior.coords)[:4]
    e = [q[1] - q[0], q[2] - q[1]]
    u = unit(e[0] if np.linalg.norm(e[0]) > np.linalg.norm(e[1]) else e[1])
    v = np.array([-u[1], u[0]])
    c = np.array(mrr.centroid.coords[0])
    pu = (q - c) @ u
    pv = (q - c) @ v
    z = P_.top + 0.03
    k = 0
    cars = [(176, 30, 30), (230, 230, 232), (40, 40, 44), (150, 152, 156), (30, 60, 120), (200, 200, 196)]
    for vr in np.arange(pv.min() + 2.5, pv.max() - 2.5, 16.0):
        for row, sgn in ((vr, 1), (vr + 11.0, -1)):
            for su in np.arange(pu.min() + 1.25, pu.max() - 1.25, 2.6):
                p = c + u * su + v * row
                if not rr.contains(Point(*(p + v * sgn * 2.5))):
                    continue
                obox(g, p + v * sgn * 2.5, v, 5.0, 0.12, z, z + 0.01, (226, 226, 220), bottom=False)
                k += 1
                if hash2(k, P_.id % 9973, 6) < 0.45:
                    cc = p + u * 1.3 + v * sgn * 2.5
                    col = cars[int(hash2(k, 3, 7) * len(cars)) % len(cars)]
                    obox(g, cc, v, 4.3, 1.8, z, z + 0.75, col)
                    obox(g, cc - v * sgn * 0.2, v, 2.4, 1.6, z + 0.75, z + 1.35, mul(col, 0.55))


def roof_stuff(g, P_, r, k0):
    """Оборудование на кровле: блоки кондиционеров (расстановка условная)."""
    rr = r.buffer(-3)
    if rr.is_empty or rr.area < 60:
        return
    x0, y0, x1, y1 = rr.bounds
    n = int(min(8, rr.area / 300))
    k = 0
    for t in range(60):
        if k >= n:
            break
        p = np.array([x0 + (x1 - x0) * hash2(t, k0, 11), y0 + (y1 - y0) * hash2(t, k0, 12)])
        if rr.contains(Point(*p)):
            obox(g, p, [1, 0.2], 2.4, 1.4, P_.top, P_.top + 1.5, (186, 188, 190))
            k += 1


def billboard_frame(g, c, u, w, h, z0):
    """Решётчатая рама рекламного щита на кровле (фото «вид с юго-запада 3»)."""
    u = unit(u)
    v = np.array([-u[1], u[0]])
    col = (150, 154, 158)
    for t in np.linspace(-w / 2, w / 2, 9):
        obox(g, c + u * t, u, 0.18, 0.18, z0, z0 + 2.0 + h, col)
        obox(g, c + u * t - v * 1.6, u, 0.14, 0.14, z0, z0 + 2.0 + h * 0.7, col)
    for zz in np.linspace(z0 + 2.0, z0 + 2.0 + h, 5):
        obox(g, c, u, w, 0.16, zz - 0.08, zz + 0.08, col)
    for t in np.linspace(-w / 2, w / 2, 5):
        obox(g, c + u * t + v * 0.5, u, 0.5, 0.4, z0 + 2.2 + h, z0 + 2.6 + h, (220, 222, 224))


def pyramid_and_box(g):
    """Восьмиугольная стеклянная пирамида и куб «МОСТ» с рамой прожекторов на ней (фото «крыша»)."""
    global PYR_K
    base = orient(PYR.poly, 1.0)
    bq = BOX.poly
    c = np.array(bq.centroid.coords[0])
    inner = bq.buffer(-0.4)
    ring = np.array(base.exterior.coords)[:-1]
    lo, hi = 0.1, 1.0
    for _ in range(30):
        k = (lo + hi) / 2
        q = Polygon(c + (ring - c) * k)
        lo, hi = (k, hi) if inner.contains(q) else (lo, k)
    PYR_K = lo
    top = c + (ring - c) * lo
    z0, z1 = PYR.top, BOX.bot
    n = len(ring)
    for i in range(n):
        a, b = ring[i], ring[(i + 1) % n]
        ta, tb = top[i], top[(i + 1) % n]
        nrm = np.array([*(((a + b) / 2) - c), 0.0])
        nrm[2] = np.linalg.norm(nrm[:2]) * 0.8
        uv = [GLASS.uv('pyr', 0, 1), GLASS.uv('pyr', 1, 1), GLASS.uv('pyr', 0.5 + 0.5 * lo, 0),
              GLASS.uv('pyr', 0.5 - 0.5 * lo, 0)]
        g.quad('glass', [v3(a, z0), v3(b, z0), v3(tb, z1), v3(ta, z1)], uv, hint=nrm)
        beam(g, v3(a, z0), v3(ta, z1), 0.4, 0.3, (238, 238, 236))       # белое ребро
    # окантовка основания пирамиды
    for i in range(n):
        a, b = ring[i], ring[(i + 1) % n]
        obox(g, (a + b) / 2, b - a, float(np.linalg.norm(b - a)) + 0.3, 0.5, z0, z0 + 0.6, (226, 226, 224))
    flat(g, 'trim', Polygon(top), z1, True, (200, 202, 204))
    # куб: грани с буквами
    q = np.array(orient(bq, 1.0).exterior.coords)
    for i in range(len(q) - 1):
        F = Frame(q[i], q[i + 1])
        if F.L < 1.0:
            continue
        cell_rect(g, F, 0, F.L, BOX.bot, BOX.top, 'box')
        g.quad('trim', [F.pt(0, BOX.bot, 0), F.pt(F.L, BOX.bot, 0), F.pt(F.L, BOX.bot, -1.0),
                        F.pt(0, BOX.bot, -1.0)], NOUV, lin((110, 112, 116)), -UP)
        # рама с прожекторами по верху (фото «крыша»)
        for t in np.arange(0.5, F.L, 2.0):
            obox(g, F.pt(t, 0, 0.6)[:2], F.d, 0.12, 0.12, BOX.top, BOX.top + 1.6, (120, 124, 128))
            obox(g, F.pt(t, 0, 1.0)[:2], F.d, 0.5, 0.35, BOX.top + 1.4, BOX.top + 1.8, (210, 212, 214))
        obox(g, F.pt(F.L / 2, 0, 0.6)[:2], F.d, F.L, 0.12, BOX.top + 1.0, BOX.top + 1.12, (120, 124, 128))
        obox(g, F.pt(F.L / 2, 0, 0.6)[:2], F.d, F.L, 0.12, BOX.top + 1.6, BOX.top + 1.72, (120, 124, 128))
    flat(g, 'trim', bq, BOX.top, True, (128, 130, 134))


def build_mall(g):
    ctx = {'used': set(), 'post': 0}
    for P_ in PARTS:
        if P_.kind in ('mass', 'over', 'bridge'):
            build_part_walls(g, P_, ctx)
    for P_ in PARTS:
        if P_.kind in ('mass', 'over', 'bridge'):
            r = roof_poly(P_)
            flat(g, 'trim', r, P_.top, True, ASPHALT if P_.parking else ROOF)
            if P_.parking:
                roof_parking(g, P_, r)
            elif P_.kind == 'mass':
                roof_stuff(g, P_, r, P_.id % 997)
        if P_.kind in ('over', 'bridge'):
            flat(g, 'trim', P_.poly, P_.bot, False, (92, 92, 96))
        if P_.kind == 'col':
            c = P_.poly.centroid
            top = OVER.bot if OVER else ZREF + 2 * LH
            cyl(g, (c.x, c.y), 0.7, 0.7, ZB, top, (176, 172, 166), n=14)
    pyramid_and_box(g)
    # рама щита на кровле над углом (фото «вид с юго-запада 3»): на высокой части у юго-западного угла
    hi = max((P_ for P_ in PARTS if P_.kind == 'mass'), key=lambda q: q.top)
    r = roof_poly(hi).buffer(-4)
    if not r.is_empty:
        sw = np.array(MALL.exterior.coords)
        corner = sw[np.argmin(sw[:, 0] + sw[:, 1])]
        rp = r if r.geom_type == 'Polygon' else max(r.geoms, key=lambda q: q.area)
        q = np.array(rp.exterior.coords)
        p = q[np.argmin(np.linalg.norm(q - corner, axis=1))]
        cc = p + unit(np.array(rp.centroid.coords[0]) - p) * 6
        es = np.array(orient(MALL, 1.0).exterior.coords)
        k = int(np.argmax([np.linalg.norm(es[i + 1] - es[i]) if (es[i + 1] - es[i])[0] > abs(es[i + 1] - es[i])[1]
                           and es[i][1] < 0 else 0 for i in range(len(es) - 1)]))
        billboard_frame(g, cc, es[k + 1] - es[k], 14.0, 6.0, hi.top)
    return ctx


# ============================================================================ башни
def ang(az):
    return math.radians(90.0 - az)


class TowerGeo:
    def __init__(self, key):
        d = SITE['towers'][key]
        s = TOWER[key]
        self.key, self.s = key, s
        self.c = np.array(d['center']) - _O
        self.R = float(d['radius_eq'])
        fp = site_poly(d['footprint'])
        q = np.array(fp.exterior.coords)
        self.zg = float(np.mean(ground(q[:, 0], q[:, 1])))
        self.n = int(round(2 * math.pi * (self.R - R_GLASS) / SEG))
        self.z_rings = self.zg + s['gf']
        self.z_tech = self.z_rings + s['nr'] * s['rh']
        self.z_glass = self.z_tech + s['tech']
        self.z_roof = self.z_glass + s['nf'] * s['fh']
        self.z_top = self.z_roof + s['top']
        self.core = site_poly(d['core']['footprint'])
        self.core_top = self.z_top + s['core']
        self.osm = d['osm']
        self.poly = Point(*self.c).buffer(self.R, 64)

    def P(self, a, r):
        return self.c + r * np.array([math.cos(a), math.sin(a)])

    def chords(self, r):
        for k in range(self.n):
            a0, a1 = 2 * math.pi * k / self.n, 2 * math.pi * (k + 1) / self.n
            yield k, a0, a1, Frame(self.P(a0, r), self.P(a1, r))


def ring_face(g, T, r0, r1, z0, z1, col):
    """Боковая однотонная поверхность (цилиндр r0=r1 или конус) вокруг башни."""
    for k in range(T.n):
        a0, a1 = 2 * math.pi * k / T.n, 2 * math.pi * (k + 1) / T.n
        am = (a0 + a1) / 2
        g.quad('trim', [v3(T.P(a0, r0), z0), v3(T.P(a1, r0), z0), v3(T.P(a1, r1), z1), v3(T.P(a0, r1), z1)], NOUV,
               lin(col), np.array([math.cos(am), math.sin(am), (r0 - r1) / max(abs(z1 - z0), 1e-6)]))


def annulus(g, T, r0, r1, z, up, col):
    for k in range(T.n):
        a0, a1 = 2 * math.pi * k / T.n, 2 * math.pi * (k + 1) / T.n
        g.quad('trim', [v3(T.P(a0, r0), z), v3(T.P(a1, r0), z), v3(T.P(a1, r1), z), v3(T.P(a0, r1), z)], NOUV,
               lin(col), UP if up else -UP)


def disc(g, T, r, z, col):
    flat(g, 'trim', Point(*T.c).buffer(r, T.n // 4), z, True, col)


def arc_crop(T, a0, a1, r, az_c, w):
    """Доли (fu0, fu1) клетки шириной w, центрированной на азимуте az_c, для хорды a0..a1; None — вне."""
    ac = ang(az_c)
    d0 = ((a0 - ac + math.pi) % (2 * math.pi) - math.pi) * r
    d1 = d0 + (a1 - a0) * r
    if d0 < -w / 2 - 1e-6 or d1 > w / 2 + 1e-6:
        return None
    return ((d0 + w / 2) / w, (d1 + w / 2) / w)


def build_tower(g, T):
    s = T.s
    R = T.R
    Rg = R - R_GLASS
    north = T.key == 'north'
    # цоколь: тёмные плиты, вход, въезд в паркинг / логотип
    rb = R - 1.0
    for k, a0, a1, F in T.chords(rb):
        az = (90 - math.degrees((a0 + a1) / 2)) % 360
        if north:
            ent = 'tdoor' if abs(((az - 0 + 180) % 360) - 180) < 14 else None
            pk = arc_crop(T, a0, a1, rb, 312.0, 6.0)
        else:
            ent = 'tdoor' if abs(((az - 200 + 180) % 360) - 180) < 12 else None
            pk = arc_crop(T, a0, a1, rb, 150.0, 12.0)
        cell_rect(g, F, 0, F.L, ZB, T.zg - 0.3, 'tbase%d' % (k % 2), (0, 1, 0, 0.2))
        if pk:
            cell_rect(g, F, 0, F.L, T.zg - 0.3, T.z_rings, 'park' if north else 'tlogo', (pk[0], pk[1], 0, 1))
        elif ent:
            cell_rect(g, F, 0, F.L, T.zg - 0.3, T.z_rings, ent, (0, 1, 0, 1), off=-0.1)
        else:
            cell_rect(g, F, 0, F.L, T.zg - 0.3, T.z_rings, 'tbase%d' % (k % 2))
    # кольца паркинга: скруглённые белые пояса и тёмные проёмы (фото «вид с юго-востока», «вид с севера»)
    ro = R - 0.8
    for i in range(s['nr']):
        z = T.z_rings + i * s['rh']
        zs = z + s['rh'] - 1.15
        annulus(g, T, rb if i == 0 else ro, R - 0.35, z, False, (150, 152, 156))
        ring_face(g, T, R - 0.35, R, z, z + 0.35, mul(SILVER, 0.9))
        ring_face(g, T, R, R, z + 0.35, zs - 0.35, SILVER)
        ring_face(g, T, R, R - 0.35, zs - 0.35, zs, mul(SILVER, 1.05))
        annulus(g, T, R - 0.35, ro, zs, True, (190, 192, 194))
        for k, a0, a1, F in T.chords(ro):
            cell_rect(g, F, 0, F.L, zs, z + s['rh'], 'pk%d' % (0 if k % 5 == 0 else 1))
    # технический пояс со щелями
    rt = R - 1.2
    annulus(g, T, ro, rt, T.z_tech, False, (150, 152, 156))
    tech_w = 6.0
    for k, a0, a1, F in T.chords(rt):
        sa = (a0 * rt) % (2 * tech_w)
        cells_grid(g, F, 0, F.L, T.z_tech, T.z_glass, tech_w, s['tech'],
                   lambda i, j, k=k: 'tech%d' % ((i % 2)), sref=-sa, zref=T.z_tech)
    annulus(g, T, Rg, rt + 0.25, T.z_glass, True, (196, 198, 200))
    ring_face(g, T, rt + 0.25, rt + 0.25, T.z_glass - 0.35, T.z_glass, SILVER)
    annulus(g, T, rt, rt + 0.25, T.z_glass - 0.35, False, SILVER_D)
    # стеклянные этажи
    kind = s['glass']
    for k, a0, a1, F in T.chords(Rg):
        cells_grid(g, F, 0, F.L, T.z_glass, T.z_roof, F.L, s['fh'],
                   lambda i, j, k=k: 'tw_%s%d' % (kind, int(hash2(k, j, 21 if north else 22) * NTW) % NTW),
                   zref=T.z_glass)
    # пояса-«ступени» по этажам (у южной — крупнее через этаж)
    for f in range(1, s['nf'] + 1):
        z = T.z_glass + f * s['fh'] - (0.0 if north else 0.0)
        big = (not north and f % 2 == 0) or f == s['nf']
        o, h = (0.45, 0.4) if big else (0.22, 0.22)
        ring_face(g, T, Rg + o, Rg + o, z - h, z, SILVER)
        annulus(g, T, Rg, Rg + o, z, True, (200, 202, 204))
        annulus(g, T, Rg, Rg + o, z - h, False, SILVER_D)
    # венчание
    if s['crown'] == 'drum':
        rd = Rg + 0.25
        for k, a0, a1, F in T.chords(rd):
            sign = None
            for az_c in (180.0, 270.0, 0.0, 90.0):
                cr = arc_crop(T, a0, a1, rd, az_c, RADA_W)
                if cr:
                    sign = cr
            zs0 = T.z_roof + 3.4
            cells_grid(g, F, 0, F.L, T.z_roof, zs0, F.L, 3.0, lambda i, j: 'louvre', zref=T.z_roof)
            if sign:
                cell_rect(g, F, 0, F.L, zs0, zs0 + RADA_H, 'rada', (sign[0], sign[1], 0, 1))
            else:
                cells_grid(g, F, 0, F.L, zs0, zs0 + RADA_H, F.L, 3.0, lambda i, j: 'louvre', zref=zs0)
            cells_grid(g, F, 0, F.L, zs0 + RADA_H, T.z_top, F.L, 3.0, lambda i, j: 'louvre', zref=zs0 + RADA_H)
        annulus(g, T, Rg, rd, T.z_roof, False, SILVER_D)
        ring_face(g, T, rd + 0.3, rd + 0.3, T.z_top - 0.4, T.z_top, mul(SILVER, 1.05))
        annulus(g, T, rd, rd + 0.3, T.z_top - 0.4, False, SILVER_D)
        annulus(g, T, rd - 0.3, rd + 0.3, T.z_top, True, (210, 212, 214))
        ring_face(g, T, rd - 0.3, rd - 0.3, T.z_top, T.z_top - 0.8, (150, 152, 156))
        disc(g, T, rd - 0.3, T.z_top - 0.8, ROOF)
    else:
        rd = Rg + 0.1
        for k, a0, a1, F in T.chords(rd):
            cells_grid(g, F, 0, F.L, T.z_roof, T.z_top, F.L, 3.0, lambda i, j: 'louvre', zref=T.z_roof)
        annulus(g, T, Rg, rd, T.z_roof, False, SILVER_D)
        annulus(g, T, rd - 0.4, rd, T.z_top, True, (206, 208, 210))
        ring_face(g, T, rd - 0.4, rd - 0.4, T.z_top, T.z_top - 0.6, (150, 152, 156))
        disc(g, T, rd - 0.4, T.z_top - 0.6, ROOF)
        # решётчатая корона: стойки и кольца (фото «вид с юго-запада 3», «крыша»)
        rl = rd - 1.5
        zc0, zc1 = T.z_top - 0.6, T.z_top + s['crown_h']
        m = int(2 * math.pi * rl / 1.8)
        for k in range(m):
            a = 2 * math.pi * k / m
            obox(g, T.P(a, rl), [-math.sin(a), math.cos(a)], 0.16, 0.16, zc0, zc1, (176, 180, 184), top=False)
        for zz in np.linspace(zc0 + 1.2, zc1, 4):
            for rr_, up in ((rl + 0.09, True), (rl - 0.09, False)):
                pass
            ring_face(g, T, rl + 0.1, rl + 0.1, zz - 0.14, zz, (186, 190, 194))
            ring_face(g, T, rl - 0.1, rl - 0.1, zz, zz - 0.14, (150, 154, 158))
            annulus(g, T, rl - 0.1, rl + 0.1, zz, True, (200, 204, 206))
    # «пластина» ядра
    q = np.array(orient(T.core, 1.0).exterior.coords)
    for i in range(len(q) - 1):
        F = Frame(q[i], q[i + 1])
        if F.L < 0.3:
            continue
        cells_grid(g, F, 0, F.L, ZB, T.core_top, F.L, 3.6, lambda i_, j_, i=i: 'core%d' % ((i + j_) % 3),
                   zref=T.zg)
    flat(g, 'trim', T.core, T.core_top, True, (170, 172, 174))
    # северная: колонна круглых балконов (фото «вид с севера»); южная: вертикальная пилястра (фото «1»)
    if north:
        a = ang(s['balcony_az'])
        bc = T.P(a, Rg + 0.2)
        for f in range(s['nf']):
            z = T.z_glass + f * s['fh'] + 0.05
            base_a = a - math.pi / 2
            cyl(g, bc, 1.5, 1.5, z - 0.25, z, (200, 202, 204), n=10, a0=base_a, a1=base_a + math.pi)
            flat(g, 'trim', Polygon([bc] + [bc + 1.5 * np.array([math.cos(base_a + math.pi * t / 10),
                                                                  math.sin(base_a + math.pi * t / 10)])
                                           for t in range(11)]), z, True, (206, 208, 210))
            cyl(g, bc, 1.46, 1.46, z, z + 1.05, (176, 190, 196), n=10, a0=base_a, a1=base_a + math.pi)
    else:
        a = ang(s['fin_az'])
        p = T.P(a, Rg + 0.6)
        obox(g, p, [math.cos(a), math.sin(a)], 1.6, 1.2, T.z_glass, T.z_roof + 1.0, SILVER)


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
            g.quad('trim', Pq, NOUV, col, UP)


# ============================================================================ экспорт glTF
TILE_IMG = {}
MATS = {
    'stone': dict(rough=0.84, metal=0.0, repeat=True),
    'brick': dict(rough=0.9, metal=0.0, repeat=True),
    'glass': dict(atlas=GLASS, rough=0.12, metal=0.55),
    'matte': dict(atlas=MATTE, rough=0.7, metal=0.1),
    'trim': dict(color=(255, 255, 255), rough=0.65, metal=0.05, vcol=True),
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
        img = d['atlas'].img if 'atlas' in d else TILE_IMG.get(m)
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
    gltf = {"asset": {"version": "2.0", "generator": "build_most.py"},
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
    global STONE_ARR, NEAR_SHOPS
    STONE_ARR = stone_tile()
    TILE_IMG['stone'] = to_img(STONE_ARR)
    TILE_IMG['brick'] = to_img(brick_tile())
    bq = np.array(BOX.poly.minimum_rotated_rectangle.exterior.coords)
    box_side = float(np.mean([np.linalg.norm(bq[i + 1] - bq[i]) for i in range(4)]))
    NEAR_SHOPS = shop_names()
    build_atlases(box_side)
    towers = {k: TowerGeo(k) for k in TOWER}
    for P_ in PARTS:
        if P_.kind in ('mass', 'over', 'bridge', 'pyr'):
            VOLS.append(Vol(P_.osm, P_.poly, P_.bot, P_.top))
    for T in towers.values():
        VOLS.append(Vol(T.osm, T.poly, ZB, T.z_top))
        VOLS.append(Vol(T.osm + '/core', T.core, ZB, T.core_top))

    groups = {k: Group(k) for k in ('Most_Mall', 'Tower_North', 'Tower_South', 'Ground')}
    ctx = build_mall(groups['Most_Mall'])
    for k, T in towers.items():
        build_tower(groups[TOWER[k]['node']], T)
    build_ground(groups['Ground'])
    order = ['Most_Mall', 'Tower_North', 'Tower_South', 'Ground']
    size = write_glb([groups[k] for k in order], OUT, {
        "units": "m", "up": "Y", "north": "-Z",
        "origin": "центр контура OSM way/1331908773 и минимальная отметка рельефа под ним (см. site.json)",
        "site_origin_scene_m": SITE['origin'],
        "optional": "Ground — рельеф участка из site.json, для отдельного просмотра; на карте скрыт",
    })
    tris = sum(groups[k].ntris() for k in order if k != 'Ground')
    print('%s: %.0f KB, %d треугольников без Ground (%s); атласы: glass %dx%d, matte %dx%d' % (
        OUT.name, size / 1024, tris, ', '.join('%s %d' % (k, groups[k].ntris()) for k in order[:-1]),
        GLASS.W, GLASS.H, MATTE.W, MATTE.H))
    print('пол ТРЦ ZREF %.2f м; верх частей: %s; куб %.1f..%.1f; пирамида k=%.2f' % (
        ZREF, ', '.join('%s:%s %.1f' % (P_.osm[-4:], P_.kind, P_.top) for P_ in PARTS), BOX.bot, BOX.top, PYR_K))
    for k, T in towers.items():
        print('башня %s: земля %.2f, кольца %.1f, стекло %.1f..%.1f, верх %.1f (над землёй %.1f), ядро %.1f, '
              'сегментов %d' % (k, T.zg, T.z_rings, T.z_glass, T.z_roof, T.z_top, T.z_top - T.zg, T.core_top, T.n))
    print('вывесок магазинов OSM на фасаде: %d, щитов: %d' % (len(ctx['used']), ctx['post']))
    if '--textures' in sys.argv:
        (HERE / 'preview').mkdir(exist_ok=True)
        GLASS.img.save(HERE / 'preview' / 'atlas_glass.jpg', quality=90)
        MATTE.img.save(HERE / 'preview' / 'atlas_matte.jpg', quality=90)
        TILE_IMG['stone'].save(HERE / 'preview' / 'stone.jpg', quality=90)
        TILE_IMG['brick'].save(HERE / 'preview' / 'brick.jpg', quality=90)


if __name__ == '__main__':
    main()
