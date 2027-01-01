# -*- coding: utf-8 -*-
"""Граница тестового участка по естественным рубежам (осевые линии улиц из OSM).

Участок 1 — «клин» вокруг ЖК «Баку»:
    запад  — вул. Степана Бандери (от пр. Лесі Українки до Старокозацької)
    север  — Старокозацька вул. (до пр. Олександра Поля)
    восток — пр. Олександра Поля (пешеходная аллея у парка Глоби)
    юг     — пр. Лесі Українки (северная проезжая часть)

Область сцены = ядро + 100 м контекста, а к северу и западу — дальше, до следующих рубежей:
    запад  — Філософська вул.
    север  — Звивиста вул. / край парку Глоби (~340 м к северу от дома)

Расширение 2 (по просьбе пользователя) — до следующих рубежей включительно (с застройкой по дальней стороне):
    север  — пр. Дмитра Яворницького
    запад  — вул. Надії Алексєєнко
    юг     — вул. Володимира Антоновича
    восток — без изменений у парка; к северу — до театра драмы и комедии, к югу — вдоль пр. Олександра Поля

Расширение 3 (2026-12-30, по скетчу пользователя boundary/sketch_ext3.geojson) — центр правого берега:
    от вокзала Дніпро-Головний и Старого моста до Монастирського острова, от Дніпра до Довгої балки.
    Скетч — ориентир: область собирается из целых кварталов (грани сети проезжих улиц и магистральных путей),
    квартал берётся, если больше половины его площади внутри скетча; край проходит по оси улицы + EXT3_EDGE_M
    (улица с тротуаром целиком в сцене, дома не обрезаны). По Дніпру край — полоса воды EXT3_WATER_M от берега.
    Очень большие грани (промзоны, балки, набережная) обрезаются по скетчу.

Расширение 4 (2027-01-01, по линии пользователя boundary/sketch_ext4.geojson) — юго-восточный угол:
    от прежнего края у Севастопольського парку на юг до вул. Набережна Перемоги, 56-А (Varus) с соседними домами
    и аквапарку Happy Day через дорогу, по воде — по протоке до вершины длинного острова «Т». Прежняя область
    зафиксирована файлом boundary/load_area_v3.geojson. Острова не обрезаются «карманами»: целиком внутри — суша,
    пересечённые краем — на карте вода (решает build_scene.river_islands).

Результат:
    boundary/area.geojson      — исходный полигон (ядро участка)
    boundary/load_area.geojson — фактическая область сцены (ядро + буфер контекста)
"""
import json
import math
import os
import numpy as np
import shapely
import shapely.ops
from shapely.geometry import Polygon, LineString, MultiLineString, Point, box, mapping
from shapely.ops import linemerge, split, unary_union, polygonize, substring
from common import load_osm, P, to_geo, to_local, path

CONTEXT_BUFFER_M = 100.0   # полоса «через дорогу»: здания там показываются упрощённо
FRONTAGE_M = 40.0          # запас за граничной улицей расширения (дома по её дальней стороне)

# расширение на запад и север: Філософська (с юга на север), затем к Бандери и вдоль края парка
EXT_WEST_WAYS = [916235631, 1115187938, 749733263]
EXT_TAIL = [(-50.0, 340.0), (70.0, 345.0), (430.0, 345.0), (660.0, 130.0), (690.0, -40.0), (300.0, -200.0)]

# расширение 2: улицы-рубежи (по имени в OSM) и ручная восточная кромка
EXT2_STREETS = ('вулиця Надії Алексєєнко', 'проспект Дмитра Яворницького', 'вулиця Володимира Антоновича')
EXT2_EAST = [(900.0, 900.0), (900.0, 250.0), (790.0, 40.0), (735.0, -120.0), (660.0, -430.0), (640.0, -1200.0)]
EXT2_NW_CORNER = (-445.0, 775.0)
EXT2_FRONTAGE_M = 45.0     # дома по дальней стороне граничной улицы


# расширение 3
EXT3_SKETCH = 'sketch_ext3.geojson'
EXT3_EDGE_M = 14.0         # от оси граничной улицы наружу: проезжая часть + тротуар
EXT3_WATER_M = 200.0       # полоса Дніпра от берега (и от гаваней, и от мысов)
EXT3_CLOSE_M = 130.0       # «карманы» на краю уже 2 x 130 м заполняются
EXT3_ROADS = ('motorway', 'trunk', 'primary', 'secondary', 'tertiary', 'unclassified', 'residential',
              'living_street', 'motorway_link', 'trunk_link', 'primary_link', 'secondary_link', 'tertiary_link')
EXT3_MAJOR = ('motorway', 'trunk', 'primary', 'secondary', 'tertiary')
# маршрут края: цена ребра = длина x класс x (1 + (удаление от скетча / EXT3_DEV_M)^2) + штраф за поворот
EXT3_DEV_M = 170.0
EXT3_CORRIDOR_M = 350.0    # дальше от линии скетча край не уходит
EXT3_TURN_M = 260.0        # штраф за поворот на 90° (меньше поворотов — ровнее край, без «лесенки» кварталов)
EXT3_CLASS = {'major': 0.75, 'rail': 0.85, 'minor': 1.0, 'service': 1.2, 'gap': 1.4}
EXT3_OPEN_M = 450.0        # перемычка через парк/балку между перекрёстками, не длиннее
EXT3_GAP_M = 600.0         # длина перемычки через разрыв сети (Довга балка ~500 м), не больше

# расширение 4 (2027-01-01, по эскизу пользователя boundary/sketch_ext4.geojson) — юго-восточный угол до
# вул. Набережна Перемоги, 56-А и аквапарку Happy Day (relation/5967956). Эскиз — ориентир: линия нарисована
# на карте Google и привязана по метке адреса 56-А и прежнему краю у Севастопольського парку (точность ~50 м).
EXT4_SKETCH = 'sketch_ext4.geojson'
# край по воде (м, оси сцены): от конца маршрута на суше (EXT4_DRY_END, южнее аквапарку и построек в северном углу
# парку) к берегу, затем по линии эскиза
# по протоке восточнее коси у берега и узкого острова у яхт-клубу
# (оба внутри целиком); в конце — через вершину длинного острова «Т» к прежнему краю, чтобы не было выреза
# вокруг неё (эта вершина на карте — вода); дальше юг длинных островов снаружи целиком
EXT4_DRY_END = (3585.0, -3790.0)
EXT4_WATER = [(3650.0, -3792.0), (3770.0, -3640.0), (3844.0, -3467.0), (3953.0, -3269.0), (4063.0, -3092.0), (4194.0, -2937.0),
              (4330.0, -2800.0), (4450.0, -2722.0), (4545.0, -2682.0), (4615.0, -2620.0), (4648.0, -2545.0),
              (4660.0, -2470.0)]   # последние точки — по касательной к прежнему восточному краю, без излома
# замыкание добавки — точки внутри прежней области (от конца линии по воде обратно к началу маршрута)
EXT4_CLOSE = [(4620.0, -2420.0), (4150.0, -2250.0), (3600.0, -2300.0), (3000.0, -2350.0)]
EXT4_JOIN_M = 250.0        # стык с прежним краем на суше: край сходит с него косо на таком протяжении
EXT4_LOCAL_M = 300.0       # сглаживание края (замыкание EXT3_CLOSE_M) — только в этой полосе вокруг добавки


def _route(pieces, start, end, cost_of):
    """Дейкстра по направленным рёбрам с учётом поворотов. pieces: [(LineString, класс)]."""
    import heapq
    key = lambda p: (round(p[0], 1), round(p[1], 1))   # noqa: E731
    out = {}
    for k, (ls, _) in enumerate(pieces):
        c = list(ls.coords)
        out.setdefault(key(c[0]), []).append((k, False))
        out.setdefault(key(c[-1]), []).append((k, True))
    base = [cost_of(ls, cl) for ls, cl in pieces]
    nodes = [n for n, lst in out.items() if any(base[k] < 1e17 for k, _ in lst)]
    na = np.array(nodes)
    s = nodes[int(np.argmin(((na - start) ** 2).sum(1)))]
    t = nodes[int(np.argmin(((na - end) ** 2).sum(1)))]

    def dirs(ls, rev):
        c = list(ls.coords)
        if rev:
            c = c[::-1]
        a0 = ls.interpolate(0.0 if not rev else ls.length)
        a1 = ls.interpolate(min(8.0, ls.length) if not rev else max(0.0, ls.length - 8.0))
        b1 = ls.interpolate(ls.length if not rev else 0.0)
        b0 = ls.interpolate(max(0.0, ls.length - 8.0) if not rev else min(8.0, ls.length))
        return (math.atan2(a1.y - a0.y, a1.x - a0.x), math.atan2(b1.y - b0.y, b1.x - b0.x), key(c[-1]))
    info = {}
    for k, (ls, _) in enumerate(pieces):
        for rev in (False, True):
            info[(k, rev)] = dirs(ls, rev)
    print('  маршрут: от', [round(v) for v in s], 'до', [round(v) for v in t])
    dist, prev, heap = {}, {}, []
    for k, rev in out[s]:
        st = (k, rev)                # из узла s: если в s конец ребра, идём по нему в обратную сторону
        if base[k] < 1e17:
            dist[st] = base[k]
            heapq.heappush(heap, (base[k], st))
    goal = None
    while heap:
        dc, st = heapq.heappop(heap)
        if dc > dist.get(st, 1e18):
            continue
        a_in, a_out, nd = info[st]
        if nd == t:
            goal = st
            break
        for k, rev in out[nd]:
            nst = (k, rev)
            if k == st[0] or base[k] >= 1e17:
                continue
            th = abs((info[nst][0] - a_out + math.pi) % (2 * math.pi) - math.pi)
            pen = EXT3_TURN_M * (th / (math.pi / 2)) ** 1.5 if th > math.radians(12) else 0.0
            nc = dc + base[k] + pen
            if nc < dist.get(nst, 1e18):
                dist[nst] = nc
                prev[nst] = st
                heapq.heappush(heap, (nc, nst))
    if goal is None:
        print('  достигнуто состояний:', len(dist))
        if os.environ.get('ROUTE_DEBUG'):
            json.dump({'reach': [list(pieces[k][0].coords) for k, _ in dist],
                       'all': [[list(ls.coords), cl, bool(base[i] < 1e17)] for i, (ls, cl) in enumerate(pieces)]},
                      open(os.environ['ROUTE_DEBUG'], 'w'))
        raise SystemExit('ext3: маршрут края не найден')
    seq = [goal]
    while seq[-1] in prev:
        seq.append(prev[seq[-1]])
    coords = []
    for k, rev in reversed(seq):
        c = list(pieces[k][0].coords)
        coords += c[::-1] if rev else c
    return LineString(coords)


def _gather(d, element_polygon, win, service=False):
    """Крупная вода (Дніпро, с дырами-островами) и сеть улиц/путей в окне win -> (water, [(LineString, класс)]).
    service — брать и служебные проезды (без парковочных и подъездных к домам)."""
    water, lines = [], []
    for e in d['elements']:
        t = e.get('tags', {})
        if e['type'] == 'node':
            continue
        if t.get('natural') == 'water' or t.get('waterway') == 'riverbank':
            pg = element_polygon(e)
            if pg is not None and pg.area > 500000 and pg.intersects(win):
                water.append(pg)
            continue
        if e['type'] != 'way' or len(e.get('geometry') or []) < 2:
            continue
        hw, rw = t.get('highway'), t.get('railway')
        if hw in EXT3_ROADS and t.get('area') != 'yes' and 'tunnel' not in t:
            cl = 'major' if hw.split('_')[0] in EXT3_MAJOR else 'minor'
        elif rw == 'rail' and 'service' not in t and 'tunnel' not in t:
            cl = 'rail'
        elif service and hw == 'service' and t.get('service') not in ('parking_aisle', 'driveway', 'drive-through') \
                and t.get('area') != 'yes' and 'tunnel' not in t:
            cl = 'service'
        else:
            continue
        ls = LineString([P(p) for p in e['geometry'] if p])
        if ls.intersects(win):
            lines.append((ls, cl))
    water = unary_union(water).intersection(win)
    shapely.prepare(water)
    return water, lines


def _edge_route(d, element_polygon, lines, water, win, dry, keep):
    """Край области на суше: непрерывный маршрут по улицам (и магистральным путям) вдоль линии dry, от её
    начала до конца; прежнюю область keep (с запасом 40 м) и воду не пересекает."""
    start, end = np.array(dry.coords[0]), np.array(dry.coords[-1])
    # узлы сети: все линии разрезаются в пересечениях
    noded = unary_union([ls for ls, _ in lines])
    tree = shapely.STRtree([ls for ls, _ in lines])
    pieces = []
    for pc in getattr(noded, 'geoms', [noded]):
        if pc.length < 0.5:
            continue
        mid = pc.interpolate(0.5, normalized=True)
        cand = tree.query(mid.buffer(0.05))
        cls = [lines[int(k)][1] for k in cand if lines[int(k)][0].distance(mid) < 0.05]
        cl = next(c for c in ('major', 'minor', 'service', 'rail') if c in cls)
        # длинный кусок улицы режется на отрезки ~40 м: в коридор вдоль скетча может войти и часть улицы
        n = max(1, int(math.ceil(pc.length / 40.0)))
        for k in range(n):
            sub = substring(pc, pc.length * k / n, pc.length * (k + 1) / n)
            if sub.length > 0.2:
                pieces.append((sub, cl))
    inner = keep.buffer(40.0)     # прежняя область внутри с запасом: край обходит её, а не огибает выступом
    shapely.prepare(inner)

    def cost_of(ls, cl):
        if ls.intersects(inner) or ls.intersects(water):
            return 1e18
        pts = [ls.interpolate(f, normalized=True) for f in (0.0, 0.25, 0.5, 0.75, 1.0)]
        devs = [dry.distance(p) for p in pts]
        if max(devs) > EXT3_CORRIDOR_M:
            return 1e18
        dev = np.mean(devs)
        return ls.length * EXT3_CLASS[cl] * (1.0 + (dev / EXT3_DEV_M) ** 2)
    # перемычки через разрывы сети (балка, ж/д узел): прямые между ближайшими узлами разных связных кусков,
    # не через дома и воду; дороже улиц (EXT3_CLASS['gap']), поэтому используются только там, где улиц нет
    blds = [element_polygon(e) for e in d['elements'] if e['type'] != 'node' and 'building' in e.get('tags', {})]
    blds = unary_union([b.buffer(6.0) for b in blds if b is not None and b.intersects(win)])
    shapely.prepare(blds)
    key = lambda p: (round(p[0], 1), round(p[1], 1))   # noqa: E731
    par = {}

    def root(a):
        while par.setdefault(a, a) != a:
            par[a] = par[par[a]]
            a = par[a]
        return a
    for ls, cl in pieces:
        if cost_of(ls, cl) < 1e17:
            par[root(key(ls.coords[0]))] = root(key(ls.coords[-1]))
    nodes = list(par)
    comp = np.array([hash(root(n)) for n in nodes])
    pts = shapely.points(np.array(nodes))
    ntree = shapely.STRtree(pts)
    best = {}
    for i, n in enumerate(nodes):
        for j in ntree.query(pts[i], predicate='dwithin', distance=EXT3_GAP_M):
            j = int(j)
            if comp[j] == comp[i]:
                continue
            pair = (min(comp[i], comp[j]), max(comp[i], comp[j]))
            dd = math.dist(n, nodes[j])
            best.setdefault(pair, []).append((dd, i, j))
    n_gap = 0
    for pair, lst in best.items():
        lst.sort()
        got = 0
        for dd, i, j in lst[:600]:
            ls = LineString([nodes[i], nodes[j]])
            if ls.intersects(blds) or ls.intersects(water):
                continue
            pieces.append((ls, 'gap'))
            got += 1
            n_gap += 1
            if got >= 6:
                break
    # и напрямую через открытые места (парки, балки, пустыри) между перекрёстками в коридоре
    deg = {}
    for ls, cl in pieces:
        if cl != 'gap':
            for q in (key(ls.coords[0]), key(ls.coords[-1])):
                deg[q] = deg.get(q, 0) + 1
    junc = [q for q in nodes if deg.get(q, 0) != 2 and dry.distance(Point(q)) < EXT3_CORRIDOR_M]
    jp = shapely.points(np.array(junc))
    jtree = shapely.STRtree(jp)
    n_open = 0
    for i, q in enumerate(junc):
        for j in jtree.query(jp[i], predicate='dwithin', distance=EXT3_OPEN_M):
            j = int(j)
            if j <= i or math.dist(q, junc[j]) < 60:
                continue
            ls = LineString([q, junc[j]])
            if ls.intersects(blds) or ls.intersects(water):
                continue
            pieces.append((ls, 'gap'))
            n_open += 1
    print('  перемычек через разрывы сети: %d, через открытые места: %d' % (n_gap, n_open))
    return _route(pieces, start, end, cost_of)


def ext3_polygon(d, element_polygon, keep):
    """Область по скетчу. Край на суше — непрерывный маршрут по улицам (и магистральным путям) вдоль линии
    скетча; со стороны Дніпра — полоса воды EXT3_WATER_M от берега, не дальше середины пролива до островов.
    keep — прежняя область: маршрут её не пересекает. -> (land, water, sketch)"""
    g = json.load(open(path('boundary', EXT3_SKETCH), encoding='utf-8'))['features'][0]['geometry']['coordinates'][0]
    sketch = Polygon([to_local(la, lo) for lo, la in g]).buffer(0)
    win = sketch.buffer(900)
    water, lines = _gather(d, element_polygon, win)
    # линия скетча по суше: часть кольца от СЗ до ЮВ выхода к воде
    ring = sketch.exterior
    cut = ring.difference(water)
    dry = max((x for x in getattr(cut, 'geoms', [cut]) if x.geom_type == 'LineString'), key=lambda x: x.length)
    if dry.geom_type != 'LineString':
        dry = linemerge(dry)
    route = _edge_route(d, element_polygon, lines, water, win, dry, keep)
    # маршрут продлевается от концов в воду и делит окно на две части; берётся та, где дом
    c = list(route.coords)

    def outward(p, q):
        L = math.dist(p, q) or 1
        return (p[0] + (p[0] - q[0]) / L * 3000, p[1] + (p[1] - q[1]) / L * 3000)
    a = route.interpolate(min(60.0, route.length / 4)).coords[0]
    b = route.interpolate(max(route.length - 60.0, route.length * 3 / 4)).coords[0]
    def to_water(p, q):
        """Продление конца маршрута: к ближайшей воде и дальше в том же направлении (а не вдоль берега)."""
        w = shapely.ops.nearest_points(Point(p), water)[1]
        L = math.dist(p, (w.x, w.y))
        if L < 1.0:
            return [outward(p, q)]
        ux, uy = (w.x - p[0]) / L, (w.y - p[1]) / L
        return [(w.x + ux * 3000, w.y + uy * 3000)]
    cut_line = LineString(to_water(c[0], a)[::-1] + c + to_water(c[-1], b))
    region = None
    for pg in split(box(*win.bounds), cut_line).geoms:
        if pg.contains(Point(55, 40)):
            region = pg
    region = region.intersection(sketch.buffer(700))
    land_all = region.difference(water)
    parts = sorted(getattr(land_all, 'geoms', [land_all]), key=lambda x: -x.area)
    main = parts[0]
    land = main.union(route.buffer(EXT3_EDGE_M, quad_segs=4).difference(water))   # граничная улица целиком
    # вода: полоса от берега; к островам — не дальше середины пролива (сами острова не задеваются)
    wat = water.intersection(main.buffer(EXT3_WATER_M)).intersection(region)
    islands = [x for x in parts[1:] if x.area > 200]
    for isl in islands:
        gap = isl.distance(main)
        if gap < 2 * EXT3_WATER_M:
            wat = wat.difference(isl.buffer(max(10.0, gap / 2)))
    print('ext3: маршрут края %.1f км, суша %.2f км2, вода %.2f км2, островов рядом: %d' % (
        route.length / 1000, land.area / 1e6, wat.area / 1e6, len(islands)))
    return land, wat, sketch, route, unary_union(islands) if islands else Polygon()


def _chaikin(coords, n=3):
    """Сглаживание ломаной (концы на месте)."""
    c = [tuple(p) for p in coords]
    for _ in range(n):
        out = [c[0]]
        for a, b in zip(c[:-1], c[1:]):
            out += [(0.75 * a[0] + 0.25 * b[0], 0.75 * a[1] + 0.25 * b[1]),
                    (0.25 * a[0] + 0.75 * b[0], 0.25 * a[1] + 0.75 * b[1])]
        c = out + [c[-1]]
    return c


def ext4_polygon(d, element_polygon, keep):
    """Расширение 4: юго-восточный угол по линии пользователя (boundary/sketch_ext4.geojson). На суше край —
    маршрут по улицам вдоль линии (как в расширении 3), по воде — плавная линия EXT4_WATER по протоке между
    берегом и длинными островами; острова, которые она пересекла бы, на карте — вода (см. build_scene).
    keep — прежняя область. -> (полигон добавки, маршрут края)"""
    g = json.load(open(path('boundary', EXT4_SKETCH), encoding='utf-8'))['features'][0]['geometry']['coordinates']
    line = LineString([to_local(la, lo) for lo, la in g])
    win = line.buffer(900)
    # между Мандриківською и Набережною Перемоги у 56-А улиц нет, только служебные проезды
    water, lines = _gather(d, element_polygon, win, service=True)
    filled = unary_union([Polygon(q.exterior) for q in getattr(water, 'geoms', [water]) if q.geom_type == 'Polygon'])
    # линия по суше: от начала до выхода к воде
    hit = line.intersection(filled.boundary)
    s_in = min(line.project(p) for p in getattr(hit, 'geoms', [hit]))
    # начало — на прежнем краю (эскиз начинается от него, привязка ~100 м), конец — у берега южнее аквапарку
    # и построек в углу парку (EXT4_DRY_END), а не у самого аквапарку, как на эскизе
    start0 = shapely.ops.nearest_points(keep.exterior, Point(line.coords[0]))[0]
    dry = LineString([start0.coords[0]] + list(substring(line, 0.0, s_in).coords)[:-1] + [EXT4_DRY_END])
    route = _edge_route(d, element_polygon, lines, water, win, dry, keep)
    # замыкание: от начала маршрута — косо назад к прежнему краю (точка в EXT4_JOIN_M вдоль него от ближайшей,
    # 30 м внутрь), а не по перпендикуляру: иначе на стыке двух параллельных улиц край идёт ступенькой
    ring_in = keep.buffer(-30.0).exterior
    s0 = ring_in.project(Point(route.coords[0]))
    far = route.interpolate(0.5, normalized=True)
    p_in = max((ring_in.interpolate((s0 + k * EXT4_JOIN_M) % ring_in.length) for k in (-1, 1)),
               key=lambda q: q.distance(far)).coords[0]
    close = EXT4_CLOSE + [p_in]
    for p in close:
        if not keep.contains(Point(p)):
            raise SystemExit('ext4: точка замыкания %s вне прежней области' % (p,))
    wet = _chaikin([route.coords[-1]] + EXT4_WATER)
    add = Polygon(list(route.coords) + wet[1:] + close).buffer(0)
    add = max(getattr(add, 'geoms', [add]), key=lambda x: x.area)
    print('ext4: маршрут края %.1f км, добавка %.2f км2 (суша %.2f, вода %.2f)' % (
        route.length / 1000, add.difference(keep).area / 1e6, add.difference(keep).difference(filled).area / 1e6,
        add.difference(keep).intersection(filled).area / 1e6))
    return add, route


def _extend(ls, d=6000.0, tail=150.0):
    """Продлить линию за оба конца по направлению хорды последних ~150 м."""
    c = list(ls.coords)
    a = ls.interpolate(min(tail, ls.length / 3)).coords[0]
    b = ls.interpolate(max(ls.length - tail, ls.length * 2 / 3)).coords[0]

    def far(p, q):
        L = math.dist(p, q) or 1
        return (q[0] + (q[0] - p[0]) / L * d, q[1] + (q[1] - p[1]) / L * d)
    return LineString([far(a, c[0])] + c + [far(b, c[-1])])


def ext2_polygon(d):
    lines = []
    for nm in EXT2_STREETS:
        ls = [LineString([P(g) for g in e['geometry']]) for e in d['elements']
              if e['type'] == 'way' and e.get('tags', {}).get('name') == nm and e['tags'].get('highway')]
        m = linemerge(MultiLineString(ls))
        parts = sorted(getattr(m, 'geoms', [m]), key=lambda g: -g.length)
        if nm.endswith('Алексєєнко'):
            # два куска с разрывом у Лесі Українки: южный (длинный) + северный
            south, north = parts[0], parts[1]
            # севернее Бородінської улица кончается: кромка идёт к началу проспекта у Вокзальної площі
            c = [p for p in south.coords if p[1] > -400] + list(north.coords) + [EXT2_NW_CORNER]
            lines.append(_extend(LineString(c), tail=60.0))
        elif nm.startswith('проспект'):
            # дублёр: берём северную проезжую часть
            lines.append(_extend(max(parts[:2], key=lambda g: g.centroid.y)))
        else:
            lines.append(_extend(parts[0]))
    lines.append(LineString(EXT2_EAST))
    region = box(-3000, -3000, 3000, 3000)
    home = Point(55, 40)
    for ln in lines:
        pieces = split(region, ln)
        region = next(g for g in pieces.geoms if g.buffer(1e-6).contains(home) or g.contains(home))
    return region


# (way id, развернуть?) — по часовой стрелке от юго-западного угла
CHAIN = [
    (31237818, False),    # Бандери, короткий участок у перекрёстка
    (376951472, False),   # Бандери → Старокозацька
    (441993607, False),   # Старокозацька → восток
    (688115351, False),   # связка к аллее
    (355400417, False),   # пр. Олександра Поля → юг
    (244865701, False),   # Лесі Українки (северная проезжая часть) → запад
]


def main():
    from build_scene import element_polygon
    d = load_osm()
    ways = {e['id']: e for e in d['elements'] if e['type'] == 'way'}
    ring = []
    for wid, rev in CHAIN:
        pts = [P(g) for g in ways[wid]['geometry']]
        if rev:
            pts.reverse()
        ring.extend(pts)
    core = Polygon(ring).buffer(0)
    ext_ring = [(-333.0, -230.0)]
    for wid in EXT_WEST_WAYS:
        ext_ring += [P(g) for g in ways[wid]['geometry']]
    ext_ring += EXT_TAIL
    ext = Polygon(ext_ring).buffer(0).buffer(FRONTAGE_M, join_style='round')
    # Область расширения 2 зафиксирована файлом boundary/load_area_v2.geojson (сцена до 2026-12-30): пересчёт
    # по свежему OSM сдвигает её углы (линии улиц продлеваются на 6 км). Без файла — пересчёт, как раньше.
    def read_area(fn):
        g = json.load(open(fn, encoding='utf-8'))['features'][0]['geometry']['coordinates'][0]
        return Polygon([to_local(la, lo) for lo, la in g])
    # Так же область расширения 3 зафиксирована файлом boundary/load_area_v3.geojson (сцена до 2027-01-01):
    # свежая выгрузка OSM не сдвигает её край. Без файла — пересчёт расширения 3 по скетчу.
    v2 = path('boundary', 'load_area_v2.geojson')
    v3 = path('boundary', 'load_area_v3.geojson')
    if os.path.exists(v3):
        load = read_area(v3)
    else:
        if os.path.exists(v2):
            load = read_area(v2)
        else:
            load = core.buffer(CONTEXT_BUFFER_M, join_style='round', quad_segs=8).union(ext)
            load = load.union(ext2_polygon(d).buffer(EXT2_FRONTAGE_M, join_style='mitre'))
        land3, water3, sketch, route, islands = ext3_polygon(d, element_polygon, load)
        load = load.union(land3).union(water3)
        # без «карманов»: вогнутости уже 2 x EXT3_CLOSE_M заполняются (их содержимое не важно, но дырок быть не должно)
        load = load.buffer(EXT3_CLOSE_M, quad_segs=8).buffer(-EXT3_CLOSE_M, quad_segs=8)
        # острова (Монастирський и др.) — снаружи целиком: ни берега, ни деревьев, только вода вокруг
        load = load.difference(islands.buffer(8.0))
        json.dump([[round(x, 1), round(y, 1)] for x, y in route.coords],
                  open(path('boundary', 'ext3_route.json'), 'w'))   # для проверки на карте
    # расширение 4: юго-восточный угол. Сглаживание (замыкание) — только около добавки, чтобы не заполнить
    # вырезы вокруг островов в остальной части края; окно шире полосы, чтобы его край не дал своих «заплат»
    add4, route4 = ext4_polygon(d, element_polygon, load)
    near = add4.buffer(EXT4_LOCAL_M)
    local = load.intersection(add4.buffer(2 * EXT4_LOCAL_M)).union(add4)
    local = local.buffer(EXT3_CLOSE_M, quad_segs=8).buffer(-EXT3_CLOSE_M, quad_segs=8)
    load = load.union(local.intersection(near))
    json.dump([[round(x, 1), round(y, 1)] for x, y in route4.coords],
              open(path('boundary', 'ext4_route.json'), 'w'))   # для проверки на карте
    # здания на краю: если здание взято (его точка внутри), в сцену входит весь его контур
    edge = load.boundary
    for e in d['elements']:
        t = e.get('tags', {})
        if e['type'] == 'node' or 'building' not in t:
            continue
        pg = element_polygon(e)
        if pg is None or not pg.intersects(edge):
            continue
        if load.contains(pg.representative_point()):
            load = load.union(pg.buffer(4.0, join_style='mitre'))
    load = load.buffer(20).buffer(-20)
    print('частей области:', [round(g.area) for g in getattr(load, 'geoms', [load])])
    load = max(getattr(load, 'geoms', [load]), key=lambda g: g.area)
    load = Polygon(load.exterior).simplify(1.0)

    print('load: %.2f км2' % (load.area / 1e6))

    def geo(poly):
        def f(xy):
            lat, lon = to_geo(xy[:, 0], xy[:, 1])
            return np.column_stack([lon, lat])
        return shapely.transform(poly, f)

    for name, poly, props in (
        ('area.geojson', core, {'name': 'Участок 1: ЖК «Баку» и квартал до пр. Лесі Українки',
                                'source': 'OSM ways ' + ', '.join(str(w) for w, _ in CHAIN)}),
        ('load_area.geojson', load, {'name': 'Область сцены: центр правого берега от вокзала Дніпро-Головний до '
                                       'Архієрейської протоки (Монастирський острів снаружи), от Дніпра до Довгої балки и на юг вдоль '
                                       'Набережної Перемоги до аквапарку Happy Day: по эскизам пользователя, край — по '
                                       'улицам и воде + прежняя область вокруг ЖК «Баку»'}),
    ):
        fc = {'type': 'FeatureCollection', 'features': [
            {'type': 'Feature', 'properties': dict(props, area_m2=round(poly.area)),
             'geometry': mapping(geo(poly))}]}
        json.dump(fc, open(path('boundary', name), 'w', encoding='utf-8'), ensure_ascii=False, indent=1)
        print(name, 'area m2 =', round(poly.area), 'bounds =', [round(v) for v in poly.bounds])


if __name__ == '__main__':
    main()
