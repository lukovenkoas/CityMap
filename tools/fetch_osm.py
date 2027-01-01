# -*- coding: utf-8 -*-
"""Выгрузка OSM через Overpass API в source/osm/raw_bbox.json (единственный шаг конвейера, которому нужна сеть).

    python tools/fetch_osm.py                 # bbox по умолчанию (BBOX ниже)
    python tools/fetch_osm.py S W N E         # свой bbox, градусы

Состав: все ways и отношения multipolygon/building в bbox с полной геометрией (out geom) + узлы с тегами
(деревья, фонари, входы, переходы, POI). Маршруты и associatedStreet не берутся: сборке они не нужны, а их
геометрия уходит далеко за bbox. Старая выгрузка сохраняется рядом как raw_bbox_<дата>.json.
"""
import json
import os
import shutil
import sys
import time
import urllib.parse
import urllib.request

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import path  # noqa: E402

# центр Днепра на правом берегу: от вокзала Дніпро-Головний до Монастирського острова, от набережной до
# Довгої балки и на юг вдоль Набережної Перемоги до аквапарку Happy Day (с запасом; сама область сцены —
# boundary/load_area.geojson)
BBOX = (48.424, 34.995, 48.497, 35.095)
URLS = ('https://overpass-api.de/api/interpreter', 'https://overpass.kumi.systems/api/interpreter')


def main():
    bb = tuple(float(v) for v in sys.argv[1:5]) if len(sys.argv) >= 5 else BBOX
    b = '%.5f,%.5f,%.5f,%.5f' % bb
    q = ('[out:json][timeout:600][maxsize:2000000000];'
         '(way(%s);relation(%s)[type~"^(multipolygon|building)$"];);out geom;'
         'node(%s)(if:count_tags()>0);out;') % (b, b, b)
    data = urllib.parse.urlencode({'data': q}).encode()
    last = None
    for url in URLS:
        try:
            print('Overpass:', url, b)
            t0 = time.time()
            req = urllib.request.Request(url, data=data, headers={'User-Agent': 'citymap-import/1.0'})
            raw = urllib.request.urlopen(req, timeout=900).read()
            print('  %.1f МБ за %.0f с' % (len(raw) / 1e6, time.time() - t0))
            d = json.loads(raw)
            break
        except Exception as ex:   # noqa: BLE001
            last = ex
            print('  ошибка:', ex)
    else:
        raise SystemExit('Overpass недоступен: %s' % last)
    d['bbox'] = {'s': bb[0], 'w': bb[1], 'n': bb[2], 'e': bb[3]}
    d['query'] = q
    out = path('source', 'osm', 'raw_bbox.json')
    if os.path.exists(out):
        old = json.load(open(out, encoding='utf-8')).get('osm3s', {}).get('timestamp_osm_base', 'old')[:10]
        shutil.move(out, path('source', 'osm', 'raw_bbox_%s.json' % old))
    json.dump(d, open(out, 'w', encoding='utf-8'), ensure_ascii=False)
    n = {}
    for e in d['elements']:
        n[e['type']] = n.get(e['type'], 0) + 1
    print('сохранено:', out, n, d.get('osm3s', {}).get('timestamp_osm_base'))


if __name__ == '__main__':
    main()
