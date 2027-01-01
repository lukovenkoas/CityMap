# -*- coding: utf-8 -*-
"""Общие константы и проекция проекта.

Локальная система сцены (метры):
    x — восток, y — север (2D-обработка);
    во viewer/glTF: X = восток, Y = вверх, Z = -север.
Начало координат совпадает с origin модели дома (buildings/home/metadata.json),
поэтому buildings/home/model.glb ставится в (0, 0, 0) без поворота.
Проекция — локальная равнопромежуточная (equirectangular) вокруг origin;
на участке ~1 км искажения < 1 см, этого достаточно.
"""
import json
import math
import os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
HOME_META = json.load(open(os.path.join(ROOT, 'buildings', 'home', 'metadata.json'), encoding='utf-8'))
LAT0 = HOME_META['origin']['lat']
LON0 = HOME_META['origin']['lon']
R_EARTH = 6378137.0
_K = math.radians(1) * R_EARTH
_KX = _K * math.cos(math.radians(LAT0))

HOME_WAYS = (89596764, 435003618)   # контуры ЖК «Баку» в OSM: заменяются моделью buildings/home/model.glb


HOME_HEADING = math.radians(HOME_META.get('local_axis_heading_deg', 19.64))

# Что ещё, кроме двух корпусов, уже есть в buildings/home/model.glb (Baku_Yard, Baku_Neighbors; см. buildings/home/build_baku.py,
# build_neighbors). Прямоугольники в осях модели (s вдоль южного фасада, t вдоль ул. Бандери):
# s0, s1, t0, t1. Здания OSM внутри этой зоны не строятся, деревья и заборы OSM здесь не ставятся.
HOME_COVER_ST = [
    (-4.0, 95.2, 0.5, 113.4),    # двор с оградой и проездами
    (95.2, 112.0, 14.0, 52.0),   # склад на восточной границе двора
    (62.0, 94.0, 54.5, 107.5),   # котлован и дом Старокозацька, 71 к северу от него
]
HOME_PIT_ST = (62.0, 90.0, 54.5, 87.5)   # котлован 4.5 м с уступом 2.6 м у срезанного тыла дома 71 — дыра в рельефе

# Отдельные здания OSM внутри buildings/home/model.glb: узел модели -> контур OSM. Карта их не строит,
# клик по узлу показывает карточку своего здания (как parts у MODEL_LANDMARKS). Высоты — оценка по фото.
HOME_PARTS = {
    'Starokozatska_71': {'osm': 'way/89596846', 'levels': 2, 'height': 12.5,
                         'note': 'исторический дом: уличный фасад по фото пользователя, тыл срезан котлованом '
                                 '(флигель в контуре OSM длиннее, чем сейчас); этажность и высоты — оценка по фото'},
}


def home_st_to_local(s, t):
    c, sn = math.cos(HOME_HEADING), math.sin(HOME_HEADING)
    return (s * c + t * sn, -s * sn + t * c)


def home_rect(s0, s1, t0, t1):
    return [home_st_to_local(s, t) for s, t in ((s0, t0), (s1, t0), (s1, t1), (s0, t1))]


def to_local(lat, lon):
    return ((lon - LON0) * _KX, (lat - LAT0) * _K)


def to_geo(x, y):
    return (LAT0 + y / _K, LON0 + x / _KX)


def P(g):
    """OSM geometry point {'lat','lon'} -> (x, y)."""
    return to_local(g['lat'], g['lon'])


def path(*a):
    return os.path.join(ROOT, *a)


def load_osm():
    return json.load(open(path('source', 'osm', 'raw_bbox.json'), encoding='utf-8'))
