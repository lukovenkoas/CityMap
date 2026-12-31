# -*- coding: utf-8 -*-
"""Варианты хрущёвки разной длины (2..6 подъездов) из генератора buildings/khrushchyovka/khrushchyovka.py.

Запуск:
  "C:\\Program Files\\Blender 5.3\\blender.exe" -b --factory-startup --python tools/gen_khrushchyovka.py

Исходный скрипт не меняется: он читается как текст, в нём точечно подменяются захардкоженные под
длину 45 м координаты (водостоки, трубы/антенны на крыше), после чего его функции вызываются для
каждого варианта. Атлас текстур один на все варианты (тот же seed, что и в исходнике).
Результат: processed/models/khrushchyovka.glb с мешами khr_2 ... khr_6 (N подъездов, длина 15·N м,
ширина 12 м, 5 этажей). Начало координат — центр пятна; фасад с подъездами смотрит в +Z (glTF).
"""
import os
import random
import tempfile

import bpy

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC = os.path.join(ROOT, 'buildings', 'khrushchyovka', 'khrushchyovka.py')
OUT = os.path.join(ROOT, 'processed', 'models', 'khrushchyovka.glb')

src = open(SRC, encoding='utf-8').read()
src = src.rsplit('\nmain()', 1)[0]


def sub(a, b):
    global src
    assert a in src, 'в исходнике не найдено: ' + a
    src = src.replace(a, b)


sub('OUT = r"C:\\Temp\\3D\\out"', 'OUT = %r' % tempfile.mkdtemp(prefix='khr_'))
for x in ('5.0', '22.5', '41.0', '13.5', '28.5', '34.5', '31.0', '17.0'):
    sub('(%s, D' % x, '(%s * L / 45.0, D' % x)
sub('x, y = 25.0, D', 'x, y = 25.0 * L / 45.0, D')
sub('for x in (6.0 - 0.2, 21.0 - 0.2, 36.0 - 0.2):', "for x in [i * BAY - 0.2 for i, b in enumerate(FRONT) if b == 's']:")
sub('for x in (9.0, 21.0, 39.0):', 'for x in [s * 15.0 + 9.0 for s in range(len(FRONT) // 5)]:')

ns = {'__name__': 'khr'}
exec(compile(src, SRC, 'exec'), ns)

# секции по 5 пролётов (3 м): один подъезд ('s') на секцию; взяты из исходных FRONT/BACK
F_FIRST, F_MID, F_LAST = ['w', 'w', 's', 'w', 'b'], [['b', 'W', 's', 'w', 'b'], ['b', 'w', 's', 'W', 'b']], ['b', 'w', 's', 'w', 'W']
B_FIRST, B_MID, B_LAST = ['W', 'b', 'k', 'w', 'b'], [['k', 'w', 'W', 'b', 'k'], ['k', 'b', 'w', 'W', 'k']], ['w', 'b', 'k', 'w', 'W']

for o in list(bpy.data.objects):
    bpy.data.objects.remove(o)
img = ns['build_atlas']()
objs, mat = [], None
for n in range(2, 7):
    random.seed(100 + n)
    front = F_FIRST + sum((random.choice(F_MID) for _ in range(n - 2)), []) + F_LAST
    back = B_FIRST + sum((random.choice(B_MID) for _ in range(n - 2)), []) + B_LAST
    ns['FRONT'], ns['BACK'] = front, back
    ns['L'] = ns['BAY'] * len(front)
    ob = ns['make_object'](img)
    ob.name = ob.data.name = 'khr_%d' % n
    if mat is None:
        mat = ob.data.materials[0]
    else:
        old = ob.data.materials[0]
        ob.data.materials[0] = mat
        bpy.data.materials.remove(old)
    objs.append(ob)
    print('VARIANT', ob.name, 'L=%.0f' % ns['L'], ''.join(front))

bpy.ops.object.select_all(action='DESELECT')
for ob in objs:
    ob.select_set(True)
bpy.context.view_layer.objects.active = objs[0]
os.makedirs(os.path.dirname(OUT), exist_ok=True)
bpy.ops.export_scene.gltf(filepath=OUT, export_format='GLB', use_selection=True, export_apply=True,
                          export_yup=True, export_image_format='JPEG', export_jpeg_quality=88,
                          export_cameras=False, export_lights=False)
print('EXPORTED', OUT, os.path.getsize(OUT))
