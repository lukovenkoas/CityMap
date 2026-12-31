# -*- coding: utf-8 -*-
"""Сборка публичной копии для GitHub Pages: python tools/build_pages.py [выходная папка]

Кладёт в _site/ только то, что нужно просмотрщику в сети: viewer/ целиком и все
файлы, на которые ссылается processed/scene.json (чанки, текстуры, модель дома,
модели ориентиров). Исходники (source/, фото зданий, *.blend) не публикуются.
Структура папок сохраняется: пути в viewer/main.js и scene.json относительные.
"""
import json
import os
import shutil
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = sys.argv[1] if len(sys.argv) > 1 else os.path.join(ROOT, '_site')
EXTS = {'.glb', '.dds', '.png', '.jpg', '.jpeg', '.json', '.webp'}


def refs_from_scene():
    processed = os.path.join(ROOT, 'processed')
    with open(os.path.join(processed, 'scene.json'), encoding='utf-8') as f:
        scene = json.load(f)
    refs = set()

    def walk(x):
        if isinstance(x, str):
            if os.path.splitext(x)[1].lower() in EXTS:
                refs.add(x)
        elif isinstance(x, dict):
            for v in x.values():
                walk(v)
        elif isinstance(x, list):
            for v in x:
                walk(v)

    walk(scene)
    refs.add('scene.json')  # сам на себя не ссылается, а main.js грузит его напрямую
    return processed, refs


def main():
    processed, refs = refs_from_scene()
    if os.path.isdir(OUT):
        shutil.rmtree(OUT)
    os.makedirs(OUT)

    # просмотрщик целиком (index.html, main.js, локальный three.js)
    shutil.copytree(os.path.join(ROOT, 'viewer'), os.path.join(OUT, 'viewer'))
    # корень сайта -> редирект на viewer/
    shutil.copy(os.path.join(ROOT, 'index.html'), os.path.join(OUT, 'index.html'))
    open(os.path.join(OUT, '.nojekyll'), 'w').close()

    # всё, на что ссылается scene.json, с сохранением путей от корня проекта
    files, missing, total = 0, [], 0
    for ref in sorted(refs):
        src = os.path.normpath(os.path.join(processed, ref))
        rel = os.path.relpath(src, ROOT)
        if rel.startswith('..'):
            missing.append(ref)
            continue
        if not os.path.isfile(src):
            missing.append(ref)
            continue
        dst = os.path.join(OUT, rel)
        os.makedirs(os.path.dirname(dst), exist_ok=True)
        shutil.copy2(src, dst)
        files += 1
        total += os.path.getsize(src)
    if missing:
        sys.exit('Нет файлов из scene.json: ' + ', '.join(missing))
    print('_site: %d файлов сцены, %.1f МБ (+ viewer/)' % (files, total / 1e6))


if __name__ == '__main__':
    main()
