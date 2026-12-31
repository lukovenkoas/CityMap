# -*- coding: utf-8 -*-
"""Локальный сервер просмотрщика: python tools/serve.py [порт]  ->  http://localhost:8080/viewer/

Раздаёт папку проекта (viewer/, processed/, home/) только на localhost.
MIME-типы задаются явно: на Windows реестр иногда отдаёт .js как text/plain,
и тогда браузер не запускает ES-модули.
"""
import functools
import http.server
import os
import socket
import sys
import webbrowser

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PORT = next((int(a) for a in sys.argv[1:] if a.isdigit()), 8080)


class Handler(http.server.SimpleHTTPRequestHandler):
    extensions_map = {
        '': 'application/octet-stream', '.html': 'text/html; charset=utf-8', '.js': 'text/javascript',
        '.mjs': 'text/javascript', '.css': 'text/css', '.json': 'application/json', '.glb': 'model/gltf-binary',
        '.png': 'image/png', '.jpg': 'image/jpeg', '.jpeg': 'image/jpeg', '.geojson': 'application/geo+json',
    }

    def end_headers(self):
        self.send_header('Cache-Control', 'no-cache')
        super().end_headers()

    def log_message(self, fmt, *args):
        pass


class Server(http.server.ThreadingHTTPServer):
    # На Windows SO_REUSEADDR позволяет второму процессу занять тот же порт «поверх» первого —
    # тогда два сервера тихо делят 8080. Запрещаем это: второй запуск сообщит, что порт занят.
    allow_reuse_address = False
    daemon_threads = True

    def server_bind(self):
        if hasattr(socket, 'SO_EXCLUSIVEADDRUSE'):
            self.socket.setsockopt(socket.SOL_SOCKET, socket.SO_EXCLUSIVEADDRUSE, 1)
        super().server_bind()


if __name__ == '__main__':
    try:
        srv = Server(('127.0.0.1', PORT), functools.partial(Handler, directory=ROOT))
    except OSError:
        print('Порт %d уже занят — вероятно, сервер уже запущен в другом окне.' % PORT)
        print('Откройте http://localhost:%d/viewer/ или запустите с другим портом: python tools/serve.py 8081' % PORT)
        sys.exit(1)
    url = 'http://localhost:%d/viewer/' % PORT
    print('Просмотрщик:', url, '(Ctrl+C — остановить)')
    if '--no-browser' not in sys.argv:
        webbrowser.open(url)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
