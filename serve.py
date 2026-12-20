"""Serve the tour locally with caching disabled, so edits always show up.

    python3 serve.py            # http://localhost:8765
    python3 serve.py 9000       # another port

Python's plain http.server sends no cache headers, so browsers may keep an
old viewer.css or viewer.js next to a newer file after an edit.
"""
import functools
import http.server
import os
import sys


class NoCacheHandler(http.server.SimpleHTTPRequestHandler):
    def end_headers(self):
        self.send_header("Cache-Control", "no-store")
        super().end_headers()


def main():
    port = int(sys.argv[1]) if len(sys.argv) > 1 else 8765
    root = os.path.join(os.path.dirname(os.path.abspath(__file__)), "tour")
    handler = functools.partial(NoCacheHandler, directory=root)
    with http.server.ThreadingHTTPServer(("127.0.0.1", port), handler) as httpd:
        print(f"Serving {root} at http://localhost:{port} (no cache)")
        httpd.serve_forever()


if __name__ == "__main__":
    main()
