"""Open the web page on this computer.

    python scripts/serve_web.py            # then open http://localhost:8000
"""
import argparse
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

WEB = Path(__file__).resolve().parents[1] / "web"


class Page(SimpleHTTPRequestHandler):
    def end_headers(self):      # ask again every time: an old script with a new page shows an empty page
        self.send_header("Cache-Control", "no-cache")
        super().end_headers()


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--port", type=int, default=8000)
    port = ap.parse_args().port
    print(f"http://localhost:{port}")
    ThreadingHTTPServer(("127.0.0.1", port), partial(Page, directory=str(WEB))).serve_forever()
