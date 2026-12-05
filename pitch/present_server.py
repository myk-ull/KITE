"""Serve the repo for the pitch deck and log slide changes (wall-clock ms) for rebuilding the video later.

Run from anywhere: python3 pitch/present_server.py [port]. Slide changes POSTed by slides.html go to
pitch/recordings/<session>/slides.jsonl; voice is recorded separately by pitch/record_voice.sh into the same folder.
"""
import json, sys, time
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REC = ROOT / "pitch" / "recordings"
LATEST = REC / "latest.txt"


def session_dir():
    """The session the voice recorder started, else a new one."""
    if LATEST.exists():
        path = Path(LATEST.read_text().strip())
        if path.is_dir():
            return path
    path = REC / time.strftime("%Y%m%d-%H%M%S")
    path.mkdir(parents=True, exist_ok=True)
    LATEST.write_text(str(path))
    return path


class Handler(SimpleHTTPRequestHandler):
    def do_POST(self):
        if self.path != "/log":
            self.send_error(404)
            return
        body = self.rfile.read(int(self.headers.get("Content-Length", 0)) or 0)
        try:
            event = json.loads(body or b"{}")
        except ValueError:
            event = {"raw": body.decode(errors="replace")}
        event["server_ms"] = round(time.time() * 1000)
        with (session_dir() / "slides.jsonl").open("a") as f:
            f.write(json.dumps(event) + "\n")
        self.send_response(204)
        self.end_headers()

    def end_headers(self):
        self.send_header("Cache-Control", "no-store")
        super().end_headers()

    def log_message(self, *args):
        pass


if __name__ == "__main__":
    port = int(sys.argv[1]) if len(sys.argv) > 1 else 8770
    REC.mkdir(parents=True, exist_ok=True)
    print(f"serving {ROOT} on http://127.0.0.1:{port}/pitch/slides.html", flush=True)
    ThreadingHTTPServer(("127.0.0.1", port), partial(Handler, directory=str(ROOT))).serve_forever()
