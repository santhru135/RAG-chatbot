"""A local stand-in for the Firecrawl v2 and NVIDIA chat endpoints, shared by the tests.

It imitates the documented response shapes. It does NOT prove the live services behave the same.
"""

import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

def page(url, title, text, status=200):
    return {"markdown": text, "metadata": {"sourceURL": url, "title": title, "statusCode": status}}


SITE = [
    page("https://shop.example.com/", "Home", "Contoso sells reusable water bottles to hikers and cyclists."),
    page("https://shop.example.com/returns", "Returns", "Returns are accepted within 45 days of delivery."),
    page("https://shop.example.com/copy", "Copy", "Returns are accepted within 45 days of delivery."),
    page("https://shop.example.com/missing", "404", "Page not found, sorry about that one.", 404),
]


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def _send(self, code, body, kind="application/json"):
        self.send_response(code)
        self.send_header("Content-Type", kind)
        self.end_headers()
        self.wfile.write(body.encode())

    def do_POST(self):
        payload = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        self.server.log.append((self.path, self.headers["Authorization"], payload))
        if self.headers["Authorization"] == "Bearer bad":
            return self._send(401, "{}")
        if self.path == "/v2/crawl":
            return self._send(200, json.dumps({"success": True, "id": "job-1"}))
        chunks = ["Returns are accepted within ", "45 days — see [1]."]
        if not payload.get("stream"):
            return self._send(200, json.dumps({"choices": [{"message": {"content": "".join(chunks)}}]}))
        events = [json.dumps({"choices": [{"delta": {"content": c}}]}) for c in chunks]
        self._send(200, "".join(f"data: {e}\n\n" for e in events) + "data: [DONE]\n\n", "text/event-stream")

    def do_GET(self):
        host = f"http://127.0.0.1:{self.server.server_port}"
        if "skip" in self.path:
            return self._send(200, json.dumps({"status": "completed", "data": SITE[2:]}))
        self._send(200, json.dumps({"status": "completed", "data": SITE[:2], "next": host + "/v2/crawl/job-1?skip=2"}))


def start_server():
    """Return ``(server, base_url)``; call ``server.shutdown()`` and ``server_close()`` when done."""
    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    server.log = []
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return server, f"http://127.0.0.1:{server.server_port}"
