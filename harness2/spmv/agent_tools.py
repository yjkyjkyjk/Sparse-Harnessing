"""Expose matrix-local services to the OpenCode coordinator via MCP."""
from concurrent.futures import ThreadPoolExecutor, wait
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import secrets
import threading

from .contracts import encode, parse

TOOLS = [
    {"name": "delegate", "description": "Run one role, then verify and measure any Coder candidate.",
     "inputSchema": {"type": "object", "properties": {
         "role": {"type": "string", "enum": ["planner", "coder", "diagnostician"]},
         "brief": {"type": "string", "maxLength": 4000},
         "evidence_ids": {"type": "array", "maxItems": 12, "items": {"type": "string"}},
     }, "required": ["role", "brief", "evidence_ids"], "additionalProperties": False}},
    {"name": "profile_incumbent", "description": "Initialize the CSR reference if needed and profile the current incumbent.",
     "inputSchema": {"type": "object", "properties": {}, "additionalProperties": False}},
]


HEARTBEAT_SECONDS = 15
CLIENT_DISCONNECTED = (BrokenPipeError, ConnectionResetError, ConnectionAbortedError)


@contextmanager
def serve(dispatch, timeout):
    """Serve only the coordinator process on loopback, with a per-session capability."""
    path = "/" + secrets.token_urlsafe(32)
    closed = threading.Event()

    def call_tool(params, response):
        output = ({"status": "paused"} if closed.is_set() else
                  dispatch(params.get("name"), params.get("arguments", {})))
        return {**response, "result": {"content": [{"type": "text", "text": encode(output)}],
                                       "isError": output.get("status") in {"invalid_request", "paused"}}}

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *_):
            pass

        def reply(self, status, result=None):
            body = encode(result).encode() if result is not None else b""
            try:
                self.send_response(status)
                if body:
                    self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
            except CLIENT_DISCONNECTED:
                pass

        def stream_tool(self, future):
            try:
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.end_headers()
                while True:
                    self.wfile.write(b": keepalive\n\n")
                    self.wfile.flush()
                    if not wait((future,), timeout=HEARTBEAT_SECONDS).done:
                        continue
                    self.wfile.write(f"event: message\ndata: {encode(future.result())}\n\n".encode())
                    self.wfile.flush()
                    break
            except CLIENT_DISCONNECTED:
                future.cancel()

        def authorized(self):
            return secrets.compare_digest(self.path, path) and not self.headers.get("Origin")

        def do_GET(self):
            self.reply(405 if self.authorized() else 404)

        def do_POST(self):
            if not self.authorized():
                self.reply(404)
                return
            try:
                size = int(self.headers.get("Content-Length", "0"))
                if not 0 < size <= 32_768:
                    raise ValueError("Invalid request size")
                request = parse(self.rfile.read(size).decode())
                if not isinstance(request, dict) or request.get("jsonrpc") != "2.0":
                    raise ValueError("Expected a JSON-RPC request")
                method, params = request.get("method"), request.get("params", {})
                if not isinstance(params, dict):
                    raise ValueError("Expected JSON-RPC parameters")
            except (SyntaxError, ValueError):
                self.reply(400)
                return
            if "id" not in request:
                self.reply(202)
                return
            response = {"jsonrpc": "2.0", "id": request["id"]}
            if method == "initialize":
                result = {"protocolVersion": params.get("protocolVersion", "2025-03-26"),
                          "capabilities": {"tools": {}},
                          "serverInfo": {"name": "qiwu-spmv", "version": "1"}}
            elif method == "tools/list":
                result = {"tools": TOOLS}
            elif method == "ping":
                result = {}
            elif method == "tools/call":
                if closed.is_set():
                    self.reply(503)
                    return
                try:
                    future = worker.submit(call_tool, params, response)
                except RuntimeError:
                    self.reply(503)
                    return
                if "text/event-stream" in self.headers.get("Accept", ""):
                    self.stream_tool(future)
                else:
                    self.reply(200, future.result())
                return
            else:
                self.reply(200, {**response, "error": {"code": -32601, "message": "Unknown method"}})
                return
            self.reply(200, {**response, "result": result})

    with ThreadPoolExecutor(max_workers=1) as worker, ThreadingHTTPServer(("127.0.0.1", 0), Handler) as server:
        thread = threading.Thread(target=server.serve_forever, kwargs={"poll_interval": 0.05}, daemon=True)
        thread.start()
        try:
            yield {"type": "remote", "url": f"http://127.0.0.1:{server.server_port}{path}",
                   "oauth": False, "timeout": int(timeout * 1000)}
        finally:
            closed.set()
            server.shutdown()
            thread.join()
            # The executor drains admitted work before the matrix publishes a result.
