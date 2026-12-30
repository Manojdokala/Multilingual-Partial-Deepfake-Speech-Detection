"""Loopback-only web server for the local research analyzer."""
from __future__ import annotations
import argparse,json,os,threading,webbrowser
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler,ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlsplit,parse_qs,unquote
from application.analyzer_utils import MAX_BYTES

STATIC=Path(__file__).resolve().parent/"static"
STATIC_ROUTES={"/":("index.html","text/html; charset=utf-8"),
               "/style.css":("style.css","text/css; charset=utf-8"),
               "/app.js":("app.js","text/javascript; charset=utf-8")}

def safe_filename(value):
    name=unquote(value or "audio").replace("\\","/").split("/")[-1]
    return "".join(c for c in name if c.isprintable()).strip()[:180] or "audio"

def make_handler(analyzer,port,allow_cors=False):
    class Handler(BaseHTTPRequestHandler):
        server_version="SpeechAnalyzer/1.0"
        def cors_origin(self):
            return self.headers.get("Origin") or "*"
        def send_payload_headers(self,status,kind,size):
            self.send_response(status)
            self.send_header("Content-Type",kind)
            self.send_header("Content-Length",str(size))
            self.send_header("Cache-Control","no-store")
            self.send_header("X-Content-Type-Options","nosniff")
            self.send_header("X-Frame-Options","DENY")
            self.send_header("Referrer-Policy","no-referrer")
            if allow_cors:
                self.send_header("Access-Control-Allow-Origin",self.cors_origin())
                self.send_header("Vary","Origin")
                self.send_header("Access-Control-Allow-Methods","GET, POST, OPTIONS")
                self.send_header("Access-Control-Allow-Headers","Content-Type, X-Filename")
                self.send_header("Access-Control-Allow-Private-Network","true")
            else:
                self.send_header("Content-Security-Policy","default-src 'self'; script-src 'self'; style-src 'self'; media-src 'self' data: blob:; img-src 'self' data:; connect-src 'self'; object-src 'none'; frame-ancestors 'none'; base-uri 'none'")
            self.end_headers()
        def reply(self,value,status=200):
            b=json.dumps(value,ensure_ascii=False,allow_nan=False,separators=(",",":")).encode("utf-8")
            self.send_payload_headers(status,"application/json; charset=utf-8",len(b))
            try:self.wfile.write(b)
            except (BrokenPipeError,ConnectionResetError):pass
        def permitted(self):
            if allow_cors:
                return True
            host=self.headers.get("Host","").lower()
            origin=self.headers.get("Origin")
            allowed={f"127.0.0.1:{port}",f"localhost:{port}"}
            return host in allowed and (origin is None or origin in {"http://"+h for h in allowed})
        def do_OPTIONS(self):
            if not allow_cors:
                return self.reply({"error":"Loopback only."},403)
            self.send_payload_headers(204,"text/plain",0)
        def do_GET(self):
            if not self.permitted():return self.reply({"error":"Loopback only."},403)
            path=urlsplit(self.path).path
            if path=="/api/status":return self.reply(analyzer.status())
            if path in STATIC_ROUTES:
                name,kind=STATIC_ROUTES[path]; b=(STATIC/name).read_bytes()
                self.send_payload_headers(200,kind,len(b));self.wfile.write(b);return
            if path=="/favicon.ico":
                self.send_payload_headers(204,"text/plain",0);return
            return self.reply({"error":"Not found."},404)
        def do_POST(self):
            if not self.permitted():return self.reply({"error":"Loopback only."},403)
            url=urlsplit(self.path)
            try:
                if url.path=="/api/analyze":
                    if self.headers.get("Content-Type","").split(";",1)[0]!="application/octet-stream":
                        return self.reply({"error":"Expected a raw audio upload."},415)
                    n=int(self.headers.get("Content-Length","0"))
                    if n<1 or n>MAX_BYTES:return self.reply({"error":"Choose a file no larger than 25 MB."},413)
                    self.connection.settimeout(90)
                    b=self.rfile.read(n)
                    if len(b)!=n:return self.reply({"error":"Incomplete upload."},400)
                    result=analyzer.analyze(payload=b,name=safe_filename(self.headers.get("X-Filename")))
                elif url.path=="/api/example":
                    key=parse_qs(url.query).get("id",[""])[0]
                    result=analyzer.analyze(example=key)
                else:return self.reply({"error":"Not found."},404)
                return self.reply(result)
            except (ValueError,TimeoutError) as e:return self.reply({"error":str(e)},400)
            except Exception as e:
                print("Analysis error:",repr(e),flush=True)
                return self.reply({"error":str(e)[:350],"note":"No analysis result was generated."},500)
    return Handler

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",type=Path,required=True)
    p.add_argument("--port",type=int,default=8765)
    p.add_argument("--no-browser",action="store_true")
    p.add_argument("--allow-cors",action="store_true",help="Allow cross-origin requests from a frontend such as VoxTrace on localhost or Vercel.")
    args=p.parse_args()
    import torch
    from application.analyzer_engine import Analyzer
    torch.set_num_threads(min(4,os.cpu_count() or 1))
    analyzer=Analyzer(args.root)
    try:server=ThreadingHTTPServer(("127.0.0.1",args.port),make_handler(analyzer,args.port,allow_cors=args.allow_cors))
    except OSError as e:raise SystemExit(f"Could not open local port {args.port}: {e}")
    address=f"http://127.0.0.1:{args.port}/"
    print("Deepfake Speech Analyzer:",address,flush=True)
    if args.allow_cors:
        print("CORS enabled for web frontends (local Vite / Vercel via HTTPS tunnel).",flush=True)
    print("Model checkpoint verified. Encoder loads on first analysis. No uploads leave this computer.",flush=True)
    if not args.no_browser:
        threading.Timer(.5,lambda:webbrowser.open(address)).start()
    try:server.serve_forever()
    except KeyboardInterrupt:print("Server stopped.",flush=True)
    finally:server.server_close()
if __name__=="__main__":main()
