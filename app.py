"""Web demo: python app.py, then open http://127.0.0.1:8000"""
import json
import os
from dataclasses import asdict
from http.server import BaseHTTPRequestHandler, HTTPServer

from src.answer import LLMAnswerer, LLMError
from src.config import load_env
from src.pipeline import RAG

PAGE = """<!doctype html><html lang="en"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>Cybersecurity assistant</title>
<style>:root{color-scheme:light dark;font-family:system-ui,sans-serif}
body{max-width:720px;margin:0 auto;padding:16px}
.warn{background:#fff3cd;color:#333;padding:10px;border-radius:6px}
input{width:100%;box-sizing:border-box;padding:10px;font-size:16px;margin:10px 0}
button{padding:8px 16px;font-size:16px}.src{margin:8px 0;padding:8px;border-left:3px solid #2e7d32}
.none{padding:10px;border:1px solid #c62828;border-radius:6px}small{opacity:.7}</style>
<h1>Cybersecurity awareness assistant</h1>
<p class="warn">Educational project. Answers come only from the loaded CISA and NIST documents and
may be incomplete. This is not professional security or legal advice.</p>
<small id="info"></small>
<input id="q" maxlength="500" placeholder="e.g. How do I recognise a phishing email?">
<button id="go">Ask</button><div id="out"></div>
<script>
const q=document.getElementById('q'),out=document.getElementById('out');
fetch('/info').then(r=>r.json()).then(i=>{document.getElementById('info').textContent=
  'Answer mode: '+i.mode+' | documents: '+i.documents.join('; ')});
function el(tag,text,cls){const e=document.createElement(tag);if(text)e.textContent=text;if(cls)e.className=cls;return e}
async function ask(){
  const question=q.value.trim(); if(!question) return;
  out.textContent='Searching...';
  let res; try{const r=await fetch('/ask',{method:'POST',headers:{'Content-Type':'application/json'},
    body:JSON.stringify({question})}); res=await r.json(); if(!r.ok) throw new Error(res.error||'Error');}
  catch(e){out.textContent='Error: '+e.message;return;}
  out.textContent='';
  if(res.abstained){
    out.append(el('div',"I can't find this in the loaded documents. ("+res.reason+')','none'));
    if(res.closest.length){out.append(el('p','Closest passages (not an answer):'));
      res.closest.forEach(c=>out.append(el('div',c.title+' ('+c.locator+'): '+c.text.slice(0,250)+'...','src')));}
    return;}
  out.append(el('p',res.answer));
  res.citations.forEach(c=>{const d=el('details',null,'src');d.append(el('summary','['+c.n+'] '+c.title+' ('+c.locator+')'));
    d.append(el('div',c.text));out.append(d);});
}
document.getElementById('go').onclick=ask;q.onkeydown=e=>{if(e.key==='Enter')ask()};
</script></html>"""


def make_handler(rag, mode, llm):
    class Handler(BaseHTTPRequestHandler):
        def send(self, status, body, kind="application/json"):
            payload = (body if isinstance(body, str) else json.dumps(body)).encode()
            self.send_response(status)
            self.send_header("Content-Type", f"{kind}; charset=utf-8")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)

        def do_GET(self):
            if self.path == "/":
                self.send(200, PAGE, "text/html")
            elif self.path == "/info":
                self.send(200, {"mode": mode, "documents": [d["title"] for d in rag.config["documents"]]})
            else:
                self.send(404, {"error": "not found"})

        def do_POST(self):
            if self.path != "/ask":
                return self.send(404, {"error": "not found"})
            length = int(self.headers.get("Content-Length") or 0)
            if not 0 < length <= 5000:
                return self.send(400, {"error": "Send a short JSON question."})
            try:
                question = json.loads(self.rfile.read(length))["question"]
                if not isinstance(question, str) or not question.strip() or len(question) > 500:
                    raise ValueError
            except (ValueError, KeyError, TypeError):
                return self.send(400, {"error": "Question must be 1 to 500 characters."})
            try:
                answer = rag.ask(question.strip(), mode, llm=llm)
            except LLMError as error:
                return self.send(502, {"error": str(error)})
            self.send(200, asdict(answer))

    return Handler


if __name__ == "__main__":
    load_env()
    rag = RAG.load(os.environ.get("INDEX_DIR", "index"))
    llm = LLMAnswerer.from_env()
    mode = os.environ.get("ANSWER_MODE") or ("llm" if llm else "extractive")
    port = int(os.environ.get("PORT", 8000))
    print(f"Answer mode: {mode}. Open http://127.0.0.1:{port}")
    HTTPServer(("127.0.0.1", port), make_handler(rag, mode, llm)).serve_forever()
