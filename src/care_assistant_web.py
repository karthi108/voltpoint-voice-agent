"""Local web page for the VOLTPOINT Care assistant: http://127.0.0.1:8765

Run from the project folder (PowerShell), after loading the CPMS token in the same window:
    $env:PYTHONPATH = "src"; .venv\\Scripts\\python.exe src\\care_assistant_web.py
Listens on this computer only (127.0.0.1). Standard library only. Read-only.
"""
from __future__ import annotations

from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from urllib.parse import parse_qs, urlparse

from voltpoint_voice_agent.backend import default_backend
from voltpoint_voice_agent.backend.cpms_live import CpmsLiveStatus
from voltpoint_voice_agent.care_assistant import kb_answer, station_summary
from voltpoint_voice_agent.knowledge import default_knowledge

HOST, PORT = "127.0.0.1", int(os.environ.get("VOLTPOINT_CARE_PORT", "8765"))
BACKEND = default_backend()
KB = default_knowledge()
CPMS = CpmsLiveStatus.from_env()          # None without VOLTPOINT_CPMS_MCP_TOKEN: no live status

PAGE = """<!doctype html>
<html lang="en"><head><meta charset="utf-8"><title>VOLTPOINT Care assistant</title>
<style>
 body{font:15px/1.45 system-ui,sans-serif;margin:0;background:#f5f6f8;color:#1c1e21}
 header{background:#0b3d2e;color:#fff;padding:12px 20px;font-weight:600}
 header small{font-weight:400;opacity:.8;margin-left:8px}
 main{display:grid;grid-template-columns:1fr 1fr;gap:16px;padding:16px}
 section{background:#fff;border-radius:8px;padding:14px 16px;box-shadow:0 1px 2px #0002}
 h2{font-size:16px;margin:0 0 10px} form{display:flex;gap:8px;margin-bottom:10px}
 input{flex:1;padding:8px;border:1px solid #bbb;border-radius:6px;font:inherit}
 button{padding:8px 14px;border:0;border-radius:6px;background:#0b3d2e;color:#fff;font:inherit;cursor:pointer}
 .msg{color:#555;margin:6px 0} .warn{color:#8a4b00}
 table{border-collapse:collapse;width:100%;margin-top:6px} td,th{border-bottom:1px solid #eee;padding:4px 6px;text-align:left;font-size:14px}
 .Available{color:#137333;font-weight:600}.Charging{color:#1a56c4;font-weight:600}
 .Faulted,.Unavailable{color:#b3261e;font-weight:600}.Unknown{color:#777}
 ul{margin:4px 0 10px 18px;padding:0} h3{font-size:14px;margin:10px 0 2px}
 .pick{display:block;background:none;color:#0b57d0;padding:2px 0;text-align:left}
 .never{color:#b3261e}
 @media(max-width:900px){main{grid-template-columns:1fr}}
</style></head><body>
<header>VOLTPOINT Care assistant<small>prototype: read-only, from CPMS and the validated Notion KB</small></header>
<main>
<section><h2>Station summary</h2>
 <form id="sf"><input id="sq" placeholder="Station, town or postcode (e.g. Taverny)" autofocus><button>Search</button></form>
 <div id="so"></div></section>
<section><h2>KB answer</h2>
 <form id="kf"><input id="kq" placeholder="Customer's question (e.g. the light is green)"><button>Ask</button></form>
 <div id="ko"></div></section>
</main>
<script>
const el=(t,c,x)=>{const e=document.createElement(t);if(c)e.className=c;if(x!=null)e.textContent=x;return e};
async function get(path,q){const r=await fetch(path+'?q='+encodeURIComponent(q));return r.json()}
function list(box,title,items,cls){if(!items||!items.length)return;box.append(el('h3',null,title));
 const u=el('ul',cls);items.forEach(i=>u.append(el('li',null,i)));box.append(u)}
async function station(q){const o=document.getElementById('so');o.textContent='Searching…';
 const d=await get('/api/station',q);o.textContent='';
 const s=d.station;o.append(el('p','msg'+(s&&d.live!=='ok'?' warn':''),d.message));
 d.candidates.forEach(c=>{const b=el('button','pick',c.name+' ('+c.postcode+' '+c.city+')');
  b.onclick=()=>{document.getElementById('sq').value=c.name;station(c.name)};o.append(b)});
 if(!s)return;
 o.append(el('h3',null,s.name));
 o.append(el('div',null,[s.address,s.postcode,s.city].filter(Boolean).join(', ')));
 o.append(el('div',null,'Network: '+s.network+' · Hours: '+s.opening_hours+' · Source: '+s.source));
 o.append(el('div',null,'Payment: '+(s.payment.length?s.payment.join(', '):'not published')));
 const p=s.price;o.append(el('div',p?null:'warn',p?('Price: '+p.energy_eur_kwh+(p.energy_max_eur_kwh?'–'+p.energy_max_eur_kwh:'')+' €/kWh'
  +(p.session_fee_eur?' + '+p.session_fee_eur+' € per session':'')+(p.idle_fee_eur_min?' · idle '+p.idle_fee_eur_min+' €/min':'')):'Price: no published price for this station'));
 o.append(el('div',null,'Plugs: '+Object.entries(s.counts).map(([k,v])=>v+' '+k).join(', ')));
 const t=el('table');const h=el('tr');['Charge point','Plug','kW','Status','Since'].forEach(x=>h.append(el('th',null,x)));t.append(h);
 s.connectors.forEach(c=>{const r=el('tr');r.append(el('td',null,c.evse_id),el('td',null,c.plug+' '+c.current),el('td',null,c.power_kw),
  el('td',c.status,c.status+(c.error_code?' ('+c.error_code+')':'')),el('td',null,c.observed_at?c.observed_at.replace('T',' ').slice(0,16)+' UTC':'—'));t.append(r)});
 o.append(t);o.append(el('p','msg',d.not_connected))}
async function kb(q){const o=document.getElementById('ko');o.textContent='Looking up…';
 const d=await get('/api/kb',q);o.textContent='';o.append(el('p','msg',d.message));
 if(d.reason)o.append(el('div',null,'Call reason: '+d.reason.code+' – '+d.reason.label));
 const a=d.article;if(!a)return;
 const h=el('h3');const l=el('a',null,a.title+' ('+a.id+')');l.href=a.url;l.target='_blank';l.rel='noopener';h.append(l);o.append(h);
 o.append(el('div','msg','Notion, updated '+a.updated));o.append(el('p',null,a.summary));
 list(o,'Tell the customer',a.tell_customer);list(o,'Ask, one at a time',a.ask);
 list(o,'Causes and steps',a.causes_and_steps);list(o,'Never',a.never,'never');
 o.append(el('h3',null,'Escalate when'));o.append(el('p',null,a.escalate_when))}
document.getElementById('sf').onsubmit=e=>{e.preventDefault();station(document.getElementById('sq').value)};
document.getElementById('kf').onsubmit=e=>{e.preventDefault();kb(document.getElementById('kq').value)};
</script></body></html>"""


class Handler(BaseHTTPRequestHandler):
    def _send(self, code: int, body: bytes, kind: str) -> None:
        self.send_response(code)
        self.send_header("Content-Type", kind)
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self) -> None:  # noqa: N802
        url = urlparse(self.path)
        q = parse_qs(url.query).get("q", [""])[0][:200]
        if url.path == "/":
            self._send(200, PAGE.encode("utf-8"), "text/html; charset=utf-8")
        elif url.path == "/api/station":
            client = CPMS.copy() if CPMS is not None else None
            data = station_summary(BACKEND, q, client).as_dict()
            self._send(200, json.dumps(data, ensure_ascii=False).encode("utf-8"), "application/json")
        elif url.path == "/api/kb":
            data = kb_answer(KB, q).as_dict()
            self._send(200, json.dumps(data, ensure_ascii=False).encode("utf-8"), "application/json")
        else:
            self._send(404, b"not found", "text/plain")

    def log_message(self, fmt: str, *args) -> None:   # log the path only, never query text
        print("CARE_WEB:", self.command, urlparse(self.path).path)


def main() -> None:
    print(f"VOLTPOINT Care assistant on http://{HOST}:{PORT}  (live CPMS: {'on' if CPMS else 'off, no token'})")
    ThreadingHTTPServer((HOST, PORT), Handler).serve_forever()


if __name__ == "__main__":
    main()
