"""Local click-through page for reviewing flagged label areas.

Runs only on this computer and saves every decision to a JSON file.

Usage:
    python scripts/label_review_app.py --port 8765
"""
from __future__ import annotations

import argparse
import json
import os
import re
import threading
from datetime import datetime, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import unquote

ROOT = Path(__file__).resolve().parents[1]
LABEL_DIR = ROOT / "data" / "processed" / "labels"
VALID_DECISIONS = {"keep", "water", "land", "unsure"}
IMAGE_NAME = re.compile(r"^(?:[a-z0-9_]+/)?\d{4}_\d+\.png$")  # optional "<area>/" when several areas are reviewed
MAX_BODY_BYTES = 2048

PAGE = r"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Label Review</title>
<style>
:root{--bg:#f6f7f8;--panel:#fff;--text:#1d2329;--muted:#5d6873;--line:#dce1e6;--accent:#1f5f99;--keep:#2e7d4f;--water:#1f6fb5;--land:#94702a;--unsure:#7a5ea8}
@media (prefers-color-scheme:dark){:root{--bg:#14181c;--panel:#1e242a;--text:#e8ecef;--muted:#a3aeb8;--line:#333c45;--accent:#71b1e6}}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--text);font:15px/1.45 system-ui,"Segoe UI",sans-serif}
main{max-width:1240px;margin:0 auto;padding:16px}
header{display:flex;gap:16px;align-items:center;justify-content:space-between;flex-wrap:wrap;margin-bottom:10px}
h1{font-size:20px;margin:0}.count{color:var(--muted);font-variant-numeric:tabular-nums}
.bar{height:6px;background:var(--line);border-radius:3px;overflow:hidden;margin-bottom:12px}.bar div{height:100%;width:0;background:var(--accent)}
.card{background:var(--panel);border:1px solid var(--line);border-radius:8px;padding:14px}
.meta{display:flex;justify-content:space-between;gap:12px;flex-wrap:wrap;margin-bottom:8px}.title{font-weight:650;font-size:17px}
.reasons,.muted{color:var(--muted);font-size:14px}img{display:block;width:100%;height:auto;border-radius:4px;background:#fff}
.actions{display:grid;grid-template-columns:repeat(4,1fr);gap:8px;margin-top:12px}
button{font:inherit;border:1px solid var(--line);background:var(--panel);color:var(--text);border-radius:6px;padding:10px 8px;cursor:pointer;min-height:44px}
button:hover{border-color:var(--accent)}button:focus-visible,a:focus-visible,select:focus-visible{outline:2px solid var(--accent);outline-offset:2px}
.choice{font-weight:650}.choice small{display:block;font-weight:400;color:var(--muted)}
.choice.on{color:#fff}.choice.on small{color:#fff}.on[data-d=keep]{background:var(--keep);border-color:var(--keep)}.on[data-d=water]{background:var(--water);border-color:var(--water)}.on[data-d=land]{background:var(--land);border-color:var(--land)}.on[data-d=unsure]{background:var(--unsure);border-color:var(--unsure)}
.nav{display:flex;justify-content:space-between;gap:8px;margin-top:10px;align-items:center;flex-wrap:wrap}.rules{margin:12px 0 0;padding-left:18px;color:var(--muted);font-size:14px}
select{font:inherit;color:var(--text);background:var(--panel);border:1px solid var(--line);border-radius:6px;padding:7px}a{color:var(--accent)}
.status{min-height:20px;font-size:14px;color:var(--muted)}.done{border-left:4px solid var(--keep);padding:10px 12px;background:var(--panel);margin-bottom:10px;display:none}
@media(max-width:720px){.actions{grid-template-columns:repeat(2,1fr)}}
</style></head><body><main>
<header><h1>Coastal label review</h1><label>Show <select id="filter"><option value="all">All years</option><option value="2024">2024 (training)</option><option value="2018">2018 (test)</option><option value="todo">Not reviewed</option><option value="unsure">Unsure</option></select></label><span class="count" id="count"></span></header>
<div class="bar"><div id="progress"></div></div><div class="done" id="done">All areas are reviewed. Your choices are saved, so you can return to Claude and say you're done.</div>
<section class="card"><div class="meta"><div><div class="title" id="title"></div><div class="reasons" id="reasons"></div></div><div class="muted" id="draft"></div></div>
<img id="chip" alt=""><div class="actions">
<button class="choice" data-d="keep">Keep draft<small>Key K</small></button><button class="choice" data-d="water">Make all water<small>Key W</small></button><button class="choice" data-d="land">Make all land<small>Key L</small></button><button class="choice" data-d="unsure">Unsure<small>Key U</small></button></div>
<div class="nav"><button id="prev">Previous</button><span class="status" id="status" role="status"></span><a id="map" target="_blank" rel="noopener noreferrer">Open location in maps</a><button id="next">Next</button></div>
<ul class="rules"><li>Choose <b>Keep draft</b> when the blue and tan pattern inside the magenta outline is right, or mostly right.</li><li><b>Make all water</b> or <b>Make all land</b> changes the entire outlined area, so use them only when all of it is one class.</li><li>Ports, breakwaters and jetties count as <b>land</b>. Current maps may differ from the image year.</li></ul>
</section></main><script>
let items=[],decisions={},view=[],index=0;const $=id=>document.getElementById(id);
function buildView(keepId){const f=$("filter").value;view=items.filter(i=>f==="all"||String(i.year)===f||(f==="todo"&&!decisions[i.id])||(f==="unsure"&&decisions[i.id]==="unsure"));const at=view.findIndex(i=>i.id===keepId);index=at>=0?at:Math.min(index,Math.max(view.length-1,0));render()}
function render(){const done=items.filter(i=>decisions[i.id]).length;$("count").textContent=done+" of "+items.length+" reviewed";$("progress").style.width=(items.length?100*done/items.length:0)+"%";$("done").style.display=items.length&&done===items.length?"block":"none";const item=view[index];
document.querySelectorAll(".choice").forEach(b=>{b.disabled=!item;b.classList.toggle("on",!!item&&decisions[item.id]===b.dataset.d);b.setAttribute("aria-pressed",!!item&&decisions[item.id]===b.dataset.d)});$("prev").disabled=index<=0;$("next").disabled=index>=view.length-1;
if(!item){$("title").textContent="No areas in this view";$("reasons").textContent="";$("draft").textContent="";$("chip").removeAttribute("src");$("map").style.visibility="hidden";return}
$("title").textContent=item.year+" "+item.role+" · "+item.municipality+" · "+item.area_ha+" ha · area "+(index+1)+" of "+view.length;$("reasons").textContent="Flagged: "+item.reasons.join(", ");$("draft").textContent="Draft inside outline: "+item.draft_water_pct+"% water, "+item.draft_land_pct+"% land";$("chip").src="/chips/"+encodeURIComponent(item.image);$("chip").alt="Satellite views and draft label for "+item.municipality+", "+item.year;$("map").style.visibility="visible";$("map").href="https://www.google.com/maps/@"+item.lat+","+item.lon+",1500m/data=!3m1!1e3"}
async function choose(value){const item=view[index];if(!item)return;$("status").textContent="Saving...";try{const r=await fetch("/api/decision",{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify({id:item.id,decision:value})});if(!r.ok)throw new Error();decisions[item.id]=value;$("status").textContent="Saved";const next=view.findIndex((v,n)=>n>index&&!decisions[v.id]);const f=$("filter").value;if(f==="todo"||f==="unsure"){const target=view[next]?view[next].id:null;buildView(target)}else{if(next>=0)index=next;else if(index<view.length-1)index++;render()}}catch(e){$("status").textContent="Not saved. Check that the review page is still running."}}
document.querySelectorAll(".choice").forEach(b=>b.onclick=()=>choose(b.dataset.d));$("prev").onclick=()=>{if(index>0){index--;render()}};$("next").onclick=()=>{if(index<view.length-1){index++;render()}};$("filter").onchange=()=>{index=0;buildView()};
addEventListener("keydown",e=>{if(e.ctrlKey||e.metaKey||e.altKey||e.target.tagName==="SELECT")return;const k=e.key.toLowerCase();const map={k:"keep",w:"water",l:"land",u:"unsure"};if(map[k]){e.preventDefault();choose(map[k])}else if(e.key==="ArrowLeft")$("prev").click();else if(e.key==="ArrowRight")$("next").click()});
fetch("/api/state").then(r=>r.json()).then(s=>{items=s.items;decisions=s.decisions;buildView();const first=view.findIndex(i=>!decisions[i.id]);if(first>=0){index=first;render()}}).catch(()=>{$("title").textContent="Could not load the review data."});
</script></body></html>"""


class Store:
    def __init__(self, items_path: Path | list, decisions_path: Path):
        self.items = (items_path if isinstance(items_path, list)
                      else json.loads(items_path.read_text(encoding="utf-8"))["items"])
        self.ids = {item["id"] for item in self.items}
        self.path = decisions_path
        self.lock = threading.Lock()
        self.records = {}
        if decisions_path.exists():
            saved = json.loads(decisions_path.read_text(encoding="utf-8")).get("decisions", {})
            self.records = {key: value for key, value in saved.items() if key in self.ids}

    def state(self) -> dict:
        with self.lock:
            return {"items": self.items,
                    "decisions": {key: value["decision"] for key, value in self.records.items()}}

    def save(self, item_id: str, decision: str) -> None:
        if item_id not in self.ids:
            raise ValueError("Unknown review item.")
        if decision not in VALID_DECISIONS:
            raise ValueError("Unknown decision.")
        with self.lock:
            self.records[item_id] = {
                "decision": decision,
                "decided_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            }
            self.path.parent.mkdir(parents=True, exist_ok=True)
            partial = self.path.with_suffix(".partial.json")
            partial.write_text(json.dumps({"decisions": self.records}, indent=1), encoding="utf-8")
            os.replace(partial, self.path)


def make_handler(store: Store, chip_dir: Path, port: int):
    allowed_hosts = {f"127.0.0.1:{port}", f"localhost:{port}"}

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *_args) -> None:
            return

        def respond(self, status: int, body: bytes, content_type: str) -> None:
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.end_headers()
            self.wfile.write(body)

        def send_json(self, status: int, payload: dict) -> None:
            self.respond(status, json.dumps(payload).encode("utf-8"), "application/json")

        def host_allowed(self) -> bool:
            return self.headers.get("Host", "") in allowed_hosts

        def do_GET(self) -> None:
            if not self.host_allowed():
                self.send_json(403, {"error": "forbidden"})
            elif self.path == "/":
                self.respond(200, PAGE.encode("utf-8"), "text/html; charset=utf-8")
            elif self.path == "/api/state":
                self.send_json(200, store.state())
            elif self.path.startswith("/chips/"):
                name = unquote(self.path.removeprefix("/chips/"))
                file = chip_dir / name
                if IMAGE_NAME.fullmatch(name) and file.is_file():
                    self.respond(200, file.read_bytes(), "image/png")
                else:
                    self.send_json(404, {"error": "not found"})
            else:
                self.send_json(404, {"error": "not found"})

        def do_POST(self) -> None:
            is_json = self.headers.get("Content-Type", "").split(";")[0].strip() == "application/json"
            origin = self.headers.get("Origin")
            origin_ok = origin is None or origin.removeprefix("http://") in allowed_hosts
            if self.path != "/api/decision" or not self.host_allowed() or not is_json or not origin_ok:
                self.send_json(403, {"error": "forbidden"})
                return
            try:
                length = int(self.headers.get("Content-Length", "0"))
                if not 0 < length <= MAX_BODY_BYTES:
                    raise ValueError("Invalid request size.")
                payload = json.loads(self.rfile.read(length))
                store.save(str(payload["id"]), str(payload["decision"]))
                self.send_json(200, {"ok": True})
            except (ValueError, KeyError, TypeError, json.JSONDecodeError) as error:
                self.send_json(400, {"error": str(error)})

    return Handler


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--stem", default="bari")
    parser.add_argument("--stems", nargs="*", help="review several areas on one page (ids become '<area>/<id>')")
    parser.add_argument("--decisions", type=Path, default=None)
    args = parser.parse_args()
    if args.stems:
        items = []
        for stem in args.stems:
            for item in json.loads((LABEL_DIR / f"{stem}_review_items.json").read_text(encoding="utf-8"))["items"]:
                items.append({**item, "id": f"{stem}/{item['id']}", "image": f"{stem}/{item['image']}",
                              "municipality": f"{item['municipality']} ({stem.upper()})"})
        decisions = args.decisions or LABEL_DIR / "apulia_label_decisions.json"
        store, chip_dir = Store(items, decisions), LABEL_DIR / "review_chips"
    else:
        decisions = args.decisions or LABEL_DIR / f"{args.stem}_label_decisions.json"
        store = Store(LABEL_DIR / f"{args.stem}_review_items.json", decisions)
        chip_dir = LABEL_DIR / "review_chips" / args.stem
    server = ThreadingHTTPServer(("127.0.0.1", args.port), make_handler(store, chip_dir, args.port))
    print(f"Label review running at http://127.0.0.1:{args.port}", flush=True)
    server.serve_forever()


if __name__ == "__main__":
    main()
