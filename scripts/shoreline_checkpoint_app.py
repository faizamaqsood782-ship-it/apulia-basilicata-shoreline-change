"""Local click-through page for digitising the waterline at each checkpoint on orthophoto chips.

The person clicks where the transect line crosses the waterline. The click is snapped to the
transect, converted to map coordinates on the server, and saved to a JSON file after every click.

Usage:
    python scripts/shoreline_checkpoint_app.py --port 8766
"""
from __future__ import annotations

import argparse
import json
import math
import os
import re
import threading
from datetime import datetime, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CHECKPOINT_DIR = ROOT / "data" / "processed" / "checkpoints"
IMAGE_NAME = re.compile(r"^[a-z0-9_]+_cp_\d{3}\.jpg$")
MAX_BODY_BYTES = 1024
MAX_OFF_LINE_M = 25.0

PAGE = r"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Waterline Check</title>
<style>
:root{--bg:#f6f7f8;--panel:#fff;--text:#1d2329;--muted:#5d6873;--line:#dce1e6;--accent:#1f5f99;--ok:#2e7d4f;--skip:#7a5ea8}
@media (prefers-color-scheme:dark){:root{--bg:#14181c;--panel:#1e242a;--text:#e8ecef;--muted:#a3aeb8;--line:#333c45;--accent:#71b1e6}}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--text);font:15px/1.45 system-ui,"Segoe UI",sans-serif}
main{max-width:1000px;margin:0 auto;padding:16px}
header{display:flex;gap:16px;align-items:center;justify-content:space-between;flex-wrap:wrap;margin-bottom:10px}
h1{font-size:20px;margin:0}.count{color:var(--muted);font-variant-numeric:tabular-nums}
.bar{height:6px;background:var(--line);border-radius:3px;overflow:hidden;margin-bottom:12px}.bar div{height:100%;width:0;background:var(--accent)}
.card{background:var(--panel);border:1px solid var(--line);border-radius:8px;padding:14px}
.meta{display:flex;justify-content:space-between;gap:12px;flex-wrap:wrap;margin-bottom:8px}.title{font-weight:650;font-size:17px}
.muted{color:var(--muted);font-size:14px}
svg{display:block;width:100%;height:auto;border-radius:4px;background:#222;cursor:crosshair;touch-action:manipulation}
.actions{display:flex;gap:8px;margin-top:12px;flex-wrap:wrap}
button{font:inherit;border:1px solid var(--line);background:var(--panel);color:var(--text);border-radius:6px;padding:10px 14px;cursor:pointer;min-height:44px}
button:hover{border-color:var(--accent)}button:focus-visible,a:focus-visible,select:focus-visible{outline:2px solid var(--accent);outline-offset:2px}
button.on{background:var(--skip);border-color:var(--skip);color:#fff}
.nav{display:flex;justify-content:space-between;gap:8px;margin-top:10px;align-items:center;flex-wrap:wrap}
.status{min-height:20px;font-size:14px;color:var(--muted)}.saved{color:var(--ok);font-weight:600}
.rules{margin:12px 0 0;padding-left:18px;color:var(--muted);font-size:14px}a{color:var(--accent)}
select{font:inherit;color:var(--text);background:var(--panel);border:1px solid var(--line);border-radius:6px;padding:7px}
.done{border-left:4px solid var(--ok);padding:10px 12px;background:var(--panel);margin-bottom:10px;display:none}
</style></head><body><main>
<header><h1>Waterline check, 2019 photos</h1><label>Show <select id="filter"><option value="all">All points</option><option value="todo">Not done</option><option value="cant_tell">Can't tell</option></select></label><span class="count" id="count"></span></header>
<div class="bar"><div id="progress"></div></div><div class="done" id="done">All points are done. Your clicks are saved, so you can return to Claude and say you're done.</div>
<section class="card"><div class="meta"><div class="title" id="title"></div><div class="muted" id="answer"></div></div>
<svg id="view" viewBox="0 0 1000 1000" role="img" aria-label="Orthophoto with transect line">
<image id="photo" x="0" y="0" width="1000" height="1000"/>
<line id="transect" stroke="#ffd400" stroke-width="3" stroke-dasharray="14 8"/>
<circle id="centre" r="7" fill="none" stroke="#ffd400" stroke-width="3"/>
<text id="landLabel" fill="#ffd400" font-size="28" font-weight="700" stroke="#000" stroke-width="1">LAND</text>
<text id="seaLabel" fill="#ffd400" font-size="28" font-weight="700" stroke="#000" stroke-width="1">SEA</text>
<g id="marker" visibility="hidden"><circle r="10" fill="none" stroke="#ff2d55" stroke-width="4"/><circle r="2.5" fill="#ff2d55"/></g>
</svg>
<div class="actions"><button id="zoom">Zoom in (Z)</button><button id="cant">Can't tell (C)</button><button id="clear">Clear this point</button></div>
<div class="nav"><button id="prev">Previous</button><span class="status" id="status" role="status"></span><a id="map" target="_blank" rel="noopener noreferrer">Open location in maps</a><button id="next">Next</button></div>
<ul class="rules"><li><b>Click where the yellow line crosses the waterline</b>, the edge where water meets sand, rock or concrete. The click snaps onto the line and saves at once.</li>
<li>If the line crosses the waterline more than once (ports, rocks), click the crossing <b>nearest the yellow circle</b>.</li>
<li>On cliffs, rocks and breakwaters, click their seaward edge where the water starts. Ignore wave foam: click the inner edge of the white water.</li>
<li>Choose <b>Can't tell</b> if the waterline is hidden (boats, shadow, image seam) or the line does not reach it.</li></ul>
</section></main><script>
let items=[],answers={},view=[],index=0,zoomed=false;const $=id=>document.getElementById(id);const HALF=500;
function buildView(keepId){const f=$("filter").value;view=items.filter(i=>f==="all"||(f==="todo"&&!answers[i.id])||(f==="cant_tell"&&answers[i.id]&&answers[i.id].status==="cant_tell"));const at=view.findIndex(i=>i.id===keepId);index=at>=0?at:Math.min(index,Math.max(view.length-1,0));render()}
function geom(item){const s=item.chip_px/(item.bbox[2]-item.bbox[0]);const L=item.half_m*s;const dx=item.seaward[0]*L,dy=-item.seaward[1]*L;const c=item.chip_px/2;return{c,s,land:[c-dx,c-dy],sea:[c+dx,c+dy]}}
function render(){const done=items.filter(i=>answers[i.id]).length;$("count").textContent=done+" of "+items.length+" done";$("progress").style.width=(items.length?100*done/items.length:0)+"%";$("done").style.display=items.length&&done===items.length?"block":"none";
const item=view[index];$("prev").disabled=index<=0;$("next").disabled=index>=view.length-1;["cant","clear","zoom"].forEach(k=>$(k).disabled=!item);
if(!item){$("title").textContent="No points in this view";$("answer").textContent="";$("photo").removeAttribute("href");$("map").style.visibility="hidden";return}
const g=geom(item);$("view").setAttribute("viewBox",zoomed?(g.c-HALF/2)+" "+(g.c-HALF/2)+" "+HALF+" "+HALF:"0 0 "+item.chip_px+" "+item.chip_px);$("zoom").textContent=zoomed?"Zoom out (Z)":"Zoom in (Z)";
$("photo").setAttribute("href","/photos/"+encodeURIComponent(item.image));$("photo").setAttribute("width",item.chip_px);$("photo").setAttribute("height",item.chip_px);
const t=$("transect");t.setAttribute("x1",g.land[0]);t.setAttribute("y1",g.land[1]);t.setAttribute("x2",g.sea[0]);t.setAttribute("y2",g.sea[1]);$("centre").setAttribute("cx",g.c);$("centre").setAttribute("cy",g.c);
const fs=zoomed?16:28;[["landLabel",g.land,0.12],["seaLabel",g.sea,0.12]].forEach(([id,p])=>{const e=$(id);const k=zoomed?0.5:0.85;e.setAttribute("x",g.c+(p[0]-g.c)*k-fs);e.setAttribute("y",g.c+(p[1]-g.c)*k+fs/3);e.setAttribute("font-size",fs)});
const a=answers[item.id];$("cant").classList.toggle("on",!!a&&a.status==="cant_tell");$("cant").setAttribute("aria-pressed",!!a&&a.status==="cant_tell");
if(a&&a.status==="point"){$("marker").setAttribute("transform","translate("+a.px+","+a.py+")"+(zoomed?" scale(0.6)":""));$("marker").setAttribute("visibility","visible");$("answer").textContent="Waterline clicked "+(a.along_m>=0?a.along_m.toFixed(1)+" m seaward":(-a.along_m).toFixed(1)+" m landward")+" of the circle"}else{$("marker").setAttribute("visibility","hidden");$("answer").textContent=a?"Marked as can't tell":"Not done yet"}
$("title").textContent="Point "+item.number+" of "+items.length+" · "+item.municipality;$("map").style.visibility="visible";$("map").href="https://www.google.com/maps/@"+item.lat+","+item.lon+",400m/data=!3m1!1e3"}
async function send(body){const item=view[index];if(!item)return;$("status").textContent="Saving...";try{const r=await fetch("/api/answer",{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify({id:item.id,...body})});const j=await r.json();if(!r.ok)throw new Error(j.error||"error");if(j.answer)answers[item.id]=j.answer;else delete answers[item.id];$("status").innerHTML='<span class="saved">Saved</span>';render();return true}catch(e){$("status").textContent="Not saved: "+(e.message==="Failed to fetch"?"check that the page is still running.":e.message);return false}}
function advance(){const next=view.findIndex((v,n)=>n>index&&!answers[v.id]);setTimeout(()=>{if(next>=0)index=next;else if(index<view.length-1)index++;render()},450)}
$("view").addEventListener("click",async ev=>{const item=view[index];if(!item)return;const svg=$("view");const pt=svg.createSVGPoint();pt.x=ev.clientX;pt.y=ev.clientY;const p=pt.matrixTransform(svg.getScreenCTM().inverse());if(await send({status:"point",px:p.x,py:p.y})&&$("filter").value!=="cant_tell")advance()});
$("cant").onclick=async()=>{if(await send({status:"cant_tell"}))advance()};$("clear").onclick=()=>send({status:"clear"});$("zoom").onclick=()=>{zoomed=!zoomed;render()};
$("prev").onclick=()=>{if(index>0){index--;render()}};$("next").onclick=()=>{if(index<view.length-1){index++;render()}};$("filter").onchange=()=>{index=0;buildView()};
addEventListener("keydown",e=>{if(e.ctrlKey||e.metaKey||e.altKey||e.target.tagName==="SELECT")return;const k=e.key.toLowerCase();if(k==="c"){e.preventDefault();$("cant").click()}else if(k==="z"){e.preventDefault();$("zoom").click()}else if(e.key==="ArrowLeft")$("prev").click();else if(e.key==="ArrowRight")$("next").click()});
fetch("/api/state").then(r=>r.json()).then(s=>{items=s.items;answers=s.answers;buildView();const first=view.findIndex(i=>!answers[i.id]);if(first>=0){index=first;render()}}).catch(()=>{$("title").textContent="Could not load the checkpoints."});
</script></body></html>"""


def snap_click(item: dict, half_m: float, px: float, py: float) -> dict:
    """Project a click (chip pixels) onto the transect; return map position and distances."""
    size = item["chip_px"]
    if not (0 <= px <= size and 0 <= py <= size) or not (math.isfinite(px) and math.isfinite(py)):
        raise ValueError("Click is outside the photo.")
    metres_per_px = (item["bbox"][2] - item["bbox"][0]) / size
    east = (px - size / 2) * metres_per_px
    north = (size / 2 - py) * metres_per_px
    sx, sy = item["seaward"]
    along = east * sx + north * sy
    off_line = abs(-east * sy + north * sx)
    if off_line > MAX_OFF_LINE_M:
        raise ValueError(f"Click closer to the yellow line ({off_line:.0f} m away).")
    if abs(along) > half_m:
        raise ValueError("Click is beyond the end of the yellow line.")
    snapped_px = size / 2 + along * sx / metres_per_px
    snapped_py = size / 2 - along * sy / metres_per_px
    return {"status": "point", "along_m": round(along, 2), "off_line_m": round(off_line, 2),
            "x": round(item["x"] + along * sx, 2), "y": round(item["y"] + along * sy, 2),
            "px": round(snapped_px, 1), "py": round(snapped_py, 1)}


class Store:
    def __init__(self, checkpoints_path: Path, answers_path: Path):
        meta = json.loads(checkpoints_path.read_text(encoding="utf-8"))
        self.half_m = float(meta["transect_half_length_m"])
        self.items = [{**item, "half_m": self.half_m} for item in meta["items"]]
        self.by_id = {item["id"]: item for item in self.items}
        self.image_dir = ROOT / meta["image_dir"]
        self.path = answers_path
        self.lock = threading.Lock()
        self.records = {}
        if answers_path.exists():
            saved = json.loads(answers_path.read_text(encoding="utf-8")).get("answers", {})
            self.records = {key: value for key, value in saved.items() if key in self.by_id}

    def state(self) -> dict:
        with self.lock:
            return {"items": self.items, "answers": dict(self.records)}

    def save(self, item_id: str, payload: dict) -> dict | None:
        item = self.by_id.get(item_id)
        if item is None:
            raise ValueError("Unknown checkpoint.")
        status = payload.get("status")
        if status == "point":
            record = snap_click(item, self.half_m, float(payload["px"]), float(payload["py"]))
        elif status == "cant_tell":
            record = {"status": "cant_tell"}
        elif status == "clear":
            record = None
        else:
            raise ValueError("Unknown answer.")
        with self.lock:
            if record is None:
                self.records.pop(item_id, None)
            else:
                record["saved_utc"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
                self.records[item_id] = record
            self.path.parent.mkdir(parents=True, exist_ok=True)
            partial = self.path.with_suffix(".partial.json")
            partial.write_text(json.dumps({"answers": self.records}, indent=1), encoding="utf-8")
            os.replace(partial, self.path)
        return record


def make_handler(store: Store, port: int):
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
            elif self.path.startswith("/photos/"):
                name = self.path.removeprefix("/photos/")
                file = store.image_dir / name
                if IMAGE_NAME.fullmatch(name) and file.is_file():
                    self.respond(200, file.read_bytes(), "image/jpeg")
                else:
                    self.send_json(404, {"error": "not found"})
            else:
                self.send_json(404, {"error": "not found"})

        def do_POST(self) -> None:
            is_json = self.headers.get("Content-Type", "").split(";")[0].strip() == "application/json"
            origin = self.headers.get("Origin")
            origin_ok = origin is None or origin.removeprefix("http://") in allowed_hosts
            if self.path != "/api/answer" or not self.host_allowed() or not is_json or not origin_ok:
                self.send_json(403, {"error": "forbidden"})
                return
            try:
                length = int(self.headers.get("Content-Length", "0"))
                if not 0 < length <= MAX_BODY_BYTES:
                    raise ValueError("Invalid request size.")
                payload = json.loads(self.rfile.read(length))
                record = store.save(str(payload["id"]), payload)
                self.send_json(200, {"ok": True, "answer": record})
            except (ValueError, KeyError, TypeError, json.JSONDecodeError) as error:
                self.send_json(400, {"error": str(error)})

    return Handler


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--port", type=int, default=8766)
    parser.add_argument("--stem", default="bari")
    parser.add_argument("--stems", nargs="*", help="several areas on one page (ids become '<area>/cp_nnn')")
    parser.add_argument("--answers", type=Path, default=None, help="answers file (default in checkpoints folder)")
    args = parser.parse_args()
    if args.stems:
        combined, metas = [], [json.loads((CHECKPOINT_DIR / f"{s}_checkpoints.json").read_text(encoding="utf-8"))
                               for s in args.stems]
        if len({m["image_dir"] for m in metas}) != 1 or len({m["transect_half_length_m"] for m in metas}) != 1:
            raise SystemExit("Areas must share the photo folder and transect length to be reviewed together.")
        for stem, meta in zip(args.stems, metas):
            combined += [{**i, "id": f"{stem}/{i['id']}", "municipality": f"{i['municipality']} ({stem.upper()})"}
                         for i in meta["items"]]
        for n, item in enumerate(combined, start=1):
            item["number"] = n
        merged_path = CHECKPOINT_DIR / "apulia_checkpoints.json"
        merged_path.write_text(json.dumps({**metas[0], "items": combined}, indent=1), encoding="utf-8")
        store = Store(merged_path, args.answers or CHECKPOINT_DIR / "apulia_checkpoint_answers.json")
    else:
        store = Store(CHECKPOINT_DIR / f"{args.stem}_checkpoints.json",
                      args.answers or CHECKPOINT_DIR / f"{args.stem}_checkpoint_answers.json")
    server = ThreadingHTTPServer(("127.0.0.1", args.port), make_handler(store, args.port))
    print(f"Waterline check running at http://127.0.0.1:{args.port}", flush=True)
    server.serve_forever()


if __name__ == "__main__":
    main()
