#!/usr/bin/env python3
"""
Live spectrum viewer for the CD-grating spectrometer (Raspberry Pi HQ camera).

Run on the Raspberry Pi:
    python3 live_spectrum.py --exp 100000 --gain 1
Then open on the laptop:  http://raspberrypi:8000

- Shows the camera image above the spectrum graph. Both use the same x axis
  (full sensor width 0-4056 px), so a line in the image sits directly above its peak.
- Exposure, gain and white balance are fixed (no auto adjustment).
- The image is NOT rotated by default (camera mounted upside down gives
  short wavelengths on the left, as in the model). Use --rotate180 to rotate.
- Pixel positions shown here are for aligning and checking only.
  For the report, analyse the RAW (.dng) files from rpicam-still.
"""
import argparse
import json
import threading
import time
from datetime import datetime

import numpy as np
from flask import Flask, jsonify, request, Response
from picamera2 import Picamera2
from libcamera import Transform

try:
    import simplejpeg          # installed together with picamera2
except ImportError:
    simplejpeg = None
    from io import BytesIO
    from PIL import Image

WIDTH, HEIGHT = 4056, 3040
PREVIEW_STEP = 4               # preview image = every 4th pixel (1014 x 760)

# Predicted pixel positions from the model (theta_c = 20.00 deg, F = 25 mm, p = 1.55 um, d = 1.600 um)
PREDICTED = [
    ("Hg 404.66", 517), ("Hg 435.83", 845), ("Tb 487.7", 1394),
    ("532 laser", 1864), ("Hg 546.07", 2016), ("Eu 611.6", 2725),
]

p = argparse.ArgumentParser()
p.add_argument("--exp", type=int, default=100000, help="exposure time in microseconds")
p.add_argument("--gain", type=float, default=1.0, help="analogue gain")
p.add_argument("--port", type=int, default=8000)
p.add_argument("--rotate180", action="store_true", help="rotate the image 180 deg")
p.add_argument("--no-rotate", action="store_true", help="(default, kept so old commands still work)")
args = p.parse_args()

state = {
    "exp": args.exp, "gain": args.gain,
    "y0": None, "y1": None,          # rows summed; None = automatic
    "profile": [], "peaks": [], "sat": 0, "rows": [0, 0], "fps": 0.0,
    "frame_id": 0,
}
preview = {"img": None}              # small BGR uint8 image for the web page
lock = threading.Lock()

cam = Picamera2()
rot = Transform(hflip=1, vflip=1) if args.rotate180 else Transform()
cfg = cam.create_still_configuration(main={"size": (WIDTH, HEIGHT), "format": "RGB888"},
                                     buffer_count=2, transform=rot)
cam.configure(cfg)


def apply_controls():
    cam.set_controls({
        "AeEnable": False, "AwbEnable": False,
        "ExposureTime": int(state["exp"]), "AnalogueGain": float(state["gain"]),
        "ColourGains": (1.0, 1.0),
    })


apply_controls()
cam.start()


def find_peaks(y, min_frac=0.08, min_dist=15, half=5):
    """Local maxima above min_frac*max, then intensity-weighted centroid around each."""
    if y.max() <= 0:
        return []
    ys = np.convolve(y, np.ones(5) / 5, mode="same")
    thr = min_frac * ys.max()
    cand = np.where((ys[1:-1] > ys[:-2]) & (ys[1:-1] >= ys[2:]) & (ys[1:-1] > thr))[0] + 1
    cand = sorted(cand, key=lambda i: ys[i], reverse=True)
    chosen = []
    for i in cand:
        if all(abs(i - j) >= min_dist for j in chosen):
            chosen.append(i)
    out = []
    for i in sorted(chosen):
        # centroid over the part of the peak above half its height (works for flat/saturated tops too)
        lvl = 0.5 * ys[i]
        a, b = i, i + 1
        while a > 0 and ys[a - 1] > lvl:
            a -= 1
        while b < len(y) and ys[b] > lvl:
            b += 1
        a, b = max(0, a - half), min(len(y), b + half)
        seg = y[a:b] - y[a:b].min()
        if seg.sum() > 0:
            c = float((np.arange(a, b) * seg).sum() / seg.sum())
            out.append({"x": round(c, 2), "h": float(ys[i])})
    return out


def loop():
    t_last = time.time()
    while True:
        img = cam.capture_array("main")                      # H x W x 3, uint8 (BGR order)
        small = np.ascontiguousarray(img[::PREVIEW_STEP, ::PREVIEW_STEP])
        mono = img.sum(axis=2, dtype=np.uint16)
        rows = mono.sum(axis=1, dtype=np.float64)
        with lock:
            y0, y1 = state["y0"], state["y1"]
        if y0 is None or y1 is None:
            # automatic: rows brighter than half of the brightest row band
            r = rows - np.median(rows)
            idx = np.where(r > 0.5 * r.max())[0] if r.max() > 0 else np.array([HEIGHT // 2])
            y0, y1 = int(idx.min()), int(idx.max()) + 1
        prof = mono[y0:y1, :].sum(axis=0, dtype=np.float64)
        prof = prof - np.percentile(prof, 5)
        sat = int((img[y0:y1, :, :] >= 255).sum())
        peaks = find_peaks(prof)
        now = time.time()
        with lock:
            preview["img"] = small
            state.update(profile=prof.round(1).tolist(), peaks=peaks, sat=sat,
                         rows=[y0, y1], fps=round(1.0 / max(now - t_last, 1e-3), 2),
                         frame_id=state["frame_id"] + 1)
        t_last = now


threading.Thread(target=loop, daemon=True).start()
app = Flask(__name__)

PAGE = """<!doctype html><html lang="th"><head><meta charset="utf-8">
<title>Live spectrum</title>
<style>
body{font-family:Inter,"Noto Sans Thai",system-ui,sans-serif;margin:16px;color:#111;background:#fff;font-size:14px}
table{border-collapse:collapse;font-variant-numeric:tabular-nums}
td,th{border:1px solid #ddd;padding:4px 8px;text-align:right;font-weight:normal}
th{background:#f6f6f6}
input{width:80px}
.bar{display:flex;gap:16px;align-items:center;flex-wrap:wrap;margin-bottom:8px}
.bar label{display:flex;gap:6px;align-items:center}
.stat{font-variant-numeric:tabular-nums;color:#444}
canvas{display:block;width:100%;border:1px solid #ddd}
#cam{background:#000}
.cap{color:#666;margin:4px 0 12px}
#peakbox{max-height:240px;overflow-y:auto;display:inline-block;border:1px solid #eee}
</style></head><body>
<h3 style="margin:0 0 8px">สเปกตรัมสด (แกน x = พิกเซลเต็มเซนเซอร์ 0–4056)</h3>

<div class="bar">
 <label>Exposure (µs) <input id="exp"></label>
 <label>Gain <input id="gain"></label>
 <label>แถว y0 <input id="y0" placeholder="อัตโนมัติ"></label>
 <label>แถว y1 <input id="y1" placeholder="อัตโนมัติ"></label>
 <button onclick="apply()">ใช้ค่า</button>
 <button onclick="save()">บันทึก CSV</button>
</div>
<div class="bar">
 <span class="stat" id="info"></span>
 <label>ความสว่างภาพ
  <select id="bright"><option>1</option><option>2</option><option selected>4</option><option>8</option><option>16</option></select>×</label>
 <label><input type="checkbox" id="full" style="width:auto"> แสดงภาพเต็มเฟรม</label>
 <label><input type="checkbox" id="pause" style="width:auto"> หยุดภาพ</label>
 <span class="stat" id="cursor">ชี้เมาส์เพื่ออ่านตำแหน่งพิกเซล</span>
</div>

<canvas id="cam" width="1600" height="300"></canvas>
<div class="cap">ภาพจากกล้อง (ความสว่างภาพปรับเพื่อการดูเท่านั้น ไม่มีผลกับกราฟ) · เส้นส้ม = แถวที่นำมารวมเป็นกราฟ</div>

<canvas id="c" width="1600" height="360"></canvas>
<div class="cap">เส้นประสีเทา = ค่าทำนายจากแบบจำลอง (θc 20.00°) · ตัวเลขสีแดง = ตำแหน่งกึ่งกลางพีค (centroid)</div>

<div id="peakbox"><table id="peaks"></table></div>

<script>
const PRED=%PRED%, SW=4056, SH=3040, STEP=%STEP%;
let last=null, curX=null, frame=new Image(), busy=false;
const c=document.getElementById('c'), g=c.getContext('2d');
const cc=document.getElementById('cam'), gc=cc.getContext('2d');
const X=(px,W)=>px/SW*W;

async function load(){
 if(busy||pause.checked)return; busy=true;
 try{
  const r=await fetch('/data'); last=await r.json();
  document.getElementById('info').innerHTML=
   `แถวที่รวม ${last.rows[0]}–${last.rows[1]} · พิกเซลอิ่มตัว <b style="color:${last.sat>0?'#b00':'#111'}">${last.sat}</b> · ${last.fps} เฟรม/วินาที`;
  peakTable(); draw();
  const im=new Image();
  im.onload=()=>{frame=im; drawCam();};
  im.src='/frame.jpg?id='+last.frame_id;
 }finally{busy=false;}
}

function nearest(x){
 let best=null; PRED.forEach(([n,px])=>{const d=x-px; if(Math.abs(d)<=80&&(!best||Math.abs(d)<Math.abs(best.d)))best={n,d};});
 return best;
}
function peakTable(){
 document.getElementById('peaks').innerHTML=
  '<tr><th>#</th><th>พีค (px)</th><th>ความสูง</th><th>เส้นทำนายที่ใกล้สุด</th><th>ต่าง (px)</th></tr>'+
  last.peaks.map((p,i)=>{const nb=nearest(p.x);
   return `<tr><td>${i+1}</td><td>${p.x.toFixed(1)}</td><td>${p.h.toFixed(0)}</td><td>${nb?nb.n:'–'}</td><td>${nb?nb.d.toFixed(1):'–'}</td></tr>`;}).join('');
}

function predLines(ctx,W,H,label){
 ctx.save(); ctx.strokeStyle='#aaa'; ctx.setLineDash([4,4]); ctx.fillStyle='#888'; ctx.font='13px sans-serif';
 PRED.forEach(([n,px])=>{const x=X(px,W); ctx.beginPath(); ctx.moveTo(x,0); ctx.lineTo(x,H); ctx.stroke(); if(label)ctx.fillText(n,x+3,14);});
 ctx.restore();
}
function cross(ctx,W,H){
 if(curX===null)return; const x=X(curX,W);
 ctx.save(); ctx.strokeStyle='#06c'; ctx.beginPath(); ctx.moveTo(x,0); ctx.lineTo(x,H); ctx.stroke(); ctx.restore();
}

function drawCam(){
 if(!last)return;
 const full=document.getElementById('full').checked;
 const W=cc.width, H=full?Math.round(SH/SW*W):300;
 if(cc.height!==H)cc.height=H;
 const sc=W/SW;                                   // canvas px per sensor px (same in x and y)
 let top=0, rowsShown=SH;
 if(!full){
  // true aspect ratio if possible, but always show the whole summed band with some margin
  rowsShown=Math.min(SH,Math.max(Math.round(H/sc),Math.round((last.rows[1]-last.rows[0])*1.3)));
  const mid=(last.rows[0]+last.rows[1])/2;
  top=Math.max(0,Math.min(SH-rowsShown,Math.round(mid-rowsShown/2)));
 }
 gc.fillStyle='#000'; gc.fillRect(0,0,W,H);
 if(frame.complete&&frame.naturalWidth){
  gc.save(); gc.filter=`brightness(${bright.value})`;
  gc.drawImage(frame,0,top/STEP,frame.naturalWidth,rowsShown/STEP,0,0,W,H);
  gc.restore();
 }
 gc.save(); gc.strokeStyle='#f80'; gc.lineWidth=1.5;
 [last.rows[0],last.rows[1]].forEach(r=>{const y=(r-top)/rowsShown*H; gc.beginPath(); gc.moveTo(0,y); gc.lineTo(W,y); gc.stroke();});
 gc.restore();
 predLines(gc,W,H,false); cross(gc,W,H);
}

function draw(){
 if(!last)return;
 const W=c.width,H=c.height,y=last.profile,n=y.length; g.clearRect(0,0,W,H); if(!n)return;
 const m=Math.max(...y)||1;
 predLines(g,W,H,true);
 g.strokeStyle='#111'; g.beginPath();
 for(let i=0;i<n;i++){const x=i/(n-1)*W, v=H-20-(y[i]/m)*(H-40); i?g.lineTo(x,v):g.moveTo(x,v);} g.stroke();
 g.fillStyle='#b00'; g.font='13px sans-serif';
 last.peaks.forEach(p=>{const x=X(p.x,W), v=H-20-(p.h/m)*(H-40); g.fillText(p.x.toFixed(1),x+3,Math.max(28,v-4));});
 g.fillStyle='#111'; for(let t=0;t<=4000;t+=500){g.fillText(t,X(t,W)+2,H-4);}
 cross(g,W,H);
}

function track(e){
 const r=e.target.getBoundingClientRect(); curX=(e.clientX-r.left)/r.width*SW;
 document.getElementById('cursor').textContent='พิกเซล x = '+curX.toFixed(0);
 draw(); drawCam();
}
[c,cc].forEach(el=>{el.addEventListener('mousemove',track);
 el.addEventListener('mouseleave',()=>{curX=null; draw(); drawCam();});});
['bright','full'].forEach(id=>document.getElementById(id).addEventListener('change',drawCam));

async function apply(){
 const q=new URLSearchParams({exp:exp.value,gain:gain.value,y0:y0.value,y1:y1.value});
 await fetch('/set?'+q);}
function save(){window.location='/csv';}
fetch('/data').then(r=>r.json()).then(d=>{exp.value=d.exp;gain.value=d.gain;});
setInterval(load,700);
</script></body></html>"""


@app.route("/")
def index():
    return PAGE.replace("%PRED%", json.dumps(PREDICTED)).replace("%STEP%", str(PREVIEW_STEP))


@app.route("/data")
def data():
    with lock:
        return jsonify(state)


@app.route("/frame.jpg")
def frame_jpg():
    with lock:
        small = preview["img"]
    if small is None:
        return Response(status=503)
    if simplejpeg is not None:
        buf = simplejpeg.encode_jpeg(small, quality=85, colorspace="BGR")
    else:
        b = BytesIO()
        Image.fromarray(small[:, :, ::-1]).save(b, format="JPEG", quality=85)
        buf = b.getvalue()
    return Response(buf, mimetype="image/jpeg", headers={"Cache-Control": "no-store"})


@app.route("/set")
def set_params():
    with lock:
        if request.args.get("exp"):
            state["exp"] = int(float(request.args["exp"]))
        if request.args.get("gain"):
            state["gain"] = float(request.args["gain"])
        for k in ("y0", "y1"):
            v = request.args.get(k, "")
            state[k] = int(v) if v.strip() else None
    apply_controls()
    return "ok"


@app.route("/csv")
def save_csv():
    with lock:
        prof, peaks = list(state["profile"]), list(state["peaks"])
        meta = dict(exp=state["exp"], gain=state["gain"], rows=state["rows"])
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    lines = [f"# exposure_us={meta['exp']}, gain={meta['gain']}, rows={meta['rows']}", "pixel,intensity"]
    lines += [f"{i},{v}" for i, v in enumerate(prof)]
    lines += ["", "peak_pixel,height"] + [f"{p['x']},{p['h']}" for p in peaks]
    return Response("\n".join(lines), mimetype="text/csv",
                    headers={"Content-Disposition": f"attachment; filename=spectrum_{stamp}.csv"})


if __name__ == "__main__":
    print(f"Open http://raspberrypi:{args.port}  (or http://<Pi IP>:{args.port})")
    app.run(host="0.0.0.0", port=args.port, threaded=True)
