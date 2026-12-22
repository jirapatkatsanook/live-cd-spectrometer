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
import csv, io, shutil, statistics, tempfile, uuid
import json
import os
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

# ---------------- wavelength calibration, equation (7) ----------------
# lambda = (d/m) * sin(theta_c + atan((x - xc) * p / F))
# Starting values: preliminary fit from the fluorescent lamp (2026-12-13).
# "Save" on the web page writes calibration.json next to this script; it is loaded on start.
CAL_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "calibration.json")
CAL = {"theta_c": 19.92, "F": 29.47, "d_um": 1.6, "p_um": 1.55, "xc": 2028.0, "m": 1,
       "source": "preliminary fit (live view) 2026-12-13"}
if os.path.exists(CAL_FILE):
    with open(CAL_FILE) as f:
        CAL.update(json.load(f))

# Reference lines: (name, wavelength nm, used for calibration?)
REF = [("Hg 404.66", 404.66, True), ("Hg 435.83", 435.83, True), ("Tb 487.7", 487.7, False),
       ("laser 532", 532.0, False), ("Hg 546.07", 546.07, True), ("Eu 611.6", 611.6, False),
       ("laser 650", 650.0, False)]


def px2nm(x, th=None, F=None):
    th = CAL["theta_c"] if th is None else th
    F = CAL["F"] if F is None else F
    return CAL["d_um"] * 1000.0 / CAL["m"] * np.sin(np.radians(th) + np.arctan((np.asarray(x, float) - CAL["xc"]) * CAL["p_um"] / 1000.0 / F))


def nm2px(lam, th=None, F=None):
    th = CAL["theta_c"] if th is None else th
    F = CAL["F"] if F is None else F
    a = np.arcsin(CAL["m"] * np.asarray(lam, float) / (CAL["d_um"] * 1000.0)) - np.radians(th)
    return CAL["xc"] + F * np.tan(a) / (CAL["p_um"] / 1000.0)


def fit_cal(xs, lams, th0, F0):
    """Gauss-Newton least squares for (theta_c, F) in equation (7)."""
    q = np.array([th0, F0], float)
    for _ in range(50):
        r = px2nm(xs, *q) - lams
        J = np.empty((len(xs), 2))
        for j, h in enumerate((1e-4, 1e-3)):
            dq = q.copy(); dq[j] += h
            J[:, j] = (px2nm(xs, *dq) - px2nm(xs, *q)) / h
        step, *_ = np.linalg.lstsq(J, -r, rcond=None)
        q += step
        if np.all(np.abs(step) < 1e-7):
            break
    return q, px2nm(xs, *q) - lams

p = argparse.ArgumentParser()
p.add_argument("--exp", type=int, default=100000, help="exposure time in microseconds")
p.add_argument("--gain", type=float, default=1.0, help="analogue gain")
p.add_argument("--port", type=int, default=8000)
p.add_argument("--y0", type=int, default=2450, help="first summed row (use 0 with --y1 0 for automatic)")
p.add_argument("--y1", type=int, default=2750, help="last summed row")
p.add_argument("--rotate180", action="store_true", help="rotate the image 180 deg")
p.add_argument("--no-rotate", action="store_true", help="(default, kept so old commands still work)")
args = p.parse_args()

state = {
    "exp": args.exp, "gain": args.gain,
    "y0": (args.y0 if args.y1 > args.y0 else None), "y1": (args.y1 if args.y1 > args.y0 else None),  # rows summed; None = automatic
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
        # half height measured from the local floor (peaks often sit on a broad phosphor band),
        # then centroid of the part above that level
        w0, w1 = max(0, i - 120), min(len(y), i + 121)
        base = ys[w0:w1].min()
        if ys[i] - base < 0.03 * ys.max():      # skip tiny bumps on a flat band (noise)
            continue
        lvl = base + 0.5 * (ys[i] - base)
        a, b = i, i + 1
        while a > 0 and ys[a - 1] > lvl:
            a -= 1
        while b < len(y) and ys[b] > lvl:
            b += 1
        seg = np.clip(y[a:b] - lvl, 0, None)
        if seg.sum() > 0:
            c = float((np.arange(a, b) * seg).sum() / seg.sum())
            out.append({"x": round(c, 2), "h": float(ys[i])})
    return out


def loop():
    t_last = time.time()
    while True:
        img = cam.capture_array("main")                      # H x W x 3, uint8 (BGR order)
        small = np.ascontiguousarray(img[::PREVIEW_STEP, ::PREVIEW_STEP])
        with lock:
            y0, y1 = state["y0"], state["y1"]
        if y0 is None or y1 is None:
            # automatic: rows brighter than half of the brightest row band (found on the small image)
            rows = small.sum(axis=(1, 2), dtype=np.float64)
            r = rows - np.median(rows)
            idx = np.where(r > 0.5 * r.max())[0] if r.max() > 0 else np.array([HEIGHT // (2 * PREVIEW_STEP)])
            y0, y1 = int(idx.min()) * PREVIEW_STEP, min(HEIGHT, (int(idx.max()) + 1) * PREVIEW_STEP)
        band = img[y0:y1]                                     # only the summed rows are processed at full size
        prof = band.sum(axis=(0, 2), dtype=np.uint32).astype(np.float64)
        prof = prof - np.percentile(prof, 5)
        sat = int(np.count_nonzero(band == 255))
        peaks = find_peaks(prof)
        now = time.time()
        with lock:
            preview["img"] = small
            state.update(captured=time.monotonic(), profile=prof.round(1).tolist(), peaks=peaks, sat=sat,
                         rows=[y0, y1], fps=round(1.0 / max(now - t_last, 1e-3), 2),
                         frame_id=state["frame_id"] + 1)
        t_last = now


threading.Thread(target=loop, daemon=True).start()
app = Flask(__name__)

PAGE = r"""<!doctype html><html lang="th"><head><meta charset="utf-8">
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
<h3 style="margin:0 0 8px">สเปกตรัมสด (แกนล่าง = พิกเซล 0–4056 · แกนบน = ความยาวคลื่นจากการสอบเทียบ)</h3>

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
 <button id="pausebtn" onclick="togglePause()" style="min-width:110px">⏸ หยุดภาพ</button>
 <button onclick="copyData()">คัดลอกข้อมูล</button>
 <span class="stat" id="copymsg" style="color:#060"></span>
 <span class="stat" id="cursor">ชี้เมาส์เพื่ออ่านตำแหน่ง</span>
</div>

<canvas id="cam" width="1600" height="300"></canvas>
<div class="cap">ภาพจากกล้อง (ความสว่างภาพปรับเพื่อการดูเท่านั้น ไม่มีผลกับกราฟ) · เส้นส้ม = แถวที่นำมารวมเป็นกราฟ</div>

<canvas id="c" width="1600" height="380"></canvas>
<div class="cap">เส้นประสีเทา = ตำแหน่งของเส้นอ้างอิงตามการสอบเทียบปัจจุบัน · ตัวเลขสีแดง = ความยาวคลื่นของพีค (แสดง 8 พีคที่สูงที่สุด)</div>

<div class="bar" style="align-items:flex-start">
 <div id="peakbox"><table id="peaks"></table></div>
 <div style="border:1px solid #eee;padding:8px 12px;min-width:420px">
  <div><b>การสอบเทียบ</b> <span class="stat" id="calinfo"></span></div>
  <div class="bar" style="margin:8px 0">
   <button onclick="operate('fit')">สอบเทียบจากหลอดฟลูออเรสเซนต์ (เฟรมล่าสุด)</button>
   <button id="savebtn" onclick="operate('save')" disabled>ใช้ค่านี้และบันทึก</button>
  </div>
  <div id="measure" hidden>
   <p>วัดทีละแหล่ง รอภาพใหม่ให้นิ่งก่อนกดแต่ละครั้ง</p>
   <button id="lamp" onclick="operate('lamp')">บันทึกหลอด Tb + Eu</button>
   <button id="laser" onclick="operate('laser')">บันทึกเลเซอร์ 532 nm เท่านั้น</button>
   <p id="counts"></p>
   <a id="t2">CSV ตาราง 2</a>　<a id="t3" hidden>CSV ตาราง 3</a>
  </div>
  <div id="fitres" class="stat">ส่องหลอดฟลูออเรสเซนต์ ให้พิกเซลอิ่มตัวเป็น 0 แล้วกดปุ่มสอบเทียบ</div>
 </div>
</div>

<script>
const SW=4056, SH=3040, STEP=%STEP%;
let paused=false, lastFit=null, CAL=null, REFS=[], last=null, curX=null, frame=new Image(), busy=false, pending=null, ymax=1, raf=0;
const camBase=document.createElement('canvas'), cb=camBase.getContext('2d'); let camTop=0, camRows=1;
const c=document.getElementById('c'), g=c.getContext('2d');
const cc=document.getElementById('cam'), gc=cc.getContext('2d');
const X=(px,W)=>px/SW*W, RAD=Math.PI/180;
function px2nm(x,th=CAL.theta_c,F=CAL.F){return CAL.d_um*1000/CAL.m*Math.sin(th*RAD+Math.atan((x-CAL.xc)*CAL.p_um/1000/F));}
function nm2px(l){return CAL.xc+CAL.F*Math.tan(Math.asin(CAL.m*l/(CAL.d_um*1000))-CAL.theta_c*RAD)/(CAL.p_um/1000);}

async function loadCal(){
 const r=await fetch('/cal'); const d=await r.json(); CAL=d.cal; REFS=d.refs;
 document.getElementById('calinfo').textContent=`θc = ${CAL.theta_c.toFixed(3)}°, F = ${CAL.F.toFixed(2)} mm (${CAL.source})`;
}
async function load(){
 if(busy||paused||!CAL)return; busy=true;
 try{
  const r=await fetch('/data'); last=await r.json();
  document.getElementById('info').innerHTML=
   `แถวที่รวม ${last.rows[0]}–${last.rows[1]} · พิกเซลอิ่มตัว <b style="color:${last.sat>0?'#b00':'#111'}">${last.sat}</b> · ${last.fps} เฟรม/วินาที`;
  ymax=Math.max(...last.profile)||1;
  peakTable(); draw();
  const im=new Image();
  im.onload=()=>{frame=im; renderCamBase(); drawCam();};
  im.src='/frame.jpg?id='+last.frame_id;
 }finally{busy=false;}
}

function nearestRef(l){
 let best=null; REFS.forEach(rf=>{const d=l-rf.nm; if(Math.abs(d)<=6&&(!best||Math.abs(d)<Math.abs(best.d)))best={n:rf.name,d};});
 return best;
}
function peakTable(){
 const ps=[]; [...last.peaks].sort((a,b)=>b.h-a.h).forEach(p=>{if(ps.length<12&&ps.every(q=>Math.abs(q.x-p.x)>80))ps.push(p);}); ps.sort((a,b)=>a.x-b.x);
 document.getElementById('peaks').innerHTML=
  '<tr><th>พีค (px)</th><th>λ (nm)</th><th>ความสูง</th><th>เส้นอ้างอิงใกล้สุด</th><th>Δλ (nm)</th></tr>'+
  ps.map(p=>{const l=px2nm(p.x), nb=nearestRef(l);
   return `<tr><td>${p.x.toFixed(1)}</td><td>${l.toFixed(1)}</td><td>${p.h.toFixed(0)}</td><td>${nb?nb.n:'–'}</td><td>${nb?(nb.d>=0?'+':'')+nb.d.toFixed(2):'–'}</td></tr>`;}).join('');
}

function refLines(ctx,W,H,label){
 ctx.save(); ctx.strokeStyle='#aaa'; ctx.setLineDash([4,4]); ctx.fillStyle='#888'; ctx.font='13px sans-serif';
 REFS.forEach(rf=>{const px=nm2px(rf.nm); if(!(px>=0&&px<SW))return; const x=X(px,W);
  ctx.beginPath(); ctx.moveTo(x,label?22:0); ctx.lineTo(x,H); ctx.stroke(); if(label)ctx.fillText(rf.name,x+3,36);});
 ctx.restore();
}
function cross(ctx,W,H){
 if(curX===null)return; const x=X(curX,W);
 ctx.save(); ctx.strokeStyle='#06c'; ctx.beginPath(); ctx.moveTo(x,0); ctx.lineTo(x,H); ctx.stroke(); ctx.restore();
}

function renderCamBase(){
 if(!last)return;
 const full=document.getElementById('full').checked;
 const W=cc.width, H=full?Math.round(SH/SW*W):300;
 if(cc.height!==H)cc.height=H;
 camBase.width=W; camBase.height=H;
 const sc=W/SW;
 let top=0, rowsShown=SH;
 if(!full){
  rowsShown=Math.min(SH,Math.max(Math.round(H/sc),Math.round((last.rows[1]-last.rows[0])*1.3)));
  const mid=(last.rows[0]+last.rows[1])/2;
  top=Math.max(0,Math.min(SH-rowsShown,Math.round(mid-rowsShown/2)));
 }
 camTop=top; camRows=rowsShown;
 cb.fillStyle='#000'; cb.fillRect(0,0,W,H);
 if(frame.complete&&frame.naturalWidth){
  cb.save(); cb.filter=`brightness(${bright.value})`;
  cb.drawImage(frame,0,top/STEP,frame.naturalWidth,rowsShown/STEP,0,0,W,H);
  cb.restore();
 }
}
function drawCam(){
 if(!last)return;
 const W=cc.width, H=cc.height;
 gc.drawImage(camBase,0,0);
 gc.save(); gc.strokeStyle='#f80'; gc.lineWidth=1.5;
 [last.rows[0],last.rows[1]].forEach(r=>{const y=(r-camTop)/camRows*H; gc.beginPath(); gc.moveTo(0,y); gc.lineTo(W,y); gc.stroke();});
 gc.restore();
 refLines(gc,W,H,false); cross(gc,W,H);
}

function draw(){
 if(!last)return;
 const W=c.width,H=c.height,y=last.profile,n=y.length; g.clearRect(0,0,W,H); if(!n)return;
 const m=ymax, top=44, bot=22, ph=H-top-bot;
 g.fillStyle='#111'; g.font='13px sans-serif';
 for(let l=400;l<=700;l+=25){const px=nm2px(l); if(!(px>=0&&px<SW))continue; const x=X(px,W);
  g.fillRect(x,0,1,l%50===0?8:4); if(l%50===0)g.fillText(l+' nm',x+3,16);}
 refLines(g,W,H,true);
 g.strokeStyle='#111'; g.beginPath();
 for(let i=0;i<n;i++){const x=i/(n-1)*W, v=top+ph-(y[i]/m)*ph; i?g.lineTo(x,v):g.moveTo(x,v);} g.stroke();
 g.fillStyle='#b00';
 const lab=[]; [...last.peaks].sort((a,b)=>b.h-a.h).forEach(p=>{if(lab.length<8&&lab.every(q=>Math.abs(q.x-p.x)>80))lab.push(p);});
 lab.forEach(p=>{const x=X(p.x,W), v=top+ph-(p.h/m)*ph;
  g.fillText(px2nm(p.x).toFixed(1),x+3,Math.max(top+12,v-4));});
 g.fillStyle='#111'; for(let t=0;t<=4000;t+=500){g.fillText(t,X(t,W)+2,H-4);}
 cross(g,W,H);
}

function track(e){
 const r=e.target.getBoundingClientRect(); curX=(e.clientX-r.left)/r.width*SW;
 document.getElementById('cursor').textContent=`พิกเซล x = ${curX.toFixed(0)} · λ ≈ ${px2nm(curX).toFixed(1)} nm`;
 if(!raf)raf=requestAnimationFrame(()=>{raf=0; draw(); drawCam();});
}
[c,cc].forEach(el=>{el.addEventListener('mousemove',track);
 el.addEventListener('mouseleave',()=>{curX=null; draw(); drawCam();});});
['bright','full'].forEach(id=>document.getElementById(id).addEventListener('change',()=>{renderCamBase(); drawCam();}));


function togglePause(){
 paused=!paused;
 const b=document.getElementById('pausebtn');
 b.textContent=paused?'▶ เล่นต่อ':'⏸ หยุดภาพ';
 b.style.background=paused?'#fde7e7':'';
}
function copyText(t){
 const ta=document.createElement('textarea'); ta.value=t; ta.style.position='fixed'; ta.style.opacity='0';
 document.body.appendChild(ta); ta.select(); let ok=false;
 try{ok=document.execCommand('copy');}catch(e){}
 document.body.removeChild(ta);
 if(!ok&&navigator.clipboard){navigator.clipboard.writeText(t); ok=true;}
 return ok;
}
function copyData(){
 if(!last||!CAL)return;
 const now=new Date().toLocaleString('th-TH');
 const L=[];
 L.push('วันเวลา\t'+now);
 L.push('Exposure (µs)\t'+last.exp+'\tGain\t'+last.gain+'\tแถว\t'+last.rows[0]+'–'+last.rows[1]+'\tพิกเซลอิ่มตัว\t'+last.sat);
 L.push('ค่าสอบเทียบที่ใช้\tθc (°)\t'+CAL.theta_c.toFixed(4)+'\tF (mm)\t'+CAL.F.toFixed(3)+'\t'+CAL.source);
 L.push('');
 L.push('พีค (px)\tλ (nm)\tความสูง\tเส้นอ้างอิงใกล้สุด\tΔλ (nm)');
 const ps=[]; [...last.peaks].sort((a,b)=>b.h-a.h).forEach(p=>{if(ps.length<12&&ps.every(q=>Math.abs(q.x-p.x)>80))ps.push(p);}); ps.sort((a,b)=>a.x-b.x);
 ps.forEach(p=>{const l=px2nm(p.x), nb=nearestRef(l); L.push([p.x.toFixed(1),l.toFixed(2),p.h.toFixed(0),nb?nb.n:'',nb?nb.d.toFixed(2):''].join('\t'));});
 if(lastFit){
  L.push('');
  L.push('ผลสอบเทียบล่าสุด\tθc (°)\t'+lastFit.theta_c.toFixed(4)+'\tF (mm)\t'+lastFit.F.toFixed(3)+'\tRMSE (nm)\t'+lastFit.rmse.toFixed(3));
  L.push('เส้น\tλ อ้างอิง (nm)\tพีค (px)\tคลาดเคลื่อน (nm)');
  lastFit.matched.forEach(mt=>L.push([mt.name,mt.nm.toFixed(2),mt.x.toFixed(1),mt.res.toFixed(3)].join('\t')));
 }
 const ok=copyText(L.join('\n'));
 const m=document.getElementById('copymsg'); m.textContent=ok?'คัดลอกแล้ว — วางใน Excel/Google Sheets/Word ได้เลย':'คัดลอกไม่ได้';
 setTimeout(()=>m.textContent='',4000);
}

let run=null, working=false;
const el=id=>document.getElementById(id);
function showRun(r){
 run=r;
 el('measure').hidden=!r;
 if(!r)return;
 lastFit=r;
 const laser=r.laser.at(-1)?.[0];
 el('counts').textContent='หลอด '+r.lamp.length+'/5 · เลเซอร์ '+r.laser.length+'/5'+
 (laser?' · ล่าสุด FWHM '+laser.fwhm.toFixed(3)+' nm · R '+laser.R.toFixed(1):'');
 for(const k of ['lamp','laser'])el(k).disabled=r[k].length===5;
 el('t2').href='/table/2?id='+r.id;
 el('t3').hidden=r.lamp.length!==5||r.laser.length!==5;
 el('t3').href='/table/3?id='+r.id;
}
async function operate(action){
 if(working)return;
 const box=el('fitres');
 if(paused && action!=='save'){box.textContent='กดเล่นต่อก่อนวัด';return;}
 if(action==='fit'){
  pending=null; el('savebtn').disabled=true;
  el('measure').hidden=true;
 }
 working=true;
 try{
  const id=action==='save'?pending.id:run?.id;
  const response=await fetch('/experiment/'+action+'?id='+(id||''),{method:'POST'});
  const d=await response.json();
  if(!d.ok){box.textContent=d.msg; if(action==='fit')showRun(run); return;}
  if(action==='fit'){
   pending=d;
   box.textContent='θc '+d.theta_c.toFixed(4)+'° · F '+d.F.toFixed(4)+' mm · RMSE ก่อน → หลัง '+
    d.rmse_before.toFixed(3)+' → '+d.rmse.toFixed(3)+' nm'+
    d.matched.map(m=>' | '+m.name+' ('+m.x+' px) '+m.before.toFixed(3)+' → '+m.after.toFixed(3)).join('')+
    ' · ตรวจพีคก่อนบันทึก การบันทึกจะเริ่มชุดใหม่';
   el('savebtn').disabled=false;
  }else{
   showRun(d.run);
   box.textContent='บันทึกแล้ว';
   if(action==='save'){pending=null;el('savebtn').disabled=true;await loadCal();}
  }
 }catch(e){box.textContent='ตรวจผลโดยโหลดหน้าใหม่ก่อนลองอีกครั้ง';}
 finally{working=false;}
}
fetch('/experiment',{cache:'no-store'}).then(r=>r.json()).then(d=>{if(!working&&!pending&&!run)showRun(d.run)});
async function apply(){
 const q=new URLSearchParams({exp:exp.value,gain:gain.value,y0:y0.value,y1:y1.value});
 await fetch('/set?'+q);}
function save(){window.location='/csv';}
fetch('/data').then(r=>r.json()).then(d=>{exp.value=d.exp;gain.value=d.gain;if(d.y0!==null){y0.value=d.y0;y1.value=d.y1;}});
loadCal();
setInterval(load,700);
</script></body></html>"""


@app.route("/")
def index():
    return PAGE.replace("%STEP%", str(PREVIEW_STEP))


@app.route("/cal")
def get_cal():
    return jsonify(cal=CAL, refs=[{"name": n, "nm": l, "cal": c} for n, l, c in REF])


HG = [(n, l) for n, l, use in REF if use]
TEST = {"lamp": [("Tb", 487.70), ("Eu", 611.60)], "laser": [("Laser", 532.00)]}
candidate = active = None


def match(lines, peaks, shift=0):
    rows = []
    for name, nm in lines:
        target = float(nm2px(nm)) + shift
        hits = [p for p in peaks if abs(p["x"] - target) <= 60]
        if len(hits) != 1:
            raise ValueError(f"{name} ไม่พบพีคชัดเจนเพียงหนึ่งพีค")
        rows.append(dict(name=name, nm=nm, x=hits[0]["x"]))
    if any(b["x"] - a["x"] < 15 for a, b in zip(rows, rows[1:])):
        raise ValueError("พีคไม่แยกจากกัน")
    return rows


def mercury(peaks):
    # A single common displacement is allowed. Reject competing assignments.
    pred = [float(nm2px(l)) for _, l in HG]
    solutions = {}
    for shift in range(-900, 901, 5):
        if not all(any(abs(p["x"] - x - shift) <= 40 for p in peaks) for x in pred):
            continue
        rows = match(HG, peaks, shift)
        solutions[tuple(r["x"] for r in rows)] = rows
    if len(solutions) != 1:
        raise ValueError("ต้องพบ Hg 404.66, 435.83 และ 546.07 แยกกันครบชุดเดียว ตรวจหลอดและแนวกล้อง")
    xs, rows = next(iter(solutions.items()))
    refs = np.array([r["nm"] for r in rows])
    before = px2nm(xs)
    q, residual = fit_cal(np.array(xs), refs, CAL["theta_c"], CAL["F"])
    if not np.isfinite(q).all() or q[1] <= 0 or not np.isfinite(residual).all():
        raise ValueError("คำนวณค่าไม่ได้")
    for row, old, err in zip(rows, before, residual):
        row.update(before=float(old), after=float(row["nm"] + err), res=float(err))
    return dict(id=uuid.uuid4().hex, original=CAL.copy(), frame=state["frame_id"],
                theta_c=float(q[0]), F=float(q[1]), matched=rows,
                rmse_before=float(np.sqrt(np.mean((before - refs)**2))),
                rmse=float(np.sqrt(np.mean(residual**2))))


def laser_width(profile, x):
    y = np.asarray(profile, float)
    center = round(x)
    i = max(range(max(0, center-15), min(len(y), center+16)), key=y.__getitem__)
    floor = min(y[max(0, i-120):i+121])
    level = (floor + y[i]) / 2
    edges = []
    for direction in (-1, 1):
        j = i
        while 0 <= j < len(y) and y[j] > level:
            j += direction
        if j < 0 or j >= len(y) or j == i:
            raise ValueError("ไม่พบขอบครึ่งความสูงทั้งสองด้าน")
        k = j - direction
        edges.append(j + (k-j)*(level-y[j])/(y[k]-y[j]))
    width = float(px2nm(edges[1]) - px2nm(edges[0]))
    if not np.isfinite(width) or width <= 0:
        raise ValueError("FWHM ไม่ถูกต้อง")
    return width


def write_json(path, value):
    with tempfile.NamedTemporaryFile(mode="w", dir=os.path.dirname(path), delete=False) as f:
        json.dump(value, f, indent=2, allow_nan=False)
    os.replace(f.name, path)


def persist(run):
    path = os.path.join(os.path.dirname(CAL_FILE), "run_" + run["id"] + ".json")
    write_json(path, run)


def fresh():
    if not state["peaks"] or state["sat"] or time.monotonic()-state.get("captured", 0) > 5:
        raise ValueError("รอภาพใหม่ที่มีพีคและพิกเซลอิ่มตัวเป็น 0")


def current():
    if not active or request.args.get("id") != active["id"]:
        raise ValueError("ชุดวัดไม่ตรงกัน กรุณาโหลดหน้าใหม่")
    return active


@app.route("/experiment/<action>", methods=["POST"])
def experiment(action):
    global candidate, active, CAL
    with lock:
        try:
            if action == "fit":
                candidate = None
                fresh()
                candidate = mercury(state["peaks"])
                return jsonify(ok=True, **candidate)
            if action == "save":
                if not candidate or request.args.get("id") != candidate["id"]:
                    raise ValueError("กรุณาสอบเทียบใหม่")
                new = dict(CAL, theta_c=candidate["theta_c"], F=candidate["F"],
                           source="Hg " + datetime.now().isoformat(timespec="seconds"))
                run = dict(candidate, lamp=[], laser=[], last=state["frame_id"], calibration=new)
                persist(run)
                if os.path.exists(CAL_FILE):
                    shutil.copyfile(CAL_FILE, CAL_FILE + "." + run["id"] + ".bak")
                write_json(CAL_FILE, new)
                CAL, active, candidate = new, run, None
                return jsonify(ok=True, run=run)
            run = current()
            if action not in TEST or len(run[action]) >= 5:
                raise ValueError("ชุดนี้ครบแล้ว")
            fresh()
            fid = state["frame_id"]
            if fid <= run["last"]:
                raise ValueError("รอเฟรมใหม่")
            peaks = state["peaks"]
            if action == "lamp" and any(abs(p["x"] - nm2px(532.0)) <= 60 for p in peaks):
                raise ValueError("พบพีคใกล้ 532 nm กรุณาแยกหลอดจากเลเซอร์")
            rows = match(TEST[action], peaks)
            if action == "laser":
                if len(peaks) != 1:
                    raise ValueError("วัดเลเซอร์แยกจากหลอด ต้องมีพีคเดียว")
                width = laser_width(state["profile"], rows[0]["x"])
                rows[0].update(fwhm=width, R=float(px2nm(rows[0]["x"]))/width)
            for row in rows:
                row.update(value=float(px2nm(row["x"])), frame=fid,
                           time=datetime.now().isoformat(timespec="milliseconds"))
            updated = dict(run, last=fid)
            updated[action] = run[action] + [rows]
            persist(updated)
            active = updated
            return jsonify(ok=True, run=active)
        except ValueError as exc:
            return jsonify(ok=False, msg=str(exc)), 400
        except OSError:
            return jsonify(ok=False, msg="เขียนไฟล์ไม่ได้ ตรวจพื้นที่และสิทธิ์"), 500


@app.route("/experiment")
def status():
    with lock:
        return jsonify(run=active)


@app.route("/table/<int:number>")
def table(number):
    with lock:
        try:
            run = current()
        except ValueError as exc:
            return str(exc), 409
    buf = io.StringIO()
    out = csv.writer(buf)
    if number == 2:
        out.writerow(["line","reference_nm","pixel","before_nm","after_nm","RMSE_before_nm","RMSE_after_nm"])
        for r in run["matched"]:
            out.writerow([r["name"],f'{r["nm"]:.2f}',r["x"],r["before"],r["after"],run["rmse_before"],run["rmse"]])
    elif number == 3 and all(len(run[k]) == 5 for k in TEST):
        out.writerow(["source","line","reference_nm","mean_nm","sample_SD_nm","mean ± SD (nm)",
                      "absolute_error_nm","<=2 nm"] +
                     [f"{key}_{i}" for key in ("nm","frame","FWHM_nm","R") for i in range(1,6)])
        for source, lines in TEST.items():
            for j, (name, ref) in enumerate(lines):
                samples = [s[j] for s in run[source]]
                values = [s["value"] for s in samples]
                mean, sd = statistics.mean(values), statistics.stdev(values)
                error = abs(mean-ref)
                out.writerow([source,name,f"{ref:.2f}",mean,sd,f"{mean:.4f} ± {sd:.4f}",
                              error,"PASS" if error <= 2 else "FAIL"] + values +
                             [s.get(key,"") for key in ("frame","fwhm","R") for s in samples])
    else:
        return "ต้องวัดหลอดและเลเซอร์อย่างละ 5 ครั้ง", 409
    return Response("\ufeff"+buf.getvalue(), mimetype="text/csv",
                    headers={"Content-Disposition":f'attachment; filename=table{number}_{run["id"]}.csv',
                             "Cache-Control":"no-store"})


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
    lines = [f"# exposure_us={meta['exp']}, gain={meta['gain']}, rows={meta['rows']}, theta_c={CAL['theta_c']:.4f}, F={CAL['F']:.3f}", "pixel,wavelength_nm,intensity"]
    lam = px2nm(np.arange(len(prof)))
    lines += [f"{i},{lam[i]:.3f},{v}" for i, v in enumerate(prof)]
    lines += ["", "peak_pixel,peak_wavelength_nm,height"] + [f"{p['x']},{float(px2nm(p['x'])):.3f},{p['h']}" for p in peaks]
    return Response("\n".join(lines), mimetype="text/csv",
                    headers={"Content-Disposition": f"attachment; filename=spectrum_{stamp}.csv"})


if __name__ == "__main__":
    print(f"Open http://raspberrypi:{args.port}  (or http://<Pi IP>:{args.port})")
    app.run(host="0.0.0.0", port=args.port, threaded=True)
