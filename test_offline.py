"""Offline Flask test. No camera, network listener or real calibration writes."""
import csv, io, json, statistics, sys, tempfile, time
from pathlib import Path
from unittest.mock import MagicMock, patch
import numpy as np

with patch.dict(sys.modules, {k: MagicMock() for k in ("picamera2","libcamera","simplejpeg")}), \
     patch("threading.Thread.start"), patch.object(sys, "argv", ["test"]):
    import live_spectrum as s

s.app.testing = True
client = s.app.test_client()
s.CAL.update(theta_c=19.92, F=29.47, xc=2028., p_um=1.55, m=1, d_um=1.6)
hg = [404.66,435.83,546.07]
lamp = hg + [487.70,611.60]
grid = np.arange(4056)

def frame(lines):
    y = sum(1000*np.exp(-0.5*((grid-s.nm2px(l,20.,29.5))/8)**2) for l in lines)
    s.state.update(profile=y.tolist(), peaks=s.find_peaks(y), sat=0,
                   captured=time.monotonic(), frame_id=s.state["frame_id"]+1)

def post(action, key="", ok=True):
    r = client.post("/experiment/"+action+"?id="+key)
    assert r.json["ok"] == ok, (action,r.data)
    return r.json

def table(n, key):
    r = client.get(f"/table/{n}?id={key}")
    assert r.status_code == 200
    return list(csv.DictReader(io.StringIO(r.data.decode("utf-8-sig"))))

with tempfile.TemporaryDirectory() as tmp:
    path = Path(tmp)/"calibration.json"
    s.CAL_FILE = str(path)
    original = json.dumps(s.CAL)
    path.write_text(original)
    assert "operate('fit')" in client.get("/").get_data(as_text=True)
    frame(lamp)
    stale = post("fit")["id"]
    for line in hg:
        frame([v for v in lamp if v != line])
        post("fit",ok=False)
    post("save",stale,False)
    assert path.read_text()==original
    frame(lamp)
    s.state["sat"]=1
    post("fit",ok=False)
    frame(lamp)
    d=post("fit")
    assert [m["nm"] for m in d["matched"]]==hg
    assert d["rmse_before"] > 1 and d["rmse"] < .01
    for m in d["matched"]:
        assert m["before"]==s.px2nm(m["x"])
    key=d["id"]
    post("save",key)
    assert next(Path(tmp).glob("*.bak")).read_text()==original
    assert len(table(2,key))==3
    assert client.get("/table/3?id="+key).status_code==409
    post("lamp",key,False)
    frame(lamp)
    post("laser",key,False)
    frame([532])
    post("lamp",key,False)
    frame(lamp+[532])
    post("lamp",key,False)
    post("laser",key,False)
    for i in range(5):
        frame(hg+[487.7+.2*i,614.1])
        post("lamp",key)
        post("lamp",key,False)
    for i in range(5):
        frame([532+.1*i])
        post("laser",key)
    frame([532])
    post("laser",key,False)
    result=table(3,key)
    assert [r["<=2 nm"] for r in result]==["PASS","FAIL","PASS"]
    assert abs(float(result[0]["sample_SD_nm"])-statistics.stdev([.2*i for i in range(5)]))<.002
    width=float(result[2]["FWHM_nm_1"])
    assert 1.45 < width < 1.55
    assert abs(float(result[2]["R_1"])*width-532)<.01
    assert b"peak_pixel" in client.get("/csv").data
    frame(lamp)
    new=post("fit")["id"]
    assert not post("save",new)["run"]["lamp"]
    assert client.get("/table/3?id="+key).status_code==409
    assert len(list(Path(tmp).glob("run_*.json")))==2
    print("PASS Hg missing, saturation, backup, same pixels, separate sources, duplicate frames, 5 repeats, SD, PASS/FAIL, width, R, CSV, new run")
    print("Synthetic RMSE",d["rmse_before"],d["rmse"],"FWHM",width)

