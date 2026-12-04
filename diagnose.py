"""Separate geometry reconstruction errors from feature extraction errors."""
import json
import numpy as np
from PIL import Image
from shapely.geometry import Polygon
from pilot import boxes
from prepare import DATA,RESULT
from metrics import evaluate

rows=[json.loads(s) for s in (DATA/"instructions.jsonl").read_text().splitlines()]
gt={r["tile"]:r["corners_px"] for r in rows if r["split"]=="test"}
out={}
for size in [384,900]:
    preds=[]
    for k in gt:
        mask=Image.open(DATA/f"{k}_mask.png").resize((size,size),Image.Resampling.NEAREST)
        preds.extend((k,s,p) for s,p in boxes(np.asarray(mask)/255))
    m=evaluate(gt,preds)
    del m["ap"]  # equal confidence for every component
    out[size]=m
ratios=[Polygon(p).envelope.area/Polygon(p).area for v in gt.values() for p in v]
out["hbb_area_over_obb_median"]=float(np.median(ratios))
print(out)
(RESULT/"diagnostics.json").write_text(json.dumps(out,indent=2))
