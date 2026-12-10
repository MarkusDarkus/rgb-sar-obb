"""Audit paired labels and cache canonical local rectangle targets."""
import json, sys, time
from pathlib import Path
import numpy as np
import shapely

ROOT=Path("data/m4_official/M4-SAR")
CACHE=Path("data/december")
OUT=Path("results/december")
COUNTS={"val":22112,"train":56116}
NAMES=["bridge","harbor","oil tank","playground","airport","wind turbine"]

def audit(split):
    paths=sorted((ROOT/f"optical/labels/{split}").glob("*.txt"))
    assert len(paths)==COUNTS[split],(split,len(paths))
    counts=[]; labels=[]; differences=0; malformed=0
    for p in paths:
        raw=p.read_bytes()
        differences+=raw!=(ROOT/f"sar/labels/{split}"/p.name).read_bytes()
        rows=[]
        for line in raw.splitlines():
            if not line.strip():continue
            fields=line.split()
            if len(fields)!=9:malformed+=1;continue
            rows.append([float(x) for x in fields])
        counts.append(len(rows));labels.extend(rows)
    offsets=np.r_[0,np.cumsum(counts)]
    arr=np.array(labels)
    classes=arr[:,0].astype(int)
    assert np.all(arr[:,0]==classes) and classes.min()>=0 and classes.max()<6
    pts=arr[:,1:].reshape(-1,4,2)
    assert np.isfinite(pts).all()
    geom=shapely.polygons(pts)
    good=shapely.is_valid(geom)&(shapely.area(geom)>1e-10)
    rect=shapely.minimum_rotated_rectangle(geom[good])
    verts=shapely.get_coordinates(rect).reshape(-1,5,2)[:,:4]
    edges=np.roll(verts,-1,axis=1)-verts
    lens=np.linalg.norm(edges,axis=2)
    j=lens.argmax(axis=1)
    long=edges[np.arange(len(j)),j]
    angle=np.arctan2(long[:,1],long[:,0])
    ctr=verts.mean(axis=1)
    w=lens.max(axis=1);h=lens.min(axis=1)
    u=long/2
    v=np.stack([-np.sin(angle),np.cos(angle)],1)*h[:,None]/2
    tile=np.stack([ctr+u+v,ctr+u-v,ctr-u-v,ctr-u+v],1)
    restored=shapely.polygons(tile)
    iou=shapely.area(shapely.intersection(geom[good],restored))/shapely.area(shapely.union(geom[good],restored))
    targets=np.zeros((len(pts),6),np.float32)
    targets[good]=np.column_stack([ctr,w,h,np.cos(2*angle),np.sin(2*angle)])
    names=np.array([p.stem for p in paths])
    np.savez(CACHE/f"{split}.npz",names=names,offsets=offsets,classes=classes.astype("uint8"),pts=pts.astype("float32"),good=good,targets=targets)
    report=dict(split=split,images=len(names),objects=len(pts),valid=int(good.sum()),malformed=malformed,
                sensor_txt_diff=int(differences),outside=int(((pts<0)|(pts>1)).any(axis=(1,2)).sum()),
                empty=int(np.sum(np.asarray(counts)==0)),classes=np.bincount(classes,minlength=6).tolist(),
                rectangle_iou_quantiles=np.quantile(iou,[0,.01,.5,1]).tolist(),
                below_95=int((iou<.95).sum()),below_50=int((iou<.50).sum()),
                ccw=int(shapely.is_ccw(shapely.linearrings(pts)).sum()))
    (OUT/f"audit_{split}.json").write_text(json.dumps(report,indent=2))
    print(report,flush=True)

if __name__=="__main__":
    CACHE.mkdir(exist_ok=True,parents=True);OUT.mkdir(exist_ok=True,parents=True)
    for split in sys.argv[1:] or ("val","train"):audit(split)
