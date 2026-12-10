"""Quantify the effect of output-grid size, vertex order and finite precision."""
import json
import numpy as np
import shapely
from audit import CACHE,OUT
def main():
    d=np.load(CACHE/"val.npz");off=d["offsets"];p=d["pts"];t=d["targets"].astype(float)
    names=d["names"];ok=d["good"];truth=shapely.polygons(p[ok]);t=t[ok]
    ctr=t[:,:2];inside=((ctr>=0)&(ctr<1)).all(1);image=np.repeat(np.arange(len(names)),np.diff(off))[ok]
    report={"center_outside":int((~inside).sum()),"top5_limit":int(np.minimum(5,np.diff(off)).sum()),"grids":{}}
    for size in (16,96):
        scaled=ctr*size;ix=np.clip(scaled.astype(int),0,size-1)
        key=image[inside]*size**2+ix[inside,1]*size+ix[inside,0]
        collisions=int(len(key)-len(np.unique(key)))
        ctr2=(ix+(scaled-ix).astype("float16").astype(float))/size
        wh=np.exp(np.log(t[:,2:4]*size).astype("float16").astype(float))/size
        axis=.5*np.arctan2(t[:,5].astype("float16").astype(float),t[:,4].astype("float16").astype(float))
        u=np.column_stack([np.cos(axis),np.sin(axis)])*wh[:,:1]/2
        v=np.column_stack([-np.sin(axis),np.cos(axis)])*wh[:,1:2]/2
        corners=ctr2[:,None,:]+np.stack([u+v,u-v,-u-v,-u+v],1)
        pred=shapely.polygons(corners)
        iou=shapely.area(shapely.intersection(truth,pred))/shapely.area(shapely.union(truth,pred))
        report["grids"][size]=dict(collisions=collisions,median=float(np.median(iou)),min=float(iou.min()),under50=int((iou<.5).sum()))
    train=np.load(CACHE/"train.npz")
    report["duplicate_ids_train_val"]=len(set(train["names"])&set(names))
    (OUT/"geometry.json").write_text(json.dumps(report,indent=2));print(report)
if __name__=="__main__":main()
