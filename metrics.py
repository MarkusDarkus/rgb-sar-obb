import numpy as np
from shapely.geometry import Polygon
from shapely import STRtree


def axis(poly):
    edges=np.diff(np.array(poly.exterior.coords),axis=0)
    lengths=np.linalg.norm(edges,axis=1)
    x,y=edges[lengths.argmax()]
    return np.degrees(np.arctan2(y,x)), lengths.max()/max(lengths.min(),1e-9)


def evaluate(truth,predictions,threshold=.5):
    """Single class. Global ranking, one-to-one matching within each tile."""
    gt={k:[Polygon(p) for p in v] for k,v in truth.items()}
    trees={k:STRtree(v) for k,v in gt.items()}
    used=set()
    hits,angles=[],[]
    for tile,score,points in sorted(predictions,key=lambda p:-p[1]):
        box=Polygon(points)
        best,index=0,None
        for i in trees[tile].query(box):
            if (tile,i) in used:
                continue
            g=gt[tile][i]
            inter=g.intersection(box).area
            iou=inter/(g.area+box.area-inter)
            if iou>best:
                best,index=iou,i
        hits.append(best>=threshold)
        if hits[-1]:
            used.add((tile,index))
            angle,ratio=axis(gt[tile][index])
            if ratio>=1.2:
                angles.append(abs((angle-axis(box)[0]+90)%180-90))
    total=sum(map(len,gt.values()))
    precision=np.cumsum(hits)/np.arange(1,len(hits)+1)
    envelope=np.maximum.accumulate(precision[::-1])[::-1]
    return dict(gt=total,pred=len(hits),tp=len(used),recall=len(used)/total if total else None,
                ap=float(np.dot(envelope,hits)/total) if total else None,
                angle_n=len(angles),angle_mae=float(np.mean(angles)) if angles else None)
