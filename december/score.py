"""Evaluate per-class AP at ten IoUs with independent one-to-one assignments."""
import numpy as np
import shapely
from audit import NAMES

IOU=np.linspace(.50,.95,10)
class Scores:
    def __init__(self):
        self.gt=np.zeros(6,int)
        self.records=[[] for _ in NAMES]
        self.angles=[[] for _ in NAMES]
    def add(self,truth,gtclass,boxes,cls,score):
        self.gt+=np.bincount(gtclass,minlength=6)
        for c in np.unique(cls):
            pred=np.flatnonzero(cls==c);pred=pred[np.argsort(-score[pred],kind="stable")]
            gt=truth[gtclass==c]
            hit=np.zeros((len(pred),10),bool)
            if len(gt):
                pts=boxes[pred]
                valid=((pts.min(1)[:,None]<gt.max(1))&(pts.max(1)[:,None]>gt.min(1))).all(2)
                i,j=np.where(valid)
                if len(i):
                    a,b=shapely.polygons(pts),shapely.polygons(gt)
                    inter=shapely.area(shapely.intersection(a[i],b[j]))
                    overlaps=np.zeros(valid.shape)
                    overlaps[i,j]=inter/np.maximum(1e-14,shapely.area(a[i])+shapely.area(b[j])-inter)
                    used=np.zeros((10,len(gt)),bool)
                    for k in range(len(pred)):
                        vals=np.where(used,-1,overlaps[k])
                        best=vals.argmax(1);m=vals[np.arange(10),best]>=IOU
                        used[np.flatnonzero(m),best[m]]=True
                        hit[k]=m
                        if m[0]:
                            rect=shapely.minimum_rotated_rectangle(b[best[0]])
                            edges=np.diff(shapely.get_coordinates(rect),axis=0)
                            lens=np.linalg.norm(edges,axis=1)
                            if lens.max()/max(1e-12,lens.min())>=1.2:
                                true_edge=edges[lens.argmax()]
                                pred_edges=np.roll(pts[k],-1,axis=0)-pts[k]
                                pred_edge=pred_edges[np.linalg.norm(pred_edges,axis=1).argmax()]
                                diff=np.degrees(np.arctan2(*true_edge[::-1])-np.arctan2(*pred_edge[::-1]))
                                self.angles[c].append(float(abs((diff+90)%180-90)))
            self.records[c].append(np.column_stack([score[pred],hit]))
    def report(self):
        rows={}
        for i,c in enumerate(NAMES):
            arr=np.concatenate(self.records[i]) if self.records[i] else np.empty((0,11))
            hits=arr[np.argsort(-arr[:,0],kind="stable"),1:]
            count=len(hits);n=int(self.gt[i]);tp=int(hits[:,0].sum())
            cum=hits.cumsum(0); p=cum/np.arange(1,count+1)[:,None]
            ap=np.zeros(10)
            if count and n:
                env=np.maximum.accumulate(p[::-1],axis=0)[::-1]
                for j in range(10):
                    cut=np.searchsorted(cum[:,j]/n,np.linspace(0,1,101))
                    ap[j]=np.r_[env[:,j],0][cut].mean()
            rows[c]=dict(gt=n,pred=count,tp=tp,precision=tp/max(count,1),recall=tp/max(1,n),
                         ap50=float(ap[0]),ap5095=float(ap.mean()),angle_n=len(self.angles[i]),
                         angle_mae=float(np.mean(self.angles[i])) if self.angles[i] else None)
        return rows
