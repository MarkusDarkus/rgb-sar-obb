"""Controlled single-class ablation on cached SmolVLM features."""
import json
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from PIL import Image
from rasterio.features import shapes
from shapely.geometry import shape
from fusion import FusionModule
from prepare import DATA,RESULT,panel
from metrics import evaluate


class Detector(nn.Module):
    def __init__(self,mode):
        super().__init__()
        self.mode=mode
        self.fuse=FusionModule(768)
        self.project=nn.Sequential(nn.LayerNorm(768),nn.Linear(768,64))
        self.head=nn.Sequential(nn.Conv2d(64,64,3,padding=1),nn.GELU(),
                                nn.Conv2d(64,16,1),nn.PixelShuffle(4))

    def forward(self,pair):
        a,b=pair.reshape(2,1,-1,768)
        if self.mode=="gate":
            z=self.fuse(a,b)
        else:
            z={"rgb":a,"sar":b,"mean":(a+b)/2}[self.mode]
        z=self.project(z).reshape(1,96,96,64).permute(0,3,1,2)
        return self.head(z)[0,0]


def boxes(prob, scale=1):
    from scipy.ndimage import label, mean
    labels,n=label(prob>=0.5)
    scores=mean(prob,labels,np.arange(1,n+1))
    for geom,i in shapes(labels.astype("int32"),mask=labels>0):
        p=shape(geom)
        if p.area>=4:
            corners=np.asarray(p.minimum_rotated_rectangle.exterior.coords)[:4]*900/len(prob)
            center=corners.mean(0)
            corners=center+(corners-center)/scale
            yield float(scores[int(i)-1]),corners.tolist()


def loss(logits,mask,valid):
    p=logits.sigmoid()*valid
    y=mask*valid
    bce=F.binary_cross_entropy_with_logits(logits,mask,reduction="none")
    return (bce*valid).sum()/valid.sum()+1-(2*(p*y).sum()+1)/(p.sum()+y.sum()+1)


def main():
    import argparse
    parser=argparse.ArgumentParser()
    parser.add_argument("--cores",action="store_true")
    parser.add_argument("--dino",action="store_true")
    args=parser.parse_args()
    cores=args.cores
    if cores and args.dino: parser.error("choose one experiment")
    suffix=".dino" if args.dino else ""
    dest=RESULT/"cores" if cores else RESULT
    if args.dino: dest=RESULT/"dino"
    dest.mkdir(exist_ok=True)
    scale=0.55 if cores else 1
    torch.set_num_threads(6)
    rows=[json.loads(l) for l in (DATA/"instructions.jsonl").read_text().splitlines()]
    def target(k,name):
        im=Image.open(DATA/f"{k}_{name}.png").convert("L")
        return torch.tensor(np.asarray(im.resize((384,384),Image.Resampling.NEAREST)))/255
    cache={r["tile"]:(torch.load(DATA/(r["tile"]+suffix+".pt"),weights_only=True).float(),
                      target(r["tile"],"mask"),target(r["tile"],"valid")) for r in rows}
    if cores:
        from rasterio.features import rasterize
        from shapely.geometry import Polygon
        for r in rows:
            polys=[]
            for corners in r["corners_px"]:
                p=np.asarray(corners)
                polys.append(Polygon((p.mean(0)*(1-scale)+p*scale)*384/900))
            x,y,v=cache[r["tile"]]
            y=torch.tensor(rasterize(polys,out_shape=(384,384),dtype="float32"))
            cache[r["tile"]]=x,y,v
    train=[r["tile"] for r in rows if r["split"]=="train"]
    val,=[r["tile"] for r in rows if r["split"]=="val"]
    truth={r["tile"]:r["corners_px"] for r in rows if r["split"]=="test"}
    report={}
    for mode in ("rgb","sar","mean","gate"):
        torch.manual_seed(42)
        net=Detector(mode)
        opt=torch.optim.AdamW(net.parameters(),lr=0.001)
        history=[]
        path=DATA/f"{mode}{suffix}{'core' if cores else ''}.pth"
        for epoch in range(24):
            for j in torch.randperm(len(train)):
                x,y,v=cache[train[j]]
                opt.zero_grad()
                loss(net(x),y,v).backward()
                opt.step()
            with torch.no_grad():
                x,y,v=cache[val]
                history.append(float(loss(net(x),y,v)))
            if history[-1]==min(history):
                torch.save(net.state_dict(),path)
        net.load_state_dict(torch.load(path,weights_only=True))
        preds=[]
        for k in truth:
            x,y,v=cache[k]
            with torch.no_grad():
                found=list(boxes((net(x).sigmoid()*v).numpy(),scale))
            preds.extend((k,s,p) for s,p in found)
            if mode=="gate":
                rgb=Image.open(DATA/f"{k}_rgb.png")
                panel([rgb,Image.open(DATA/f"{k}_sar.png"),rgb,rgb],
                      [[],[],truth[k],[p for _,p in found]],
                      ["Optical","SAR","Reference","Predicted"],dest/f"{k}.jpg")
        report[mode]=dict(val_loss=history,epoch=int(np.argmin(history))+1,
                          iou50=evaluate(truth,preds),iou75=evaluate(truth,preds,.75))
        print(mode,report[mode]["iou50"],flush=True)
        (dest/f"{mode}.json").write_text(json.dumps(preds))
    (dest/"metrics.json").write_text(json.dumps(report,indent=2))


if __name__=="__main__":
    main()
