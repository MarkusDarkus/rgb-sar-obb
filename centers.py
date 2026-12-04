"""Direct center/size/angle prediction, same features and split as pilot."""
import json, math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from shapely.geometry import Polygon
from PIL import Image
from metrics import evaluate
from pilot import Detector
from prepare import DATA,RESULT,panel

STEP=900/96


class Centers(Detector):
    def __init__(self,mode):
        super().__init__(mode)
        self.head=nn.Sequential(nn.Conv2d(64,64,3,padding=1),nn.GroupNorm(8,64),
                                nn.SiLU(),nn.Conv2d(64,7,1),nn.Unflatten(1,(1,7)))
        self.head[-2].bias.data[0]=-3


def targets(polys):
    t=torch.zeros(7,96,96)
    for p in polys:
        p=np.asarray(p)/STEP
        cx,cy=p.mean(0)
        x,y=np.clip([int(cx),int(cy)],0,95)
        e=np.diff(p,axis=0)[:2]
        lengths=np.linalg.norm(e,axis=1)
        dx,dy=e[lengths.argmax()]
        a=2*math.atan2(dy,dx)
        t[:,y,x]=torch.tensor([1,cx-x,cy-y,math.log(lengths.max()),
                                math.log(max(.01,lengths.min())),math.cos(a),math.sin(a)])
    return t


def objective(z,t):
    hit=t[0].bool()
    ce=F.binary_cross_entropy_with_logits(z[0],t[0],reduction="none")
    focal=((1-torch.exp(-ce))**2*ce).sum()/max(32,int(hit.sum()))
    return focal+F.smooth_l1_loss(z[1:,hit],t[1:,hit],reduction="sum")/max(32,int(hit.sum()))


def decode(z):
    score=z[0].sigmoid()
    keep=(score>=.1)&(score==F.max_pool2d(score[None],3,1,1)[0])
    for y,x in torch.nonzero(keep).tolist():
        dx,dy,w,h,c,s=z[1:,y,x].tolist()
        a=.5*math.atan2(s,c)
        u=np.array([math.cos(a),math.sin(a)])*math.exp(w)/2
        v=np.array([-math.sin(a),math.cos(a)])*math.exp(h)/2
        center=np.array([x+dx,y+dy])
        p=STEP*(center+np.array([u+v,u-v,-u-v,-u+v]))
        yield float(score[y,x]),p.tolist()


def main():
    torch.set_num_threads(6)
    rows=list(map(json.loads,(DATA/"instructions.jsonl").read_text().splitlines()))
    cache={r["tile"]:(torch.load(DATA/(r["tile"]+".pt"),weights_only=True).float(),
                       targets(r["corners_px"])) for r in rows}
    train=[r["tile"] for r in rows if r["split"]=="train"]
    val,=[r["tile"] for r in rows if r["split"]=="val"]
    truth={r["tile"]:r["corners_px"] for r in rows if r["split"]=="test"}
    dest=RESULT/"centers"
    dest.mkdir(exist_ok=True)
    report={}
    for mode in ["rgb","sar","mean","gate"]:
        torch.manual_seed(42)
        net=Centers(mode)
        opt=torch.optim.AdamW(net.parameters(),lr=.001)
        history=[]
        path=DATA/f"center_{mode}.pth"
        for epoch in range(24):
            for j in torch.randperm(len(train)):
                x,y=cache[train[j]]
                opt.zero_grad()
                objective(net(x),y).backward()
                opt.step()
            with torch.no_grad():
                x,y=cache[val]
                history.append(float(objective(net(x),y)))
            if history[-1]==min(history):
                torch.save(net.state_dict(),path)
        net.load_state_dict(torch.load(path,weights_only=True))
        preds=[]
        for k in truth:
            with torch.no_grad():
                found=list(decode(net(cache[k][0])))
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
