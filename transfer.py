"""External transfer to six classes without fitting on M4-SAR."""
import json, os
from collections import defaultdict
import numpy as np
import torch
from PIL import Image
from transformers import AutoModel,CLIPModel,CLIPProcessor
os.environ.setdefault("DINO","facebook/dinov2-small")
from encode import DINO,DEVICE,encode
from pilot import Detector,boxes
from prepare import DATA,RESULT,panel
from metrics import evaluate
from shapely.geometry import Polygon

NAMES=["bridge","harbor","oil tank","playground","airport","wind turbine"]


@torch.no_grad()
def main():
    torch.set_num_threads(6)
    root=DATA/"m4/M4-SAR"
    vis=AutoModel.from_pretrained(DINO).to(DEVICE).eval()
    net=Detector("gate")
    net.load_state_dict(torch.load("weights/gate.dino.pth",weights_only=True))
    model=os.getenv("CLIP","openai/clip-vit-base-patch32")
    clip=CLIPModel.from_pretrained(model).to(DEVICE).eval()
    proc=CLIPProcessor.from_pretrained(model,use_fast=False)
    truth={c:{} for c in NAMES}
    ranked=defaultdict(list)
    confusion=np.zeros((6,6),int)
    manifest=[]
    mismatches=invalid=0
    files=sorted((root/"optical/images/train").glob("*.jpg"))
    assert len(files)==96
    for i,file in enumerate(files):
        k=file.stem
        pair=[Image.open(root/s/"images/train"/file.name).convert("RGB") for s in ["optical","sar"]]
        assert pair[0].size==pair[1].size
        pair=[im.resize((900,900)) for im in pair]
        labels=[(root/s/"labels/train"/(k+".txt")).read_text() for s in ["optical","sar"]]
        mismatches+=labels[0]!=labels[1]
        for c in NAMES:
            truth[c][k]=[]
        gt=[]
        for row in labels[0].splitlines():
            if not row.strip(): continue
            c,*xy=row.split()
            p=np.asarray(xy,float).reshape(4,2)*900
            g=Polygon(p)
            if not g.is_valid or g.area==0:
                invalid+=1
                continue
            truth[NAMES[int(c)]][k].append(p.tolist())
            gt.append((int(c),p))
        for c in NAMES:
            manifest.append(dict(tile=k,query="Find every "+c+".",corners_900=truth[c][k]))
        if i%24==0:
            panel([*pair,pair[0]],[[],[],[p.tolist() for _,p in gt]],
                  ["Optical","SAR","Optical reference"],RESULT/f"m4_{k}.jpg")
        z=torch.stack([encode(vis,im) for im in pair]).float()
        proposals=list(boxes(net(z).sigmoid().numpy()))
        items=[(None,p) for _,p in proposals]+gt
        for j in range(0,len(items),16):
            batch=items[j:j+16]
            crops=[]
            for _,p in batch:
                x,y=np.mean(p,axis=0)
                rad=max(12,np.ptp(p,axis=0).max()*.65)
                crops.append(pair[0].crop((x-rad,y-rad,x+rad,y+rad)))
            inp=proc(text=["an overhead image of a "+c for c in NAMES],images=crops,
                     padding=True,return_tensors="pt").to(DEVICE)
            scores=clip(**inp).logits_per_image.cpu().numpy()
            for (label,p),vec in zip(batch,scores):
                if label is None:
                    for c,s in zip(NAMES,vec):
                        ranked[c].append((k,float(s),p))
                else:
                    confusion[label,vec.argmax()]+=1
        print(i+1,k,len(proposals),flush=True)
    results={c:evaluate(truth[c],ranked[c]) for c in NAMES}
    report=dict(classes=NAMES,metrics=results,oracle_confusion=confusion.tolist(),
                differing_label_files=mismatches,invalid=invalid,
                map50=float(np.mean([v["ap"] for v in results.values() if v["gt"]])))
    (RESULT/"transfer.json").write_text(json.dumps(report,indent=2))
    (DATA/"m4_instructions.jsonl").write_text("".join(json.dumps(r)+"\n" for r in manifest))


if __name__=="__main__":
    main()
