"""Evaluate the original DINOv2 building models on paired SpaceNet 6 scenes."""
import json, time, os
import numpy as np
import torch
from PIL import Image,ImageEnhance
from transformers import AutoModel
os.environ.setdefault("DINO","facebook/dinov2-small")
from encode import DINO,DEVICE,encode
from pilot import Detector,boxes
from prepare import DATA,RESULT
from metrics import evaluate

@torch.inference_mode()
def main():
    out=RESULT/"december";out.mkdir(exist_ok=True)
    ref={r["tile"]:r["corners_px"] for r in map(json.loads,(DATA/"instructions.jsonl").read_text().splitlines()) if r["split"]=="test"}
    vis=AutoModel.from_pretrained(DINO).to(DEVICE).eval()
    result={}
    for mode,cond in [("rgb","clean"),("sar","clean"),("gate","clean"),("rgb","haze"),("gate","haze"),("rgb","contrast"),("gate","contrast"),("rgb","cloud"),("gate","cloud")]:
        model=Detector(mode).eval()
        model.load_state_dict(torch.load(DATA/f"{mode}.dino.pth",weights_only=True))
        pred=[];timing=[]
        for k in sorted(ref):
            start=time.perf_counter()
            rgb,sar=[Image.open(DATA/f"{k}_{s}.png").convert("RGB") for s in ("rgb","sar")]
            if cond=="haze":rgb=Image.blend(rgb,Image.new("RGB",rgb.size,(255,255,255)),.55)
            if cond=="contrast":rgb=ImageEnhance.Contrast(rgb).enhance(.25)
            if cond=="cloud":
                a=np.array(rgb);a[225:675,225:675]=240;rgb=Image.fromarray(a)
            if mode=="rgb":a=b=encode(vis,rgb)
            elif mode=="sar":a=b=encode(vis,sar)
            else:a,b=encode(vis,rgb),encode(vis,sar)
            mask=np.asarray(Image.open(DATA/f"{k}_valid.png").convert("L").resize((384,384),Image.Resampling.NEAREST))/255
            found=list(boxes(model(torch.stack([a,b]).float()).sigmoid().numpy()*mask))
            timing.append(time.perf_counter()-start)
            pred.extend((k,s,p) for s,p in found)
        ev=[evaluate(ref,pred,round(t,2)) for t in np.arange(.5,.951,.05)]
        top=ev[0]
        result[mode+"_"+cond]=dict(tp=top["tp"],pred=top["pred"],gt=top["gt"],precision=top["tp"]/max(1,top["pred"]),
            recall=top["recall"],ap50=top["ap"],ap5095=float(np.mean([v["ap"] for v in ev])),seconds=timing,angle=top["angle_mae"])
        print(mode,cond,result[mode+"_"+cond],flush=True)
        (out/"spacenet.json").write_text(json.dumps(result,indent=2))
if __name__=="__main__":main()
