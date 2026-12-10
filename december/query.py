"""Run a free-text query on two registered images and draw oriented boxes."""
import argparse,json
from pathlib import Path
import numpy as np
from PIL import Image,ImageDraw
import torch
from benchmark import DEVICE,Head,Stem
from validate import Text,decode

@torch.inference_mode()
def main(args):
    with Image.open(args.rgb) as src:rgb=src.convert("RGB")
    with Image.open(args.sar) as src:sar=src.convert("L")
    if rgb.size!=sar.size:raise ValueError("Both input images must share a registered pixel grid")
    if not args.query.strip():raise ValueError("Supply a nonempty English query")
    def tensor(im):
        a=np.array(im.resize((112,112),Image.Resampling.BILINEAR))
        return torch.from_numpy(a.reshape(112,112,-1)).permute(2,0,1)[None].to(DEVICE).float()/255
    a=tensor(rgb);b=tensor(sar).expand(-1,3,-1,-1)
    ck=torch.load(args.weights,weights_only=True,map_location=DEVICE)
    stem=Stem().to(DEVICE); head=Head("held").to(DEVICE).eval();head.load_state_dict(ck["held"])
    with torch.autocast(DEVICE,dtype=torch.float16,enabled=DEVICE!="cpu"):
        pts,_,_,obj=decode(head(stem((a-.5)*4),stem((b-.5)*4)))
    score,_=Text([args.query]).predict(a,pts)
    rank=(obj*(score+1)/2)[0].cpu().numpy()
    corners=pts[0].cpu().numpy()*np.array(rgb.size)
    draw=ImageDraw.Draw(rgb);records=[]
    for i in np.argsort(-rank):
        if float(obj[0,i])<.10:continue
        if len(records)==5:break
        p=corners[i].tolist()
        draw.line([tuple(x) for x in p+[p[0]]],fill="#ffc926",width=3)
        records.append(dict(corners_px=p,score=float(rank[i])))
    output=Path(args.output);output.parent.mkdir(parents=True,exist_ok=True)
    rgb.save(output.with_suffix(".jpg"))
    output.with_suffix(".json").write_text(json.dumps(dict(query=args.query,width=rgb.width,height=rgb.height,boxes=records),indent=2))
if __name__=="__main__":
    ap=argparse.ArgumentParser()
    for flag in ("rgb","sar","query","weights","output"):ap.add_argument("--"+flag,required=True)
    main(ap.parse_args())
