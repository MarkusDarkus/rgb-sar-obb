"""NF4 + LoRA pilot. Predict one central object's corners from a paired crop."""
import argparse, json, os
import numpy as np
import torch
from peft import LoraConfig, get_peft_model, PeftModel
from PIL import Image, ImageDraw
from shapely.geometry import Polygon
from probe import load
from prepare import DATA,RESULT
from fusion import FusionModule


def target(corners,x,y):
    boxes=np.asarray(corners).reshape(-1,4,2)-[300*x,300*y]
    boxes=boxes[((boxes>=0)&(boxes<=300)).all(axis=(1,2))]
    if not len(boxes):
        return []
    p=boxes[np.linalg.norm(boxes.mean(1)-150,axis=1).argmin()]
    return np.roll(p,-np.argmin(p.sum(1)),axis=0).round().astype(int).tolist()


def main():
    args=argparse.ArgumentParser()
    args.add_argument("--train",action="store_true")
    args.add_argument("--query",default="building")
    args.add_argument("--tile",default="69")
    args.add_argument("--x",type=int,choices=range(3),default=1)
    args.add_argument("--y",type=int,choices=range(3),default=1)
    args.add_argument("--evaluate",action="store_true")
    a=args.parse_args()
    device=os.getenv("DEVICE","cpu")
    torch.manual_seed(42)
    torch.set_num_threads(6)
    base,proc=load(device)
    connector=base.model.connector
    fuse=FusionModule(768).to(device)
    state=torch.load(DATA/"gate.pth",weights_only=True)
    fuse.load_state_dict({k[5:]:v for k,v in state.items() if k.startswith("fuse.")})
    if a.train:
        model=get_peft_model(base,LoraConfig(r=8,lora_alpha=16,
            target_modules=r".*text_model.*\.(q_proj|v_proj)"))
    else:
        model=PeftModel.from_pretrained(base,DATA/"lora")
    rows={r["tile"]:r for r in map(json.loads,(DATA/"instructions.jsonl").read_text().splitlines())}
    @torch.no_grad()
    def inputs(tile,x,y,query):
        pair=torch.load(DATA/f"{tile}.pt",weights_only=True)
        patch=pair[:,32*y:32*(y+1),32*x:32*(x+1)].reshape(2,1,1024,768).float().to(device)
        hidden=connector(fuse(*patch))
        prompt=(f"User: <image>Locate the fully visible {query} closest to the center. "
                "Return four corners in pixels (0 to 300) as JSON or [].<end_of_utterance>\nAssistant:")
        ids=proc(text=prompt,images=[Image.new("RGB",(512,512))],return_tensors="pt").input_ids.to(device)
        assert (ids==base.config.image_token_id).sum()==hidden.shape[1]
        return ids,hidden
    if a.train:
        model.train()
        opt=torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],lr=2e-4)
        losses=[]
        examples=[(k,x,y) for k,r in rows.items() if r["split"]=="train"
                  for x in range(3) for y in range(3)]
        for i in torch.randperm(len(examples)):
            k,x,y=examples[i]
            ids,h=inputs(k,x,y,"building")
            answer=json.dumps(target(rows[k]["corners_px"],x,y),separators=(",",":"))
            tail=proc.tokenizer(answer+"<end_of_utterance>",add_special_tokens=False,return_tensors="pt").input_ids.to(device)
            labels=torch.cat([torch.full_like(ids,-100),tail],1)
            opt.zero_grad()
            loss=model(input_ids=torch.cat([ids,tail],1),image_hidden_states=h,labels=labels,use_cache=False).loss
            loss.backward()
            opt.step()
            losses.append(float(loss.detach()))
            print(len(losses),losses[-1],flush=True)
        model.save_pretrained(DATA/"lora",save_embedding_layers=False)
        (RESULT/"qlora.json").write_text(json.dumps(dict(device=device,loss=losses,projected=list(h.shape)),indent=2))
    model.eval()
    def predict():
        ids,h=inputs(a.tile,a.x,a.y,a.query)
        out=model.generate(input_ids=ids,image_hidden_states=h,max_new_tokens=64,do_sample=False)
        raw=proc.decode(out[0,len(ids[0]):],skip_special_tokens=True)
        report=dict(tile=a.tile,x=a.x,y=a.y,query=a.query,raw=raw,valid_polygon=False)
        im=Image.open(DATA/rows[a.tile]["rgb"]).crop((300*a.x,300*a.y,300*a.x+300,300*a.y+300))
        try:
            p=np.asarray(json.loads(raw),dtype=float)
            if p.shape==(4,2) and ((p>=0)&(p<=300)).all() and Polygon(p).is_valid and Polygon(p).area>0:
                rect=Polygon(p).minimum_rotated_rectangle
                report.update(valid_polygon=True,obb=list(rect.exterior.coords)[:4])
                ImageDraw.Draw(im).line(list(rect.exterior.coords),fill="yellow",width=2)
        except (ValueError,TypeError):
            pass
        if a.query=="building":
            gt=target(rows[a.tile]["corners_px"],a.x,a.y)
            report["reference"]=gt
            if gt:
                g=Polygon(gt)
                report["iou"]=rect.intersection(g).area/rect.union(g).area if report["valid_polygon"] else 0
        return report,im

    if a.evaluate:
        reports=[]
        for k,r in rows.items():
            if r["split"]!="test":
                continue
            for a.x in range(3):
                for a.y in range(3):
                    a.tile=k
                    record,_=predict()
                    reports.append(record)
        (RESULT/"grounding.json").write_text(json.dumps(reports,indent=2))
        return
    report,im=predict()
    dest=RESULT if a.train else DATA
    im.save(dest/"query.png")
    (dest/"query.json").write_text(json.dumps(report,indent=2))
    print(report)


if __name__=="__main__":
    main()
