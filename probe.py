"""Two-image NF4 inference. Never silently falls back to full precision."""
import json, os, time
import bitsandbytes as bnb
import torch
from transformers import AutoProcessor, AutoModelForImageTextToText, BitsAndBytesConfig
from PIL import Image
from encode import MODEL, REV
from prepare import DATA, RESULT


def load(device):
    cfg=BitsAndBytesConfig(load_in_4bit=True,bnb_4bit_quant_type="nf4",
                           llm_int8_skip_modules=["vision_model","connector","lm_head"])
    model=AutoModelForImageTextToText.from_pretrained(MODEL,revision=REV,
        quantization_config=cfg,device_map={"":device},dtype=torch.float32)
    proc=AutoProcessor.from_pretrained(MODEL,revision=REV)
    proc.image_processor.do_image_splitting=False
    return model,proc


if __name__=="__main__":
    device=os.getenv("DEVICE","cuda" if torch.cuda.is_available() else "cpu")
    model,proc=load(device)
    layers=sum(isinstance(m,bnb.nn.Linear4bit) and m.weight.quant_state is not None
               and m.weight.quant_state.quant_type=="nf4" for m in model.modules())
    assert layers>0
    prompt="User: <image><image>These are optical and SAR views. Are buildings visible?<end_of_utterance>\nAssistant:"
    imgs=[Image.open(DATA/f"69_{s}.png") for s in ("rgb","sar")]
    batch=proc(text=prompt,images=imgs,return_tensors="pt").to(device)
    assert batch.pixel_values.shape[1]==2
    start=time.perf_counter()
    out=model.generate(**batch,max_new_tokens=32,do_sample=False)
    answer=proc.decode(out[0,batch.input_ids.shape[1]:],skip_special_tokens=True)
    log=dict(device=device,layers_nf4=layers,input=list(batch.pixel_values.shape),answer=answer,
             seconds=time.perf_counter()-start,peak_cuda_bytes=torch.cuda.max_memory_allocated() if device=="cuda" else None)
    (RESULT/f"nf4_{device}.json").write_text(json.dumps(log,indent=2))
