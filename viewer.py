"""Produce a standalone offline viewer of the two held-out scenes."""
import base64, io, json
from PIL import Image
from prepare import DATA,RESULT


def photo(path):
    buf=io.BytesIO()
    Image.open(path).save(buf,format="JPEG",quality=93)
    return "data:image/jpeg;base64,"+base64.b64encode(buf.getvalue()).decode()


scenes={}
for row in map(json.loads,(DATA/"instructions.jsonl").read_text().splitlines()):
    if row["split"]!="test": continue
    tile=row["tile"]
    scenes[tile]=dict(rgb=photo(DATA/row["rgb"]),sar=photo(DATA/row["sar"]),
                      gt=row["corners_px"],pred={})
    for mode in ("rgb","sar","mean","gate"):
        data=json.loads((RESULT/"dino"/f"{mode}.json").read_text())
        scenes[tile]["pred"][mode]=[(s,p) for k,s,p in data if k==tile]

html="""<!doctype html><html lang="ru"><meta charset="utf-8">
<meta name="viewport" content="width=device-width"><title>Роттердам · RGB/SAR</title>
<style>
body{margin:0;background:#101b26;color:#edf3fa;font:16px system-ui}
main{display:flex;flex-wrap:wrap;gap:24px;padding:24px;justify-content:center}
aside{width:270px} label,select{display:block;margin:16px 0 6px}
select{width:100%;padding:8px;font:inherit} input[type=range]{width:95%}
svg{width:min(92vh,94vw);height:auto;align-self:start;background:black}
polygon{fill:none;stroke-width:1.5}small,a{color:#abc5db}
</style><main><aside><small>Марк Шифрин · МФТИ</small><h1>Здания Роттердама</h1>
<label>Сцена<select id="tile"><option>8137</option><option>7924</option></select></label>
<label>Модель DINOv2<select id="mode"><option value="gate">Обучаемое слияние</option>
<option value="rgb">Оптика</option><option value="sar">Радар</option>
<option value="mean">Среднее признаков</option></select></label>
<label>Фон от оптики к радару<input id="mix" type="range" value="0"></label>
<label>Минимальная оценка <span id="threshold"></span><input id="score" type="range" min="50" max="100" value="50"></label>
<label style="color:#58f2dc"><input id="ref" type="checkbox" checked> Разметка <span id="nref"></span></label>
<label style="color:#ffbd48"><input id="pred" type="checkbox" checked> Прогноз <span id="npred"></span></label>
<p>Чёрные поля вне зоны съёмки. Ползунок фона меняет только отображение.</p>
<small>SpaceNet Partners · <a href="https://creativecommons.org/licenses/by-sa/4.0/">CC BY-SA 4.0</a></small>
</aside><svg viewBox="0 0 900 900"><image id="opt" width="900" height="900"/>
<image id="rad" width="900" height="900"/><g id="marks"></g></svg></main>
<script>
const scenes=SCENES;
const el=id=>document.getElementById(id);
function update(){
 const scene=scenes[el("tile").value], t=Number(el("score").value)/100;
 el("opt").setAttribute("href",scene.rgb);el("rad").setAttribute("href",scene.sar);
 el("rad").style.opacity=el("mix").value/100;
 const found=scene.pred[el("mode").value].filter(([s])=>s>=t).map(([,p])=>p);
 el("threshold").textContent=t.toFixed(2);
 el("nref").textContent=scene.gt.length; el("npred").textContent=found.length;
 el("marks").replaceChildren();
 for(const [id,boxes,color] of [["ref",scene.gt,"#58f2dc"],["pred",found,"#ffbd48"]]){
   if(!el(id).checked)continue;
   for(const points of boxes){
     const p=document.createElementNS("http://www.w3.org/2000/svg","polygon");
     p.setAttribute("points",points.map(a=>a.join(",")).join(" "));
     p.setAttribute("stroke",color);el("marks").append(p);
   }
 }
}
document.addEventListener("input",update);update();
</script></html>"""
(RESULT/"viewer.html").write_text(html.replace("SCENES",json.dumps(scenes)))
