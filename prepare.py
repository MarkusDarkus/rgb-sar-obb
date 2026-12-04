"""Build the Rotterdam pilot from the official SpaceNet sample."""
import hashlib
import json
import tarfile
import urllib.request
from pathlib import Path

import numpy as np
import rasterio
from rasterio.features import rasterize
from shapely.geometry import shape, box
from shapely.affinity import affine_transform
from PIL import Image, ImageDraw

DATA = Path("data")
RESULT = Path("results")
URL = "https://spacenet-dataset.s3.amazonaws.com/spacenet/SN6_buildings/tarballs/SN6_buildings_AOI_11_Rotterdam_train_sample.tar.gz"
SHA = "5762a97d662f030bd390170126df537a6ebb255f2fbe370b5c1c05b1b43a15a6"


def panel(images, boxes, titles, path):
    canvas = Image.new("RGB", (450*len(images), 478), "#142638")
    draw = ImageDraw.Draw(canvas)
    for j, (im, polys, title) in enumerate(zip(images, boxes, titles)):
        canvas.paste(im.resize((450,450)), (450*j,28))
        draw.text((450*j+12,6), title, font_size=15)
        for p in polys:
            points = [(450*j+x/2,28+y/2) for x,y in p]
            draw.line(points+[points[0]],fill="#ffcf42",width=1)
    canvas.save(path,quality=92)


def main():
    DATA.mkdir(exist_ok=True)
    RESULT.mkdir(exist_ok=True)
    archive = DATA/"sample.tgz"
    if not archive.exists():
        urllib.request.urlretrieve(URL, archive)
    if hashlib.sha256(archive.read_bytes()).hexdigest()!=SHA:
        raise ValueError("Corrupt archive: remove data/sample.tgz and retry")
    with tarfile.open(archive) as t:
        t.extractall(DATA,filter="data")
    root, = DATA.glob("SN6*/AOI*")
    rows, audit, footprints = [], [], []
    for label in sorted(root.glob("geojson_buildings/*.geojson")):
        key = label.stem.split("_Buildings_")[1]
        tile = key.split("_")[-1]
        split = "test" if tile in {"7924","8137"} else "val" if tile=="69" else "train"
        rgb, = root.glob("PS-RGB/*"+key+".tif")
        sar, = root.glob("SAR-Intensity/*"+key+".tif")
        with rasterio.open(rgb) as a, rasterio.open(sar) as b:
            assert a.crs==b.crs and a.crs.to_epsg()==32631 and a.shape==b.shape==(900,900)
            drift=max(np.linalg.norm(np.subtract((~b.transform)*(a.transform*p),p))
                      for p in [(0,0),(900,0),(0,900),(900,900)])
            assert drift < 0.1
            footprint=box(*a.bounds)
            assert all(s==split or not footprint.intersects(other) for s,other in footprints)
            footprints.append((split,footprint))
            inv=~a.transform
            optical=a.read().transpose(1,2,0)
            radar=b.read().mean(0)
        valid=optical.any(-1)&(radar>0)
        radar=np.log1p(radar)
        low,high=np.percentile(radar[valid],[1,99])
        radar=np.uint8(255*np.clip((radar-low)/(high-low),0,1))
        images=[Image.fromarray(optical),Image.fromarray(radar).convert("RGB")]
        polygons, targets=[],[]
        features=json.loads(label.read_text())["features"]
        for obj in features:
            geom=affine_transform(shape(obj["geometry"]),[inv.a,inv.b,inv.d,inv.e,inv.c,inv.f])
            geom=geom.buffer(0).intersection(box(0,0,900,900))
            if geom.is_empty or geom.area<1:
                continue
            targets.append(np.round(np.array(geom.minimum_rotated_rectangle.exterior.coords)[:4,:2],3).tolist())
            polygons.append(geom)
        mask=rasterize(polygons,out_shape=(900,900),dtype="uint8") if polygons else np.zeros((900,900),"uint8")
        for tag,im in zip(["rgb","sar","mask","valid"],images+[Image.fromarray(mask*255),Image.fromarray(valid)]):
            im.save(DATA/f"{tile}_{tag}.png")
        panel([*images,images[0]],[[],[],targets],["Optical","SAR","Reference OBB"],DATA/f"{tile}_pair.jpg")
        rows.append(dict(tile=tile,split=split,query="Find all buildings.",class_name="building",
                         rgb=f"{tile}_rgb.png",sar=f"{tile}_sar.png",corners_px=targets))
        audit.append(dict(tile=tile,split=split,source=len(features),boxes=len(targets),
                          grid_error_px=round(drift,5),joint_coverage=round(float(valid.mean()),4)))
    assert len(rows)==10
    (DATA/"instructions.jsonl").write_text("".join(json.dumps(r)+"\n" for r in rows))
    (RESULT/"audit.json").write_text(json.dumps(audit,indent=2))


if __name__=="__main__":
    main()
