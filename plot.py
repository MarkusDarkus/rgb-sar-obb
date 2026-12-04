"""Render the SpaceNet control without plotting dependencies."""
import json
from pathlib import Path

root = Path("results")
rows = [("Слияние RGB + SAR", "aligned"), ("SAR другого участка", "swapped"),
        ("Сдвиг признаков SAR", "shifted"), ("RGB вместо SAR", "rgb_duplicate")]
values = json.loads((root/"control.json").read_text())
svg = ['<svg xmlns="http://www.w3.org/2000/svg" width="840" height="275" viewBox="0 0 840 275">',
       '<rect width="840" height="275" rx="12" fill="#102034"/>',
       '<g fill="white" font-family="Arial,sans-serif" font-size="18">',
       '<text x="24" y="40" font-size="22">AP50 при замене радарного канала · 308 зданий</text>']
for i,(title,key) in enumerate(rows):
    y = 72 + i*48
    value = 100*values[key]["ap"]
    width = round(value*17)
    color = "#52d8bf" if i==0 else "#84a9dc"
    label = f"{value:.2f}%".replace(".",",")
    svg.extend([f'<text x="24" y="{y+18}">{title}</text>',
                f'<rect x="270" y="{y}" width="{width}" height="24" rx="3" fill="{color}"/>',
                f'<text x="{285+width}" y="{y+18}">{label}</text>'])
(root/"control.svg").write_text("\n".join(svg+["</g></svg>"]))
