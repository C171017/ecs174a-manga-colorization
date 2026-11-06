"""Inspect a small public preview sample; never download the full dataset locally."""
import concurrent.futures as cf
import io
import json
import urllib.parse
import urllib.request
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont, ImageOps
import numpy as np

OUT=Path('output/dataset-audit')
REV='a4f5be088cc1c47460f0bc07cafe8328e4ac8897'
OFFSETS=[40,650,2000,3850,7000,11000]

def get(url):
    with urllib.request.urlopen(url,timeout=60) as r:
        return r.read()

def rows(offset):
    query=urllib.parse.urlencode(dict(dataset='MichaelP84/manga-colorization-dataset',config='default',split='train',offset=offset,length=3))
    return json.loads(get('https://datasets-server.huggingface.co/rows?'+query))['rows']

def inspect(item):
    idx=item['row_idx']; row=item['row']; imgs=[]
    for key in ['bw_image','color_image']:
        src=row[key]['src']
        assert '/'+REV+'/' in src, 'Preview revision mismatch'
        data=get(src)
        (OUT/f'{idx}-{key}.jpg').write_bytes(data)
        imgs.append(Image.open(io.BytesIO(data)).convert('RGB'))
    bw,color=imgs
    assert bw.size==color.size
    b=np.array(bw,dtype=float); c=np.array(color,dtype=float)
    bl=np.array(bw.convert('L'),dtype=float); cl=np.array(color.convert('L'),dtype=float)
    edge=lambda a: np.hypot(*np.gradient(a))
    corr=float(np.corrcoef(edge(bl).ravel(),edge(cl).ravel())[0,1])
    metrics={'row':idx,'title':row['title'],'size':list(bw.size),'bw_channel_spread_mean':float(np.mean(np.ptp(b,axis=2))),'bw_vs_target_grayscale_mae':float(np.mean(abs(bl-cl))),'bw_vs_target_grayscale_fraction_within_5':float(np.mean(abs(bl-cl)<=5)),'edge_magnitude_correlation':corr,'tags':row['tags']}
    return metrics,imgs

def main():
    OUT.mkdir(parents=True,exist_ok=True)
    with cf.ThreadPoolExecutor(max_workers=6) as pool:
        groups=list(pool.map(rows,OFFSETS))
    (OUT/'preview-rows.json').write_text(json.dumps(groups,indent=2))
    with cf.ThreadPoolExecutor(max_workers=6) as pool:
        results=list(pool.map(inspect,[i for group in groups for i in group]))
    font=ImageFont.truetype('/System/Library/Fonts/Helvetica.ttc',16)
    for g in range(6):
        sheet=Image.new('RGB',(1280,1100),'white'); draw=ImageDraw.Draw(sheet)
        title=results[g*3][0]['title']; draw.text((12,8),title,fill='black',font=font)
        for j,label in enumerate(['B&W input','Color target','Target converted to grayscale','Absolute difference x3']):draw.text((j*320+8,38),label,fill='black',font=font)
        for r in range(3):
            met,(bw,col)=results[g*3+r]
            diff=np.clip(abs(np.array(bw.convert('L'),float)-np.array(col.convert('L'),float))*3,0,255).astype('uint8')
            panels=[bw,col,col.convert('L').convert('RGB'),Image.fromarray(diff).convert('RGB')]
            for j,panel in enumerate(panels):sheet.paste(ImageOps.contain(panel,(312,312)),(j*320+4,70+r*340))
            draw.text((8,70+r*340+314),f"row {met['row']} | gray MAE {met['bw_vs_target_grayscale_mae']:.1f} | edge correlation {met['edge_magnitude_correlation']:.3f}",fill='black',font=font)
        sheet.save(OUT/f'title-{g+1}.jpg',quality=92)
    (OUT/'metrics.json').write_text(json.dumps([r[0] for r in results],indent=2))
    print(json.dumps([{k:v for k,v in r[0].items() if k!='tags'} for r in results],indent=2))

if __name__=='__main__':main()
