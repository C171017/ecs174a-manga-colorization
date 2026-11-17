"""Recover only the six approved rows from the pinned Parquet shard (HTTP ranges)."""
import hashlib, io, json
from pathlib import Path
import fsspec
import pyarrow.parquet as pq
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
ARCHIVE = ROOT / '.training-state/runpod-import/c-v1.00'
OUT = ARCHIVE / 'native-inputs'
REV = 'a4f5be088cc1c47460f0bc07cafe8328e4ac8897'
URL = f'https://huggingface.co/datasets/MichaelP84/manga-colorization-dataset/resolve/{REV}/data/train-00036-of-00043.parquet'

def main():
    OUT.mkdir(exist_ok=True)
    records = json.loads((ARCHIVE/'evidence/run/validation-007/previews.json').read_text())
    with fsspec.open(URL, 'rb', block_size=4*1024*1024) as stream:
        file = pq.ParquetFile(stream)
        print('Pinned shard:', file.metadata.num_rows, 'rows;', file.num_row_groups, 'groups', flush=True)
        table = file.read_row_group(1, columns=['bw_image','color_image','title']).slice(70,6)
        evidence=[]
        for index,item in enumerate(table.to_pylist()):
            assert item['title']=='Shadows House - Digital Colored Comics'
            assert records[index]['id']==f'data/train-00036-of-00043.parquet:1:{70+index}'
            record={'id':f'shadows-house-page-{index+1:02d}', 'sourceRow':records[index]['id'], 'revision':REV,'files':{}}
            for column,role,mode in [('bw_image','input','L'),('color_image','reference','RGB')]:
                raw=item[column]['bytes']
                im=Image.open(io.BytesIO(raw)).convert(mode)
                assert im.size==(1024,1024)
                name=f'{record["id"]}-{role}.png'; im.save(OUT/name)
                record['files'][role]={'file':name,'encodedSourceSha256':hashlib.sha256(raw).hexdigest(),'decodedPixelSha256':hashlib.sha256(im.tobytes()).hexdigest()}
            evidence.append(record)
            print('Recovered', record['id'], record['sourceRow'], flush=True)
    (OUT/'provenance.json').write_text(json.dumps({'url':URL,'revision':REV,'samples':evidence},indent=2)+'\n')

if __name__=='__main__': main()
