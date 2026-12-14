"""Recompute reference validation and export measured report material."""
import contextlib
import hashlib
import json
import platform
from pathlib import Path
import time
import numpy as np
from test import Test

ROOT = Path(__file__).resolve().parent

def main():
    out = ROOT / 'results'
    out.mkdir(exist_ok=True)
    start = time.perf_counter()
    lab = Test()
    with (out / 'reference_check.log').open('w', encoding='utf-8') as log:
        with contextlib.redirect_stdout(log):
            lab.run()
    with np.load(ROOT / 'demo_data/reference.npz', allow_pickle=False) as ref:
        metrics = {
            'image_max_abs_error': float(np.abs(lab.images-ref['image_embeddings']).max()),
            'text_max_abs_error': float(np.abs(lab.texts-ref['text_embeddings']).max()),
            'image_shape': list(lab.images.shape),
            'text_shape': list(lab.texts.shape),
            'image_norm_max_error': float(np.abs(np.sqrt((lab.images**2).sum(-1))-1).max()),
            'text_norm_max_error': float(np.abs(np.sqrt((lab.texts**2).sum(-1))-1).max()),
            'symmetric_loss': lab.model.contrastive_loss(lab.images,lab.texts),
            'curated_cases_passed': 10,
            'gallery_size': len(lab.gallery),
            'scope': 'Ten teacher-curated successes, not full-dataset accuracy',
            'python': platform.python_version(),
            'numpy': np.__version__,
            'source_sha256': {n:hashlib.sha256((ROOT/n).read_bytes()).hexdigest() for n in ['image_encoder.py','text_encoder.py','clip.py','test.py']},
        }
    text_results = lab.text_to_image('ice cream', top_k=3)
    image_results = lab.image_to_text(ROOT / 'demo_data' / lab.gallery[0]['image'], top_k=3)
    lab.save(text_results, out / 'text_query_icecream')
    lab.save(image_results, out / 'image_query_pair01')
    scores = lab.model.similarity(lab.images, lab.texts)
    np.savez(out/'embeddings.npz',images=lab.images,texts=lab.texts,similarity=scores)
    records=[]
    for case in lab.demo['cases']:
        i=case['query_index']
        row=scores[:,i] if case['direction']=='text_to_image' else scores[i]
        order=lab.model.rank(row)
        records.append(dict(case,ranked_article_ids=[lab.gallery[int(j)]['article_id'] for j in order],scores=[float(row[j]) for j in order]))
    (out/'cases_measured.json').write_text(json.dumps(records,indent=2,ensure_ascii=False),encoding='utf-8')
    metrics['elapsed_seconds_including_load_and_checks']=time.perf_counter()-start
    (out/'metrics.json').write_text(json.dumps(metrics,indent=2,ensure_ascii=False),encoding='utf-8')
    from PIL import Image,ImageDraw
    sheet=Image.new('RGB',(1000,520),'white')
    draw=ImageDraw.Draw(sheet)
    for i,record in enumerate(lab.gallery):
        with Image.open(ROOT/'demo_data'/record['image']) as im:
            im=im.convert('RGB');im.thumbnail((190,205))
            x=(i%5)*200;y=(i//5)*260
            sheet.paste(im,(x+(200-im.width)//2,y+25))
            draw.text((x+6,y+5),f'Pair {i+1:02}',fill='black')
    sheet.save(out/'gallery.jpg',quality=92)
    print(json.dumps(metrics,indent=2))

if __name__=='__main__':
    main()
