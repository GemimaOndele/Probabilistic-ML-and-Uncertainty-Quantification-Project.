"""Create a self-contained, offline prediction explorer from validated archives."""
import argparse
import base64
from html import escape
from io import BytesIO
import json
from pathlib import Path
import numpy as np
from .artifacts import read_predictions


def prediction_summary(data):
    if 'mc_probs' in data:
        passes = data['mc_probs'].astype(np.float64)
    elif 'probs' in data:
        passes = data['probs'][None].astype(np.float64)
    else:
        z = data['logits'].astype(np.float64)
        z -= z.max(axis=-1, keepdims=True)
        exp = np.exp(z)
        passes = (exp / exp.sum(axis=-1, keepdims=True))[None]
    mean = passes.mean(0)
    def entropy(p):
        return -(p * np.log(np.clip(p, 1e-12, 1))).sum(-1)
    predictive = entropy(mean)
    mi = np.maximum(predictive - entropy(passes).mean(0), 0) if len(passes) > 1 else None
    return mean, predictive, mi, len(passes)


def _image_urls(path, data, count):
    if path is None:
        return [None] * count
    from PIL import Image
    with np.load(path, allow_pickle=False) as archive:
        if 'images' not in archive or 'sample_ids' not in archive or 'sample_ids' not in data:
            raise ValueError('image archives and predictions require matching sample_ids')
        if not np.array_equal(archive['sample_ids'], data['sample_ids']):
            raise ValueError('image sample_ids must match prediction order exactly')
        pixels = archive['images']
        n = len(data['sample_ids'])
        if (pixels.ndim not in (3, 4) or pixels.shape[0] != n
            or (pixels.ndim == 4 and pixels.shape[-1] not in (3, 4))):
            raise ValueError('images must be [N,H,W] or [N,H,W,3/4]')
        if pixels.dtype.kind not in 'fui' or not np.isfinite(pixels).all():
            raise ValueError('images must contain finite numeric values')
        if np.any(pixels < 0) or np.any(pixels > 1):
            raise ValueError('image pixels must be in [0,1], without model normalization')
        urls = []
        for pixel in pixels[:count]:
            buffer = BytesIO()
            Image.fromarray(np.rint(pixel * 255).astype('uint8')).save(buffer, format='PNG')
            urls.append('data:image/png;base64,' + base64.b64encode(buffer.getvalue()).decode('ascii'))
        return urls


def build_demo(predictions, output, *, metadata=None, images=None, synthetic=False, max_examples=100):
    if type(max_examples) is not int or not 1 <= max_examples <= 500:
        raise ValueError('max_examples must be between 1 and 500')
    data = read_predictions(predictions)
    mean, entropy, mi, passes = prediction_summary(data)
    meta = json.loads(Path(metadata).read_text(encoding='utf-8')) if metadata else {}
    if not isinstance(meta, dict):
        raise ValueError('metadata must be a JSON object')
    names = meta.get('class_names', [f'Classe {i}' for i in range(mean.shape[1])])
    if (not isinstance(names, list) or len(names) != mean.shape[1]
        or any(not isinstance(name, str) or not name for name in names) or len(set(names)) != len(names)):
        raise ValueError('class_names must match the probability columns and be unique')
    n = len(mean); count = min(n, max_examples)
    image_urls = _image_urls(images, data, count)
    rows = []
    for i in range(count):
        predicted = int(mean[i].argmax())
        target = int(data['labels'][i]) if 'labels' in data else None
        wrong = target is not None and target != predicted
        identifier = str(data['sample_ids'][i]) if 'sample_ids' in data else f'Ligne {i+1} (sans identifiant fourni)'
        top = np.argsort(-mean[i])[:3]
        distribution = ''.join(f'<div class="prob"><span>{escape(names[j])}</span>'
                               f'<meter min="0" max="1" value="{mean[i,j]:.9f}" aria-label="Probabilité de {escape(names[j], quote=True)}"></meter>'
                               f'<span>{mean[i,j]:.1%}</span></div>' for j in top)
        picture = f'<img alt="Image source" src="{image_urls[i]}">' if image_urls[i] else ''
        outcome = ('Erreur' if wrong else 'Correct') if target is not None else 'Non évalué'
        rows.append(f'<tr data-wrong="{int(wrong)}" data-confidence="{mean[i,predicted]:.12f}" '
                    f'data-entropy="{entropy[i]:.12f}" data-mi="{mi[i] if mi is not None else -1:.12f}">'
                    f'<td>{picture}<span class="id">{escape(identifier)}</span></td>'
                    f'<td><strong>{escape(names[predicted])}</strong><br><span class="badge {"wrong" if wrong else ""}">{outcome}</span>'
                    f'<br><small>Référence : {escape(names[target]) if target is not None else "non fournie"}</small></td>'
                    f'<td>{distribution}</td><td>{entropy[i]:.4f}</td>'
                    f'<td>{f"{mi[i]:.4f}" if mi is not None else "Non estimée"}</td></tr>')
    accuracy = f"{(mean.argmax(-1) == data['labels']).mean():.1%}" if 'labels' in data else 'Non fournie'
    banner = '<aside class="simulation">Données synthétiques — illustration de l’interface, aucun résultat scientifique.</aside>' if synthetic else ''
    html = '''<!doctype html><html lang="fr"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>PML-UQ · Explorer les prédictions</title><style>
:root{font-family:system-ui,sans-serif;color:#18243a;background:#f2f5fa}body{margin:0}main{max-width:1250px;margin:auto;padding:32px 24px}
h1{font-size:30px;margin:8px 0}h2{font-size:18px}.eyebrow{color:#526585;font-size:13px;letter-spacing:.12em}.intro{max-width:850px;color:#526075}
.simulation{padding:14px 18px;background:#fff1cc;border:1px solid #e3b13a;border-radius:10px;margin:20px 0}.stats{display:grid;grid-template-columns:repeat(4,1fr);gap:12px;margin:24px 0}
.stat{background:white;border:1px solid #dfe6ef;border-radius:12px;padding:18px}.stat span{display:block;color:#586a82;font-size:13px}.stat strong{display:block;font-size:25px;margin-top:8px}
.controls{display:flex;gap:16px;align-items:center;flex-wrap:wrap;margin:20px 0}label{font-size:14px}input[type=search],select{border:1px solid #aebcd1;border-radius:6px;padding:9px;background:white}
.panel{background:white;border:1px solid #dfe6ef;border-radius:12px;overflow:auto}table{width:100%;border-collapse:collapse}th{text-align:left;font-size:12px;color:#5b6e88;background:#eaf0f8}th,td{padding:16px;border-bottom:1px solid #e4ebf3;vertical-align:top}td{font-size:14px}td:first-child{min-width:110px}td:nth-child(3){min-width:260px}.id{display:block;font-size:12px;overflow-wrap:anywhere}img{width:72px;height:72px;object-fit:contain;background:#eaf0f8;border-radius:8px;image-rendering:pixelated}
.prob{display:grid;grid-template-columns:1fr 100px 45px;gap:8px;margin-bottom:6px;font-size:12px}meter{width:100%;height:14px}.badge{display:inline-block;margin:8px 0;padding:3px 7px;background:#e5f5ed;color:#236346;border-radius:5px;font-size:12px}.badge.wrong{background:#ffe9e6;color:#9a3929}small,footer{color:#5d6e85}footer{font-size:13px;line-height:1.7;margin-top:20px}[hidden]{display:none!important}@media(max-width:700px){.stats{grid-template-columns:repeat(2,1fr)}main{padding:20px 12px}}
</style></head><body><main><div class="eyebrow">PROBABILISTIC ML &amp; UNCERTAINTY QUANTIFICATION</div>
<h1>Explorer les prédictions</h1>__BANNER__<p class="intro">Comparer les classes proposées et repérer les prédictions incertaines. La confiance correspond à la probabilité maximale ; l’entropie décrit la dispersion des probabilités. L’information mutuelle résume le désaccord entre les passes.</p>
<p>Source : <strong>__DATASET__</strong> · Méthode : <strong>__METHOD__</strong></p>
<div class="stats"><div class="stat"><span>Exemples dans l’archive</span><strong>__N__</strong></div><div class="stat"><span>Passes par exemple</span><strong>__PASSES__</strong></div><div class="stat"><span>Accuracy sur l’archive</span><strong>__ACCURACY__</strong></div><div class="stat"><span>Confiance moyenne</span><strong>__CONFIDENCE__</strong></div></div>
<div class="controls"><label>Rechercher <input id="search" type="search" placeholder="Identifiant ou classe"></label><label>Trier <select id="sort"><option value="entropy">Entropie décroissante</option><option value="mi">Information mutuelle décroissante</option><option value="confidence">Confiance décroissante</option></select></label><label><input id="errors" type="checkbox"> Erreurs uniquement</label><span id="count" role="status"></span></div>
<div class="panel"><table><thead><tr><th>Exemple</th><th>Prédiction</th><th>Trois classes les plus probables</th><th>Entropie (nats)</th><th>Information mutuelle (nats)</th></tr></thead><tbody id="predictions">__ROWS__</tbody></table></div>
<footer>__COUNT__ exemples affichables parmi __N__. Les statistiques portent sur l’archive complète. Avec une seule passe, l’information mutuelle n’est pas estimée. Ce fichier fonctionne hors ligne ; aucun contenu n’est transmis. La provenance et l’ordre des classes restent à vérifier dans les manifestes.</footer>
</main><script>
const body=document.getElementById('predictions');const rows=Array.from(body.rows);
function update(){const query=document.getElementById('search').value.toLocaleLowerCase();const errors=document.getElementById('errors').checked;const key=document.getElementById('sort').value;let visible=0;rows.sort((a,b)=>Number(b.dataset[key])-Number(a.dataset[key]));rows.forEach(row=>{row.hidden=!(row.textContent.toLocaleLowerCase().includes(query)&&(!errors||row.dataset.wrong==='1'));if(!row.hidden)visible++;body.appendChild(row)});document.getElementById('count').textContent=visible+' exemple(s) affiché(s)';}
['search','sort','errors'].forEach(id=>document.getElementById(id).addEventListener('input',update));update();
</script></body></html>'''
    values = {'BANNER':banner, 'DATASET':escape(str(meta.get('dataset','Non précisée'))),
              'METHOD':escape(str(meta.get('method','Non précisée'))), 'N':str(n), 'PASSES':str(passes),
              'ACCURACY':accuracy, 'CONFIDENCE':f'{mean.max(-1).mean():.1%}',
              'ROWS':''.join(rows), 'COUNT':str(count)}
    # Single substitution pass: metadata cannot inject replacement placeholders.
    import re
    html = re.sub(r'__(BANNER|DATASET|METHOD|N|PASSES|ACCURACY|CONFIDENCE|ROWS|COUNT)__',
                  lambda match: values[match.group(1)], html)
    output=Path(output);output.parent.mkdir(parents=True,exist_ok=True)
    with output.open('x',encoding='utf-8') as handle:
        handle.write(html)
    return {'output':str(output),'examples':n,'displayed':count,'synthetic':synthetic}


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--predictions',required=True)
    parser.add_argument('--metadata')
    parser.add_argument('--images')
    parser.add_argument('--output',required=True)
    parser.add_argument('--synthetic',action='store_true',help='visibly label non-scientific example data')
    parser.add_argument('--max-examples',type=int,default=100)
    args=parser.parse_args(argv)
    try:
        result=build_demo(args.predictions,args.output,metadata=args.metadata,images=args.images,
                          synthetic=args.synthetic,max_examples=args.max_examples)
    except (ValueError,OSError) as exc:
        parser.exit(2,f'error: {exc}\n')
    print(json.dumps(result))
    return 0


if __name__=='__main__':
    raise SystemExit(main())
