"""Generate reproducible synthetic fixtures and an offline demonstration page."""
import argparse
import json
from pathlib import Path
import numpy as np
from experiment.demo import build_demo


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir',default='results/demo-synthetique')
    args=parser.parse_args()
    root=Path(args.output_dir);root.mkdir(parents=True,exist_ok=False)
    rng=np.random.default_rng(42)
    probabilities=rng.dirichlet([2,1,1],size=(8,12))
    labels=np.arange(12)%3
    ids=np.array([f'synthetic:{i:02d}' for i in range(12)])
    images=np.zeros((12,24,24))
    for i in range(12):
        images[i,3+i%6:15+i%6,3:20]=.25+.05*i
    np.savez_compressed(root/'predictions.npz',mc_probs=probabilities,labels=labels,sample_ids=ids)
    np.savez_compressed(root/'images.npz',images=images,sample_ids=ids)
    (root/'metadata.json').write_text(json.dumps({'dataset':'Exemple synthétique','method':'Probabilités simulées',
                                               'class_names':['Motif A','Motif B','Motif C']}),encoding='utf-8')
    print(build_demo(root/'predictions.npz',root/'index.html',metadata=root/'metadata.json',
                     images=root/'images.npz',synthetic=True))


if __name__=='__main__':
    main()
