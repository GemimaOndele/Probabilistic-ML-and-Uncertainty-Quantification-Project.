"""Evaluate validated prediction archives using the team's evaluation module.

Calibration and test must have globally stable, disjoint sample IDs. Conformal
prediction is deliberately excluded: it needs an independent calibration set.
"""
import argparse
import hashlib
from importlib import import_module
import json
from pathlib import Path
import numpy as np
from .artifacts import read_predictions, validate_pair


def _modules():
    try:
        return (import_module('src.evaluation.metrics'),
                import_module('src.evaluation.calibration'),
                import_module('src.evaluation.report'))
    except ModuleNotFoundError as exc:
        if exc.name not in ('src', 'src.evaluation', 'src.evaluation.metrics'):
            raise
        raise RuntimeError('Evaluation module missing: integrate PR #35 and run from the repository root.') from exc


def _as_mc(data):
    if 'mc_probs' in data:
        return data['mc_probs']
    if 'probs' in data:
        return data['probs'][None]
    logits = data['logits'].astype(np.float64)
    z = logits - logits.max(axis=-1, keepdims=True)
    exp = np.exp(z)
    return (exp / exp.sum(axis=-1, keepdims=True))[None]


def evaluate_archives(calibration, test, metadata_path, output):
    pair = validate_pair(calibration, test)
    metadata = json.loads(Path(metadata_path).read_text(encoding='utf-8'))
    required = ('dataset', 'class_names', 'checkpoint_id', 'training_seed', 'split_seed', 'method')
    if not isinstance(metadata, dict) or any(k not in metadata for k in required):
        raise ValueError('metadata requires dataset/class_names/checkpoint_id/training_seed/split_seed/method')
    if metadata['dataset'] not in ('CIFAR-10', 'Fashion-MNIST'):
        raise ValueError('dataset must be validated and use the shared canonical name')
    if metadata['method'] not in ('deterministic', 'mc_dropout', 'deep_ensemble'):
        raise ValueError('invalid method')
    if any(type(metadata[k]) is not int or metadata[k] < 0 for k in ('training_seed', 'split_seed')):
        raise ValueError('invalid seeds')
    if not isinstance(metadata['checkpoint_id'], str) or not metadata['checkpoint_id'].strip():
        raise ValueError('checkpoint_id is required')
    cal, test_data = read_predictions(calibration), read_predictions(test)
    cal_mc, test_mc = _as_mc(cal), _as_mc(test_data)
    names = metadata['class_names']
    if (not isinstance(names, list) or len(names) != test_mc.shape[-1]
        or any(not isinstance(x, str) or not x for x in names) or len(set(names)) != len(names)):
        raise ValueError('class_names must be unique ordered strings matching the probability columns')
    if metadata['method'] == 'deterministic' and (cal_mc.shape[0] != 1 or test_mc.shape[0] != 1):
        raise ValueError('deterministic method requires one prediction per example')
    if metadata['method'] != 'deterministic' and (cal_mc.shape[0] < 2 or test_mc.shape[0] < 2 or cal_mc.shape[0] != test_mc.shape[0]):
        raise ValueError('stochastic method requires matching pass counts greater than one')
    metrics, calibration_module, report = _modules()
    scaler = calibration_module.TemperatureScaler()
    if 'logits' in cal:
        scaler.fit(cal['logits'], cal['labels'])
        scaled = scaler.transform(test_data['logits'])[None]
    else:
        scaler.fit(cal_mc, cal['labels'], from_probs=True)
        scaled = scaler.transform_mc(test_mc)
    raw_metrics = metrics.evaluate_mc(test_mc, test_data['labels'])
    calibrated_metrics = metrics.evaluate_mc(scaled, test_data['labels'])
    if metadata['method'] == 'deterministic':
        for row in (raw_metrics, calibrated_metrics):
            for k in list(row):
                if 'mutual_information' in k:
                    row[k] = None
    result = {
        'schema_version': 1, 'status': 'evaluated_predictions', 'metadata': metadata,
        'inputs': {name: {'path': str(path), 'sha256': hashlib.sha256(Path(path).read_bytes()).hexdigest()}
                   for name, path in (('calibration', calibration), ('test', test), ('metadata', metadata_path))},
        'identity_check': pair, 'temperature_scaling': scaler.to_dict(),
        'test_raw': raw_metrics, 'test_calibrated': calibrated_metrics,
        'ece_bin_convention': '(a,b], confidence=0 included in first bin; 15 uniform bins (PR #35)',
        'conformal': {'enabled': False, 'reason': 'requires independent calibration'},
        'limitations': ['Metadata is declared by the producer; verify it against checkpoint and split manifests.',
                        'Prediction archive evaluation does not measure training or inference costs.'],
    }
    # Compute everything first, then reserve a new directory to avoid clobbering another seed/run.
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    records = [report.make_record(metadata['method'] + suffix, metadata['dataset'], 'test',
                                 metadata['training_seed'], values,
                                 checkpoint_id=metadata['checkpoint_id'], split_seed=metadata['split_seed'])
               for suffix, values in (('', raw_metrics), ('+TS', calibrated_metrics))]
    report.save_json(result, output / 'metrics.json')
    report.save_csv(records, output / 'metrics.csv')
    (output / 'comparison.md').write_text(report.comparison_table(records) + '\n', encoding='utf-8')
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cal', required=True)
    parser.add_argument('--test', required=True)
    parser.add_argument('--metadata', required=True)
    parser.add_argument('--output', required=True)
    args = parser.parse_args(argv)
    try:
        result = evaluate_archives(args.cal, args.test, args.metadata, args.output)
    except (ValueError, OSError, RuntimeError) as exc:
        parser.exit(2, f'error: {exc}\n')
    print(json.dumps({'output': args.output, 'status': result['status']}))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
