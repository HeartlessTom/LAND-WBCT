"""Analyze one cohort per invocation, with participant-level resampling."""
import argparse
import csv
import json
import math
from collections import defaultdict
from pathlib import Path
from statistics import NormalDist

import numpy as np
from sklearn.metrics import (roc_auc_score, average_precision_score, confusion_matrix,
                             precision_recall_fscore_support)

TYPES = ['none', 'I', 'II', 'III']


def read(path):
    with open(path, encoding='utf-8-sig', newline='') as f:
        rows = list(csv.DictReader(f))
    if not rows:
        raise ValueError("No input rows")
    return rows


def index(rows):
    d = {(r['patient'], r['exam']): r for r in rows}
    if len(d) != len(rows) or len({r['exam'] for r in rows}) != len(rows):
        raise ValueError("Duplicate exam key")
    if any(not all(k) for k in d):
        raise ValueError("Missing key")
    return d


def join(scores, ref):
    a, b = index(scores), index(ref)
    if a.keys() != b.keys():
        raise ValueError("Reference/prediction keys differ")
    return [dict(v, type=b[k]['type']) for k, v in a.items()]


def collapse(rows):
    people = defaultdict(list)
    for r in rows:
        if r['type'] not in TYPES or not 0 <= float(r['score']) <= 1:
            raise ValueError("Invalid reference or score")
        people[r['patient']].append(r)
    out = []
    for scans in people.values():
        positive = {r['type'] for r in scans} - {'none'}
        if len(positive) > 1:
            raise ValueError("Conflicting reference subtypes")
        best = max(scans, key=lambda r: float(r['score']))
        out.append(dict(best, type=next(iter(positive), 'none')))
    return out


def wilson(a, n):
    if not n:
        return None
    z = NormalDist().inv_cdf(.975)
    p = a/n
    radius = z * math.sqrt(n*p*(1-p)+z*z/4)
    return [max(0., (a+z*z/2-radius)/(n+z*z)), min(1., (a+z*z/2+radius)/(n+z*z))]


def fraction(a, n):
    a, n = int(a), int(n)
    return dict(count=a, total=n, value=a/n if n else None, wilson95=wilson(a, n))


def binary(y, s, cut):
    if not y.any() or y.all():
        raise ValueError("Both classes required")
    t = s >= cut
    tp, tn = (t & y).sum(), (~t & ~y).sum()
    return dict(auc=float(roc_auc_score(y, s)), ap=float(average_precision_score(y, s)),
                balanced_accuracy=float((t[y].mean()+(~t[~y]).mean())/2),
                accuracy=fraction(tp+tn, len(y)), sensitivity=fraction(tp, y.sum()),
                specificity=fraction(tn, (~y).sum()), ppv=fraction(tp, t.sum()),
                npv=fraction(tn, (~t).sum()))


def sensitivity(rows, cut):
    y = np.array([r['type'] != 'none' for r in rows])
    s = np.array([float(r['score']) for r in rows])
    stats = binary(y, s, cut)
    if min(y.sum(), (~y).sum()) < 2:
        stats['delete_one_range'] = None
    else:
        loo = [binary(np.delete(y, i), np.delete(s, i), cut) for i in range(len(rows))]
        for r in loo:
            for k in ['accuracy', 'sensitivity', 'specificity']:
                r[k] = r[k]['value']
        stats['delete_one_range'] = {k: [min(a[k] for a in loo), max(a[k] for a in loo)]
            for k in ['auc','accuracy','sensitivity','specificity','balanced_accuracy']}
    return stats


def multiclass(y, pred, labels):
    if not len(y):
        return None
    prec, rec, f, support = precision_recall_fscore_support(y, pred, labels=labels, zero_division=0)
    return dict(order=list(labels), confusion=confusion_matrix(y, pred, labels=labels).tolist(),
                accuracy=fraction((y == pred).sum(), len(y)), precision=prec.tolist(),
                recall=rec.tolist(), support=support.tolist(), macro_f1=float(f.mean()),
                balanced_accuracy=float(rec.mean()) if support.min() else None)


def analyze(scores, ref, cfg, initial=None, excluded=()):
    cut = cfg['threshold']
    joined = join(scores, ref)
    pts = collapse(joined)
    out = sensitivity(pts, cut)
    y = np.array([TYPES.index(r['type']) for r in pts])
    s = np.array([float(r['score']) for r in pts])
    found = s >= cut
    out['exam_level'] = binary(np.array([r['type']!='none' for r in joined]),
                               np.array([float(r['score']) for r in joined]), cut)
    out['by_subtype'] = {t: fraction(found[y == j].sum(), (y == j).sum())
                         for j, t in enumerate(TYPES) if j}
    if initial is not None:
        alt = collapse(join(scores, initial))
        out['initial'] = sensitivity(alt, cut)
        x = np.array([r['type'] != 'none' for r in alt])
        out['reference_change'] = dict(initial_by_final=confusion_matrix(x, y > 0, labels=[0,1]).tolist(),
                                       flagged_among_changes=int(found[x != (y > 0)].sum()))
    if excluded:
        if not set(excluded) <= {r['patient'] for r in pts}:
            raise ValueError("Unknown exclusion")
        out['influence_subset'] = sensitivity([r for r in pts if r['patient'] not in excluded], cut)
    if 'p_I' in pts[0]:
        prob = np.array([[float(r['p_'+k]) for k in TYPES[1:]] for r in pts])
        if (prob < 0).any() or not np.allclose(prob.sum(1), 1):
            raise ValueError("Invalid subtype probabilities")
        direct = prob.argmax(1)+1
        calls = np.where(found, direct, 0)
        tp = found & (y > 0)
        out['cascade'] = multiclass(y, calls, range(4))
        out['conditional'] = multiclass(y[tp], direct[tp], range(1,4))
        out['end_to_end_positive'] = fraction(((calls == y) & (y > 0)).sum(), (y > 0).sum())
        out['bypass'] = multiclass(y[y > 0], direct[y > 0], range(1,4))
    rng = np.random.default_rng(cfg['seed'])
    strata = [np.flatnonzero(y > 0), np.flatnonzero(y == 0)]
    boot = []
    for _ in range(cfg['replicates']):
        ix = np.concatenate([rng.choice(a, len(a), replace=True) for a in strata])
        z = binary(y[ix] > 0, s[ix], cut)
        boot.append([z[k] for k in ('auc', 'ap', 'balanced_accuracy')])
    out['percentile95'] = dict(zip(['auc','ap','balanced_accuracy'],
                                  np.quantile(boot, [.025,.975], axis=0).T.tolist()))
    return out


def paired(rows, cfg):
    """Patient-level OOF scores. Reuse draws across methods and seeds."""
    by_seed = defaultdict(dict)
    for r in rows:
        if r['patient'] in by_seed[r['seed']]:
            raise ValueError("Duplicate patient per seed")
        by_seed[r['seed']][r['patient']] = r
    baseline = next(iter(by_seed.values()))
    keys = sorted(baseline)
    strata = [(baseline[k]['fold'], int(baseline[k]['label'])) for k in keys]
    y = np.array([v[1] for v in strata])
    if set(y) != {0,1}:
        raise ValueError("Both binary classes required")
    cut = cfg['threshold']
    delta = []
    for d in by_seed.values():
        if sorted(d) != keys or [(d[k]['fold'], int(d[k]['label'])) for k in keys] != strata:
            raise ValueError("Seed pairing mismatch")
        scores = np.array([[float(d[k][v]) for k in keys] for v in ['a','b']])
        if not np.all((scores >= 0) & (scores <= 1)):
            raise ValueError("Invalid score")
        a, b = ((scores >= cut) == y).astype(float)
        delta.append(b-a)
    change = np.mean(delta, axis=0)
    rng = np.random.default_rng(cfg['seed'])
    estimates = np.zeros(cfg['paired_replicates'])
    for group in sorted(set(strata), key=lambda pair: (pair[1], int(pair[0]))):
        ix = np.array([i for i, v in enumerate(strata) if v == group])
        sampled = rng.choice(ix, size=(len(estimates), len(ix)), replace=True)
        estimates += change[sampled].sum(axis=1)/(2*(y == group[1]).sum())
    return dict(b_minus_a=float((change[y == 1].mean()+change[y == 0].mean())/2),
                percentile95=np.quantile(estimates,[.025,.975]).tolist())


def mask_metrics(ref, pred, spacing_zyx):
    from scipy import ndimage as nd
    if ref.shape != pred.shape or not (ref.any() and pred.any()):
        raise ValueError("Invalid or empty mask: record failures before pooling")
    conn = nd.generate_binary_structure(3,1)
    a, b = [v & ~nd.binary_erosion(v, structure=conn) for v in (ref, pred)]
    d = np.concatenate([nd.distance_transform_edt(~p, sampling=spacing_zyx)[q]
                        for p,q in [(a,b),(b,a)]])
    overlap = (ref & pred).sum()
    return [2*overlap/(ref.sum()+pred.sum()), overlap/(ref | pred).sum(), np.percentile(d,95), d.mean()]


def segmentation(rows, cfg, excluded=()):
    """One method per file. Accept native masks or precomputed per-examination metrics."""
    index(rows)
    name = ['dice','iou','hd95_mm','assd_mm']
    people = defaultdict(list)
    for row in rows:
        if 'reference' in row:
            import SimpleITK as sitk
            from roi import read_lps, pair, largest
            image = read_lps(row['reference'])
            other = pair(image, row['prediction'])
            ref = sitk.GetArrayFromImage(image) > 0
            pred = largest(sitk.GetArrayFromImage(other))
            values = mask_metrics(ref, pred, image.GetSpacing()[::-1])
        else:
            values = [float(row[k]) for k in name]
        if not np.isfinite(values).all():
            raise ValueError("Invalid metrics")
        people[row['patient']].append(values)
    if not set(excluded) <= set(people):
        raise ValueError("Unknown exclusion")
    arr = np.array([np.mean(v,axis=0) for k,v in people.items() if k not in excluded])
    if not len(arr):
        raise ValueError("No observations")
    rng = np.random.default_rng(cfg['seed'])
    ix = rng.integers(len(arr), size=(cfg['replicates'], len(arr)))
    ci = np.quantile(arr[ix].mean(1), [.025,.975], axis=0)
    return dict(n=len(arr), means=dict(zip(name, arr.mean(0).tolist())), percentile95=dict(zip(name,ci.T.tolist())))


if __name__ == '__main__':
    a = argparse.ArgumentParser(description=__doc__)
    a.add_argument('mode', choices=['detect','paired','seg'])
    a.add_argument('config')
    a.add_argument('input')
    a.add_argument('--reference')
    a.add_argument('--initial')
    a.add_argument('--exclude', nargs='+', default=[])
    args = a.parse_args()
    c = json.loads(Path(args.config).read_text(encoding='utf-8-sig'))['analysis']
    data = read(args.input)
    if args.mode == 'detect':
        if not args.reference:
            a.error("--reference is required for detection")
        result = analyze(data, read(args.reference), c, read(args.initial) if args.initial else None, args.exclude)
    elif args.mode == 'seg':
        result = segmentation(data, c, args.exclude)
    else:
        if args.exclude:
            a.error("Exclusions are not supported in paired analysis")
        result = paired(data, c)
    print(json.dumps(result, indent=2, allow_nan=False))

