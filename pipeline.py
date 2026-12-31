"""Local training, out-of-fold scoring and ensemble inference. See README."""
import argparse
import csv
import hashlib
import json
import random
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from model import MultiPlaneClassifier
from roi import prepare, fit_bounds, crop


def load_config(path):
    cfg = json.loads(Path(path).read_text(encoding='utf-8-sig'))
    template = json.loads(Path(__file__).with_name('config.template.json').read_text())
    for section, spec in template.items():
        for key in spec:
            if cfg.get(section, {}).get(key) is None:
                raise ValueError(f"Set {section}.{key} in a private configuration")
    m, t, p = cfg['model'], cfg['training'], cfg['input']
    if m['variant'] not in ('A0', 'A1', 'A2') or (m['cascade'] and m['variant'] != 'A2'):
        raise ValueError("Choose A0, A1 or A2. The cascade requires A2.")
    if min(p['spacing_mm'], p['clip'], p['long_side'], t['patients_per_update'],
           t['epochs'], m['chunk_slices'], *p['imagenet_std']) <= 0 or p['long_side'] > p['canvas_size']:
        raise ValueError("Invalid dimensions or scaling")
    if not 0 < t['attention_floor'] <= 1 or not 0 < cfg['analysis']['threshold'] < 1:
        raise ValueError("Invalid attention floor or decision threshold")
    return cfg


def groups(rows):
    g = defaultdict(list)
    for r in rows:
        g[r['patient']].append(r)
    return g


def manifest(path, training):
    with open(path, encoding='utf-8-sig', newline='') as f:
        rows = list(csv.DictReader(f))
    if not rows or len({r['exam'] for r in rows}) != len(rows):
        raise ValueError("Expected unique nonempty examination list")
    for r in rows:
        if not r['exam'] or not r['patient'] or r['side'] not in ('L', 'R'):
            raise ValueError("Check coded keys and side")
        if training and (r['type'] not in ('none', 'I', 'II', 'III') or int(r['fold']) < 0):
            raise ValueError("Check development labels/folds")
    if training:
        for exams in groups(rows).values():
            if len({r['fold'] for r in exams}) != 1 or len({r['type'] for r in exams} - {'none'}) > 1:
                raise ValueError("Mixed folds or discordant positive subtypes within a patient")
    return rows


def attention_loss(weights, targets, eps):
    if targets is None:
        return weights[0].new_zeros(())
    mass = [w[torch.as_tensor(t, device=w.device)].sum() for w, t in zip(weights, targets)]
    return -torch.stack(mass).clamp(min=eps, max=1.).log().mean()


def planes(vol):
    return [torch.from_numpy(np.moveaxis(vol, j, 0).copy())[:, None] for j in range(3)]


def fit_model(train, cache, cfg, fold, device):
    t, m, p = cfg['training'], cfg['model'], cfg['input']
    seed = t['seed'] + fold
    random.seed(seed)
    torch.manual_seed(seed)
    np.random.seed(seed)
    bounds = None if m['variant'] == 'A0' else fit_bounds((cache[r['exam']] for r in train), p)
    samples = {r['exam']: crop(cache[r['exam']], bounds, p) for r in train}
    init = None if t['initialization'] == 'random' else t['initialization']
    model = MultiPlaneClassifier(cfg, init).to(device)
    opt = torch.optim.AdamW([{'params': model.encoder.parameters(), 'lr': t['backbone_lr']},
                             {'params': list(model.attention.parameters()) + list(model.head.parameters()),
                              'lr': t['head_lr']}], weight_decay=t['weight_decay'])
    patients = groups(train)
    ids = sorted(patients)
    pos = sum(any(r['type'] != 'none' for r in exams) for exams in patients.values())
    if not 0 < pos < len(ids):
        raise ValueError("Training fold needs both classes")
    pw = torch.tensor((len(ids) - pos) / pos, device=device)
    size = t['patients_per_update']
    for epoch in range(t['epochs']):
        model.train()
        model.set_encoder_active(epoch >= t['head_warmup_epochs'])
        random.shuffle(ids)
        for i in range(0, len(ids), size):
            batch = ids[i:i + size]
            opt.zero_grad(set_to_none=True)
            for pid in batch:
                exams = patients[pid]
                for r in exams:
                    vol, hits = samples[r['exam']]
                    d = t['rotation_degrees']
                    angles = [random.uniform(-d, d) for _ in range(3)]
                    z, w = model(planes(vol), angles, return_attention=True)
                    y = z.new_tensor(float(r['type'] != 'none'))
                    loss = F.binary_cross_entropy_with_logits(z, y, pos_weight=pw)
                    if m['variant'] == 'A2':
                        loss = loss + t['attention_weight'] * attention_loss(w, hits, t['attention_floor'])
                    if not torch.isfinite(loss):
                        raise FloatingPointError("Non-finite objective")
                    (loss / len(batch) / len(exams)).backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), t['gradient_clip_norm'], error_if_nonfinite=True)
            opt.step()
        print(f"Fold {fold}, epoch {epoch+1} completed", flush=True)
    return model.eval(), bounds


@torch.inference_mode()
def encode(model, item, bounds, pars):
    vol, _ = crop(item, bounds, pars)
    features = []
    def capture(_module, inputs):
        features.append(inputs[0].detach().cpu().numpy().ravel().astype(float))
    hook = model.head.register_forward_pre_hook(capture)
    try:
        score = model(planes(vol)).sigmoid().item()
    finally:
        hook.remove()
    return score, features[0]


def fit_head(model, train, cache, bounds, cfg):
    # Positive references only, one feature per training patient.
    x, y = [], []
    for exams in groups(train).values():
        eligible = [r for r in exams if r['type'] != 'none']
        if eligible:
            pairs = [encode(model, cache[r['exam']], bounds, cfg['input']) for r in eligible]
            j = int(np.argmax([s for s, _ in pairs]))
            x.append(pairs[j][1])
            y.append(eligible[j]['type'])
    if set(y) != {'I', 'II', 'III'}:
        raise ValueError("The subtype head requires all three types in each training partition")
    scaler = StandardScaler().fit(x)
    s = cfg['subtype']
    lr = LogisticRegression(C=s['C'], class_weight='balanced', solver='lbfgs',
                            max_iter=s['max_iter'], tol=s['tol']).fit(scaler.transform(x), y)
    return [v.tolist() for v in (scaler.mean_, scaler.scale_, lr.coef_, lr.intercept_)]


def score_rows(rows, model, get_item, bounds, head, cfg):
    for r in rows:
        score, vec = encode(model, get_item(r), bounds, cfg['input'])
        prob = []
        if head is not None:
            mu, scale, coef, offset = map(np.asarray, head)
            z = coef @ ((vec - mu) / scale) + offset
            ex = np.exp(z - z.max())
            prob = (ex / ex.sum()).tolist()
        yield np.array([score] + prob)


def export(path, rows, scores, cfg):
    if not np.isfinite(scores).all():
        raise ValueError("Invalid score")
    fields = ['patient', 'exam', 'score', 'positive']
    if scores.shape[1] > 1:
        fields += ['p_I', 'p_II', 'p_III', 'call']
    with open(path, 'x', encoding='utf-8', newline='') as f:
        w = csv.writer(f)
        w.writerow(fields)
        for r, v in zip(rows, scores, strict=True):
            found = int(v[0] >= cfg['analysis']['threshold'])
            row = [r['patient'], r['exam'], v[0], found]
            if len(v) > 1:
                row.extend(v[1:])
                row.append(['I','II','III'][np.argmax(v[1:])] if found else 'none')
            w.writerow(row)


def run(action, manifest_path, config, run_dir, device, output=None):
    cfg = load_config(config)
    fingerprint = hashlib.sha256(json.dumps(cfg, sort_keys=True).encode()).hexdigest()
    rows = manifest(manifest_path, action == 'train')
    root = Path(run_dir)
    if action == 'train':
        folds = sorted({int(r['fold']) for r in rows})
        if len(folds) < 2 or folds != list(range(len(folds))):
            raise ValueError("Use contiguous zero-based development folds")
        root.mkdir(exist_ok=False, parents=True)
        cache = {r['exam']: prepare(r, cfg['input']) for r in rows}
        oof = {}
        for fold in folds:
            train = [r for r in rows if int(r['fold']) != fold]
            valid = [r for r in rows if int(r['fold']) == fold]
            training_data = cache.copy()
            if cfg['model']['variant'] != 'A0':
                for r in train:
                    if r['type'] in ('I','II'):
                        training_data[r['exam']] = prepare(r, cfg['input'], use_ossicle=True)
            model, bounds = fit_model(train, training_data, cfg, fold, device)
            head = fit_head(model, train, cache, bounds, cfg) if cfg['model']['cascade'] else None
            torch.save(dict(state=model.state_dict(), bounds=bounds, head=head),
                       root / f'fold_{fold}.pt')
            pred = score_rows(valid, model, lambda r: cache[r['exam']], bounds, head, cfg)
            oof.update({r['exam']: v for r, v in zip(valid, pred, strict=True)})
            del model, training_data
        export(root/'oof.csv', rows, np.stack([oof[r['exam']] for r in rows]), cfg)
        # Local-only output. Retain keys to detect overlap with evaluation inputs.
        (root/'run.json').write_text(json.dumps(dict(folds=folds, config=fingerprint,
            patients=list(groups(rows)), exams=[r['exam'] for r in rows])), encoding='utf-8')
    else:
        if not output:
            raise ValueError("Supply --output for predictions")
        meta = json.loads((root/'run.json').read_text('utf-8'))
        if fingerprint != meta['config']:
            raise ValueError("This configuration does not match the run")
        if set(groups(rows)) & set(meta['patients']) or {r['exam'] for r in rows} & set(meta['exams']):
            raise ValueError("Evaluation identifiers overlap development data")
        cache = {r['exam']: prepare(r, cfg['input']) for r in rows}
        scores = []
        for fold in meta['folds']:
            ck = torch.load(root/f'fold_{fold}.pt', map_location='cpu', weights_only=True)
            model = MultiPlaneClassifier(cfg)
            model.load_state_dict(ck['state'])
            model.to(device).eval()
            scores.append(list(score_rows(rows, model, lambda r: cache[r['exam']],
                                          ck['bounds'], ck['head'], cfg)))
            del model
        export(output, rows, np.mean(scores, axis=0), cfg)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=['train','predict'])
    for field in ['manifest_path','config','run_dir']:
        parser.add_argument(field)
    parser.add_argument('--device', default='cpu')
    parser.add_argument('--output')
    run(**vars(parser.parse_args()))

