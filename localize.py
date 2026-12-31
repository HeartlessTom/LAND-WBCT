"""Local nnU-Net v2 interface for a single-channel CT / binary navicular dataset."""
import argparse
import csv
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
from tempfile import TemporaryDirectory


def splits(path):
    """Split by participant. Fold column belongs to localization."""
    with open(path, newline='', encoding='utf-8-sig') as f:
        rows = list(csv.DictReader(f))
    seen, held = set(), {}
    for r in rows:
        key, person, fold = r['exam'], r['patient'], int(r['fold'])
        if not re.fullmatch('[a-zA-Z0-9_-]+', key) or not person or key in seen:
            raise ValueError('Invalid or duplicate exam')
        if held.setdefault(person, fold) != fold:
            raise ValueError('Examinations for one patient must share a fold')
        seen.add(key)
    ids = sorted(set(held.values()))
    if ids != list(range(len(ids))) or len(ids) < 2:
        raise ValueError('Expected consecutive zero-based folds')
    return [dict(train=sorted(x['exam'] for x in rows if int(x['fold']) != k),
                 val=sorted(x['exam'] for x in rows if int(x['fold']) == k)) for k in ids]


def execute(a):
    if not re.fullmatch(r'Dataset\d{3}_[A-Za-z0-9_-]+', a.dataset):
        raise ValueError('Use the full DatasetNNN_Name')
    dataset_id = str(int(a.dataset[7:10]))
    ds = Path(os.environ['nnUNet_raw']) / a.dataset
    manifest = Path(os.environ['nnUNet_preprocessed']) / a.dataset / 'splits_final.json'
    if not os.environ.get('nnUNet_results'):
        raise ValueError('Define nnUNet_results')
    spec = json.loads((ds/'dataset.json').read_text(encoding='utf-8-sig'))
    if spec['file_ending'] != '.nii.gz' or set(spec['labels'].values()) != {0, 1}:
        raise ValueError('Expected binary NIfTI labels')
    if a.action == 'plan':
        if not a.manifest:
            raise ValueError('Provide --manifest')
        plans = splits(a.manifest)
        exams = set(plans[0]['train'] + plans[0]['val'])
        if ({x.name for x in (ds/'imagesTr').glob('*.nii.gz')} != {k+'_0000.nii.gz' for k in exams}
           or {x.name for x in (ds/'labelsTr').glob('*.nii.gz')} != {k+'.nii.gz' for k in exams}):
            raise ValueError('Manifest does not match the development dataset')
        if manifest.exists():
            raise FileExistsError('Use a fresh dataset directory; a split already exists')
        subprocess.run(['nnUNetv2_plan_and_preprocess','-d',dataset_id,
                        '--verify_dataset_integrity','-c',a.configuration],check=True)
        with manifest.open('x',encoding='utf8') as f:
            json.dump(plans,f,indent=2)
        return
    plans = json.loads(manifest.read_text(encoding='utf-8-sig'))
    flags = ['-tr',a.trainer,'-p',a.plans,'-device',a.device]
    if a.action == 'train':
        for k in range(len(plans)):
            subprocess.run(['nnUNetv2_train',dataset_id,a.configuration,str(k),*flags],check=True)
        return
    if not a.output or (a.action == 'predict' and not a.images):
        raise ValueError('Specify output and evaluation inputs as applicable')
    out = Path(a.output)
    out.mkdir(parents=True,exist_ok=False)
    def predict(src, dst, folds):
        subprocess.run(['nnUNetv2_predict','-i',str(src),'-o',str(dst),'-d',dataset_id,
                        '-c',a.configuration,*flags,'-f',*map(str,folds)],check=True)
    if a.action == 'oof':
        for k, part in enumerate(plans):
            with TemporaryDirectory() as folder:
                for key in part['val']:
                    shutil.copyfile(ds/'imagesTr'/(key+'_0000.nii.gz'),
                                    Path(folder)/(key+'_0000.nii.gz'))
                target = out/f'fold_{k}'
                predict(folder,target,[k])
                if any(not (target/(key+'.nii.gz')).is_file() for key in part['val']):
                    raise RuntimeError('Incomplete OOF predictions')
    else:
        predict(a.images,out,range(len(plans)))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action',choices=['plan','train','oof','predict'])
    parser.add_argument('dataset')
    parser.add_argument('configuration')
    parser.add_argument('--plans',default='nnUNetPlans')
    parser.add_argument('--trainer',default='nnUNetTrainer')
    parser.add_argument('--device',default='cpu')
    parser.add_argument('--manifest')
    parser.add_argument('--images')
    parser.add_argument('--output')
    execute(parser.parse_args())

