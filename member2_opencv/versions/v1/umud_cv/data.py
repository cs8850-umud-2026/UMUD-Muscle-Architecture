"""Strict manifest matching and opt-in, evidence-backed label alignment."""
import csv
import hashlib
import json
from pathlib import Path
import cv2
import numpy as np
from PIL import Image


def load_mask(path):
    """Read stored label values, preserving TIFF palette indices.

    cv2 expands palette TIFFs to display colors; those are not label IDs.
    foreground_value in the member-1 manifest refers to stored 0/255 IDs.
    """
    with Image.open(path) as im:
        return np.array(im)


def read_csv(path):
    with Path(path).open(newline='',encoding='utf-8-sig') as f:return list(csv.DictReader(f))


def write_csv(path,rows,fields=None):
    fields=fields or list(dict.fromkeys(k for row in rows for k in row))
    with Path(path).open('w',newline='',encoding='utf-8') as f:
        writer=csv.DictWriter(f,fieldnames=fields);writer.writeheader();writer.writerows(rows)


def digest(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def key(row):return (row['dataset'],row['filename'])


class Resolver:
    def __init__(self,root):
        self.root=Path(root).resolve()
        self.paths=None

    def get(self,relative):
        rel=Path(relative)
        if rel.is_absolute() or '..' in rel.parts:raise ValueError('Manifest paths must be relative without ..')
        exact=self.root/rel
        if exact.is_file():return exact
        if self.paths is None:self.paths=[p for p in self.root.rglob('*') if p.is_file() and '__MACOSX' not in p.parts]
        matches=[p for p in self.paths if p.as_posix().endswith('/'+rel.as_posix())]
        if len(matches)==1:return matches[0]
        raise FileNotFoundError(f'Expected one match, found {len(matches)} for {relative} under {self.root}')


def check_manifest(rows):
    if not rows:raise ValueError('Empty manifest')
    required={'dataset','filename','image_path','mask_path','split'}
    if not required.issubset(rows[0]):raise ValueError(f'Missing columns: {required-set(rows[0])}')
    seen=set()
    for row in rows:
        k=key(row)
        if k in seen:raise ValueError(f'Duplicate sample key: {k}')
        seen.add(k)
        if row['split'] not in ['train','validation','test']:raise ValueError(f'Unknown split: {row["split"]}')
    # Reject leakage across BOTH datasets, if hash/group evidence is present.
    for col in ['pixel_hash','candidate_group']:
        groups={}
        for row in rows:
            if row.get(col):groups.setdefault(row[col],set()).add(row['split'])
        if any(len(v)>1 for v in groups.values()):raise ValueError(f'Cross-split leakage in {col}')


def load_reviews(path):
    if path is None:return {}
    rows=read_csv(path); result={}
    for row in rows:
        if key(row) in result:raise ValueError(f'Duplicate review: {key(row)}')
        result[key(row)]=row
    return result


def aligned_target(mask,shape,review):
    if not review or review.get('verified','').lower()!='true':
        raise ValueError('alignment_or_foreground_unverified')
    if not review.get('evidence','').strip():raise ValueError('missing_review_evidence')
    if mask.ndim==3:
        if not np.all(mask==mask[:,:,:1]):raise ValueError('multichannel_mask_requires_review')
        mask=mask[:,:,0]
    if mask.ndim!=2:raise ValueError('unsupported_mask_dimensions')
    if not set(np.unique(mask)).issubset({0,255}):raise ValueError('mask_not_binary_0_255')
    value=int(review['foreground_value'])
    if value not in [0,255]:raise ValueError('foreground_must_be_0_or_255')
    target=(mask==value).astype(np.uint8)
    mode=review['alignment_mode']
    h,w=shape
    if mode=='identity':
        if target.shape!=(h,w):raise ValueError('identity_shape_mismatch')
    elif mode=='resize':
        # Only allowed after explicit verified review, never inferred from dimensions.
        target=cv2.resize(target,(w,h),interpolation=cv2.INTER_NEAREST)
    elif mode=='affine':
        matrix=np.array(json.loads(review['mask_to_image_affine']),dtype=float)
        if matrix.shape!=(2,3) or not np.isfinite(matrix).all():raise ValueError('invalid_affine')
        target=cv2.warpAffine(target,matrix,(w,h),flags=cv2.INTER_NEAREST,borderValue=0)
    else:raise ValueError('unknown_alignment_mode')
    if not target.any():raise ValueError('empty_target_requires_separate_negative_sample_protocol')
    return target.astype(bool)


def metrics(pred,target,tolerance=3):
    p=pred.astype(bool);t=target.astype(bool)
    if p.shape!=t.shape:raise ValueError('Metric shapes differ')
    intersection=int((p&t).sum());union=int((p|t).sum())
    dice=2*intersection/(int(p.sum())+int(t.sum())) if p.any() or t.any() else None
    iou=intersection/union if union else None
    dt=cv2.distanceTransform((~t).astype(np.uint8),cv2.DIST_L2,cv2.DIST_MASK_PRECISE)
    dp=cv2.distanceTransform((~p).astype(np.uint8),cv2.DIST_L2,cv2.DIST_MASK_PRECISE) if p.any() else None
    precision=float((dt[p]<=tolerance).mean()) if p.any() else 0.
    recall=float((dp[t]<=tolerance).mean()) if dp is not None and t.any() else 0.
    return {'dice':dice,'iou':iou,'tolerant_precision':precision,'tolerant_recall':recall,
            'tolerance_original_pixels':tolerance,'target_foreground_pixels':int(t.sum()),'pred_foreground_pixels':int(p.sum())}
