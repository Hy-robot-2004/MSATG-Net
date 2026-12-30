# -*- coding: utf-8 -*-
"""Offline TRD-Net instance/candidate export. Never controls a robot.
Uses GT instance IDs for isolated evaluation (ID 0 is a valid sandbag).
Preserves raw anchor locations separately from predicted centroid votes.
"""
import argparse
import csv
import json
import math
from pathlib import Path
from types import SimpleNamespace
import numpy as np


def axial_distance(a, b):
    return np.abs((np.asarray(a) - b + np.pi / 2) % np.pi - np.pi / 2)


def axial_mean(a, weights):
    z = np.sum(weights * np.exp(2j * a))
    strength = float(abs(z) / max(float(np.sum(weights)), 1e-12))
    if strength < 1e-6:
        return float(a[np.argmax(weights)] % np.pi), strength
    return float((np.angle(z) / 2) % np.pi), strength


def choose_nms(points, indices, score, k, radius):
    order = indices[np.argsort(-score[indices], kind='stable')]
    kept = []
    for i in order:
        if not kept or np.all(np.linalg.norm(points[kept] - points[i], axis=1) >= radius):
            kept.append(int(i))
            if len(kept) >= k:
                break
    return kept


def load_scene(path, n):
    with np.load(path, allow_pickle=False) as d:
        p = np.asarray(d['points'], np.float32).copy()
        off = np.asarray(d['gt_offsets'], np.float32)
        q = np.asarray(d['gt_score'], np.float32)
        a = np.asarray(d['gt_angle'], np.float32)
        w = np.asarray(d['gt_width'], np.float32)
        ids = np.asarray(d['gt_instance_ids'])
        t = np.asarray(d['instance_topness'], np.float32)
    if p.shape != (n, 3) or off.shape != (n, 3) or any(x.shape != (n,) for x in (q, a, w, ids)):
        raise ValueError(f'{path.name}: unexpected shape, no resampling permitted')
    if not all(np.isfinite(x).all() for x in (p, off, q, a, w, ids, t)) or not np.all(ids == np.round(ids)):
        raise ValueError(f'{path.name}: invalid or nonfinite labels')
    ids = ids.astype(np.int64)
    uids = np.unique(ids)
    if t.shape != (len(uids),):
        raise ValueError(f'{path.name}: Topness mapping count mismatch')
    if np.any(t < -1e-5) or np.any(t > 1.00001):
        raise ValueError(f'{path.name}: Topness outside [0,1]')
    # Same non-augmented preprocessing as dataset2.py; preserve every index.
    center = np.mean(p, axis=0)
    centered = p - center
    radius = float(np.max(np.sqrt(np.sum(centered ** 2, axis=1))))
    if radius < 1e-6:
        radius = 1.0
    x = np.ascontiguousarray((centered / radius).T, dtype=np.float32)
    return p, off, q, a, w, ids, np.clip(t, 0, 1), center, radius, x


def write_csv(path, rows):
    if not rows:
        raise ValueError(f'No rows to export: {path}')
    with path.open('w', newline='', encoding='utf-8-sig') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def load_model(args):
    import torch
    from model import MSA_DGCNN_MultiTask
    device = torch.device(args.device if args.device != 'auto' else ('cuda' if torch.cuda.is_available() else 'cpu'))
    model = MSA_DGCNN_MultiTask(SimpleNamespace(input_dim=3), k_local=args.k_local, k_global=args.k_global)
    try:
        ck = torch.load(args.checkpoint, map_location='cpu', weights_only=False)
    except TypeError:
        ck = torch.load(args.checkpoint, map_location='cpu')
    sd = ck.get('model_state_dict', ck.get('state_dict', ck))
    model.load_state_dict({k.removeprefix('module.'): v for k, v in sd.items()}, strict=True)
    print(f'[PASS] Checkpoint strictly loaded: {args.checkpoint} | device={device}')
    return model.to(device).eval(), device


def predict(model, device, x, radius):
    import torch
    with torch.inference_mode():
        q, a, w, t, o = model(torch.from_numpy(x).unsqueeze(0).to(device))
        n = x.shape[1]
        expected = [(1,n),(1,18,n),(1,n),(1,n),(1,3,n)]
        if [tuple(v.shape) for v in (q,a,w,t,o)] != expected:
            raise ValueError('Unexpected model output shapes')
        if not all(torch.isfinite(v).all().item() for v in (q,a,w,t,o)):
            raise ValueError('Nonfinite model output')
        probs = a.softmax(dim=1)[0].cpu().numpy()
        # Same angle-bin center decoding as train2/eval_compare_ABC2.
        angle = (np.argmax(probs, axis=0) + 0.5) * np.pi / 18
        return (q.sigmoid()[0].cpu().numpy(), angle, w[0].cpu().numpy()*radius,
                t.sigmoid()[0].cpu().numpy(), o[0].T.cpu().numpy()*radius, probs)


def aggregate(scene, split, data, pred, args):
    p, off_gt, qgt, agt, wgt, ids, tgt, centroid, radius, x = data
    q, a, w, t, off, probs = pred
    votes = p + off
    votes_gt = p + off_gt
    instances, candidates = [], []
    for uid, gt_t in zip(np.unique(ids), tgt):
        ix = np.flatnonzero(ids == uid)
        # Top scoring 20% for angle/width/center consensus. No GT used for selection.
        order = ix[np.argsort(-q[ix], kind='stable')]
        pool = order[:max(1, int(math.ceil(len(ix) * args.aggregate_fraction)))]
        weights = np.maximum(q[pool].astype(float), 1e-6)
        c = np.average(votes[pool], axis=0, weights=weights)
        theta, consistency = axial_mean(a[pool], weights)
        width = float(np.median(w[pool]))
        top = float(np.median(t[ix]))
        cgt = np.mean(votes_gt[ix], axis=0)
        theta_gt, gt_consistency = axial_mean(agt[ix], np.ones(len(ix)))
        width_gt = float(np.median(wgt[ix]))
        kept = choose_nms(p, ix, q, args.top_k, args.nms_radius)
        # Keep all instances, including those with low scores and ID 0.
        instances.append(dict(scene=scene, split=split, instance_id=int(uid), points=len(ix),
            candidate_count=len(kept), score_max=float(q[ix].max()), score_mean=float(q[ix].mean()),
            score_top_mean=float(q[pool].mean()), score_mae=float(np.mean(np.abs(q[ix]-qgt[ix]))),
            pred_center_x=float(c[0]), pred_center_y=float(c[1]), pred_center_z=float(c[2]),
            gt_center_x=float(cgt[0]), gt_center_y=float(cgt[1]), gt_center_z=float(cgt[2]),
            center_l2=float(np.linalg.norm(c-cgt)),
            center_vote_spread=float(np.sqrt(np.mean(np.sum((votes[pool]-c)**2,axis=1)))),
            gt_center_vote_spread=float(np.sqrt(np.mean(np.sum((votes_gt[ix]-cgt)**2,axis=1)))),
            angle_deg=float(np.degrees(theta)), gt_angle_deg=float(np.degrees(theta_gt)),
            angle_abs_error_deg=float(np.degrees(axial_distance(theta,theta_gt))),
            angle_consistency=consistency, gt_angle_consistency=gt_consistency,
            width=width, gt_width=width_gt, width_abs_error=abs(width-width_gt),
            width_positive=bool(width>0), topness=top, gt_topness=float(gt_t),
            topness_abs_error=abs(top-float(gt_t)),
            mean_z=float(p[ix,2].mean()), max_z=float(p[ix,2].max())))
        for rank, i in enumerate(kept, 1):
            # Candidate anchor matches original inference.py. Centroid vote is diagnostic.
            candidates.append(dict(scene=scene, split=split, instance_id=int(uid), rank=rank, point_index=i,
                x=float(p[i,0]), y=float(p[i,1]), z=float(p[i,2]), score=float(q[i]),
                angle_deg=float(np.degrees(a[i])), angle_class_confidence=float(probs[:,i].max()),
                width=float(w[i]), width_positive=bool(w[i]>0), point_topness=float(t[i]), instance_topness=top,
                vote_x=float(votes[i,0]), vote_y=float(votes[i,1]), vote_z=float(votes[i,2]),
                gt_score=float(qgt[i]), gt_angle_deg=float(np.degrees(agt[i]%np.pi)), gt_width=float(wgt[i])))
    return instances, candidates


def visualize(path, p, ids, q, rows, candidates):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1,2, figsize=(12,5), constrained_layout=True)
    for uid in np.unique(ids):
        m=ids==uid
        axes[0].scatter(p[m,0],p[m,1],s=4,label=str(uid),alpha=.8)
    axes[0].legend(title='GT ID', fontsize=7, loc='best')
    axes[0].set_title('Instance labels and centroid votes')
    im=axes[1].scatter(p[:,0],p[:,1],c=q,s=5,vmin=0,vmax=1,cmap='viridis')
    fig.colorbar(im,ax=axes[1],label='Predicted Score')
    axes[1].set_title('Score and per-instance candidate anchors')
    for r in rows:
        axes[0].scatter(r['gt_center_x'],r['gt_center_y'],marker='+',c='black',s=55)
        axes[0].scatter(r['pred_center_x'],r['pred_center_y'],marker='x',c='red',s=45)
        axes[0].annotate(str(r['instance_id']),(r['pred_center_x'],r['pred_center_y']),fontsize=8)
    for r in candidates:
        if r['rank']!=1: continue
        xx,yy=r['x'],r['y']; th=np.deg2rad(r['angle_deg']); wd=r['width']
        axes[1].scatter(xx,yy,marker='x',c='red',s=50)
        axes[1].annotate(str(r['instance_id']),(xx,yy),fontsize=8)
        if wd>0:
            v=.5*wd*np.array([np.cos(th),np.sin(th)])
            axes[1].plot([xx-v[0],xx+v[0]],[yy-v[1],yy+v[1]],c='red',linewidth=1.5)
    for ax in axes:
        ax.set_aspect('equal'); ax.set_xlabel('X (source units)'); ax.set_ylabel('Y (source units)')
    fig.suptitle('Offline geometry only; black + = GT centroid, red x = predicted centroid / anchor')
    fig.savefig(path,dpi=160); plt.close(fig)


def summarize(rows):
    keys=('score_mae','center_l2','angle_abs_error_deg','width_abs_error','topness_abs_error')
    return {**{k:float(np.mean([r[k] for r in rows])) for k in keys},
            'instances':len(rows),'scenes':len({r['scene'] for r in rows}),
            'negative_or_zero_aggregated_width':sum(not r['width_positive'] for r in rows),
            'max_gt_center_vote_spread':max(r['gt_center_vote_spread'] for r in rows)}


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--data_root',default='./training_data_real')
    ap.add_argument('--checkpoint',default='./checkpoints/stage2b_real_epoch_490.pth')
    ap.add_argument('--val_list',default='./eval_compare_ABC/validation_files.txt')
    ap.add_argument('--split',choices=('val','train','all'),default='val')
    ap.add_argument('--output_dir',default='./trd_instance_export_A2')
    ap.add_argument('--num_points',type=int,default=4096)
    ap.add_argument('--k_local',type=int,default=20); ap.add_argument('--k_global',type=int,default=50)
    ap.add_argument('--top_k',type=int,default=10)
    ap.add_argument('--nms_radius',type=float,default=.05,help='Source coordinate units; 0.05 = 5cm if source is metres')
    ap.add_argument('--aggregate_fraction',type=float,default=.2)
    ap.add_argument('--vis',type=int,default=3,help='Number of scenes to visualize (0 disables matplotlib)')
    ap.add_argument('--device',choices=('auto','cuda','cpu'),default='auto')
    args=ap.parse_args()
    if args.top_k<1 or args.nms_radius<=0 or not 0<args.aggregate_fraction<=1 or args.num_points<max(args.k_local,args.k_global):
        ap.error('Invalid candidate/aggregation/point settings')
    root=Path(args.data_root); out=Path(args.output_dir)
    files=sorted(root.glob('*.npz')); names={f.name for f in files}
    val=[Path(l.strip()).name for l in Path(args.val_list).read_text(encoding='utf-8-sig').splitlines() if l.strip()]
    if not val or len(set(val))!=len(val) or not set(val)<=names:
        raise ValueError('Validation manifest empty, duplicated or missing NPZ files')
    vs=set(val)
    chosen=[(f,'val' if f.name in vs else 'train') for f in files if args.split=='all' or (f.name in vs)==(args.split=='val')]
    if not chosen: raise ValueError('No selected scenes')
    model,device=load_model(args)
    out.mkdir(parents=True,exist_ok=True); (out/'scene_npz').mkdir(exist_ok=True)
    all_i,all_c=[],[]
    for j,(f,split) in enumerate(chosen,1):
        d=load_scene(f,args.num_points); pred=predict(model,device,d[-1],d[-2])
        ir,cr=aggregate(f.stem,split,d,pred,args); all_i.extend(ir); all_c.extend(cr)
        p,og,qg,ag,wg,ids,tg,centroid,radius,x=d; q,a,w,t,off,probs=pred
        np.savez_compressed(out/'scene_npz'/f.name, points=p, gt_instance_ids=ids,
            pred_score=q,pred_angle_rad=a,pred_width=w,pred_topness=t,pred_offsets=off,
            pred_center_votes=p+off,pred_angle_probs=probs.T,gt_score=qg,gt_angle=ag,gt_width=wg,
            gt_offsets=og,gt_instance_topness=tg,instance_ids_sorted=np.unique(ids),
            centroid=centroid,scale=radius,candidate_point_indices=np.array([r['point_index'] for r in cr],dtype=np.int64))
        if j<=args.vis:
            try: visualize(out/(f.stem+'.png'),p,ids,q,ir,cr)
            except ImportError: print('[WARN] matplotlib unavailable; use --vis 0')
        print(f'[{j:03d}/{len(chosen):03d}] {f.name} | {split} | instances={len(ir)} | candidates={len(cr)} | ID0={int(np.any(ids==0))}')
    write_csv(out/'instance_predictions.csv',all_i); write_csv(out/'grasp_candidates.csv',all_c)
    summaries=[]
    for split in ('train','val'):
        sub=[r for r in all_i if r['split']==split]
        if sub: summaries.append(dict(split=split,**summarize(sub)))
    write_csv(out/'instance_metrics.csv',summaries)
    (out/'export_config.json').write_text(json.dumps(dict(vars(args),label_source='GT instances (oracle segmentation)',angle_decode='argmax bin center',candidate_center='raw point anchor, not centroid vote',unit='source coordinate units'),indent=2),encoding='utf-8')
    print('\nINSTANCE METRICS (macro average over instances, source length units)')
    for s in summaries: print(json.dumps(s,indent=2))
    print(f'Total candidates: {len(all_c)} | nonpositive width candidates: {sum(not r["width_positive"] for r in all_c)}')
    print(f'Exported: {out.resolve()} | offline only; no weights or source NPZ modified')

if __name__=='__main__': main()
