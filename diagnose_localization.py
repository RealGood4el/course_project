"""Oracle localization diagnostic using raw_logits.pth from compare_predictions.py.
No training or model inference; never modifies the dataset or cached tensors.
"""
import argparse
import json
import math
from pathlib import Path

import pandas as pd
import torch
from config import IMAGE_SIZE, STRIDE
from src.target_encoder import grid_size_for
from src.decoder import box_iou, nms

PROJECT = Path(__file__).resolve().parent
COORDS = ['xmin','ymin','xmax','ymax']


def project_path(p):
    p=Path(p)
    return p if p.is_absolute() else PROJECT/p


def size_bin(w,h,image_size=IMAGE_SIZE):
    # Keep historical labels: longest side in equivalent 320px coordinates.
    side=max(w,h)*320/image_size
    return '01_<32' if side<32 else '02_32-96' if side<96 else '03_96-160' if side<160 else '04_>=160'


def decode_cells(item, indices, *, image_size=IMAGE_SIZE, stride=STRIDE):
    """Same box math and clipping as src.decoder, but explicit cell IDs."""
    grid_size=grid_size_for(image_size,stride)
    y,x=indices//grid_size,indices%grid_size
    dx,dy=item[1,y,x].sigmoid(),item[2,y,x].sigmoid()
    cx,cy=stride*(x+dx),stride*(y+dy)
    wh=item[3:5,y,x].clamp(math.log(.001/stride),math.log(4*image_size/stride)).exp()*stride
    w,h=wh[0],wh[1]
    return torch.stack((cx-w/2,cy-h/2,cx+w/2,cy+h/2),dim=1).clamp(0,image_size)


def matched_scores(boxes, scores, truth, iou_threshold):
    """Return scores of the one-to-one matches used by DetectionMetrics."""
    found = {}
    overlaps=box_iou(boxes,truth)
    for i in scores.argsort(descending=True,stable=True).tolist():
        if len(found)==len(truth): break
        row=overlaps[i].clone()
        if found: row[list(found)]=-1
        value,j=row.max(dim=0)
        if float(value)>=iou_threshold:
            found[int(j)] = float(scores[i])
    return found


def max_iou_by_object(overlaps, candidates):
    if not candidates.numel():
        return overlaps.new_zeros(overlaps.shape[1])
    return overlaps[candidates].amax(dim=0)


def candidate_stage_summary(frame, score_threshold):
    stages = []
    for mode, group in frame.groupby('mode', sort=True):
        subsets = (
            ('all', group),
            ('small', group[group['size_bin'] == '01_<32']),
            ('robocup_msl', group[group['source'] == 'robocup_msl']),
        )
        for scope, objects in subsets:
            all_cells = int(objects['best_any_cell_iou'].ge(.5).sum())
            after_topk = int(objects['best_topk_iou'].ge(.5).sum())
            after_nms = int(objects['best_nms_iou'].ge(.5).sum())
            after_score = int(objects['best_selected_iou'].ge(.5).sum())
            actual = int(objects['actual_detected'].sum())
            matched_all_scores = int(objects['matched_score'].notna().sum())
            stages.append({
                'mode': mode, 'scope': scope, 'objects': len(objects),
                'score_threshold': score_threshold,
                'available_all_cells': all_cells,
                'available_after_topk': after_topk,
                'available_after_nms': after_nms,
                'available_after_score': after_score,
                'matched': actual, 'matched_all_scores': matched_all_scores,
                'no_suitable_box': len(objects) - all_cells,
                'lost_at_topk': all_cells - after_topk,
                'lost_at_nms': after_topk - after_nms,
                'lost_at_score_threshold': after_nms - after_score,
                'lost_at_matching': after_score - actual,
            })
    return pd.DataFrame(stages)


def summarize(frame):
    n=len(frame)
    if n==0: return dict(objects=0)
    return dict(objects=n,mean_iou=float(frame.oracle_iou.mean()),median_iou=float(frame.oracle_iou.median()),
                oracle_recall50=float((frame.oracle_iou>=.5).mean()),oracle_recall75=float((frame.oracle_iou>=.75).mean()),
                mean_center_score=float(frame.center_score.mean()),median_center_score=float(frame.center_score.median()),
                center_pass_rate=float(frame.center_pass.mean()),topk_rate=float(frame.in_topk.mean()),
                nms_survival_rate=float(frame.in_nms.mean()),center_usable_rate=float(frame.center_usable.mean()),
                best_any_cell_recall50=float((frame.best_any_cell_iou>=.5).mean()),actual_recall50=float(frame.actual_detected.mean()),
                mean_center_error_320px=float(frame.center_error_320px.mean()),
                 mean_abs_width_error_320px=float(frame.abs_width_error_320px.mean()),mean_abs_height_error_320px=float(frame.abs_height_error_320px.mean()),
                 mean_center_error_px=float(frame.center_error_px.mean()),mean_abs_width_error_px=float(frame.abs_width_error_px.mean()),
                mean_abs_height_error_px=float(frame.abs_height_error_px.mean()),
                high_iou_low_score=int(((frame.oracle_iou>=.5)&(frame.center_pass==0)).sum()),
                low_iou_high_score=int(((frame.oracle_iou<.5)&(frame.center_pass==1)).sum()),
                low_iou_low_score=int(((frame.oracle_iou<.5)&(frame.center_pass==0)).sum()),
                high_iou_high_score=int(((frame.oracle_iou>=.5)&(frame.center_pass==1)).sum()))


@torch.inference_mode()
def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--cache',default='results/visualization_exp02/raw_logits.pth')
    p.add_argument('--root',default=None,help='Prepared dataset root; defaults to root in cache metadata')
    p.add_argument('--output',default='results/localization_diagnostics')
    p.add_argument('--modes',nargs='+',choices=['A','B','C','D'],default=None)
    p.add_argument('--score_threshold',type=float,default=None)
    p.add_argument('--nms-threshold',type=float,default=None)
    p.add_argument('--top-k',type=int,default=None)
    p.add_argument('--threads',type=int,default=4)
    p.add_argument('--allow-partial',action='store_true',help='Allow a cache from a limited validation run')
    args=p.parse_args()
    if args.threads<1: p.error('threads must be positive')
    torch.set_num_threads(args.threads)
    cache_path,out=project_path(args.cache),project_path(args.output)
    if out.exists(): raise FileExistsError(f'Choose a new --output: {out}')
    cache=torch.load(cache_path,map_location='cpu',weights_only=True)
    metadata,samples=cache['metadata'],cache['samples']
    if metadata.get('split')!='val': raise ValueError('Expected validation cache; keep test split independent')
    image_size=metadata['image_size']
    stride=metadata['stride']
    grid_size=grid_size_for(image_size,stride)
    if metadata.get('grid_size')!=grid_size:
        raise ValueError('Cache grid size inconsistent with image size / stride')
    if not samples or len(samples)!=metadata.get('images'): raise ValueError('Invalid cache sample count')
    if not metadata.get('complete_validation') and not args.allow_partial:
        raise ValueError('Cache is partial. Use full validation cache or --allow-partial explicitly.')
    saved_args=metadata['args']
    root=project_path(args.root or saved_args['root'])
    score_threshold=args.score_threshold if args.score_threshold is not None else saved_args['score_threshold']
    nms_threshold=args.nms_threshold if args.nms_threshold is not None else saved_args['nms_threshold']
    top_k=args.top_k if args.top_k is not None else saved_args['top_k']
    if not 0<=score_threshold<=1 or not 0<=nms_threshold<=1 or top_k<1: p.error('Invalid thresholds/top-k')
    modes=args.modes or list(samples[0]['logits'])
    if not modes or len(set(modes))!=len(modes): p.error('Use unique modes')
    images=pd.read_csv(root/'images.csv',dtype={'image_id':str},keep_default_na=False)
    if images.image_id.duplicated().any(): raise ValueError('Duplicate IDs in images.csv')
    val=images[images.split=='val'].set_index('image_id')
    ann=pd.read_csv(root/'annotations.csv',dtype={'image_id':str})
    groups={i:torch.tensor(g[COORDS].values.tolist(),dtype=torch.float32) for i,g in ann.groupby('image_id',sort=False)}
    ids=[str(s['image_id']) for s in samples]
    if len(set(ids))!=len(ids) or not set(ids)<=set(val.index): raise ValueError('Cache IDs do not match validation CSV')
    if metadata.get('complete_validation') and set(ids)!=set(val.index): raise ValueError('Full cache differs from current validation split')
    rows=[]; image_rows=[]
    all_indices=torch.arange(grid_size**2)
    for number,sample in enumerate(samples,1):
        image_id=str(sample['image_id']); row=val.loc[image_id]
        truth=sample['boxes'].cpu().float()
        if truth.ndim!=2 or truth.shape[1]!=4 or not torch.isfinite(truth).all(): raise ValueError(f'Invalid truth: {image_id}')
        csv_truth=groups.get(image_id,torch.empty((0,4)))
        if truth.shape!=csv_truth.shape or not torch.allclose(truth,csv_truth,rtol=0,atol=1e-5):
            raise ValueError(f'Cached boxes differ from annotations.csv: {image_id}. Regenerate cache or use original dataset snapshot.')
        if len(truth) and not ((truth[:,:2]>=0).all() and (truth[:,2:]<=image_size).all() and (truth[:,2:]>truth[:,:2]).all()):
            raise ValueError(f'Invalid ground-truth geometry: {image_id}')
        # Match encoder's stable largest-first rule using the same float32 areas.
        widths,heights=(truth[:,2:]-truth[:,:2]).unbind(1)
        centers=(truth[:,:2].double()+truth[:,2:].double())/2
        cells=(centers/stride).long()
        cell_ids=cells[:,1]*grid_size+cells[:,0]
        retained=set(); occupied=set()
        for j in (widths*heights).argsort(descending=True,stable=True).tolist():
            cell=int(cell_ids[j]);
            if cell not in occupied: retained.add(j); occupied.add(cell)
        for mode in modes:
            item=sample['logits'][mode].cpu().float()
            if tuple(item.shape)!=(5,grid_size,grid_size) or not torch.isfinite(item).all(): raise ValueError(f'Invalid logits: {image_id}, {mode}')
            scores=item[0].sigmoid().flatten()
            all_boxes=decode_cells(item,all_indices,image_size=image_size,stride=stride)
            valid=((all_boxes[:,2:]-all_boxes[:,:2])>0).all(dim=1)
            # Original evaluation decodes at zero threshold; threshold is applied in metrics.
            top_scores,top_ids=scores.topk(min(top_k,scores.numel()))
            valid_top=valid[top_ids]
            eligible_ids=top_ids[valid_top]; eligible_scores=top_scores[valid_top]
            eligible_boxes=all_boxes[eligible_ids]
            keep=nms(eligible_boxes,eligible_scores,nms_threshold)
            final_ids=eligible_ids[keep]; final_scores=eligible_scores[keep]; final_boxes=eligible_boxes[keep]
            matches = matched_scores(final_boxes, final_scores, truth, .5)
            actual = {j for j, score in matches.items() if score >= score_threshold}
            top_set=set(top_ids.tolist()); final_set=set(final_ids.tolist())
            source=str(row.get('source','unknown'))
            selected = final_scores >= score_threshold
            nselected = int(selected.sum())
            image_rows.append(dict(image_id=image_id,source=source,mode=mode,gt=len(truth),tp=len(actual),fp=nselected-len(actual),fn=len(truth)-len(actual)))
            if not len(truth): continue
            overlaps=box_iou(all_boxes,truth)
            best_topk = max_iou_by_object(overlaps, eligible_ids)
            best_nms = max_iou_by_object(overlaps, final_ids)
            best_selected = max_iou_by_object(overlaps, final_ids[selected])
            for j,gt in enumerate(truth):
                idx=int(cell_ids[j]); b=all_boxes[idx]; iou=float(overlaps[idx,j]); score=float(scores[idx]);
                w,h=float(widths[j]),float(heights[j]); pw,ph=(b[2:]-b[:2]).tolist()
                center_error=float(torch.linalg.vector_norm((b[:2]+b[2:])/2-centers[j]))
                cell_pass=int(score>=score_threshold)
                rows.append(dict(image_id=image_id,source=source,image_path=str(row['path']),mode=mode,gt_index=j,
                                 gt_xmin=float(gt[0]),gt_ymin=float(gt[1]),gt_xmax=float(gt[2]),gt_ymax=float(gt[3]),
                                 width=w,height=h,area=w*h,size_bin=size_bin(w,h,image_size),image_size=image_size,stride=stride,ix=int(cells[j,0]),iy=int(cells[j,1]),
                                 retained_by_encoder=int(j in retained),center_score=score,
                                 score_rank_min=int((scores>scores[idx]).sum())+1,score_rank_max=int((scores>=scores[idx]).sum()),
                                 center_pass=cell_pass,oracle_iou=iou,oracle_box_valid=int(valid[idx]),
                                 pred_xmin=float(b[0]),pred_ymin=float(b[1]),pred_xmax=float(b[2]),pred_ymax=float(b[3]),
                                 center_error_px=center_error,abs_width_error_px=abs(pw-w),abs_height_error_px=abs(ph-h),
                                 center_error_320px=center_error*320/image_size,abs_width_error_320px=abs(pw-w)*320/image_size,abs_height_error_320px=abs(ph-h)*320/image_size,
                                 best_any_cell_iou=float(overlaps[:,j].max()),in_topk=int(idx in top_set),in_nms=int(idx in final_set),
                                 best_topk_iou=float(best_topk[j]),best_nms_iou=float(best_nms[j]),
                                 best_selected_iou=float(best_selected[j]),matched_score=matches.get(j),
                                 center_usable=int(iou>=.5 and cell_pass and idx in final_set),actual_detected=int(j in actual)))
        if number%25==0 or number==len(samples): print(f'Diagnosed {number}/{len(samples)}',flush=True)
    df=pd.DataFrame(rows)
    if df.empty: raise ValueError('No annotated objects in selected cache')
    out.mkdir(parents=True)
    def save(frame,name): frame.to_csv(out/name,index=False,encoding='utf-8-sig')
    save(df,'objects.csv'); save(pd.DataFrame(image_rows),'images.csv')
    stages = candidate_stage_summary(df, score_threshold)
    save(stages, 'candidate_stages.csv')
    def grouped(columns):
        result=[]
        for scope,sub in [('all',df),('encoder_retained',df[df.retained_by_encoder==1]),('collision_discarded',df[df.retained_by_encoder==0])]:
            for keys,g in sub.groupby(columns,sort=True):
                if not isinstance(keys,tuple): keys=(keys,)
                result.append(dict(zip(columns,keys),scope=scope,**summarize(g)))
        return pd.DataFrame(result)
    overall=grouped(['mode']); save(overall,'by_model.csv'); save(grouped(['mode','source']),'by_source.csv'); save(grouped(['mode','size_bin']),'by_size.csv'); save(grouped(['mode','source','size_bin']),'by_source_size.csv')
    # Confidence/IoU distribution, fixed bins, counts rather than image averages.
    hist=df.copy()
    hist['iou_bin']=pd.cut(hist.oracle_iou,[-1e-9,.1,.25,.5,.75,.9,1.000001],right=False)
    hist['score_bin']=pd.cut(hist.center_score,[-1e-9,.1,.25,.5,.75,.9,.99,1.000001],right=False)
    save(hist.groupby(['mode','iou_bin'],observed=True).size().rename('objects').reset_index(),'iou_histogram.csv')
    save(hist.groupby(['mode','score_bin'],observed=True).size().rename('objects').reset_index(),'score_histogram.csv')
    summary=dict(cache=str(cache_path),root=str(root),images=len(samples),complete_validation=metadata['complete_validation'],
                 image_size=image_size,grid_size=grid_size,stride=stride,size_bin_reference=320,iou_threshold=.5,
                 score_threshold=score_threshold,nms_threshold=nms_threshold,top_k=top_k,checkpoints=metadata.get('checkpoints',{}),
                 models={mode:{scope:summarize(g) for scope,g in [('all',df[df['mode']==mode]),('encoder_retained',df[(df['mode']==mode)&(df.retained_by_encoder==1)]),('collision_discarded',df[(df['mode']==mode)&(df.retained_by_encoder==0)])]} for mode in modes},
                 notes=['Oracle uses known GT cell; not a deployable detector.', 'best_any_cell_iou is independent per object, not one-to-one matching or achievable recall.', 'in_nms is membership after original zero-threshold top-k and NMS; center_usable also requires IoU and score threshold.', 'actual_detected uses one-to-one greedy matching.', 'Size bins use longest side rescaled to equivalent 320px image: <32, [32,96), [96,160), >=160. Raw pixel errors are resolution dependent; compare *_320px across resolutions.'])
    (out/'summary.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')
    print(overall.to_string(index=False))
    print(stages.to_string(index=False))
    print(f'Saved to {out}')


if __name__=='__main__': main()
