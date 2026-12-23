"""Evaluate saved D and YOLO26n weights on the same CSV validation/test data.

No training, no modification of data or model files, no tuning on test.
Run in the project root using an environment with PyTorch and Ultralytics.
"""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import math
import platform
import random
import statistics
import subprocess
import sys
import time

import numpy as np

MIB = 2 ** 20
IOUS = np.linspace(.50, .95, 10)
COORDS = ['xmin', 'ymin', 'xmax', 'ymax']


def parse():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root', type=Path, default=Path('dataset'))
    p.add_argument('--d-checkpoint', type=Path, default=Path('results/D_exp43/best_model.pth'))
    p.add_argument('--yolo-checkpoint', type=Path,
                   default=Path('runs/detect/results/yolo26n_scratch/weights/best.pt'))
    p.add_argument('--output', type=Path, default=Path('results/final_comparison'))
    p.add_argument('--devices', nargs='+', choices=['cpu','cuda'], default=['cuda','cpu'])
    p.add_argument('--eval-device', choices=['cpu','cuda'], default='cuda')
    p.add_argument('--threads', type=int, default=6)
    p.add_argument('--benchmark-images', type=int, default=30)
    p.add_argument('--warmup', type=int, default=5)
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--visualize', type=int, default=8)
    p.add_argument('--d-score', type=float, default=.70)
    p.add_argument('--d-nms', type=float, default=.45)
    p.add_argument('--d-top-k', type=int, default=100)
    p.add_argument('--yolo-score', type=float, default=.349)
    p.add_argument('--yolo-nms', type=float, default=.70)
    p.add_argument('--yolo-max-det', type=int, default=300)
    p.add_argument('--ap-min-score', type=float, default=.001,
                   help='Common lower confidence cutoff for AP calculation')
    p.add_argument('--_model', choices=['D','YOLO26n'], help=argparse.SUPPRESS)
    p.add_argument('--_device', choices=['cpu','cuda'], help=argparse.SUPPRESS)
    a = p.parse_args()
    if a.eval_device not in a.devices or len(set(a.devices)) != len(a.devices):
        p.error('Unique devices, including eval-device, required')
    if min(a.threads,a.benchmark_images,a.d_top_k,a.yolo_max_det) < 1:
        p.error('Positive threads/images/candidate limits required')
    if min(a.warmup,a.visualize) < 0:
        p.error('Nonnegative warmup/visualize required')
    if not 0 <= a.ap_min_score <= min(a.d_score,a.yolo_score) <= 1 or max(a.d_score,a.yolo_score)>1:
        p.error('Invalid confidence thresholds')
    if not all(0<=x<=1 for x in (a.d_nms,a.yolo_nms)):
        p.error('Invalid NMS threshold')
    for k in ('root','d_checkpoint','yolo_checkpoint','output'):
        setattr(a,k,getattr(a,k).resolve())
    return a


def digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda:f.read(1024*1024),b''):
            h.update(b)
    return h.hexdigest()


def json_out(path,data):
    path.write_text(json.dumps(data,ensure_ascii=False,indent=2,allow_nan=False)+'\n',
                    encoding='utf-8')


def csv_out(path,rows,fields=None):
    if fields is None:
        fields = list(rows[0])
    with path.open('w',newline='',encoding='utf-8-sig') as f:
        w=csv.DictWriter(f,fieldnames=fields)
        w.writeheader();w.writerows(rows)


def iou_matrix(boxes, truth):
    if not len(boxes) or not len(truth):
        return np.zeros((len(boxes),len(truth)),dtype=np.float64)
    left=np.maximum(boxes[:,None,:2],truth[None,:,:2])
    right=np.minimum(boxes[:,None,2:],truth[None,:,2:])
    inter=np.maximum(right-left,0).prod(axis=2)
    a=np.maximum(boxes[:,2:]-boxes[:,:2],0).prod(axis=1)
    b=np.maximum(truth[:,2:]-truth[:,:2],0).prod(axis=1)
    return inter/np.maximum(a[:,None]+b[None,:]-inter,1e-12)


def match_boxes(boxes,scores,truth):
    # Stable descending score; independently for each matching threshold.
    order=np.argsort(-scores,kind='stable')
    boxes=boxes[order]; scores=scores[order]
    overlaps=iou_matrix(boxes,truth)
    flags=np.zeros((len(IOUS),len(scores)),dtype=np.int8)
    matched_ids=np.full(len(scores),-1,dtype=int)
    for k,th in enumerate(IOUS):
        used=np.zeros(len(truth),dtype=bool)
        for i,row in enumerate(overlaps):
            if not len(truth) or used.all():
                break
            eligible=np.where(used,-1,row)
            j=int(eligible.argmax())
            if eligible[j]>=th:
                flags[k,i]=1;used[j]=True
                if k==0: matched_ids[i]=j
    return boxes,scores,flags,matched_ids


def ap101(flags,gt):
    if gt==0:
        return None
    if not len(flags):
        return 0.0
    c=np.cumsum(flags,dtype=np.float64)
    r=c/gt
    p=c/np.arange(1,len(c)+1)
    env=np.maximum.accumulate(p[::-1])[::-1]
    inds=np.searchsorted(r,np.linspace(0,1,101),side='left')
    return float(np.append(env,0)[inds].mean())


def summarize(scores,flags,gt,threshold):
    order=np.argsort(-scores,kind='stable')
    scores=scores[order];flags=flags[:,order]
    chosen=scores>=threshold
    tp=int(flags[0,chosen].sum()); fp=int(chosen.sum())-tp; fn=gt-tp
    p=tp/max(tp+fp,1);r=tp/max(gt,1)
    aps=[ap101(row,gt) for row in flags]
    return dict(gt=int(gt),tp=tp,fp=fp,fn=int(fn),precision=p,recall=r,
                f1=2*p*r/max(p+r,1e-12),ap50=aps[0],ap75=aps[5],
                ap50_95=float(np.mean(aps)) if gt else None,score_threshold=threshold)


def load_data(root):
    import pandas as pd
    images=pd.read_csv(root/'images.csv',dtype={'image_id':str},keep_default_na=False)
    ann=pd.read_csv(root/'annotations.csv',dtype={'image_id':str})
    if images.image_id.duplicated().any() or images.path.duplicated().any():
        raise ValueError('Duplicate IDs or paths in images.csv')
    if not set(ann.image_id)<=set(images.image_id):
        raise ValueError('Orphan annotations')
    if not set(images.split)<= {'train','val','test'}:
        raise ValueError('Unexpected split in images.csv')
    gt={str(k):g[COORDS].to_numpy(dtype=np.float64)
        for k,g in ann.groupby('image_id',sort=False)}
    for k,b in gt.items():
        if not np.isfinite(b).all() or np.any(b[:,2:]<=b[:,:2]):
            raise ValueError(f'Invalid ground truth: {k}')
    result={}
    for split in ('val','test'):
        result[split]=[]
        for row in images[images.split==split].to_dict('records'):
            iid=row['image_id']
            path=root/row['path']
            if not path.is_file():
                raise FileNotFoundError(path)
            truth=gt.get(iid,np.empty((0,4),dtype=np.float64))
            result[split].append(dict(image_id=iid,path=path,
                                      source=row.get('source','unknown'),truth=truth))
        if not result[split]:
            raise ValueError(f'Empty {split}')
    return result


def ram_peak():
    if sys.platform=='win32':
        import psutil
        return psutil.Process().memory_info().peak_wset/MIB
    import resource
    v=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return v/MIB if sys.platform=='darwin' else v/1024


class Predictor:
    def __init__(self,a):
        import torch
        self.torch=torch; self.a=a;self.kind=a._model
        self.device=torch.device(a._device)
        if self.device.type=='cuda' and not torch.cuda.is_available():
            raise RuntimeError('CUDA is unavailable in this environment')
        torch.set_num_threads(a.threads)
        self.image_size=512;self.stride=8
        self.threshold=a.d_score if self.kind=='D' else a.yolo_score
        if self.kind=='D':
            from train import build_model,model_geometry
            from src.decoder import decode_predictions
            from src.transform import to_tensor
            self.decode=decode_predictions;self.to_tensor=to_tensor
            ckpt=torch.load(a.d_checkpoint,map_location='cpu',weights_only=True)
            s=ckpt['settings']
            self.image_size,_,self.stride=model_geometry(s)
            self.model=build_model(s)
            self.model.load_state_dict(ckpt['model_state'],strict=True)
            self.params=sum(x.numel() for x in self.model.parameters())
            self.model=self.model.to(self.device).eval()
            self.version=None
        else:
            import ultralytics
            from ultralytics import YOLO
            self.version=ultralytics.__version__
            self.model=YOLO(str(a.yolo_checkpoint),task='detect')
            if len(self.model.names)!=1:
                raise ValueError('YOLO checkpoint must have exactly one class')
            self.params=sum(x.numel() for x in self.model.model.parameters())
        self.sync()

    def sync(self):
        if self.device.type=='cuda':
            self.torch.cuda.synchronize(self.device)

    def predict(self,path,threshold):
        from PIL import Image
        torch=self.torch;a=self.a
        self.sync();t0=time.perf_counter()
        with Image.open(path) as im:
            image=im.convert('RGB')
        if image.size!=(self.image_size,self.image_size):
            raise ValueError(f'Unexpected image size: {path} {image.size}')
        with torch.inference_mode():
            if self.kind=='D':
                x=self.to_tensor(image).unsqueeze(0).to(self.device)
                self.sync();t1=time.perf_counter()
                logits=self.model(x)
                self.sync();t2=time.perf_counter()
                out=self.decode(logits.detach().float().cpu(),score_threshold=threshold,
                                nms_threshold=a.d_nms,top_k=a.d_top_k,
                                image_size=self.image_size,stride=self.stride)[0]
                boxes=out['boxes'].cpu().numpy();scores=out['scores'].cpu().numpy()
                self.sync();t3=time.perf_counter()
                times=dict(preprocess_ms=(t1-t0)*1000,forward_ms=(t2-t1)*1000,
                           postprocess_ms=(t3-t2)*1000,full_ms=(t3-t0)*1000)
            else:
                # Ultralytics accepts a uint8 BGR numpy image. Load the same RGB
                # file with PIL for both predictors; convert channel order here.
                bgr=np.asarray(image)[:,:,::-1].copy()
                t1=time.perf_counter()
                res=self.model.predict(source=bgr,imgsz=self.image_size,
                     conf=threshold,iou=a.yolo_nms,max_det=a.yolo_max_det,
                     nms=True,device=0 if self.device.type=='cuda' else 'cpu',
                     rect=False,verbose=False,save=False,stream=False)[0]
                boxes=res.boxes.xyxy.detach().cpu().numpy()
                scores=res.boxes.conf.detach().cpu().numpy()
                if not (res.boxes.cls.detach().cpu().numpy()==0).all():
                    raise ValueError('Unexpected YOLO predicted class')
                self.sync();t3=time.perf_counter()
                times=dict(preprocess_ms=(t1-t0)*1000+float(res.speed['preprocess']),
                           forward_ms=float(res.speed['inference']),
                           postprocess_ms=float(res.speed['postprocess']),
                           full_ms=(t3-t0)*1000)
        boxes=np.asarray(boxes,dtype=np.float64).reshape(-1,4)
        scores=np.asarray(scores,dtype=np.float64)
        if len(boxes)!=len(scores) or not np.isfinite(boxes).all() or not np.isfinite(scores).all():
            raise ValueError(f'Invalid predictions: {path}')
        good=np.all(boxes[:,2:]>boxes[:,:2],axis=1)
        return boxes[good],scores[good],times


def draw(path,out,truth,boxes,scores,flags):
    from PIL import Image,ImageDraw
    with Image.open(path) as f:
        image=f.convert('RGB')
    d=ImageDraw.Draw(image)
    for b in truth:
        d.rectangle(tuple(b),outline='#19e66c',width=3)
    for b,score,tp in zip(boxes,scores,flags):
        color='#FFD34D' if tp else '#FF4040'
        d.rectangle(tuple(b),outline=color,width=2)
        d.text((b[0]+2,max(0,b[1]-12)),f'{score:.2f}',fill=color,stroke_width=1,stroke_fill='black')
    image.save(out)


def evaluate(a,predictor,data,split,dest):
    samples=data[split];n=len(samples);threshold=predictor.threshold
    vis=set(random.Random(a.seed).sample(range(n),min(a.visualize,n))) if split=='test' else set()
    if vis: (dest/'examples').mkdir()
    all_scores=[];all_flags=[];rows=[];pred_rows=[];image_tp=image_fp=image_fn=image_tn=0
    for i,sample in enumerate(samples):
        truth=sample['truth']; iid=sample['image_id']
        if np.any(truth<-.01) or np.any(truth>predictor.image_size+.01):
            raise ValueError(f'Ground-truth coordinates outside image: {iid}')
        boxes,scores,_=predictor.predict(sample['path'],a.ap_min_score)
        boxes,scores,flags,_=match_boxes(boxes,scores,truth)
        all_scores.append(scores);all_flags.append(flags)
        selected=scores>=threshold
        tp=int(flags[0,selected].sum());fp=int(selected.sum())-tp;fn=len(truth)-tp
        rows.append(dict(image_id=iid,source=sample['source'],gt=len(truth),tp=tp,fp=fp,fn=fn))
        for b,sc,match in zip(boxes,scores,flags[0]):
            pred_rows.append(dict(image_id=iid,xmin=b[0],ymin=b[1],xmax=b[2],ymax=b[3],
                                  score=sc,tp_iou50=int(match),selected=int(sc>=threshold)))
        actual=bool(len(truth)); detected=bool(selected.any())
        image_tp+=int(actual and detected);image_fp+=int(not actual and detected)
        image_fn+=int(actual and not detected);image_tn+=int(not actual and not detected)
        if i in vis:
            draw(sample['path'],dest/'examples'/f'{i:03d}.png',truth,boxes[selected],
                 scores[selected],flags[0,selected])
        if (i+1)%50==0 or i+1==n:
            print(f'{predictor.kind} {split}: {i+1}/{n}',flush=True)
    total=summarize(np.concatenate(all_scores),np.concatenate(all_flags,axis=1),
                    sum(r['gt'] for r in rows),threshold)
    neg=[r for r in rows if r['gt']==0]
    total.update(model=predictor.kind,split=split,images=n,
                 negative_images=len(neg),fp_per_negative_image=sum(r['fp'] for r in neg)/len(neg) if neg else None,
                 image_tp=image_tp,image_fp=image_fp,image_fn=image_fn,image_tn=image_tn,
                 image_accuracy=(image_tp+image_tn)/n,
                 image_macro_f1=None if not neg else .5*(
                    2*image_tp/max(2*image_tp+image_fp+image_fn,1)+
                    2*image_tn/max(2*image_tn+image_fp+image_fn,1)))
    csv_out(dest/'per_image.csv',rows)
    csv_out(dest/'predictions.csv',pred_rows,
            ['image_id','xmin','ymin','xmax','ymax','score','tp_iou50','selected'])
    json_out(dest/'metrics.json',total)
    return total


def latency(a,predictor,data,dest):
    samples=data['val']
    subset=random.Random(a.seed).sample(samples,min(a.benchmark_images,len(samples)))
    for i in range(a.warmup):
        predictor.predict(subset[i%len(subset)]['path'],predictor.threshold)
    torch=predictor.torch
    if predictor.device.type=='cuda':
        torch.cuda.reset_peak_memory_stats(predictor.device)
    rows=[]
    for s in subset:
        _,_,times=predictor.predict(s['path'],predictor.threshold)
        rows.append(dict(image_id=s['image_id'],**times))
    csv_out(dest/'latency_images.csv',rows)
    result=dict(model=predictor.kind,device=str(predictor.device),
                parameters=predictor.params,images=len(rows),batch_size=1,
                score_threshold=predictor.threshold,
                mean_preprocess_ms=statistics.mean(r['preprocess_ms'] for r in rows),
                mean_forward_ms=statistics.mean(r['forward_ms'] for r in rows),
                mean_postprocess_ms=statistics.mean(r['postprocess_ms'] for r in rows),
                mean_full_ms=statistics.mean(r['full_ms'] for r in rows),
                median_full_ms=statistics.median(r['full_ms'] for r in rows),
                p95_full_ms=sorted(r['full_ms'] for r in rows)[math.ceil(.95*len(rows))-1],
                ram_peak_process_mib=ram_peak(),
                vram_allocated_mib=torch.cuda.max_memory_allocated(predictor.device)/MIB if predictor.device.type=='cuda' else None,
                vram_reserved_mib=torch.cuda.max_memory_reserved(predictor.device)/MIB if predictor.device.type=='cuda' else None)
    result['fps']=1000/result['mean_full_ms']
    json_out(dest/'latency.json',result)
    return result


def child(a):
    data=load_data(a.root)
    dest=a.output/f'{a._model}_{a._device}'
    dest.mkdir(exist_ok=False)
    predictor=Predictor(a)
    if predictor.image_size!=512:
        raise ValueError('Expected D/512 checkpoint')
    # Benchmark first, before keeping any metric arrays or reading the test set.
    latency(a,predictor,data,dest)
    if a._device==a.eval_device:
        for split in ('val','test'):
            d=dest/split;d.mkdir()
            evaluate(a,predictor,data,split,d)
    torch=predictor.torch
    json_out(dest/'environment.json',dict(
        system=platform.platform(),processor=platform.processor(),python=platform.python_version(),
        torch=str(torch.__version__),ultralytics=predictor.version,threads=a.threads,
        gpu=torch.cuda.get_device_name(predictor.device) if predictor.device.type=='cuda' else None,
        device=str(predictor.device),checkpoint=str(a.d_checkpoint if a._model=='D' else a.yolo_checkpoint),
        checkpoint_sha256=digest(a.d_checkpoint if a._model=='D' else a.yolo_checkpoint),
        model_parameters=predictor.params))
    print(f'Finished {a._model}/{a._device}',flush=True)


def parent(a):
    for f in (a.d_checkpoint,a.yolo_checkpoint,a.root/'images.csv',a.root/'annotations.csv'):
        if not f.is_file(): raise FileNotFoundError(f)
    data=load_data(a.root)
    a.output.mkdir(parents=True,exist_ok=False)
    json_out(a.output/'protocol.json',dict(
        root=str(a.root),images_csv_sha256=digest(a.root/'images.csv'),
        annotations_csv_sha256=digest(a.root/'annotations.csv'),
        models={'D':{'path':str(a.d_checkpoint),'score':a.d_score,'nms':a.d_nms,'top_k_pre_nms':a.d_top_k},
                'YOLO26n':{'path':str(a.yolo_checkpoint),'score':a.yolo_score,'nms':a.yolo_nms,'max_det_post_nms':a.yolo_max_det,'nms_head':'one-to-many'}},
        eval_device=a.eval_device,devices=a.devices,threads=a.threads,
        ap_min_score=a.ap_min_score,ap_method='101-point interpolated precision envelope; greedy score-descending one-to-one matching',
        ap_ious=[round(float(t),2) for t in IOUS],operating_iou=.5,
        split_counts={k:{'images':len(v),'gt':sum(len(s['truth']) for s in v)} for k,v in data.items()},
        latency='same deterministic validation images, batch 1, FP32, warmup; wall time starts before disk read, ends with CPU boxes/scores; YOLO forward from Results.speed; excludes metrics and drawing',
        note='Different native candidate filters and NMS settings; AP is over retained candidates; no threshold tuning on test.',
        seed=a.seed,warmup=a.warmup,benchmark_images=a.benchmark_images))
    # Preserve the run arguments verbatim when spawning isolated processes.
    base=[sys.executable,str(Path(__file__).resolve()),*sys.argv[1:]]
    summaries=[];latencies=[]
    for device in a.devices:
        for model in ('D','YOLO26n'):
            subprocess.run(base+['--_model',model,'--_device',device],check=True)
            dest=a.output/f'{model}_{device}'
            latencies.append(json.loads((dest/'latency.json').read_text(encoding='utf-8')))
            csv_out(a.output/'latency_comparison.csv',latencies)
            if device==a.eval_device:
                summaries.extend(json.loads((dest/split/'metrics.json').read_text(encoding='utf-8'))
                                 for split in ('val','test'))
                csv_out(a.output/'quality_comparison.csv',summaries)
    print(f'All results: {a.output}',flush=True)


if __name__=='__main__':
    args=parse()
    if args._model:
        child(args)
    else:
        parent(args)
