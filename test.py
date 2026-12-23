"""Offline experiment report for the mobile robot detector. No training or inference."""
import argparse
import json
from pathlib import Path
import math
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

RATES = {'ap50','precision','recall','f1','oracle_recall50','oracle_recall75','center_pass_rate','actual_recall50','best_any_cell_recall50','topk_rate','nms_survival_rate','center_usable_rate'}
CORE = ['ap50','precision','recall','f1','tp','fp','fn','fp_per_image']
ORACLE = ['mean_iou','oracle_recall50','oracle_recall75','center_pass_rate','topk_rate','nms_survival_rate','center_usable_rate','best_any_cell_recall50','actual_recall50']
ERR = ['fp_duplicate','fp_partial_overlap','fp_low_overlap']
LABEL = {'ap50':'AP50','precision':'Precision','recall':'Recall','f1':'F1','mean_iou':'Mean IoU','oracle_recall50':'Oracle R50','oracle_recall75':'Oracle R75','center_pass_rate':'Центр ≥ порога','actual_recall50':'Recall фактическая','best_any_cell_recall50':'Лучшая ячейка R50','topk_rate':'Центр в Top K','nms_survival_rate':'Центр после NMS','center_usable_rate':'Пригодный центр','fp_per_image':'FP / изображение','fp_duplicate':'Дубли','fp_partial_overlap':'Частичное IoU','fp_low_overlap':'Слабое IoU'}

def read_csv(path):
    if not path.is_file(): return None
    return pd.read_csv(path, dtype={'image_id':str})

def read_json(path):
    if not path.is_file(): return None
    return json.loads(path.read_text(encoding='utf-8-sig'))

def required(df, columns, name):
    absent=set(columns)-set(df.columns)
    if absent: raise ValueError(f'{name}: missing columns {sorted(absent)}')

def finite(v):
    return v is not None and pd.notna(v) and math.isfinite(float(v))

def fmt(v,k=''):
    if not finite(v): return '—'
    if k in RATES: return f'{100*float(v):.2f}%'
    if k in ('tp','fp','fn','gt','images','objects','parameters','epoch','best_epoch','epochs','fp_duplicate','fp_partial_overlap','fp_low_overlap','conv_layers','image_size','grid_size'): return str(int(v))
    return f'{float(v):.3f}'

def table(headers, rows):
    return '\n'.join(['| '+' | '.join(map(str,headers))+' |','| '+' | '.join(['---']*len(headers))+' |']+['| '+' | '.join(map(str,r))+' |' for r in rows])

def clean_json(v):
    if isinstance(v, dict): return {str(k):clean_json(x) for k,x in v.items()}
    if isinstance(v, (list,tuple)): return [clean_json(x) for x in v]
    if isinstance(v, (np.integer,)): return int(v)
    if isinstance(v, (float,np.floating)): return float(v) if math.isfinite(v) else None
    if isinstance(v, (np.bool_,)): return bool(v)
    return v

def ap101(scores, flags, gt):
    if not gt: return np.nan
    order=np.argsort(-np.asarray(scores),kind='stable')
    if not len(order): return 0.
    tp=np.cumsum(np.asarray(flags)[order]); r=tp/gt; p=tp/np.arange(1,len(tp)+1)
    env=np.maximum.accumulate(p[::-1])[::-1]
    return float(np.append(env,0)[np.searchsorted(r,np.linspace(0,1,101))].mean())

def load_run(results, exp, modes, vis, loc, audit):
    run={'exp':exp,'history':{},'settings':{},'notes':[], 'training':{}}
    for m in modes:
        folder=results/f'{m}_exp{exp}'
        h=read_csv(folder/'history.csv'); s=read_json(folder/'settings.json')
        if s: run['settings'][m]=s
        if h is None:
            run['notes'].append(f'{m}: история обучения отсутствует ({folder.name}).'); continue
        required(h,['epoch','train_loss','val_loss','val_ap50'],'history.csv')
        if h.empty or h['epoch'].duplicated().any(): raise ValueError(f'{folder}: empty or duplicate epochs')
        h=h.sort_values('epoch'); run['history'][m]=h
        valid=h.dropna(subset=['val_ap50','val_loss'])
        if valid.empty: raise ValueError(f'{folder}: no valid AP50/loss')
        best=valid.sort_values(['val_ap50','val_loss','epoch'],ascending=[False,True,True]).iloc[0]
        last=h.iloc[-1]; minval=h.loc[h.val_loss.idxmin()]
        row={'epochs':len(h),'best_epoch':int(best.epoch),'min_val_epoch':int(minval.epoch),'min_val_loss':float(minval.val_loss),'last_val_loss':float(last.val_loss),'last_train_loss':float(last.train_loss),'best_ap50':float(best.val_ap50)}
        for k in ('precision','recall','f1','tp','fp','fn','gt'):
            if 'val_'+k in best: row['best_'+k]=best['val_'+k]
        if {'train_seconds','val_seconds'}<=set(h): row['minutes']=float((h.train_seconds+h.val_seconds).sum()/60)
        if s:
            for k in ('parameters','conv_layers','image_size','grid_size','device','amp','optimizer'):
                if k in s: row[k]=s[k]
        for split in ('train','val'):
            for kind in ('allocated','reserved'):
                k=f'{split}_peak_cuda_{kind}_mib'
                if k in h and h[k].notna().any(): row[k]=float(h[k].max())
        if s and len(h)<s.get('epochs',len(h)): run['notes'].append(f'{m}: выполнено {len(h)} из {s["epochs"]} эпох (ранняя остановка или неполный запуск).')
        run['training'][m]=row
    run['vis_meta']=read_json(vis/'visualization_settings.json')
    run['loc_meta']=read_json(loc/'summary.json')
    run['audit']=read_json(audit/'summary.json') if audit else None
    summary=read_json(vis/'summary.json') or {}
    run['summary']={m:summary[m] for m in modes if m in summary}
    for name,folder in [('statistics',vis),('predictions',vis),('thresholds',vis),('by_model',loc),('by_size',loc),('by_source',loc),('by_source_size',loc),('objects',loc)]:
        df=read_csv(folder/(name+'.csv'))
        if df is not None:
            required(df,['mode'],name); df=df[df['mode'].isin(modes)].copy()
            if 'scope' in df: df=df[df.scope=='all'].copy()
        run[name]=df
    for name in ['summary','thresholds','statistics','by_model','by_size','by_source']:
        x=run[name]
        if x is None or len(x)==0: run['notes'].append(f'Нет данных: {name}.')
    if run['vis_meta'] and not run['vis_meta'].get('complete_validation',False): run['notes'].append('Визуализация охватывает не всю валидационную выборку.')
    if run['loc_meta'] and not run['loc_meta'].get('complete_validation',False): run['notes'].append('Диагностика локализации охватывает не всю валидационную выборку.')
    if run['vis_meta'] and run['loc_meta']:
        for k in ['score_threshold','nms_threshold','top_k']:
            v=run['vis_meta'].get('args',{}).get(k); l=run['loc_meta'].get(k)
            if v is not None and l is not None and v!=l: run['notes'].append(f'Несовпадение параметра {k}: визуализация {v}, локализация {l}.')
        if run['vis_meta'].get('checkpoints')!=run['loc_meta'].get('checkpoints'): run['notes'].append('Метаданные контрольных точек визуализации и локализации отличаются.')
    if run['statistics'] is not None:
        st=run['statistics']; required(st,['image_id','mode','source','gt','tp','fp','fn'],'statistics')
        if st.duplicated(['mode','image_id']).any(): raise ValueError('statistics: duplicate image/model rows')
        for m,g in st.groupby('mode'):
            for k in ['gt','tp','fp','fn']:
                if m in run['summary'] and int(g[k].sum())!=run['summary'][m][k]: run['notes'].append(f'{m}: несогласованность summary и statistics: {k}.')
        source=[]
        pred=run['predictions']
        if pred is not None: required(pred,['mode','source','score','tp'],'predictions')
        for (m,src),g in st.groupby(['mode','source']):
            tp,fp,fn,gt=(int(g[k].sum()) for k in ['tp','fp','fn','gt'])
            row=dict(mode=m,source=src,images=len(g),gt=gt,tp=tp,fp=fp,fn=fn,fp_per_image=fp/len(g),precision=tp/max(tp+fp,1),recall=tp/gt if gt else np.nan,f1=2*tp/(2*tp+fp+fn) if gt else np.nan,ap50=np.nan)
            if pred is not None and gt:
                sub=pred[(pred['mode']==m)&(pred.source==src)]
                row['ap50']=ap101(sub.score,sub.tp,gt)
            source.append(row)
        run['source_metrics']=pd.DataFrame(source)
    else: run['source_metrics']=None
    if run['by_model'] is not None:
        for _,r in run['by_model'].iterrows():
            m=r['mode']; s=run['summary'].get(m,{})
            if s and (r['objects']!=s['gt'] or abs(r['actual_recall50']-s['recall'])>1e-8): run['notes'].append(f'{m}: локализация и визуализация не совпадают по GT/Recall.')
    for m,s in run['summary'].items():
        if m in run['training'] and finite(s.get('ap50')) and abs(s['ap50']-run['training'][m]['best_ap50'])>1e-6:
            run['notes'].append(f'{m}: AP50 оценки отличается от лучшей эпохи; проверь выборку, веса и постобработку (при переоценке на новых данных это ожидаемо).')
    if not run['vis_meta'] and run['summary']: run['notes'].append('Нет visualization_settings.json: полнота выборки и параметры оценки не подтверждены метаданными.')
    if not run['loc_meta'] and run['by_model'] is not None: run['notes'].append('Нет метаданных локализации: соответствие кэша эксперименту требует проверки.')
    return run

def geometry_for(run, mode):
    """Evaluation geometry first; refuse inconsistent metadata rather than guessing."""
    sizes=[]
    for meta in (run.get('vis_meta'),run.get('loc_meta'),run.get('settings',{}).get(mode)):
        if meta and meta.get('image_size') is not None:
            sizes.append(meta['image_size'])
    if not sizes or any(not finite(x) or float(x)<=0 for x in sizes) or len(set(sizes))!=1:
        return None
    return float(sizes[0])


def validation_comparison(a,b,pairs=None):
    # Compare every selected pair, including negative images and box multiplicity.
    # Across resolutions allow one pixel of rounding in 320-equivalent coordinates.
    if pairs is None:
        pairs={m:m for m in a.get('summary',{}) if m in b.get('summary',{})}
    if not pairs: return 'unknown'
    stcols=['image_id','source','gt']
    coords=['gt_xmin','gt_ymin','gt_xmax','gt_ymax']
    cols=['image_id','source',*coords]
    normalized=False
    for current,baseline in pairs.items():
        sizes=(geometry_for(a,current),geometry_for(b,baseline))
        if None in sizes: return 'unknown'
        for key,fields in [('statistics',stcols),('objects',cols)]:
            x,y=a[key],b[key]
            if x is None or y is None or not set(fields+['mode'])<=set(x) or not set(fields+['mode'])<=set(y): return 'unknown'
            x=x.loc[x['mode']==current,fields].copy()
            y=y.loc[y['mode']==baseline,fields].copy()
            if x.empty or y.empty: return 'unknown'
            if len(x)!=len(y): return 'different'
            if key=='objects' and sizes[0]!=sizes[1]:
                normalized=True
                x[coords]=x[coords].astype(float)*320/sizes[0]
                y[coords]=y[coords].astype(float)*320/sizes[1]
                x=x.sort_values(cols).reset_index(drop=True); y=y.sort_values(cols).reset_index(drop=True)
                if not x[['image_id','source']].equals(y[['image_id','source']]): return 'different'
                if not np.allclose(x[coords],y[coords],rtol=0,atol=1.0): return 'different'
            else:
                x=x.sort_values(fields).reset_index(drop=True); y=y.sort_values(fields).reset_index(drop=True)
                if not x.equals(y): return 'different'
    return 'same_ids_boxes_normalized' if normalized else 'same_ids_boxes'


def plots(run, base, out, modes):
    plt.rcParams.update({'font.size':10,'axes.grid':True,'grid.alpha':.22,'figure.dpi':140})
    files=[]
    def save(name,title,xlabel='',ylabel=''):
        plt.title(title); plt.xlabel(xlabel); plt.ylabel(ylabel)
        handles,labels=plt.gca().get_legend_handles_labels()
        if handles: plt.legend(fontsize=8)
        plt.tight_layout(); p=out/(name+'.png'); plt.savefig(p,bbox_inches='tight'); plt.close(); files.append(p.name)
    runs=[run]+([base] if base else [])
    for metric in ['loss','object','offset','size']:
        plt.figure(figsize=(9,4.6)); has=False
        for rr in runs:
            for m,h in rr['history'].items():
                for split,ls in [('train','-'),('val','--')]:
                    k=f'{split}_{metric}'
                    if k in h: plt.plot(h.epoch,h[k],ls,label=f'{m}/{rr["exp"]} {split}'); has=True
        if has: save('loss_'+metric,'Функция потерь: '+metric,'Эпоха','Loss')
        else: plt.close()
    for metric in ['ap50','precision','recall','f1']:
        plt.figure(figsize=(8,4.4)); has=False
        for rr in runs:
            for m,h in rr['history'].items():
                if 'val_'+metric in h: plt.plot(h.epoch,100*h['val_'+metric],label=f'{m}/{rr["exp"]}'); has=True
        if has: save('history_'+metric,LABEL[metric]+' по эпохам','Эпоха','%')
        else: plt.close()
    for metric in ['precision','recall','f1']:
        plt.figure(figsize=(8,4.4)); has=False
        for rr in runs:
            d=rr['thresholds']
            if d is None: continue
            for m,g in d.groupby('mode'):
                g=g.sort_values('score_threshold'); plt.plot(g.score_threshold,100*g[metric],'.-',label=f'{m}/{rr["exp"]}'); has=True
        if has: save('threshold_'+metric,LABEL[metric]+' от порога','Порог уверенности','%')
        else: plt.close()
    plt.figure(figsize=(7,5)); has=False
    for rr in runs:
        d=rr['thresholds']
        if d is None: continue
        for m,g in d.groupby('mode'):
            g=g.sort_values('recall'); plt.plot(100*g.recall,100*g.precision,'.-',label=f'{m}/{rr["exp"]}'); has=True
    if has: save('pr_sampled','Precision–Recall (исследованные пороги)','Recall, %','Precision, %')
    else: plt.close()
    def bars(name, key, group, metric, title):
        parts=[]
        for rr in runs:
            d=rr[key]
            if d is None or d.empty or metric not in d: continue
            q=d[[group,'mode',metric]].copy(); q['series']=q['mode']+'/'+rr['exp']; parts.append(q)
        if not parts: return
        d=pd.concat(parts).pivot(index=group,columns='series',values=metric)
        if metric in RATES: d=d*100
        if not d.notna().any().any(): return
        ax=d.plot.bar(figsize=(max(8,len(d)*1.5),4.8),rot=20); ax.set_xlabel(''); save(name,title,'','%' if metric in RATES else metric)
    for m in ['ap50','recall','fp_per_image']: bars('source_'+m,'source_metrics','source',m,LABEL[m]+' по источникам')
    for m in ['oracle_recall50','center_pass_rate','actual_recall50','mean_iou']: bars('size_'+m,'by_size','size_bin',m,LABEL[m]+' по размерам (экв. 320 px)')
    for m in ['oracle_recall50','center_pass_rate']: bars('oracle_source_'+m,'by_source','source',m,LABEL[m]+' по источникам')
    for metric,title in [('seconds','Время этапа, с'),('peak_cuda_allocated_mib','Пик выделенной CUDA-памяти, МиБ'),('peak_cuda_reserved_mib','Пик зарезервированной CUDA-памяти, МиБ')]:
        plt.figure(figsize=(8,4.4)); has=False
        for rr in runs:
            for m,h in rr['history'].items():
                for split,ls in [('train','-'),('val','--')]:
                    k=f'{split}_{metric}'
                    if k in h and h[k].notna().any():
                        plt.plot(h.epoch,h[k],ls,label=f'{m}/{rr["exp"]} {split}'); has=True
        if has: save('resource_'+metric,title,'Эпоха',title)
        else: plt.close()
    rows=[]
    for rr in runs:
        for m,s in rr['summary'].items():
            if all(k in s for k in ERR): rows.append({'model':m+'/'+rr['exp'],**{k:s[k] for k in ERR}})
    if rows:
        pd.DataFrame(rows).set_index('model')[ERR].rename(columns=LABEL).plot.bar(stacked=True,figsize=(8,4.5),rot=0)
        save('fp_types','Типы ложных обнаружений','','Количество')
    return files

# Agreed quality scale v1. Scores use the common operating point (0.5).
QUALITY_TARGETS = {
    'version': '1.0', 'score_threshold': 0.5, 'iou_threshold': 0.5,
    'criteria': {
        'ap50': {'target': 0.70, 'weight': 0.25, 'direction': 'max'},
        'precision': {'target': 0.85, 'weight': 0.20, 'direction': 'max'},
        'recall': {'target': 0.85, 'weight': 0.20, 'direction': 'max'},
        'mean_iou': {'target': 0.75, 'weight': 0.10, 'direction': 'max'},
        'custom_ap50': {'target': 0.65, 'weight': 0.20, 'direction': 'max'},
        'negative_fp_per_image': {'target': 0.10, 'weight': 0.05, 'direction': 'min'},
    }
}
QUALITY_LABELS = ['AP50', 'Precision', 'Recall', 'Mean IoU', 'Custom AP50', 'FP/negative']

def quality_score(run, modes):
    rows, totals, warnings = [], {}, []
    for m in modes:
        s = run['summary'].get(m, {})
        v = {k:s.get(k) for k in ('ap50','precision','recall')}
        loc = run['by_model']; src = run['source_metrics']; st = run['statistics']
        l = loc[loc['mode']==m] if loc is not None else pd.DataFrame()
        v['mean_iou'] = l.iloc[0]['mean_iou'] if len(l)==1 else None
        c = src[(src['mode']==m)&(src['source']=='custom')] if src is not None else pd.DataFrame()
        v['custom_ap50'] = c.iloc[0]['ap50'] if len(c)==1 else None
        g = st[st['mode']==m] if st is not None else pd.DataFrame()
        neg = g[g['gt']==0] if len(g) else pd.DataFrame()
        v['negative_fp_per_image'] = float(neg['fp'].sum()/len(neg)) if len(neg) else None
        # Precision/Recall and background FP must come from the same fixed threshold.
        t = run['vis_meta'].get('args',{}).get('score_threshold') if run['vis_meta'] else None
        d = run['thresholds']
        if t is None and d is not None:
            h=d[(d['mode']==m)&np.isclose(d['score_threshold'],0.5)]
            if len(h)==1 and all(k in s and k in h and int(h.iloc[0][k])==s[k] for k in ('tp','fp','fn','gt')):
                t=0.5
        if t is None or not math.isclose(float(t),0.5):
            warnings.append(f'{m}/exp{run["exp"]}: порог 0,5 не подтверждён; итог Q не рассчитан.')
            for k in ('precision','recall','negative_fp_per_image'): v[k]=None
        if len(g) and (not s or any(int(g[k].sum())!=s.get(k) for k in ('gt','tp','fp','fn'))):
            warnings.append(f'{m}/exp{run["exp"]}: статистика не совпадает с summary; Q не рассчитан.')
            v['negative_fp_per_image']=None
        if len(l)==1 and s and (l.iloc[0]['objects']!=s.get('gt') or not math.isclose(float(l.iloc[0]['actual_recall50']),float(s['recall']),abs_tol=1e-8)):
            warnings.append(f'{m}/exp{run["exp"]}: локализация не совпадает с оценкой; Q не рассчитан.')
            v['mean_iou']=None
        if any(meta and not meta.get('complete_validation',False) for meta in (run['vis_meta'],run['loc_meta'])):
            warnings.append(f'{m}/exp{run["exp"]}: неполная валидация; Q не рассчитан.')
            v['mean_iou']=None
        if not run['vis_meta'] or not run['loc_meta']:
            warnings.append(f'{m}/exp{run["exp"]}: Q предварительная при отсутствии метаданных оценки.')
        if run['vis_meta'] and run['loc_meta']:
            for k in ('score_threshold','nms_threshold','top_k'):
                vmeta=run['vis_meta'].get('args',{}).get(k); lmeta=run['loc_meta'].get(k)
                if vmeta is not None and lmeta is not None and vmeta!=lmeta:
                    warnings.append(f'{m}/exp{run["exp"]}: параметры визуализации и локализации различаются ({k}); Q не рассчитан.')
                    v['mean_iou']=None
            if run['vis_meta'].get('checkpoints')!=run['loc_meta'].get('checkpoints'):
                warnings.append(f'{m}/exp{run["exp"]}: различные контрольные точки диагностики; Q не рассчитан.')
                v['mean_iou']=None
        if run['vis_meta'] and run['loc_meta']:
            vm,lm=run['vis_meta'],run['loc_meta']
            if any(vm.get(k) is not None and lm.get(k) is not None and vm[k]!=lm[k] for k in ('image_size','grid_size','stride')):
                warnings.append(f'{m}/exp{run["exp"]}: различается геометрия диагностики; Q не рассчитан.')
                v['mean_iou']=None
            if vm.get('iou_threshold',.5)!=.5 or lm.get('iou_threshold',.5)!=.5:
                warnings.append(f'{m}/exp{run["exp"]}: требуется IoU=0,5; Q не рассчитан.')
                v['ap50']=None
        model_rows=[]
        for k,cfg in QUALITY_TARGETS['criteria'].items():
            x=v.get(k); target=cfg['target']; weight=cfg['weight']
            valid=finite(x) and float(x)>=0 and (k=='negative_fp_per_image' or float(x)<=1)
            q=(min(float(x)/target,1.0) if cfg['direction']=='max' else target/max(float(x),target)) if valid else None
            model_rows.append(dict(experiment=run['exp'],mode=m,criterion=k,actual=float(x) if valid else None,target=target,weight=weight,direction=cfg['direction'],normalized=q,points=100*weight*q if q is not None else None))
        rows.extend(model_rows)
        missing=[r['criterion'] for r in model_rows if r['points'] is None]
        totals[m]={'score':sum(r['points'] for r in model_rows) if not missing else None,'missing':missing,'targets_met':sum(r['normalized']==1 for r in model_rows),'negative_images':len(neg),'provisional':not bool(run['vis_meta'] and run['loc_meta'])}
        if missing: warnings.append(f'{m}/exp{run["exp"]}: нет пригодных данных для '+', '.join(missing)+'. Веса не перенормированы.')
    return rows,totals,warnings

def quality_outputs(run,base,out,modes,status,pairs=None):
    pairs=pairs or {m:m for m in modes}
    current,totals,warnings=quality_score(run,modes)
    old,previous,bwarn=quality_score(base,list(dict.fromkeys(pairs.values()))) if base else ([],{},[])
    warnings.extend(bwarn)
    if base:
        for k in ('nms_threshold','top_k'):
            x=(run['vis_meta'] or {}).get('args',{}).get(k); y=(base['vis_meta'] or {}).get('args',{}).get(k)
            if x is not None and y is not None and x!=y:
                warnings.append(f'Q: {k} различается между экспериментами ({y} → {x}); разность описывает совместный эффект модели и постобработки.')
    # Use one frozen scale for both runs; report descriptive deltas if GT differs.
    comparison=[]
    for m in modes:
        x=totals[m]['score']; y=previous.get(pairs[m],{}).get('score')
        comparison.append(dict(mode=m,baseline_mode=pairs[m] if base else None,current=x,baseline=y,delta_points=x-y if x is not None and y is not None else None,relative_pct=100*(x-y)/y if x is not None and y is not None and y>0 else None))
    (out/'quality_targets.json').write_text(json.dumps(QUALITY_TARGETS,ensure_ascii=False,indent=2),encoding='utf-8')
    pd.DataFrame(current+old).to_csv(out/'quality_score.csv',index=False,encoding='utf-8-sig')
    pd.DataFrame(comparison).to_csv(out/'quality_comparison.csv',index=False,encoding='utf-8-sig')
    figures=[]
    angle=np.linspace(0,2*np.pi,len(QUALITY_LABELS),endpoint=False); closed=np.r_[angle,angle[0]]
    fig,ax=plt.subplots(figsize=(7,6),subplot_kw={'projection':'polar'})
    ax.set_theta_offset(np.pi/2); ax.set_theta_direction(-1)
    ax.set_xticks(angle,QUALITY_LABELS); ax.set_ylim(0,1); ax.set_yticks([.25,.5,.75,1])
    ax.plot(closed,np.ones(len(closed)),'--',color='gray',label='Цель')
    for rr,tt,ls in [(current,totals,'-'),(old,previous,'--')]:
        for m,t in tt.items():
            if t['score'] is None: continue
            q=[r['normalized'] for r in rr if r['mode']==m]
            ax.plot(closed,q+[q[0]],ls,label=f'{m}/exp{next(r["experiment"] for r in rr if r["mode"]==m)}')
    ax.set_title('Достижение целевых показателей (0–1)',pad=22); ax.legend(loc='upper right',bbox_to_anchor=(1.34,1.14),fontsize=8)
    fig.tight_layout(); fig.savefig(out/'quality_radar.png',dpi=150,bbox_inches='tight'); plt.close(fig); figures.append('quality_radar.png')
    # Current and explicitly selected baseline, rather than silently mixing incomparable runs.
    fig,ax=plt.subplots(figsize=(7,4.5))
    exps=[base['exp'],run['exp']] if base else [run['exp']]
    for m in modes:
        vals=[previous[pairs[m]]['score'],totals[m]['score']] if base else [totals[m]['score']]
        if any(v is not None for v in vals): ax.plot(exps,[np.nan if v is None else v for v in vals],'o-',label=f'{pairs[m]} → {m}' if base else m)
    ax.set_ylim(0,100); ax.set_ylabel('Q, баллы из 100'); ax.set_xlabel('Эксперимент'); ax.grid(alpha=.25)
    ax.set_title('Интегральная оценка качества'+(' (описательное сравнение)' if base and status not in ('same_ids_boxes','same_ids_boxes_normalized') else ''))
    if ax.get_legend_handles_labels()[0]: ax.legend()
    fig.tight_layout(); fig.savefig(out/'quality_progress.png',dpi=150); plt.close(fig); figures.append('quality_progress.png')
    detail=table(['Модель','Критерий','Факт','Цель','Вес','q','Баллы'],[[r['mode'],r['criterion'],fmt(r['actual']),fmt(r['target']),f'{100*r["weight"]:.0f}%',fmt(r['normalized']),fmt(r['points'])] for r in current])
    compact=table(['Модель','Q / 100','Модель контроля','Контроль','Δ баллов','Целей достигнуто'],[[m,fmt(totals[m]['score']),pairs[m] if base else '—',fmt(previous.get(pairs[m],{}).get('score')),fmt(next(r['delta_points'] for r in comparison if r['mode']==m)),f'{totals[m]["targets_met"]}/6'] for m in modes])
    return {'targets':QUALITY_TARGETS,'current':totals,'baseline':previous,'comparison':comparison,'criteria':current,'baseline_criteria':old},warnings,detail,compact,figures

def main():
    p=argparse.ArgumentParser(description='Offline analysis of detector experiments')
    p.add_argument('--experiment',default='03'); p.add_argument('--baseline',default=None)
    p.add_argument('--modes',nargs='+',choices=['A','B','C','D'],default=['A','B','C'])
    p.add_argument('--baseline-modes',nargs='+',choices=['A','B','C','D'],default=None,help='Baseline modes paired in order with --modes')
    p.add_argument('--results',type=Path,default=Path('results'))
    for opt in ['visualization','localization','baseline-visualization','baseline-localization','audit','baseline-audit','output']: p.add_argument('--'+opt,type=Path)
    a=p.parse_args(); r=a.results
    if a.baseline==a.experiment: p.error('baseline and experiment must differ')
    if len(set(a.modes))!=len(a.modes): p.error('Use unique modes')
    if a.baseline_modes and (not a.baseline or len(a.baseline_modes)!=len(a.modes)):
        p.error('--baseline-modes requires --baseline and the same number of entries as --modes')
    pairs=dict(zip(a.modes,a.baseline_modes or a.modes))
    run=load_run(r,a.experiment,a.modes,a.visualization or r/f'visualization_exp{a.experiment}',a.localization or r/f'localization_exp{a.experiment}',a.audit)
    base=load_run(r,a.baseline,list(dict.fromkeys(pairs.values())),a.baseline_visualization or r/f'visualization_exp{a.baseline}',a.baseline_localization or r/f'localization_exp{a.baseline}',a.baseline_audit) if a.baseline else None
    if not run['training'] and not run['summary'] and run['by_model'] is None: p.error('No current experiment data found; check paths')
    out=a.output or r/f'report_exp{a.experiment}'; out.mkdir(parents=True,exist_ok=True)
    report=[f'# Эксперимент exp{a.experiment}', 'Валидация, не независимый тест. Доли приведены в процентах. Oracle — диагностика с известной разметкой.']
    notes=list(run['notes']); status=None
    if base:
        status=validation_comparison(run,base,pairs)
        notes.append({'unknown':'Сопоставимость разметки контрольной и текущей оценки не подтверждена.',
                      'different':'ID или координаты GT различаются: сравнение описательное, не изолирует влияние изменения модели.',
                      'same_ids_boxes':'ID и координаты GT совпадают; идентичность пикселей и обучающих данных этим не доказана.',
                      'same_ids_boxes_normalized':'ID, число объектов и координаты GT совпадают в эквиваленте 320 px с допуском 1 px на координату. Это приближённая проверка разметки, не доказательство идентичности оригиналов или обучающих данных.'}[status])
        notes.extend('Контроль: '+x for x in base['notes'])
        for m in a.modes:
            bm=pairs[m]
            s,t=run['settings'].get(m,{}),base['settings'].get(bm,{})
            notes.append(f'Сравнение: {m}/exp{a.experiment} ← {bm}/exp{a.baseline}.')
            defaults={'dilation':1,'negative_weight':1.0,'focal_gamma':0.0,'gaussian_sigma':0.0,'smooth_l1_beta':1.0,'quality_target_mix':0.0}
            keys=['architecture','root','batch_size','epochs','patience','lr','weight_decay','seed','offset_weight','size_weight','image_size','grid_size','stride','score_threshold','nms_threshold','top_k','optimizer','adam_betas','adam_eps','device','amp','stem_channels','stage_channels','stage_blocks','stage_dilations','fusion_channels','head_channels','activation','decoupled_head','upsample_mode','bn_eps','bn_momentum',*defaults]
            if s and t:
                for k in keys:
                    current=s.get(k,defaults.get(k)); old=t.get(k,defaults.get(k))
                    if current!=old:
                        notes.append(f'{m} ← {bm}: {k}: {old if old is not None else "не зафиксирован"} → {current if current is not None else "не зафиксирован"}.')
            if geometry_for(run,m)!=geometry_for(base,bm):
                notes.append(f'{m} ← {bm}: разрешения различаются; размерные группы приведены к 320 px, сравнение описательное.')
            if s and t and any(s.get(k,defaults.get(k))!=t.get(k,defaults.get(k)) for k in ('offset_weight','size_weight','negative_weight','focal_gamma','gaussian_sigma','smooth_l1_beta','quality_target_mix')):
                notes.append(f'{m} ← {bm}: функции потерь различаются, абсолютные Loss не сопоставимы напрямую.')
    quality,qnotes,qdetail,qcompact,qfigures=quality_outputs(run,base,out,a.modes,status,pairs)
    notes.extend(qnotes)
    if notes: report+=['## Проверки и ограничения','\n'.join('- '+n for n in dict.fromkeys(notes))]
    if run['training']:
        report+=['## Обучение',table(['Модель','Эпох','Лучшая AP50 (эпоха)','Min Val Loss (эпоха)','Train/Val Loss последняя','Мин','Параметры'],[[m,v['epochs'],f'{fmt(v["best_ap50"],"ap50")} ({v["best_epoch"]})',f'{v["min_val_loss"]:.3f} ({v["min_val_epoch"]})',f'{v["last_train_loss"]:.3f} / {v["last_val_loss"]:.3f}',fmt(v.get('minutes')),fmt(v.get('parameters'),'parameters')] for m,v in run['training'].items()])]
    resource_rows=[]
    for rr in [run]+([base] if base else []):
        for m,v in rr['training'].items():
            ss=rr['settings'].get(m,{})
            resource_rows.append([m+'/exp'+rr['exp'],fmt(ss.get('image_size'),'image_size'),fmt(ss.get('conv_layers'),'conv_layers'),fmt(v.get('parameters'),'parameters'),str(ss.get('device','—')),str(ss.get('amp','—')),str(ss.get('optimizer','—')),fmt(v.get('train_peak_cuda_allocated_mib')),fmt(v.get('val_peak_cuda_allocated_mib')),fmt(v.get('train_peak_cuda_reserved_mib')),fmt(v.get('val_peak_cuda_reserved_mib'))])
    if resource_rows:
        report+=['## Архитектура и ресурсы',table(['Модель','Вход','Свёртки','Параметры','Device','AMP','Optimizer','Train alloc, МиБ','Val alloc, МиБ','Train reserved, МиБ','Val reserved, МиБ'],resource_rows),'Пики CUDA берутся по всем эпохам; — означает, что показатель не записан. RAM и скорость инференса здесь не измеряются.']
    if run['summary']:
        report+=['## Детектирование',table(['Модель']+CORE,[[m]+[fmt(s.get(k),k) for k in CORE] for m,s in run['summary'].items()])]
        report+=['## Типы FP',table(['Модель','Дубли','Частичное IoU','Слабое IoU','Слабое IoU, % FP'],[[m]+[fmt(s.get(k),k) for k in ERR]+[f'{100*s.get(ERR[2],0)/max(s["fp"],1):.1f}%'] for m,s in run['summary'].items()])]
    best_thresholds={}
    if run['thresholds'] is not None:
        for m,g in run['thresholds'].groupby('mode'):
            v=g.sort_values(['f1','recall','score_threshold'],ascending=[False,False,True]).iloc[0]; best_thresholds[m]=v.to_dict()
        report+=['## Лучший исследованный порог по F1',table(['Модель','Порог','Precision','Recall','F1','FP'],[[m,fmt(s['score_threshold']),*[fmt(s[k],k) for k in ['precision','recall','f1','fp']]] for m,s in best_thresholds.items()]),'Порог выбран на валидации; AP50 не зависит от него при фиксированных кандидатах/NMS.']
    if run['by_model'] is not None:
        d=run['by_model']; report+=['## Локализация',table(['Модель','GT','Mean IoU','Oracle R50','Oracle R75','Центр проходит','Any-cell R50'],[[v['mode'],fmt(v['objects'],'objects'),*[fmt(v[k],k) for k in ['mean_iou','oracle_recall50','oracle_recall75','center_pass_rate','best_any_cell_recall50']]] for _,v in d.iterrows()])]
    if run['by_model'] is not None:
        report+=['## Отбор истинных ячеек',table(['Модель','Top K','После NMS','Пригодная ячейка','Высокая IoU / низкая уверенность','Низкая IoU / высокая уверенность'],[[v['mode'],*[fmt(v[k],k) for k in ['topk_rate','nms_survival_rate','center_usable_rate']],str(int(v['high_iou_low_score'])),str(int(v['low_iou_high_score']))] for _,v in run['by_model'].iterrows()])]
    for name,key,group,metrics in [('Источники','source_metrics','source',['ap50','recall','fp_per_image']),('Размеры (эквивалент 320 px)','by_size','size_bin',['oracle_recall50','center_pass_rate','actual_recall50'])]:
        d=run[key]
        if d is not None and len(d):
            report+=['## '+name,table(['Модель',group,'GT']+metrics,[[v['mode'],v[group],fmt(v.get('gt',v.get('objects')),'gt')]+[fmt(v[k],k) for k in metrics] for _,v in d.iterrows()])]
            d.to_csv(out/(key+'.csv'),index=False,encoding='utf-8-sig')
    delta=[]
    if base:
        for m in a.modes:
            bm=pairs[m]
            groups=[('detection',run['summary'].get(m,{}),base['summary'].get(bm,{}),CORE),('training',run['training'].get(m,{}),base['training'].get(bm,{}),['best_ap50','min_val_loss','last_train_loss','last_val_loss','minutes','parameters','conv_layers','train_peak_cuda_allocated_mib','val_peak_cuda_allocated_mib','train_peak_cuda_reserved_mib','val_peak_cuda_reserved_mib'])]
            if run['by_model'] is not None and base['by_model'] is not None:
                x=run['by_model'].set_index('mode'); y=base['by_model'].set_index('mode')
                if m in x.index and bm in y.index: groups.append(('oracle',x.loc[m],y.loc[bm],ORACLE))
            for category,x,y,keys in groups:
                for k in keys:
                    v,w=x.get(k),y.get(k)
                    if finite(v) and finite(w): delta.append(dict(mode=m,baseline_mode=bm,category=category,metric=k,baseline=w,current=v,delta=v-w,delta_pp=100*(v-w) if k in RATES or k=='best_ap50' else None,relative_pct=100*(v-w)/abs(w) if w else None))
        pd.DataFrame(delta,columns=['mode','baseline_mode','category','metric','baseline','current','delta','delta_pp','relative_pct']).to_csv(out/'delta.csv',index=False,encoding='utf-8-sig')
        report+=['## Изменение относительно exp'+a.baseline,table(['Модель','Модель контроля','Метрика','Контроль','Текущая','Δ'],[[v['mode'],v['baseline_mode'],v['metric'],fmt(v['baseline'],v['metric']),fmt(v['current'],v['metric']),f'{v["delta_pp"]:+.2f} п.п.' if v['delta_pp'] is not None else f'{v["delta"]:+.3f}'] for v in delta if v['metric'] in ['ap50','precision','recall','f1','fp_per_image','oracle_recall50','center_pass_rate']])]
    if run['audit']: report+=['## Аудит данных',table(['Показатель','Значение'],[[k,run['audit'].get(k,'—')] for k in ['images','annotations','invalid_boxes','negative_images','collisions','images_flagged']])]
    report+=['## Интегральное качество Q (шкала 1.0, порог 0,5)',qcompact,qdetail,'Цели Precision и Recall обязательны для достижения 100; Q не заменяет проверку отдельных критериев. F1 и ресурсоёмкость в Q не входят.']
    report+=['## Графики','См. каталог отчёта. Низкая уверенность и плохая IoU — разные виды ошибок; размер и источник могут быть взаимосвязаны.']
    figures=plots(run,base,out,a.modes)+qfigures
    report.append(', '.join(figures))
    (out/'report.md').write_text('\n\n'.join(report)+'\n',encoding='utf-8')
    payload={'experiment':a.experiment,'baseline':a.baseline,'baseline_modes':pairs if base else None,'baseline_settings':base['settings'] if base else {},'baseline_training':base['training'] if base else {},'validation_comparison':status,'notes':notes,'training':run['training'],'settings':run['settings'],'detection':run['summary'],'best_thresholds':best_thresholds,'localization':run['by_model'].to_dict('records') if run['by_model'] is not None else [],'by_source':run['source_metrics'].to_dict('records') if run['source_metrics'] is not None else [],'by_size':run['by_size'].to_dict('records') if run['by_size'] is not None else [],'audit':run['audit'],'delta':delta,'quality':quality}
    (out/'report.json').write_text(json.dumps(clean_json(payload),ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')
    brief=[f'# exp{a.experiment}' + (f' / контроль exp{a.baseline}' if base else '')]
    brief+=['**Интегральное качество Q (порог 0,5):**',qcompact]
    if notes: brief+=['**Ограничения:** '+ '; '.join(dict.fromkeys(notes))]
    if run['summary']:
        brief+=[table(['Модель','GT','AP50','P','R','F1','FP/кадр'],[[m,fmt(s.get('gt'),'gt'),*[fmt(s.get(k),k) for k in ['ap50','precision','recall','f1','fp_per_image']]] for m,s in run['summary'].items()])]
    if run['training']:
        brief+=[table(['Модель','Лучшая эпоха','Min Val Loss','Последняя Train/Val Loss','Мин'],[[m,v['best_epoch'],fmt(v['min_val_loss']),f'{v["last_train_loss"]:.3f}/{v["last_val_loss"]:.3f}',fmt(v.get('minutes'))] for m,v in run['training'].items()])]
    if best_thresholds:
        brief+=[table(['Модель','Лучший порог F1','P','R','F1'],[[m,fmt(v['score_threshold']),*[fmt(v[k],k) for k in ['precision','recall','f1']]] for m,v in best_thresholds.items()])]
    if run['by_model'] is not None:
        brief+=[table(['Модель','Mean IoU','Oracle R50','Центр ≥ порога','Any-cell R50'],[[v['mode'],*[fmt(v[k],k) for k in ['mean_iou','oracle_recall50','center_pass_rate','best_any_cell_recall50']]] for _,v in run['by_model'].iterrows()])]
    if delta:
        brief+=['**Изменения (текущий минус контроль):**',table(['Модель','Δ AP50, п.п.','Δ F1, п.п.','Δ Recall, п.п.','Δ FP/кадр','Δ Oracle R50, п.п.'],[[m]+[next((f'{(v["delta_pp"] if k in RATES else v["delta"]):+.2f}' for v in delta if v['mode']==m and v['metric']==k),'—') for k in ['ap50','f1','recall','fp_per_image','oracle_recall50']] for m in a.modes])]
    if run['source_metrics'] is not None and not run['source_metrics'].empty:
        brief+=['**Слабые источники:** '+ '; '.join(f'{m}: {g.loc[g.ap50.idxmin(),"source"]} (AP50 {fmt(g.ap50.min(),"ap50")})' for m,g in run['source_metrics'].dropna(subset=['ap50']).groupby('mode'))]
    if run['by_size'] is not None and not run['by_size'].empty:
        brief+=['**Слабые размеры по уверенности центра:** '+ '; '.join(f'{m}: {g.loc[g.center_pass_rate.idxmin(),"size_bin"]} ({fmt(g.center_pass_rate.min(),"center_pass_rate")})' for m,g in run['by_size'].dropna(subset=['center_pass_rate']).groupby('mode'))]
    (out/'brief.md').write_text('\n\n'.join(brief)+'\n',encoding='utf-8')
    print(f'Report: {out / "report.md"}\nBrief: {out / "brief.md"}\nPlots: {len(figures)}\nWarnings: {len(notes)}')

if __name__=='__main__': main()
