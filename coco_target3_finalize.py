#!/usr/bin/env python3
"""CoCo Target3: one-shot post-training audit, held-out evaluation, and deployment accounting.
No training entrypoints are invoked. Never selects models using Test475.
Run: python -u coco_target3_finalize.py --root /mnt/F/M11307316/run_Final/CoCo2026_Official_Target3_v1
"""
import argparse, csv, hashlib, json, os, re, shutil, statistics, subprocess, sys, time, traceback
from datetime import datetime, timezone
from pathlib import Path

LABELS = ['dog', 'chair', 'sofa']
SEEDS = list(range(5))


def now(): return datetime.now(timezone.utc).isoformat()
def sha(p):
    h=hashlib.sha256()
    with open(p,'rb') as f:
        for x in iter(lambda:f.read(4*1024*1024), b''): h.update(x)
    return h.hexdigest()
def write_json(p,d):
    p=Path(p); p.parent.mkdir(parents=True,exist_ok=True)
    t=p.with_name(p.name+'.partial')
    with t.open('w',encoding='utf-8') as f: json.dump(d,f,indent=2,ensure_ascii=False,allow_nan=False)
    os.replace(t,p)
def read_json(p): return json.loads(Path(p).read_text(encoding='utf-8'))
def calc_stats(xs):
    xs=[float(x) for x in xs if x is not None]
    return {'n':len(xs),'mean':statistics.mean(xs) if xs else None,'sample_sd':statistics.stdev(xs) if len(xs)>1 else None}

def precheck(root, source):
    stage=root/'official_code_frozen'
    ds=stage/'data'/'voc_target3_official'
    if not stage.is_dir() or not ds.is_dir(): raise RuntimeError('Missing frozen stage/dataset')
    sizes={'train.txt':282,'calibration.txt':100,'test.txt':166,'holdout_test.txt':475,'label.txt':3}
    hashes={}
    for name,count in sizes.items():
        p=ds/name
        if not p.exists(): raise RuntimeError(f'Missing {p}')
        rows=p.read_text(encoding='utf-8').splitlines()
        if len(rows)!=count:raise RuntimeError(f'{name}: expected {count}, got {len(rows)}')
        hashes[name]=sha(p)
    if ds.joinpath('label.txt').read_text().splitlines()!=LABELS: raise RuntimeError('Label order mismatch')
    sets={}
    for name in ['train.txt','calibration.txt','test.txt','holdout_test.txt']:
        rows=ds.joinpath(name).read_text().splitlines()
        ids=[]
        for row in rows:
            path,labels=row.split('\t')
            if any(x not in LABELS for x in labels.split(',')): raise RuntimeError('Unexpected label')
            ids.append(path)
        if len(set(ids))!=len(ids): raise RuntimeError(f'Duplicates in {name}')
        sets[name]=set(ids)
    for a in sets:
        for b in sets:
            if a<b and sets[a]&sets[b]:raise RuntimeError(f'Split leakage: {a} intersects {b}')
    source_manifest=root/'audit'/'source_manifest.json'
    if source_manifest.exists():
        m=read_json(source_manifest)
        for name in ['train.txt','test.txt','holdout_test.txt','calibration.txt']:
            old=m.get('split_stats',{}).get(name,{}).get('sha256')
            if old and old!=hashes[name]:raise RuntimeError(f'Dataset hash changed: {name}')
    receipts=[]
    for seed in SEEDS:
        rpath=root/f'seed_{seed}'/'receipt.json'
        if not rpath.is_file():raise RuntimeError(f'Seed {seed} missing receipt; never retrain automatically')
        r=read_json(rpath)
        if int(r.get('seed',-1))!=seed or int(r.get('epochs',-1))!=80 or int(r.get('batch_size',-1))!=2:
            raise RuntimeError(f'Seed {seed} receipt protocol mismatch')
        cp=Path(r.get('checkpoint',''))
        if not cp.is_file() or cp.stat().st_size<1_000_000:raise RuntimeError(f'Seed {seed} checkpoint missing or too small: {cp}')
        if not cp.resolve().is_relative_to(stage.resolve()):raise RuntimeError(f'Checkpoint outside frozen stage: {cp}')
        digest=sha(cp)
        if r.get('checkpoint_sha256')!=digest:raise RuntimeError(f'Seed {seed} checkpoint SHA256 mismatch')
        console=root/f'seed_{seed}'/'console.log'
        if not console.is_file():raise RuntimeError(f'Seed {seed} console log missing')
        txt=console.read_text(encoding='utf-8',errors='replace')
        vals=re.findall(r'VALID \[epoch (\d+)\] mAP: ([\d.]+) ema_mAP: ([\d.]+)',txt)
        losses=re.findall(r'EPOCH_LOSS \[epoch (\d+)\] loss: ([\d.]+) bce: ([\d.]+) ctr: ([\d.]+)',txt)
        if [int(x[0]) for x in vals]!=list(range(80)) or [int(x[0]) for x in losses]!=list(range(80)):
            raise RuntimeError(f'Seed {seed} missing 80 valid epochs/loss reports')
        if 'training over, best validation score:' not in txt:raise RuntimeError(f'Seed {seed} missing train-completion marker')
        actual_best=max(float(x[2]) for x in vals)
        if abs(actual_best-float(r.get('best_val_ema_map',-1)))>0.00011:
            raise RuntimeError(f'Seed {seed} receipt best val mAP inconsistent with train log')
        receipts.append(r)
    return stage,ds,hashes,receipts


def worker(root,seed,device,warmup,repeats,skip_export):
    import numpy as np
    import torch
    from scipy.stats import rankdata
    from torch.utils.data import DataLoader
    stage=root/'official_code_frozen'
    sys.path.insert(0,str(stage))
    os.chdir(stage)
    from models.factory import create_model
    from lib.dataset import MLDataset
    from lib.utils import get_args
    dev=torch.device('cuda:0' if device=='cuda' else 'cpu')
    torch.manual_seed(20261124)
    r=read_json(root/f'seed_{seed}'/'receipt.json')
    cp=Path(r['checkpoint']); dest=root/'postprocess'/f'seed_{seed}'
    dest.mkdir(parents=True,exist_ok=True)
    parser=get_args(parsing=False)
    cfg=parser.parse_args(['--model','mlic','--arch','resnet101','--data','voc_target3_official','--img-size','448','--num-heads','8','--enc-layers','1','--dec-layers','2','--num-steps','2','--lamda','1.0','--loss','asl','--gamma-neg','0.0'])
    cfg.num_classes=3
    cfg.label_path=str(stage/'data'/'voc_target3_official'/'label.txt')
    cfg.test_path=str(stage/'data'/'voc_target3_official'/'holdout_test.txt')
    print(f'[Seed {seed}] loading MLIC and EMA checkpoint',flush=True)
    net=create_model('mlic',cfg=cfg)
    st=torch.load(cp,map_location='cpu',weights_only=True)
    if all(k.startswith('module.') for k in st): st={k[7:]:v for k,v in st.items()}
    net.load_state_dict(st,strict=True)
    net.to(dev).eval()
    n_all=sum(p.numel() for p in net.parameters())
    n_train=sum(p.numel() for p in net.parameters() if p.requires_grad)
    fp32_weights=sum(t.numel()*t.element_size() for t in net.state_dict().values())
    params={'all_parameters_m':n_all/1e6,'trainable_parameters_m':n_train/1e6,'fp32_weights_mib':fp32_weights/(1024**2),'checkpoint_file_mib':cp.stat().st_size/(1024**2),'active_parameters_m':None,'active_parameters_note':'All parameters are in the inference model, but per-input executed subset has not been instrumented; total model parameters reported, not mislabelled as active.'}
    images=MLDataset(cfg,cfg.test_path,training=False)
    dl=DataLoader(images,batch_size=2,shuffle=False,num_workers=2)
    truth=[];scores=[];paths=[]
    with torch.inference_mode():
        for batch in dl:
            logits=net(batch['img'].to(dev))['logits']
            scores.append(torch.sigmoid(logits).cpu().numpy())
            truth.append(batch['target'].numpy());paths.extend(batch['img_path'])
    y=np.concatenate(truth); p=np.concatenate(scores)
    if y.shape!=(475,3) or p.shape!=(475,3) or not np.isfinite(p).all():raise RuntimeError('Invalid predictions')
    # VOC2012 interpolation AP matches the existing CoCo validation policy.
    aps=[];aucs=[];sk_ap=[]
    for j in range(3):
        yt=y[:,j].astype(int); sc=p[:,j].astype(float)
        pos=int(yt.sum()); neg=int(len(yt)-pos)
        if pos==0 or neg==0:raise RuntimeError(f'Class {LABELS[j]} cannot support ROC-AUC: positives={pos}, negatives={neg}')
        order=np.argsort(sc)[::-1]
        tp=(yt[order]==1).astype(np.int64)
        recall=np.cumsum(tp)/pos
        precision=np.cumsum(tp)/np.arange(1,len(yt)+1)
        mrec=np.concatenate(([0.],recall,[1.]))
        mpre=np.concatenate(([0.],precision,[0.]))
        for i in range(len(mpre)-1,0,-1):mpre[i-1]=max(mpre[i-1],mpre[i])
        inds=np.where(mrec[1:]!=mrec[:-1])[0]
        aps.append(float(np.sum((mrec[inds+1]-mrec[inds])*mpre[inds+1])))
        try:
            from sklearn.metrics import average_precision_score
            sk_ap.append(float(average_precision_score(yt,sc)))
        except ImportError:
            sk_ap.append(None)
        ranks=rankdata(sc,method='average')
        aucs.append(float((ranks[yt==1].sum()-pos*(pos+1)/2)/(pos*neg)))
    metrics={'seed':seed,'checkpoint':str(cp),'checkpoint_sha256':sha(cp),'dataset_sha256':sha(stage/'data'/'voc_target3_official'/'holdout_test.txt'),'samples':475,'labels':LABELS,'roc_auc_macro':float(np.mean(aucs)),'map_voc2012':float(np.mean(aps)),'per_class_auc':dict(zip(LABELS,aucs)),'per_class_ap_voc2012':dict(zip(LABELS,aps)),'per_class_ap_sklearn':dict(zip(LABELS,sk_ap)),'metric_note':'Main mAP uses CoCo VOC2012 interpolated AP, not VOC2007 11-point AP or sklearn AP; use same protocol for comparator.'}
    write_json(dest/'metrics.json',metrics)
    with (dest/'predictions.csv').open('w',newline='') as f:
        w=csv.writer(f);w.writerow(['path']+[f'true_{c}' for c in LABELS]+[f'score_{c}' for c in LABELS]);
        for name,t,s in zip(paths,y,p):w.writerow([name]+list(map(int,t))+list(map(float,s)))
    print(f'[Seed {seed}] Test475 AUC {metrics["roc_auc_macro"]:.6f}, VOC12 mAP {metrics["map_voc2012"]:.6f}',flush=True)
    # Synthetic image is not part of train/val/test; benchmark model-only latency.
    x=torch.randn(1,3,448,448,device=dev)
    with torch.inference_mode():
        for _ in range(warmup):net(x)
        if dev.type=='cuda':torch.cuda.synchronize()
        durations=[]
        if dev.type=='cuda':torch.cuda.reset_peak_memory_stats()
        for _ in range(repeats):
            if dev.type=='cuda':torch.cuda.synchronize()
            t0=time.perf_counter()
            with torch.inference_mode():net(x)
            if dev.type=='cuda':torch.cuda.synchronize()
            durations.append(time.perf_counter()-t0)
    fps=1/statistics.mean(durations)
    vram=torch.cuda.max_memory_allocated()/(1024**2) if dev.type=='cuda' else None
    # Count total parameter bytes and optionally export the actual inference module to TorchScript.
    deployment={'format':None,'path':None,'size_mib':None,'parity_max_abs':None,'error':None}
    if not skip_export:
        try:
            wrap=net_for_flops(net).eval()
            with torch.inference_mode():
                reference=wrap(x).detach()
                traced=torch.jit.trace(wrap,x,strict=False,check_trace=False)
                file=dest/'deployment_torchscript.pt'
                traced.save(str(file))
                loaded=torch.jit.load(str(file),map_location=dev).eval()
                prediction=loaded(x)
                err=float((reference-prediction).abs().max())
                if not torch.allclose(reference,prediction,rtol=1e-3,atol=1e-4):
                    file.unlink(missing_ok=True)
                    raise RuntimeError(f'TorchScript parity mismatch (max abs={err})')
            deployment={'format':'torchscript_trace_fixed_B1_3x448x448','path':str(file),'sha256':sha(file),'size_mib':file.stat().st_size/(1024**2),'parity_max_abs':err,'error':None}
        except Exception as e:
            (dest/'deployment_torchscript.pt').unlink(missing_ok=True)
            deployment['error']=f'{type(e).__name__}: {e}'
    # Best-effort fvcore FLOPs, with explicitly reported unsupported operations.
    flops={'gflops_per_image':None,'status':'not_measured','unsupported_ops':None,'note':'FLOPs requires verified operator coverage, not profiler partial count.'}
    try:
        from fvcore.nn import FlopCountAnalysis
        import warnings
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            analysis=FlopCountAnalysis(net_for_flops(net),x)
            analysis.unsupported_ops_warnings(False).uncalled_modules_warnings(False)
            unsupported=dict(analysis.unsupported_ops())
            estimate=float(analysis.total()/1e9)
        if not unsupported:
            flops={'gflops_per_image':estimate,'status':'fvcore_complete_supported_ops','unsupported_ops':unsupported,'note':'fvcore standard multiply-add=1 flop convention; review operator mapping.'}
        else:
            flops={'gflops_per_image':None,'partial_gflops_per_image':estimate,'status':'fvcore_incomplete_unsupported_ops','unsupported_ops':unsupported,'note':'DO NOT put partial FLOPs into table; unsupported operators cause undercount.'}
    except ImportError:
        flops['status']='fvcore_not_installed'
        flops['note']='Optional: python -m pip install fvcore; rerun with --recompute-costs to attempt FLOPs'
    except Exception as e:
        flops['status']='fvcore_failed';flops['error']=f'{type(e).__name__}: {e}'
    costs={'seed':seed,'checkpoint_sha256':sha(cp),'parameters':params,'deployment':deployment,'inference':{'model_only_fps_mean':fps,'mean_latency_ms':statistics.mean(durations)*1000,'median_latency_ms':statistics.median(durations)*1000,'warmup':warmup,'repeats':repeats,'batch_size':1,'input_shape':[1,3,448,448],'device':str(dev),'torch_peak_inference_allocated_mib':vram,'note':'Eager PyTorch forward-only model latency on synthetic data, no I/O, batch1, synchronized CUDA. Not deployed TorchScript FPS.'},'flops':flops,'adaptation':{'accounted_wall_seconds':r.get('wall_seconds'),'sampled_gpu_total_memory_peak_mib':r.get('gpu_memory_used_peak_mib_sampled'),'gpu_memory_sampling_interval_seconds':r.get('gpu_memory_sampling_interval_seconds'),'note':'Wall time includes train+validation+checkpoint according to receipt; sampled GPU total usage may include other processes; missing historical samples are N/A.'},'communication':{'mib':None,'status':'N/A','reason':'No cross-device source–target communication in this centralized CoCo Target3 training; do not equate with zero-cost transfer.'}}
    write_json(dest/'costs.json',costs)
    print(f'[Seed {seed}] benchmark FPS {fps:.2f}; deployed size {deployment["size_mib"]}; FLOPs status {flops["status"]}',flush=True)


def net_for_flops(net):
    import torch
    class W(torch.nn.Module):
        def __init__(self,m):super().__init__();self.m=m
        def forward(self,x):return self.m(x)['logits']
    return W(net).eval()


def summarize(root,receipts,hashes):
    rows=[]
    for s in SEEDS:
        m=read_json(root/'postprocess'/f'seed_{s}'/'metrics.json')
        c=read_json(root/'postprocess'/f'seed_{s}'/'costs.json')
        r=receipts[s]
        if m['checkpoint_sha256']!=r['checkpoint_sha256'] or c['checkpoint_sha256']!=r['checkpoint_sha256'] or m['dataset_sha256']!=hashes['holdout_test.txt']:
            raise RuntimeError(f'Seed {s} postprocess artifact checkpoint/dataset mismatch')
        rows.append({'seed':s,'AUC_percent':m['roc_auc_macro']*100,'mAP_percent':m['map_voc2012']*100,'adaptation_time_seconds':r.get('wall_seconds'),'communication_mib':None,'model_size_torchscript_mib':c['deployment']['size_mib'],'weights_size_fp32_estimate_mib':c['parameters']['fp32_weights_mib'],'total_parameters_m':c['parameters']['all_parameters_m'],'active_parameters_m':c['parameters']['active_parameters_m'],'flops_g_per_image':c['flops']['gflops_per_image'],'fps_model_eager':c['inference']['model_only_fps_mean'],'peak_adaptation_vram_sampled_mib':r.get('gpu_memory_used_peak_mib_sampled'),'peak_inference_allocated_mib':c['inference']['torch_peak_inference_allocated_mib'],'best_val_ema_map':r.get('best_val_ema_map'),'best_epoch':r.get('best_epoch')})
    cols=[k for k in rows[0] if k not in ('seed','best_epoch')]
    metrics={c:calc_stats([r[c] for r in rows]) for c in cols}
    out=root/'postprocess';out.mkdir(exist_ok=True)
    with (out/'all_seeds_metrics.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    report={'status':'complete_with_explicit_na','date_utc':now(),'dataset_sha256':hashes,'labels':LABELS,'seeds':SEEDS,'mean_sd':metrics,'per_seed':rows,'caveats':['Test475 used only for fixed final evaluation; no tuning','VOC2012 interpolated AP, macro across dog/chair/sofa; AUC macro ROC AUC','CoCo is centralized and has no cross-device source–target transfer step: communication N/A','Best-val checkpoints selected using Val166, not Test475','Model size is TorchScript traced only if successfully exported and parity-checked; not directly comparable with another deployment format','FPS uses eager PyTorch model-only forward, batch1 448x448; compare only if other methods use same hardware/protocol','Active parameters requires dedicated instrumentation; total parameters is a different metric','FLOPs N/A if fvcore absent or unsupported operators','Adaptation VRAM is historical sampled nvidia-smi GPU total usage (possibly other processes), not torch allocator peak','No missing metrics are fabricated; missing historical time or memory remain N/A','RandAugment compatibility layer differs from unverified original author implementation','Exact original VOC2007 20-class protocol not reproduced: 3-class target, batch2, frozen splits']}
    write_json(out/'FINAL_RESEARCH_SUMMARY.json',report)
    with (out/'paper_table_row.md').open('w') as f:
        names=['AUC_percent','mAP_percent','adaptation_time_seconds','communication_mib','model_size_torchscript_mib','active_parameters_m','flops_g_per_image','fps_model_eager','peak_adaptation_vram_sampled_mib']
        def fmt(n):
            z=metrics[n]
            return f'{z["mean"]:.3f} ± {z["sample_sd"]:.3f}' if z['n']==5 else 'N/A'
        f.write('| Method | AUC (%) | mAP (%) | Adaptation time (s) | Communication (MiB) | Model size (MiB) | Active params (M) | FLOPs (G/image) | FPS | Peak Adaptation VRAM (MiB) |\n')
        f.write('|---|---|---|---|---|---|---|---|---|---|\n')
        f.write('| CoCo 2026 (Full MLIC, Target3 Adaptation) | '+' | '.join(fmt(n) for n in names)+' |\n\n')
        f.write('N/A must remain N/A; inspect FINAL_RESEARCH_SUMMARY.json for metric provenance. FPS refers to eager model, model size to TorchScript export.\n')
    print('\n===== Five-seed final summary =====')
    for n in ['AUC_percent','mAP_percent','adaptation_time_seconds','model_size_torchscript_mib','flops_g_per_image','fps_model_eager']:
        print(n,metrics[n])
    print('Output:',out/'paper_table_row.md')


def main():
    p=argparse.ArgumentParser(description='No-training CoCo final Test475 and cost accounting')
    p.add_argument('--root',default='/mnt/F/M11307316/run_Final/CoCo2026_Official_Target3_v1')
    p.add_argument('--worker',action='store_true',help=argparse.SUPPRESS)
    p.add_argument('--seed',type=int,default=None,help=argparse.SUPPRESS)
    p.add_argument('--device',choices=['cuda','cpu'],default='cuda')
    p.add_argument('--warmup',type=int,default=15)
    p.add_argument('--repeats',type=int,default=50)
    p.add_argument('--skip-torchscript',action='store_true')
    p.add_argument('--preflight',action='store_true',help='Only audit receipts/hashes, no Test475 evaluation')
    p.add_argument('--recompute-costs',action='store_true',help='Currently a no-op for completed seeds; leave prior eval intact')
    a=p.parse_args()
    root=Path(a.root).resolve()
    if a.worker:
        worker(root,a.seed,a.device,a.warmup,a.repeats,a.skip_torchscript);return
    stage,ds,hashes,receipts=precheck(root,None)
    print('[PREFLIGHT] All 5 seeds, complete 80-epoch logs, checkpoint hashes, split disjointness verified',flush=True)
    if a.preflight:return
    dest=root/'postprocess'
    lock=dest/'TEST475_EVALUATION_LOCK.json'
    manifest={'seeds':SEEDS,'test_sha256':hashes['holdout_test.txt'],'checkpoint_sha256':{str(s):receipts[s]['checkpoint_sha256'] for s in SEEDS}}
    if lock.exists():
        prev=read_json(lock)
        if prev.get('manifest')!=manifest: raise RuntimeError('Existing final-test lock hashes differ; refusing repeat/changed model selection')
    else:
        dest.mkdir(exist_ok=True)
        write_json(lock,{'created_utc':now(),'status':'evaluation_started','manifest':manifest})
    for s in SEEDS:
        m=dest/f'seed_{s}'/'metrics.json'
        c=dest/f'seed_{s}'/'costs.json'
        if m.exists() and c.exists():
            got=read_json(m);gotc=read_json(c)
            if got.get('checkpoint_sha256')!=receipts[s]['checkpoint_sha256'] or got.get('dataset_sha256')!=manifest['test_sha256'] or gotc.get('checkpoint_sha256')!=receipts[s]['checkpoint_sha256']:
                raise RuntimeError(f'Seed {s} output exists with mismatching hashes')
            print(f'[REUSE] seed {s} existing test metrics and costs; never reevaluate',flush=True)
            continue
        if m.exists() != c.exists():
            print(f'[RECOVERY] Seed {s} partial outputs detected: do not silently rerun holdout test',flush=True)
            raise RuntimeError(f'Seed {s} partial eval; inspect {dest/f"seed_{s}"} before continuing')
        print(f'===== FINAL TEST seed {s} =====',flush=True)
        cmd=[sys.executable,str(Path(__file__).resolve()),'--worker','--root',str(root),'--seed',str(s),'--device',a.device,'--warmup',str(a.warmup),'--repeats',str(a.repeats)]
        if a.skip_torchscript:cmd.append('--skip-torchscript')
        logfile=dest/f'seed_{s}'/'postprocess.log';logfile.parent.mkdir(parents=True,exist_ok=True)
        with logfile.open('w') as f:
            pr=subprocess.run(cmd,cwd=stage,stdout=f,stderr=subprocess.STDOUT)
        if pr.returncode!=0:
            print(logfile.read_text()[-5000:],flush=True)
            raise RuntimeError(f'Seed {s} final evaluation failed; see {logfile}. No retraining was performed.')
        print(logfile.read_text()[-1800:],flush=True)
    summarize(root,receipts,hashes)
    write_json(lock,{'created_utc':read_json(lock)['created_utc'],'completed_utc':now(),'status':'complete','manifest':manifest})

if __name__=='__main__':main()
