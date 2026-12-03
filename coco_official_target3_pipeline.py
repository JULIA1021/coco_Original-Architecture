#!/usr/bin/env python3
"""CoCo Target3 audit/training/final evaluation runner; standard library + installed CoCo deps.
Creates an isolated copy of the user's current CoCo code. Does not alter original repository.
"""
import argparse, csv, hashlib, json, os, re, shutil, subprocess, sys, threading, time
from datetime import datetime, timezone
from pathlib import Path

LABELS = ['dog','chair','sofa']
FILES = {'train.txt':282,'calibration.txt':100,'test.txt':166,'holdout_test.txt':475,'label.txt':3}
VAL_PATTERN = re.compile(r'VALID \[epoch (\d+)\] mAP: ([\d.]+) ema_mAP: ([\d.]+)')
LOSS_PATTERN = re.compile(r'EPOCH_LOSS \[epoch (\d+)\] loss: ([\d.]+) bce: ([\d.]+) ctr: ([\d.]+)')

def sha(path):
    h=hashlib.sha256()
    with open(path,'rb') as f:
        for chunk in iter(lambda:f.read(1024*1024), b''):h.update(chunk)
    return h.hexdigest()

def write_json(path, value):
    path.parent.mkdir(parents=True,exist_ok=True)
    with open(path,'w',encoding='utf-8') as f:json.dump(value,f,indent=2,ensure_ascii=False,allow_nan=False)

def utc():return datetime.now(timezone.utc).isoformat()

def preflight(repo):
    data=repo/'data'/'voc_target3_official'
    for name, n in FILES.items():
        p=data/name
        if not p.is_file():raise RuntimeError(f'Missing {p}')
        cnt=sum(1 for _ in open(p,encoding='utf-8'))
        if cnt!=n:raise RuntimeError(f'{name}: expected {n}, got {cnt}')
    labels=(data/'label.txt').read_text().splitlines()
    if labels!=LABELS:raise RuntimeError(f'Label order mismatch: {labels}')
    paths={}; stats={}
    for name in ('train.txt','test.txt','holdout_test.txt','calibration.txt'):
        s=set(); positive=[0,0,0]; multi=0
        with open(data/name,encoding='utf-8') as f:
            for line in f:
                img,labs=line.rstrip('\n').split('\t')
                if not Path(img).is_file():raise RuntimeError(f'Missing JPEG: {img}')
                if img in s: raise RuntimeError(f'Duplicate image: {name}: {img}')
                s.add(img)
                lablist=labs.split(',')
                if not lablist or any(x not in LABELS for x in lablist):raise RuntimeError('Invalid label list')
                multi+=len(lablist)>=2
                for l in set(lablist):positive[LABELS.index(l)]+=1
        paths[name]=s;stats[name]={'rows':len(s),'positive_counts':dict(zip(LABELS,positive)),'multilabel_images':multi,'sha256':sha(data/name)}
    for a,x in paths.items():
        for b,y in paths.items():
            if a<b and x&y:raise RuntimeError(f'Split overlap: {a} {b}: {len(x&y)}')
    if not (repo/'randaugment.py').exists():raise RuntimeError('Missing randaugment.py compatibility adapter')
    if not (repo/'train.py').exists():raise RuntimeError('Missing train.py')
    return stats

def make_stage(repo, out, stats):
    stage=out/'official_code_frozen'
    manifest=out/'audit'/'source_manifest.json'
    if not stage.exists():
        stage.mkdir(parents=True)
        for d in ['models','lib','src']:
            if (repo/d).is_dir():shutil.copytree(repo/d,stage/d,ignore=shutil.ignore_patterns('__pycache__','*.pyc'))
        for f in ['train.py','evaluate.py','randaugment.py','README.md']:
            if (repo/f).is_file():shutil.copy2(repo/f,stage/f)
        (stage/'data').mkdir()
        (stage/'data'/'voc_target3_official').symlink_to((repo/'data'/'voc_target3_official').resolve(),target_is_directory=True)
        src=(stage/'train.py').read_text()
        needle='''            scaler.step(self.optimizer)
            scaler.update()
            dur = time.time() - batch_begin
            self.lr_scheduler.step()
            self.ema_model.update(self.model)'''
        replacement='''            scale_before = scaler.get_scale()
            scaler.step(self.optimizer)
            scaler.update()
            dur = time.time() - batch_begin
            # AMP may skip the optimizer update on overflow; do not advance OneCycleLR or EMA.
            if scaler.get_scale() >= scale_before:
                self.lr_scheduler.step()
                self.ema_model.update(self.model)
            else:
                self.skipped_amp_steps += 1'''
        if src.count(needle)!=1:raise RuntimeError('Training code changed: scheduler patch anchor not unique; abort')
        src=src.replace(needle,replacement)
        anchor='''        self.model.train()
        for _, batch in enumerate(self.train_loader):'''
        replac='''        self.model.train()
        self.skipped_amp_steps = 0
        epoch_loss = [0., 0., 0.]
        epoch_n = 0
        for _, batch in enumerate(self.train_loader):'''
        if src.count(anchor)!=1:raise RuntimeError('Train loop anchor not unique')
        src=src.replace(anchor,replac)
        anchor='''            loss = bce + self.cfg.lamda * ctr
            self.optimizer.zero_grad()'''
        replac='''            loss = bce + self.cfg.lamda * ctr
            if not torch.isfinite(loss):
                raise RuntimeError('Non-finite train loss: stop this seed')
            epoch_loss[0] += float(loss.detach())
            epoch_loss[1] += float(bce.detach())
            epoch_loss[2] += float(ctr.detach())
            epoch_n += 1
            self.optimizer.zero_grad()'''
        if src.count(anchor)!=1:raise RuntimeError('Loss anchor not unique')
        src=src.replace(anchor,replac)
        anchor='''    @torch.no_grad()
    def validation(self, epoch):'''
        replac='''        self.logger.info('EPOCH_LOSS [epoch {}] loss: {:.6f} bce: {:.6f} ctr: {:.6f} amp_skips: {}'.format(
            epoch, epoch_loss[0]/epoch_n, epoch_loss[1]/epoch_n,
            epoch_loss[2]/epoch_n, self.skipped_amp_steps))

    @torch.no_grad()
    def validation(self, epoch):'''
        if src.count(anchor)!=1:raise RuntimeError('Validation anchor not unique')
        src=src.replace(anchor,replac)
        (stage/'train.py').write_text(src)
        files={str(p.relative_to(stage)):sha(p) for p in sorted(stage.rglob('*.py'))}
        write_json(manifest,{'created_utc':utc(),'source_repo':str(repo),'raw_repo_train_sha256':sha(repo/'train.py'),'staged_train_sha256':sha(stage/'train.py'),'staged_py_sha256':files,'changes':['Isolated source copy','AMP skipped optimizer update does not advance scheduler/EMA','Adds finite-loss guard and per-epoch loss logs'],'note':'Torchvision RandAugment compatibility shim is NOT verified identical to original CoCo augmentation','split_stats':stats})
    elif not manifest.exists():raise RuntimeError('Frozen stage without source manifest; refusing to overwrite')
    else:
        prev=json.loads(manifest.read_text())
        for name,info in stats.items():
            if info['sha256']!=prev['split_stats'][name]['sha256']:raise RuntimeError('Dataset hash changed; refusing to mix runs')
    return stage

def gpu_mem():
    try:
        x=subprocess.run(['nvidia-smi','--query-gpu=memory.used','--format=csv,noheader,nounits'],capture_output=True,text=True,timeout=5)
        return int(x.stdout.splitlines()[0].strip()) if x.returncode==0 else None
    except Exception:return None

def run_seed(stage,out,seed,epochs,batch):
    record=out/f'seed_{seed}'
    record.mkdir(parents=True,exist_ok=True)
    done=record/'receipt.json'
    if done.exists():
        r=json.loads(done.read_text())
        if r.get('epochs')!=epochs or r.get('batch_size')!=batch:raise RuntimeError(f'Seed {seed} existing run uses different protocol')
        print(f'[REUSE] seed {seed} completed with checkpoint {r["checkpoint"]}',flush=True)
        return r

    # Recover a completed run before launching another GPU job.
    previous_log = record / 'console.log'
    if previous_log.is_file():
        txt = previous_log.read_text(
            encoding='utf-8', errors='replace'
        )
        vals = [
            {'epoch': int(a), 'map': float(b), 'ema_map': float(c)}
            for a,b,c in VAL_PATTERN.findall(txt)
        ]
        losses = [
            {'epoch': int(a), 'loss': float(b),
             'asl': float(c), 'ctr': float(d)}
            for a,b,c,d in LOSS_PATTERN.findall(txt)
        ]
        m = re.search(
            r'(?m)^\s*exp_dir:\s*(\S+)\s*$',
            txt
        )
        expdir = (
            (stage / m.group(1)).resolve()
            if m and not Path(m.group(1)).is_absolute()
            else Path(m.group(1)) if m else None
        )
        checkpoint = (
            expdir / 'checkpoints' / 'best_ema_model.pth'
            if expdir else None
        )
        indices_ok = (
            [v['epoch'] for v in vals] == list(range(epochs))
            and [v['epoch'] for v in losses] == list(range(epochs))
        )
        completed = (
            indices_ok
            and 'training over, best validation score:' in txt
            and checkpoint is not None
            and checkpoint.is_file()
            and checkpoint.stat().st_size > 1000000
        )
        if not completed:
            raise RuntimeError(
                f'Seed {seed} has an earlier log but is not '
                f'verifiably complete. '
                f'Validation={len(vals)}/{epochs}, '
                f'Loss={len(losses)}/{epochs}, '
                f'checkpoint={checkpoint}. '
                f'Original evidence preserved; no retraining.'
            )
        with open(record / 'epochs.csv', 'w', newline='') as f:
            w = csv.DictWriter(
                f, fieldnames=[
                    'epoch','loss','asl','ctr','map','ema_map'
                ]
            )
            w.writeheader()
            for loss_row, val_row in zip(losses, vals):
                w.writerow({**loss_row,
                            'map': val_row['map'],
                            'ema_map': val_row['ema_map']})
        best = max(vals, key=lambda x: x['ema_map'])
        failure = record / 'failure.json'
        old = json.loads(failure.read_text()) if failure.exists() else {}
        receipt = {
            'seed': seed,
            'epochs': epochs,
            'batch_size': batch,
            'start_or_end_utc': utc(),
            'wall_seconds': old.get('wall_s'),
            'gpu_memory_used_peak_mib_sampled': None,
            'gpu_memory_sampling_interval_seconds': 1,
            'best_epoch': best['epoch'],
            'best_val_ema_map': best['ema_map'],
            'last_val_raw_map': vals[-1]['map'],
            'first_epoch_mean_loss': losses[0]['loss'],
            'last_epoch_mean_loss': losses[-1]['loss'],
            'checkpoint': str(checkpoint),
            'checkpoint_sha256': sha(checkpoint),
            'checkpoint_bytes': checkpoint.stat().st_size,
            'experiment_dir': str(expdir),
            'recovered_from_completed_training': True,
            'note': (
                'Reconstructed from original completed console log '
                'and EMA checkpoint. Historical sampled VRAM is '
                'unavailable; do not substitute zero.'
            )
        }
        write_json(done, receipt)
        print(
            f'[RECOVERED] seed {seed}: '
            f'80-epoch checkpoint verified at {checkpoint}',
            flush=True
        )
        return receipt
    cmd=[sys.executable,'train.py','--model','mlic','--arch','resnet101','--data','voc_target3_official','--seed',str(seed),'--img-size','448','--batch-size',str(batch),'--max-epochs',str(epochs),'--num-heads','8','--enc-layers','1','--dec-layers','2','--num-steps','2','--lamda','1.0','--loss','asl','--gamma-neg','0.0','--lr','0.0001','--optimizer','AdamW','--lr-scheduler','OneCycleLR','--pct-start','0.4','--ema-decay','0.9994','--amp']
    write_json(record/'command.json',{'command':cmd,'start_utc':utc(),'python':sys.executable,'cwd':str(stage),'env':{'CUDA_VISIBLE_DEVICES':os.environ.get('CUDA_VISIBLE_DEVICES')}})
    # This isolated stage has an incrementing exp1/exp2/... . Determine new path by difference.
    exp_home=stage/'experiments'/'mlic_voc_target3_official'
    before=set(exp_home.iterdir()) if exp_home.exists() else set()
    stop=threading.Event(); samples=[]
    def watcher():
        while not stop.is_set():
            m=gpu_mem()
            if m is not None:samples.append(m)
            stop.wait(1.0)
    th=threading.Thread(target=watcher,daemon=True);th.start()
    start=time.monotonic();lines=[]
    print(f'\n========== TRAIN seed={seed} epochs={epochs} batch={batch} ==========',flush=True)
    with open(record/'console.log','w',encoding='utf-8') as f:
        p=subprocess.Popen(cmd,cwd=stage,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,bufsize=1)
        for line in p.stdout:
            f.write(line);f.flush();print(line,end='',flush=True);lines.append(line)
        rc=p.wait()
    wall=time.monotonic()-start;stop.set();th.join(timeout=3)
    after=set(exp_home.iterdir()) if exp_home.exists() else set();new=sorted(after-before)
    val=[{'epoch':int(a),'map':float(b),'ema_map':float(c)} for a,b,c in VAL_PATTERN.findall(''.join(lines))]
    loss=[{'epoch':int(a),'loss':float(b),'asl':float(c),'ctr':float(d)} for a,b,c,d in LOSS_PATTERN.findall(''.join(lines))]
    with open(record/'epochs.csv','w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=['epoch','loss','asl','ctr','map','ema_map']);w.writeheader()
        for i in range(min(len(val),len(loss))):w.writerow({**loss[i],**{k:v for k,v in val[i].items() if k!='epoch'}})

    # Resolve actual experiment directory from training output.
    match = re.search(
        r'(?m)^\s*exp_dir:\s*(\S+)\s*$',
        ''.join(lines)
    )
    expdir = None
    if match:
        candidate = Path(match.group(1))
        expdir = (
            candidate if candidate.is_absolute()
            else (stage / candidate).resolve()
        )
    ckpt = (
        expdir / 'checkpoints' / 'best_ema_model.pth'
        if expdir else None
    )

    if rc!=0 or len(val)!=epochs or len(loss)!=epochs or not ckpt or not ckpt.is_file():
        write_json(record/'failure.json',{'returncode':rc,'epochs_validated':len(val),'epochs_logged':len(loss),'expected_epochs':epochs,'candidate_exp_dirs':[str(p) for p in new],'wall_s':wall})
        raise RuntimeError(f'Seed {seed} incomplete: review {record / "console.log"}; no test evaluation')
    best=max(val,key=lambda x:x['ema_map'])
    receipt={'seed':seed,'epochs':epochs,'batch_size':batch,'start_or_end_utc':utc(),'wall_seconds':wall,'gpu_memory_used_peak_mib_sampled':max(samples) if samples else None,'gpu_memory_sampling_interval_seconds':1,'best_epoch':best['epoch'],'best_val_ema_map':best['ema_map'],'last_val_raw_map':val[-1]['map'],'first_epoch_mean_loss':loss[0]['loss'],'last_epoch_mean_loss':loss[-1]['loss'],'checkpoint':str(ckpt),'checkpoint_sha256':sha(ckpt),'checkpoint_bytes':ckpt.stat().st_size,'experiment_dir':str(expdir),'note':'wall_seconds includes train, validation, checkpoint I/O; GPU memory is 1-second sampled nvidia-smi, not torch max alloc.'}
    write_json(done,receipt)
    return receipt

def eval_worker(stage,ckpt,batch,out_path):
    sys.path.insert(0,str(stage))
    import numpy as np
    import torch
    from torch.utils.data import DataLoader
    from models.factory import create_model
    from lib.dataset import MLDataset
    from lib.utils import get_args
    from lib.metrics import VOCmAP
    from scipy.stats import rankdata
    from argparse import Namespace
    parser=get_args(parsing=False)
    cfg=parser.parse_args(['--model','mlic','--arch','resnet101','--data','voc_target3_official','--img-size','448','--num-heads','8','--enc-layers','1','--dec-layers','2','--num-steps','2','--lamda','1.0','--loss','asl','--gamma-neg','0.0'])
    cfg.label_path=str(stage/'data'/'voc_target3_official'/'label.txt')
    cfg.test_path=str(stage/'data'/'voc_target3_official'/'holdout_test.txt')
    cfg.num_classes=3
    # Ensure checkpoint exists before model construction, then load exact EMA checkpoint.
    if not Path(ckpt).is_file():raise FileNotFoundError(ckpt)
    ds=MLDataset(cfg,cfg.test_path,training=False)
    dl=DataLoader(ds,batch_size=batch,shuffle=False,num_workers=2)
    model=create_model(cfg.model,cfg=cfg).cuda().eval()
    sd=torch.load(ckpt,map_location='cpu',weights_only=True)
    if next(iter(sd)).startswith('module.'):
        sd={k[7:]:v for k,v in sd.items()}
    model.load_state_dict(sd,strict=True)
    preds=[];truth=[];paths=[]
    with torch.inference_mode():
        for b in dl:
            p=torch.sigmoid(model(b['img'].cuda())['logits']).cpu().numpy()
            preds.append(p);truth.append(b['target'].numpy());paths.extend(b['img_path'])
    scores=np.concatenate(preds);y=np.concatenate(truth)
    assert scores.shape==(475,3) and y.shape==(475,3)
    metric=VOCmAP(3,year='2012',ignore_path=None);metric.reset();metric.update(scores,y);ap,mapval=metric.compute()
    auc=[]
    for j in range(3):
        yy=y[:,j];ss=scores[:,j];np1=(yy==1).sum();nn=(yy==0).sum()
        auc.append(float((rankdata(ss,method='average')[yy==1].sum()-np1*(np1+1)/2)/(np1*nn)) if np1 and nn else None)
    result={'model_checkpoint':str(ckpt),'checkpoint_sha256':sha(ckpt),'num_examples':475,'labels':LABELS,'map_voc2012':float(mapval),'macro_auc':sum(auc)/len(auc) if all(x is not None for x in auc) else None,'per_label_ap':dict(zip(LABELS,[float(x) for x in ap])),'per_label_auc':dict(zip(LABELS,auc)),'evaluation_utc':utc(),'test_txt_sha256':sha(stage/'data'/'voc_target3_official'/'holdout_test.txt')}
    write_json(Path(out_path),result)
    with open(Path(out_path).with_suffix('.predictions.csv'),'w',newline='') as f:
        w=csv.writer(f);w.writerow(['path']+[f'true_{s}' for s in LABELS]+[f'score_{s}' for s in LABELS])
        for path,t,p in zip(paths,y,scores):w.writerow([path]+[int(v) for v in t]+[float(v) for v in p])
    print(json.dumps(result,indent=2),flush=True)

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--repo',default='/mnt/F/M11307316/coco')
    p.add_argument('--out',default='/mnt/F/M11307316/run_Final/CoCo2026_Official_Target3_v1')
    p.add_argument('--epochs',type=int,default=80)
    p.add_argument('--batch-size',type=int,default=2)
    p.add_argument('--seeds',default='0,1,2,3,4')
    p.add_argument('--final-test',action='store_true',help='Evaluate holdout Test475 exactly once after every seed is finished')
    p.add_argument('--preflight-only',action='store_true')
    p.add_argument('--eval-worker',action='store_true',help=argparse.SUPPRESS)
    p.add_argument('--ckpt',help=argparse.SUPPRESS)
    p.add_argument('--stage',help=argparse.SUPPRESS)
    p.add_argument('--eval-out',help=argparse.SUPPRESS)
    a=p.parse_args()
    if a.eval_worker:
        eval_worker(Path(a.stage),a.ckpt,a.batch_size,a.eval_out);return
    repo=Path(a.repo).resolve();out=Path(a.out).resolve()
    seeds=[int(v) for v in a.seeds.split(',')]
    if len(set(seeds))!=len(seeds) or not seeds or a.epochs<1 or a.batch_size<1:raise ValueError('Invalid run settings')
    print('===== CoCo Frozen Target3 preflight =====',flush=True)
    stats=preflight(repo)
    print(json.dumps(stats,indent=2),flush=True)
    if a.preflight_only:
        print('PREFLIGHT PASS; no training or test evaluation');return
    if a.final_test and (seeds!=[0,1,2,3,4] or a.epochs!=80):raise RuntimeError('Final test requires frozen 80 epochs and five seeds 0–4')
    out.mkdir(parents=True,exist_ok=True)
    stage=make_stage(repo,out,stats)
    if a.final_test and (out/'FINAL_TEST_LOCK.json').exists():
        raise RuntimeError('Holdout test already finalized; do not reevaluate for tuning')
    receipts=[run_seed(stage,out,seed,a.epochs,a.batch_size) for seed in seeds]
    write_json(out/'audit'/'training_summary.json',receipts)
    if not a.final_test:
        print('TRAINING COMPLETED. Test475 NOT inspected. Use --final-test only after protocol is frozen.',flush=True)
        return
    lock=out/'FINAL_TEST_LOCK.json'
    write_json(lock,{'created_utc':utc(),'status':'evaluation_started','seed_checkpoints':{str(r['seed']):r['checkpoint_sha256'] for r in receipts}})
    try:
        for r in receipts:
            res=out/f'seed_{r["seed"]}'/'test475_metrics.json'
            cmd=[sys.executable,str(Path(__file__).resolve()),'--eval-worker','--stage',str(stage),'--ckpt',r['checkpoint'],'--eval-out',str(res),'--batch-size',str(a.batch_size)]
            with open(out/f'seed_{r["seed"]}'/'test475_console.log','w') as f:
                x=subprocess.run(cmd,cwd=stage,stdout=f,stderr=subprocess.STDOUT)
            if x.returncode!=0 or not res.is_file():raise RuntimeError(f'Final test failed for seed {r["seed"]}; see log')
        import statistics
        reports=[json.loads((out/f'seed_{s}'/'test475_metrics.json').read_text()) for s in seeds]
        summary={'status':'final_test_complete','seeds':seeds,'auc_mean':statistics.mean(r['macro_auc'] for r in reports),'auc_sample_sd':statistics.stdev(r['macro_auc'] for r in reports),'map_mean':statistics.mean(r['map_voc2012'] for r in reports),'map_sample_sd':statistics.stdev(r['map_voc2012'] for r in reports),'note':'Different architectures/hardware/training budgets must not be compared as pure pairing effects'}
        write_json(out/'FINAL_TEST_SUMMARY.json',summary)
        write_json(lock,{'created_utc':utc(),'status':'complete','seed_checkpoints':{str(r['seed']):r['checkpoint_sha256'] for r in receipts}})
        print('FINAL TEST COMPLETED',json.dumps(summary,indent=2),flush=True)
    except Exception:
        print('FINAL_TEST_LOCK retained to prevent accidental repeated test inspection. Review logs.',flush=True)
        raise
if __name__=='__main__':main()
