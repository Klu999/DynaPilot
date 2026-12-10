"""Reproduce short candidate/decoder adaptation using only calibrated images.

The packaged original reference is used as initialization for every seed.
The frozen frontend is cached once; all labels stay outside model inputs.
"""
import os
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
import argparse,copy,gc,json,time
from pathlib import Path
import torch
from runtime import load_model,model_from_payload,restore_reference_payload,make_loader,to_device,validate_splits
from refinement_training import (SPATIAL_KEYS,seed_all,digest,write,log,configure,FeatureDataset,train)


@torch.no_grad()
def export(args,payload,split,directory):
    directory=Path(directory)
    fingerprint=dict(checkpoint_sha256=digest(args.checkpoint),split_sha256=digest(split),
        code_sha256=digest(__file__),
        frontend_code={name:digest(Path(__file__).parent/name) for name in ['runtime.py','data_nuscenes.py','dynapilot_model.py','pure_visual_experiment.py']},
        feature_dtype='spatial float16; observations, labels and reference outputs float32')
    if (directory/'manifest.json').exists():
        meta=json.loads((directory/'manifest.json').read_text())
        if meta['fingerprint']!=fingerprint:raise ValueError('Stale frontend cache; use a new directory')
        return
    if directory.exists() and list(directory.glob('*.pt')):raise FileExistsError('Interrupted cache: '+str(directory))
    directory.mkdir(parents=True,exist_ok=True);seed_all(2026)
    model=model_from_payload(payload,args.device).requires_grad_(False).eval();captured={}
    def hook(module,inputs,kwargs):captured.update({k:v for k,v in kwargs.items() if torch.is_tensor(v)})
    handle=model.parent.traj_head.register_forward_pre_hook(hook,with_kwargs=True)
    dl=make_loader(split,args.data_root,args.export_batch,args.workers)
    rows=json.loads(Path(split).read_text());rows=[r for s in rows for r in s] if isinstance(rows[0],list) else rows
    arrays={};shards=[];seen=0;start=0
    for batch in dl:
        data=to_device(batch,args.device);output=model(data['image'],route_cmd=data['route'],calib=data['calib'])
        item={k:captured[k].detach().cpu().half() for k in SPATIAL_KEYS if k in captured}
        for k in ['route_probs','visual_route_probs']:
            if k in captured:item[k]=captured[k].detach().cpu()
        item.update(obs_enc=output[-1]['obs_enc'].cpu(),visual=model.parent._experiment_visual.cpu(),
            route=data['route'].cpu(),gt=data['gt'].cpu(),base_logits=output[0].cpu(),
            base_trajectories=output[-1]['v10_refined_trajectories'].cpu(),index=torch.arange(seen,seen+len(data['gt'])))
        for k,v in item.items():arrays.setdefault(k,[]).append(v)
        seen+=len(data['gt'])
        if len(arrays['gt'])==4 or seen==len(rows):
            packed={k:torch.cat(v) for k,v in arrays.items()};filename='shard_%04d.pt'%len(shards)
            torch.save(packed,directory/filename);shards.append(dict(file=filename,n=seen-start));start=seen;arrays={}
            log(dict(export=str(directory),samples=seen,total=len(rows)))
    handle.remove()
    if seen!=len(rows):raise ValueError('Incomplete frontend export')
    write(directory/'manifest.json',dict(n=seen,shards=shards,scene_tokens=[r['scene_token'] for r in rows],fingerprint=fingerprint))
    del model,dl;gc.collect()
    if args.device.startswith('cuda'):torch.cuda.empty_cache()


def main(objective=None):
    p=argparse.ArgumentParser(__doc__)
    p.add_argument('--checkpoint',default='models/best_model.pth');p.add_argument('--data-root',required=True)
    p.add_argument('--train-json',required=True);p.add_argument('--val-json',required=True)
    p.add_argument('--cache-dir',required=True);p.add_argument('--output',required=True)
    p.add_argument('--epochs',type=int,choices=range(5,9),default=5)
    p.add_argument('--seed',type=int,default=2026);p.add_argument('--lr',type=float,default=3e-6)
    p.add_argument('--device',default='cuda');p.add_argument('--batch',type=int,default=16)
    p.add_argument('--export-batch',type=int,default=16);p.add_argument('--workers',type=int,default=2)
    args=p.parse_args()
    if not callable(objective):
        raise RuntimeError("A training objective callable is required.")
    if args.device!='cuda':p.error('This reference training recipe uses CUDA; CPU pipeline tests use train.py/train_core.py')
    validate_splits(args.train_json,args.val_json)
    out=Path(args.output)
    if out.exists():raise FileExistsError(out)
    payload=torch.load(args.checkpoint,map_location='cpu',weights_only=True)
    payload=restore_reference_payload(payload)
    if payload['format_version']!=1:raise ValueError('Use the bundled native visual checkpoint')
    cache=Path(args.cache_dir)
    # The validation split is checked for overlap but is not opened for epoch selection.
    export(args,payload,args.train_json,cache/'fit')
    out.mkdir(parents=True);seed_all(args.seed,training=True)
    model=model_from_payload(payload,args.device)
    config=dict(name='joint_decoder',epochs=args.epochs,lr=args.lr,tube=True,decoder=True,rank=True,turn_weight=1.)
    names=configure(model,config);model.eval()
    write(out/'config.json',dict(args=vars(args),strategy=config,trainable_names=names,
        validation_used_for_selection=False,epochs_fixed_before_validation=True,
        labels='future trajectory only; no historical ego motion inputs or labels needed for this adopted strategy'))
    dataset=FeatureDataset(cache/'fit');train(model,dataset,config,args,out,'refit',objective=objective)
    artifact=dict(payload)
    artifact['model_state_dict']={k:v.detach().cpu().clone() for k,v in model.parent.state_dict().items()}
    artifact['selector_state_dict']={k:v.detach().cpu().clone() for k,v in model.selector.state_dict().items()}
    artifact['core_trial_config']=config
    artifact['refinement_seed']=args.seed
    torch.save(artifact,out/'model.pth')
    log(dict(saved=str(out/'model.pth'),seed=args.seed,epochs=args.epochs))


if __name__=='__main__':main()
