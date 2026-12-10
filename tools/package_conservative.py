"""Package equal-weight refinement models and an immutable reference delta."""
import argparse, copy, hashlib, json
from pathlib import Path
import torch


def digest(path):
    h=hashlib.sha256()
    with open(path,'rb') as f:
        for data in iter(lambda:f.read(8*1024*1024),b''):h.update(data)
    return h.hexdigest()


def package(baseline, models, output, radius3=1.5, radius6=3.):
    output=Path(output)
    if output.exists():raise FileExistsError(output)
    if radius3<=0 or radius6<=0:raise ValueError('Trust-region radii must be positive')
    original=torch.load(baseline,map_location='cpu',weights_only=True,mmap=True)
    sources=[torch.load(p,map_location='cpu',weights_only=True,mmap=True) for p in models]
    if original['format_version']!=1 or original.get('trust_region'):
        raise ValueError('Use an unwrapped native format-1 reference checkpoint')
    if any(a['network_config']!=original['network_config'] or a['selector_config']!=original['selector_config'] for a in sources):
        raise ValueError('Models must share network and selector configurations')
    payload=copy.copy(sources[0])
    for group in ['model_state_dict','selector_state_dict']:
        if any(set(a[group])!=set(original[group]) for a in sources):
            raise ValueError('Checkpoint parameter keys differ: '+group)
        state={}
        for key,value in original[group].items():
            values=[a[group][key] for a in sources]
            if all(torch.equal(v,values[0]) for v in values):
                state[key]=values[0].clone()  # exact frozen-state preservation
            elif value.is_floating_point():state[key]=torch.stack(values).mean(0)
            else:raise ValueError('Non-floating states differ: '+key)
        payload[group]=state
    overrides={key:value.clone() for key,value in original['model_state_dict'].items()
               if not torch.equal(value,payload['model_state_dict'][key])}
    reference=dict(payload['model_state_dict']);reference.update(overrides)
    assert all(torch.equal(reference[k],v) for k,v in original['model_state_dict'].items())
    payload['trust_region']=dict(radius3_m=radius3,radius6_m=radius6,
        reference_parent_overrides=overrides,
        reference_selector_state_dict={k:v.clone() for k,v in original['selector_state_dict'].items()},
        baseline_sha256=digest(baseline),source_model_sha256=[digest(p) for p in models],
        policy='equal model weight average followed by fixed selected-path trust region',
        runtime_inputs='five front-camera frames, route and calibration; no measured ego motion')
    output.parent.mkdir(parents=True,exist_ok=True)
    torch.save(payload,output)
    return dict(output=str(output),sha256=digest(output),reference_overridden_tensors=len(overrides),
                source_models=len(models),reference_restored_exactly=True)


def main():
    p=argparse.ArgumentParser(__doc__)
    p.add_argument('--baseline',required=True);p.add_argument('--models',nargs='+',required=True)
    p.add_argument('--output',required=True);p.add_argument('--radius3',type=float,default=1.5)
    p.add_argument('--radius6',type=float,default=3.)
    a=p.parse_args();torch.set_num_threads(4)
    print(json.dumps(package(a.baseline,a.models,a.output,a.radius3,a.radius6),indent=2))

if __name__=='__main__':main()
