"""Check runtime imports, Python compatibility."""
from pathlib import Path
import importlib
import json
import sys

def main():
    errors=[]
    if not (3,8)<=sys.version_info[:2]<=(3,10):
        errors.append('Supported Python versions: 3.8-3.10')
    versions={}
    for name in ['torch','torchvision','numpy','scipy','PIL','cv2','matplotlib','tqdm','tensorboard','nuscenes','shapely','pyquaternion']:
        try:
            module=importlib.import_module(name)
            versions[name]=getattr(module,'__version__','import OK')
        except Exception as exc:
            errors.append(name+': '+str(exc))
    if 'torch' in sys.modules:
        versions['cuda_available']=sys.modules['torch'].cuda.is_available()
    print(json.dumps({'python':sys.version.split()[0],'versions':versions,'errors':errors},indent=2))
    return bool(errors)

if __name__=='__main__':
    raise SystemExit(main())
