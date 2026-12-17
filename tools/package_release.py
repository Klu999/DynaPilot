"""Create a clean source ZIP without datasets, run outputs or credentials."""
import argparse
import hashlib
from pathlib import Path
import zipfile

ROOT=Path(__file__).resolve().parents[1]
TOP={'.gitignore','.gitattributes','README.md','LICENSE','requirements.txt','requirements-torch.txt','environment.yml','SHA256SUMS'}
DIRS={'tools','scripts','tests','utils_comma2k19','.github','docs'}

def release_files():
    files=[]
    for p in ROOT.rglob('*'):
        if not p.is_file() or p.is_symlink():continue
        rel=p.relative_to(ROOT)
        if any(s in rel.parts for s in ('__pycache__','.git','.venv')):continue
        if len(rel.parts)==1:
            if p.suffix!='.py' and p.name not in TOP:continue
        elif rel.parts[0] not in DIRS:continue
        if p.suffix in {'.pyc','.log','.pth','.pt','.ckpt','.safetensors','.onnx','.bin','.npz','.npy'}:continue
        files.append(p)
    return sorted(files)

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',required=True)
    a=parser.parse_args();out=Path(a.output).resolve()
    if out.exists():raise FileExistsError('Refusing to overwrite '+str(out))
    files=[p for p in release_files() if p.name!='SHA256SUMS']
    (ROOT/'SHA256SUMS').write_text(''.join(hashlib.sha256(p.read_bytes()).hexdigest()+'  '+p.relative_to(ROOT).as_posix()+'\n' for p in files))
    files.append(ROOT/'SHA256SUMS')
    out.parent.mkdir(parents=True,exist_ok=True)
    with zipfile.ZipFile(out,'w',zipfile.ZIP_DEFLATED) as archive:
        for path in sorted(files):archive.write(path,ROOT.name+'/'+path.relative_to(ROOT).as_posix())
    print('Packaged '+str(len(files))+' files: '+str(out))

if __name__=='__main__':main()
