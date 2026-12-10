"""Extract the self-contained original reference for comparisons or retraining."""
import argparse,sys
from pathlib import Path
import torch
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from runtime import restore_reference_payload

def main():
    p=argparse.ArgumentParser(__doc__);p.add_argument('--checkpoint',default='models/best_model.pth')
    p.add_argument('--output',required=True);a=p.parse_args();out=Path(a.output)
    if out.exists():raise FileExistsError(out)
    payload=torch.load(a.checkpoint,map_location='cpu',weights_only=True)
    reference=restore_reference_payload(payload);out.parent.mkdir(parents=True,exist_ok=True)
    torch.save(reference,out);print('Saved reference: '+str(out))

if __name__=='__main__':main()
