"""Create tiny synthetic camera/trajectory data for software tests, not accuracy claims."""
import argparse
import json
from pathlib import Path
import numpy as np
from PIL import Image

def create(destination):
    destination=Path(destination)
    destination.mkdir(parents=True,exist_ok=True)
    rows=[]
    rotation=[[0.,0.,1.],[-1.,0.,0.],[0.,-1.,0.]]
    for i in range(4):
        images=[]
        for frame in range(5):
            name=f'images/scene{i}_frame{frame}.png'
            p=destination/name;p.parent.mkdir(exist_ok=True)
            pixels=np.zeros((224,480,3),dtype=np.uint8)
            pixels[:,:,0]=40+i*20;pixels[:,:,1]=np.arange(480,dtype=np.uint16)[None,:]%256
            pixels[:,:,2]=80+frame*20
            Image.fromarray(pixels).save(p)
            images.append(name)
        rows.append({'sample_token':f'synthetic_sample_{i}','scene_token':f'synthetic_scene_{i}',
                     'imgs':images,'future_poses':[[float(t*4),float(i*.05*t),0.] for t in np.linspace(0,10,21)],
                     'route_command_id':0,'oracle_route_command_id':0,
                     'camera_intrinsic':[[400.,0.,240.],[0.,400.,112.],[0.,0.,1.]],
                     'camera_rotation_matrix_inv':np.asarray(rotation).T.tolist(),
                     'camera_translation_inv':[-1.5,0.,-1.5],
                     'camera_to_ego_rotation':rotation,'camera_to_ego_translation':[1.5,0.,1.5]})
    for name,data in [('train.json',rows[:2]),('val.json',rows[2:])]:
        (destination/name).write_text(json.dumps(data,indent=2)+'\n')
    return destination

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output',required=True)
    print(create(p.parse_args().output))
