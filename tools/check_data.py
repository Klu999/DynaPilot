"""Validate prepared NuScenes metadata and all referenced image files."""
import argparse
import json
from pathlib import Path

def inspect(path, root):
    rows=json.loads(Path(path).read_text())
    if rows and isinstance(rows[0],list):rows=[r for scene in rows for r in scene]
    if not rows:raise ValueError('Empty split: '+path)
    tokens=set();scenes=set();missing=[]
    required=('camera_intrinsic','camera_rotation_matrix_inv','camera_translation_inv')
    for row in rows:
        if not row.get('sample_token') or not row.get('scene_token'):
            raise ValueError('Missing sample_token/scene_token in '+path)
        if row['sample_token'] in tokens:raise ValueError('Duplicate sample token in '+path)
        tokens.add(row['sample_token']);scenes.add(row['scene_token'])
        if len(row.get('imgs',[]))!=5:raise ValueError('Expected five frames per sample')
        if not row.get('future_poses'):raise ValueError('Missing future_poses')
        if any(k not in row for k in required):raise ValueError('Missing camera calibration')
        for image in row['imgs']:
            p=Path(image) if Path(image).is_absolute() else Path(root)/image
            if not p.is_file() and len(missing)<10:missing.append(str(p))
    if missing:raise FileNotFoundError('Missing images (first 10): '+str(missing))
    return tokens,scenes

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data-root',required=True)
    p.add_argument('--train-json',required=True)
    p.add_argument('--val-json',required=True)
    a=p.parse_args()
    train,train_scenes=inspect(a.train_json,a.data_root)
    val,val_scenes=inspect(a.val_json,a.data_root)
    if train&val or train_scenes&val_scenes:raise ValueError('Train/val samples or scenes overlap')
    print(json.dumps({'valid':True,'train_samples':len(train),'val_samples':len(val),
                      'train_scenes':len(train_scenes),'val_scenes':len(val_scenes)}))

if __name__=='__main__':main()
