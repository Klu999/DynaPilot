"""Exercise model save, reload, forward evaluation and visualization on CPU."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from tools.create_smoke_data import create


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', required=True)
    parser.add_argument('--skip-selector', action='store_true', help=argparse.SUPPRESS)
    args = parser.parse_args()
    output = Path(args.output).resolve()
    if output.exists():
        raise FileExistsError('Choose a new smoke-test output directory')
    data = create(output / 'data')
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE='1', CUDA_VISIBLE_DEVICES='',
               MPLCONFIGDIR=str(output / 'mpl'))

    def run(arguments):
        subprocess.run([sys.executable, '-B', *map(str, arguments)], cwd=ROOT, env=env, check=True)

    run(['-m', 'unittest', 'discover', '-s', 'tests', '-v'])
    run(['tools/check_data.py', '--data-root', data, '--train-json', data / 'train.json',
         '--val-json', data / 'val.json'])

    import torch
    from dynapilot_model import DynaPilotNetwork
    from runtime import load_model, trajectory_candidates

    torch.manual_seed(42)
    torch.set_num_threads(2)
    config = dict(M=6, num_pts=33, backbone_name='resnet18', use_pretrained_backbone=False,
                  traj_d_model=128, traj_num_layers=1, traj_nhead=4)
    model = DynaPilotNetwork(**config).eval()
    image = torch.randn(1, 15, 224, 480)
    with torch.no_grad():
        expected = model(image)
    checkpoint = output / 'core_model.pth'
    torch.save({'format_version': 2, 'network_config': config,
                'model_state_dict': model.state_dict()}, checkpoint)
    restored, payload = load_model(checkpoint, 'cpu')
    with torch.no_grad():
        actual = restored(image)
    torch.testing.assert_close(actual[0], expected[0])
    torch.testing.assert_close(trajectory_candidates(actual), trajectory_candidates(expected))
    assert trajectory_candidates(actual).shape == (1, 6, 33, 2)
    del model, restored, payload, expected, actual

    shared = ['--data-root', data, '--device', 'cpu', '--batch-size', 1, '--workers', 0, '--threads', 2]
    run(['evaluate.py', *shared, '--checkpoint', checkpoint, '--split', data / 'val.json',
         '--output', output / 'core_eval'])
    run(['visualize.py', *shared, '--checkpoint', checkpoint, '--split', data / 'val.json',
         '--max-samples', 1, '--output', output / 'visualization'])
    report = json.loads((output / 'core_eval' / 'metrics.json').read_text())
    assert report['samples'] == 2
    assert all(__import__('math').isfinite(value) for value in report['metrics'].values())
    assert (output / 'visualization' / 'sample_000000.png').stat().st_size > 1000
    (output / 'acceptance.json').write_text(json.dumps({
        'passed': True, 'synthetic_data_only': True, 'checkpoint_roundtrip': True,
        'evaluations': {'core': report}}, indent=2) + '\n')
    print('PASS: ' + str(output / 'acceptance.json'))


if __name__ == '__main__':
    main()
