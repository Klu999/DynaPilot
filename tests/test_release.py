import json
from pathlib import Path
import tempfile
import unittest
import torch

from dynapilot_model import trajectory_time_anchors
from objectives import candidate_labels
from runtime import validate_splits, trajectory_candidates
from utils import get_val_metric

class ReleaseTests(unittest.TestCase):
    def test_exact_time_linear_trajectory(self):
        times=trajectory_time_anchors(33)
        gt=torch.zeros(1,33,3);gt[0,:,0]=times*3
        candidates=gt[:,:,:2].unsqueeze(1).repeat(1,2,1,1)
        candidates[:,1,:,1]=2
        fde,ade=candidate_labels(candidates,gt)
        torch.testing.assert_close(fde[0,0],torch.zeros(3))
        torch.testing.assert_close(fde[0,1],torch.full((3,),2.))
        torch.testing.assert_close(ade,torch.tensor([[0.,2.]]))

    def test_validation_distance_geometry(self):
        ground_truth = torch.zeros(1, 33, 3)
        candidates = torch.zeros(1, 2, 33, 3)
        candidates[:, 1, :, 0] = 3.
        candidates[:, 1, :, 1] = 4.
        metrics = get_val_metric(torch.tensor([[0., 1.]]), candidates, ground_truth, namespace=None)
        torch.testing.assert_close(metrics['eucliden_0_10'], torch.full((33,), 5.))
        torch.testing.assert_close(metrics['l2_dist'], torch.tensor([25. / 3.]))
        self.assertFalse(metrics['cls_acc'].item())

    def test_split_overlap_is_rejected(self):
        with tempfile.TemporaryDirectory() as d:
            a,b=Path(d)/'train.json',Path(d)/'val.json'
            a.write_text(json.dumps([{'sample_token':'a','scene_token':'same'}]))
            b.write_text(json.dumps([{'sample_token':'b','scene_token':'same'}]))
            with self.assertRaisesRegex(ValueError,'overlap'):validate_splits(a,b)
            b.write_text(json.dumps([{'sample_token':'b','scene_token':'different'}]))
            validate_splits(a,b)
            with self.assertRaises(FileNotFoundError):validate_splits(a,Path(d)/'missing.json')

    def test_core_and_refined_candidates(self):
        raw=torch.zeros(2,6,33,3)
        refined=torch.ones(2,6,33,2)
        self.assertEqual(trajectory_candidates((None,raw,{})).shape,(2,6,33,2))
        self.assertTrue(torch.equal(trajectory_candidates((None,raw,{'v10_refined_trajectories':refined})),refined))

if __name__=='__main__':unittest.main()
