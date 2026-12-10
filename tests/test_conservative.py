import unittest
import torch
from torch import nn
from conservative_planner import bounded_update, ConservativePlanner
from dynapilot_model import trajectory_time_anchors,interpolate_trajectory_at_time


class Dummy(nn.Module):
    def __init__(self,paths,choice):
        super().__init__();self.paths=nn.Parameter(paths.clone());self.choice=choice
    def forward(self,image,**kwargs):
        paths=self.paths.expand(len(image),-1,-1,-1)
        logits=paths.new_zeros(len(image),paths.size(1));logits[:,self.choice]=1.
        mu=torch.cat([paths,torch.zeros_like(paths[...,:1])],-1)
        return logits,mu,torch.zeros_like(mu),None,{'v10_refined_trajectories':paths}


class ConservativeTests(unittest.TestCase):
    def test_bounds_and_identity(self):
        t=trajectory_time_anchors(33)
        reference=torch.stack([t*5,t*0],-1)[None]
        updated,alpha=bounded_update(reference,reference)
        self.assertTrue(torch.equal(updated,reference));self.assertEqual(float(alpha),1.)
        proposed=reference+torch.stack([t*2,t*0],-1)[None]
        updated,alpha=bounded_update(proposed,reference)
        self.assertAlmostEqual(float(alpha),.25,places=5)
        for horizon,radius in [(3.,1.5),(6.,3.)]:
            error=interpolate_trajectory_at_time(updated-reference,horizon).norm(dim=-1)
            self.assertLessEqual(float(error),radius+1e-5)
        with self.assertRaises(ValueError):bounded_update(proposed,reference,radius3=0)

    def test_reference_uses_its_selected_path_and_stays_frozen(self):
        t=trajectory_time_anchors(33)
        def path(speed):return torch.stack([t*speed,t*0],-1)
        reference=Dummy(torch.stack([path(20),path(5)])[None],1)
        primary=Dummy(torch.stack([path(10),path(2)])[None],0)
        model=ConservativePlanner(primary,reference).train()
        self.assertFalse(model.reference.training)
        self.assertTrue(all(not p.requires_grad for p in model.reference.parameters()))
        output=model(torch.zeros(1,15,8,8))
        selected=output[-1]['v10_refined_trajectories'][:,0]
        torch.testing.assert_close(selected,path(5.5)[None],rtol=1e-5,atol=1e-5)
        self.assertEqual(int(output[0].argmax(1)),0)
        torch.testing.assert_close(output[1][...,:2],output[-1]['v10_refined_trajectories'])


if __name__=='__main__':unittest.main()
