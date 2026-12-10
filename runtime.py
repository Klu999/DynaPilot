"""Shared native model loading and calibrated camera input pipeline."""
import argparse
import torch
from torch.utils.data import DataLoader, Dataset, Subset

from data_nuscenes import NuScenesSequenceDataset
from dynapilot_model import DynaPilotNetwork, SpatialCandidateCostHead, OdometryCandidateCostHead
from pure_visual_experiment import ControlledVisualSelector, PureVisualDeployment, install_visual_capture


CALIBRATION_KEYS = ("camera_intrinsic", "camera_rotation_matrix_inv", "camera_translation_inv",
                    "camera_to_ego_rotation", "camera_to_ego_translation")


def load_model(checkpoint="models/best_model.pth", device="cpu"):
    payload = torch.load(checkpoint, map_location="cpu", weights_only=True)
    if not isinstance(payload, dict) or payload.get("format_version") not in (1, 2, 3, 4):
        raise ValueError("Use the bundled checkpoint or a checkpoint saved by train.py/train_core.py in this release")
    return model_from_payload(payload, device), payload


def model_from_payload(payload, device="cpu", include_reference=True):
    if payload.get('format_version') == 4:
        from exploration_planner import AdaptiveModule, AdaptivePlanner
        raw = dict(payload)
        item = raw.pop('adaptive_refinement')
        raw['format_version'] = 1
        base = model_from_payload(raw, device, include_reference=True)
        module = AdaptiveModule(item['config'])
        module.load_state_dict(item['state_dict'], strict=True)
        return AdaptivePlanner(base, module.to(device)).to(device).eval()
    if payload.get('format_version') == 3:
        from progress_planner import ProgressHead, ProgressPlanner
        base_payload = dict(payload)
        progress = base_payload.pop('progress_refinement')
        base_payload['format_version'] = 1
        base = model_from_payload(base_payload, device, include_reference=True)
        head = ProgressHead(**progress['config'])
        head.load_state_dict(progress['state_dict'], strict=True)
        return ProgressPlanner(base, head.to(device)).to(device).eval()
    config = dict(payload["network_config"])
    config.update(use_pretrained_backbone=False, intention_bank_path=None)
    if config.get("proposal_future_bev_history"):
        raise ValueError("Historical ego odometry is not a visual input")
    parent = DynaPilotNetwork(**config)
    state = payload["model_state_dict"]
    if any(key.startswith("selector_layer3.") for key in state):
        parent.enable_selector_visual_branch()
    prefix = "traj_head.proposal_future_tube.candidate_pair_rank_head."
    if prefix + "spatial_cost_head.token_proj.1.weight" in state:
        head = parent.traj_head.proposal_future_tube.candidate_pair_rank_head
        head.spatial_cost_head = SpatialCandidateCostHead.from_saved_state(
            head.candidate_norm.normalized_shape[0], state, prefix + "spatial_cost_head.")
    if prefix + "motion_cost_head.history.1.weight" in state:
        head = parent.traj_head.proposal_future_tube.candidate_pair_rank_head
        head.motion_cost_head = OdometryCandidateCostHead.from_saved_state(state, prefix + "motion_cost_head.")
    parent.load_state_dict(state, strict=True)
    if any(key.endswith("motion_cost_scale") and value.ne(0).any() for key, value in state.items()):
        raise ValueError("Checkpoint has an active odometry branch")
    if payload["format_version"] == 2:
        return parent.to(device).eval()
    selector_config = payload["selector_config"]
    selector = ControlledVisualSelector(selector_config["evidence_mode"], selector_config["width"])
    selector.load_state_dict(payload["selector_state_dict"], strict=True)
    install_visual_capture(parent)
    model = PureVisualDeployment(parent, selector, selector_config["weight6"],
                                 selector_config["scale"], selector_config["residual"])
    model = model.to(device).eval()
    trust = payload.get("trust_region")
    if trust and include_reference:
        from conservative_planner import ConservativePlanner
        reference_payload = restore_reference_payload(payload)
        reference = model_from_payload(reference_payload, device, include_reference=False)
        model = ConservativePlanner(model, reference, trust["radius3_m"], trust["radius6_m"])
    return model.to(device).eval()


def restore_reference_payload(payload):
    """Recover the immutable pre-adaptation model without external downloads."""
    result = dict(payload)
    if result.get('format_version') == 4:
        result.pop('adaptive_refinement')
        result['format_version'] = 1
    if result.get('format_version') == 3:
        result.pop('progress_refinement')
        result['format_version'] = 1
    trust = result.pop('trust_region', None)
    if trust:
        state = dict(payload['model_state_dict'])
        unknown = set(trust['reference_parent_overrides']) - set(state)
        if unknown:raise ValueError('Unknown reference parameter keys: ' + str(sorted(unknown)))
        state.update(trust['reference_parent_overrides'])
        result['model_state_dict'] = state
        result['selector_state_dict'] = trust['reference_selector_state_dict']
        result.pop('core_trial_config', None)
        result.pop('short_trial_confirmation', None)
    return result


def trajectory_candidates(output):
    """Use refined proposals when available, otherwise the core decoder output."""
    refined = output[-1].get("v10_refined_trajectories")
    return (refined if refined is not None else output[1])[..., :2]


def validate_splits(train_json, val_json):
    """Reject missing, empty or overlapping splits before starting training."""
    import json
    from pathlib import Path
    if Path(train_json).resolve() == Path(val_json).resolve():
        raise ValueError("Training and validation must use different JSON files")
    def read(path):
        with open(path, encoding="utf-8") as handle:
            rows = json.load(handle)
        if rows and isinstance(rows[0], list):
            rows = [row for scene in rows for row in scene]
        if not rows:
            raise ValueError("Empty dataset split: " + str(path))
        tokens = {row.get("sample_token") for row in rows} - {None}
        scenes = {row.get("scene_token") for row in rows} - {None}
        if not tokens or not scenes:
            raise ValueError("Each prepared split must include sample_token and scene_token")
        return tokens, scenes
    train_tokens, train_scenes = read(train_json)
    val_tokens, val_scenes = read(val_json)
    if train_tokens & val_tokens or train_scenes & val_scenes:
        raise ValueError("Training and validation overlap by sample or scene; prepare separate scene splits")


class ModelDataset(Dataset):
    def __init__(self, split, root, mode="val"):
        self.source = NuScenesSequenceDataset(split, root, mode=mode, view_transform=False)

    def __len__(self):
        return len(self.source)

    def __getitem__(self, index):
        sample = self.source[index]
        missing = [key for key in CALIBRATION_KEYS if key not in sample]
        if missing:
            raise ValueError("Prepared sample is missing camera calibration: " + str(missing))
        return {"image": sample["seq_input_img"].flatten(0, 1),
                "gt": sample["seq_future_poses"], "route": sample["route_command_id"],
                "calib": {key: sample[key] for key in CALIBRATION_KEYS}, "index": index}


def make_loader(split, root, batch_size=8, workers=0, train=False, max_samples=0, start=0):
    dataset = ModelDataset(split, root, "train" if train else "val")
    if start or max_samples:
        end = min(len(dataset), start + max_samples) if max_samples else len(dataset)
        dataset = Subset(dataset, range(start, end))
    if len(dataset) == 0:
        raise ValueError("No samples selected")
    return DataLoader(dataset, batch_size=batch_size, shuffle=train, num_workers=workers)


def to_device(item, device):
    if torch.is_tensor(item):
        return item.to(device)
    return {key: to_device(value, device) for key, value in item.items()}


def common_parser(description):
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--checkpoint", default="models/best_model.pth")
    parser.add_argument("--data-root", required=True)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--max-samples", type=int, default=0, help="0: all samples")
    parser.add_argument("--threads", type=int, default=4)
    return parser
