"""
NuScenes 数据集接口：每个样本返回 5 帧图像窗口和该窗口最后一帧对应的 33 点轨迹标签，
供 train_core 的 NuScenesModelInputAdapter 和训练循环复用。
"""
import os
import json
import re
import torch
import numpy as np
import cv2
from scipy.interpolate import interp1d
from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms


T_ANCHORS = np.array(
    (0.        ,  0.00976562,  0.0390625 ,  0.08789062,  0.15625   ,
     0.24414062,  0.3515625 ,  0.47851562,  0.625     ,  0.79101562,
     0.9765625 ,  1.18164062,  1.40625   ,  1.65039062,  1.9140625 ,
     2.19726562,  2.5       ,  2.82226562,  3.1640625 ,  3.52539062,
     3.90625   ,  4.30664062,  4.7265625 ,  5.16601562,  5.625     ,
     6.10351562,  6.6015625 ,  7.11914062,  7.65625   ,  8.21289062,
     8.7890625 ,  9.38476562, 10.)
)
NUM_PTS = 33
ROUTE_COMMAND_TO_ID = {
    "straight": 0,
    "left": 1,
    "right": 2,
    "stop": 3,
    "unknown": 4,
}
ROUTE_ID_TO_COMMAND = {v: k for k, v in ROUTE_COMMAND_TO_ID.items()}
CAMERA_TIMESTAMP_RE = re.compile(r"__(\d+)\.[^.]+$")


def _history_timestamps_seconds(paths):
    """Return causal camera times relative to the current (last) frame."""
    values = []
    for path in paths:
        match = CAMERA_TIMESTAMP_RE.search(os.path.basename(path))
        if match is None:
            raise ValueError(f"cannot parse camera timestamp from {path!r}")
        values.append(int(match.group(1)))
    times = np.asarray(values, dtype=np.float64)
    if len(times) != 5 or np.any(np.diff(times) <= 0):
        raise ValueError(f"history camera timestamps must be five increasing values: {values}")
    return torch.tensor((times - times[-1]) / 1e6, dtype=torch.float32)


def _interp_future_poses_to_33(future_poses):
    """
    将任意长度的 future_poses (list of [x,y,z]) 插值到 33 个点。
    future_poses 对应时间需均匀覆盖 [0, 10] 秒（如 NuScenes 2Hz 则 0,0.5,...,10）。
    """
    pts = np.array(future_poses, dtype=np.float32)
    if pts.shape[0] == NUM_PTS:
        return pts
    n = pts.shape[0]
    t_idx = np.linspace(0, 10, num=n) if n > 1 else np.array([0.0])
    out = np.zeros((NUM_PTS, 3), dtype=np.float32)
    for j in range(3):
        if n >= 2:
            f = interp1d(t_idx, pts[:, j], kind='linear', fill_value='extrapolate')
            out[:, j] = f(T_ANCHORS)
        else:
            out[:, j] = pts[0, j]
    return out


class NuScenesSequenceDataset(Dataset):
    """
    从 prepare_nuscenes_dynapilot.py 生成的 JSON 加载 NuScenes 序列数据。
    每个样本为 5 帧图像 + 33 点轨迹：
    - seq_input_img: [5, 3, 224, 480]
    - seq_future_poses: [33, 3]

    NuScenes 的规划当前帧是第 5 帧（索引 4），轨迹标签直接对应该当前帧。
    """

    def __init__(self, split_json_path, img_root, mode="train", use_memcache=False,
                 view_transform=False, future_target_manifest=None,
                 history_pose_manifest=None):
        self.img_root = os.path.abspath(img_root)
        self.mode = mode
        self.use_memcache = use_memcache
        self.view_transform = view_transform
        self.fix_seq_length = 5
        self.num_pts = NUM_PTS
        self.future_target_manifest_path = future_target_manifest
        self.future_target_root = None
        self.future_target_entries = {}
        self._future_shard_cache = {}
        self.history_pose_root = None
        self.history_pose_entries = {}
        self._history_pose_shard_cache = {}

        with open(split_json_path, "r") as f:
            data = json.load(f)

        if data and isinstance(data[0], list):
            self.samples = [s for scene in data for s in scene]
        else:
            self.samples = data
        print(f"[NuScenes] 加载 {mode} 集：{split_json_path}，共 {len(self.samples)} 个样本")

        if future_target_manifest:
            with open(future_target_manifest, "r", encoding="utf-8") as handle:
                manifest = json.load(handle)
            self.future_target_root = os.path.dirname(os.path.abspath(future_target_manifest))
            self.future_target_entries = manifest.get("samples", manifest)
            missing = sum(
                sample.get("sample_token") not in self.future_target_entries
                for sample in self.samples
            )
            if missing:
                raise ValueError(
                    f"future target manifest is missing {missing}/{len(self.samples)} samples"
                )

        if history_pose_manifest:
            with open(history_pose_manifest, "r", encoding="utf-8") as handle:
                manifest = json.load(handle)
            self.history_pose_root = os.path.dirname(os.path.abspath(history_pose_manifest))
            self.history_pose_entries = manifest.get("samples", manifest)
            missing = sum(
                sample.get("sample_token") not in self.history_pose_entries
                for sample in self.samples
            )
            if missing:
                raise ValueError(
                    f"history pose manifest is missing {missing}/{len(self.samples)} samples"
                )

        self.transforms = transforms.Compose([
            transforms.Resize((224, 480)),
            transforms.ToTensor(),
            transforms.Normalize([0.3890, 0.3937, 0.3851], [0.2172, 0.2141, 0.2209]),
        ])
        if use_memcache:
            self._init_memcache()

    def _init_memcache(self):
        try:
            from petrel_client.client import Client
            self.client = Client("~/petreloss.conf")
        except Exception as e:
            print(f"[NuScenes] Memcache 未配置: {e}，使用本地读取")
            self.use_memcache = False

    def _get_cv2_image(self, path):
        full = os.path.join(self.img_root, path) if not os.path.isabs(path) else path
        if self.use_memcache:
            img_bytes = self.client.get(str(full))
            if img_bytes is None:
                return None
            arr = np.frombuffer(img_bytes, np.uint8)
            return cv2.imdecode(arr, cv2.IMREAD_COLOR)
        if not os.path.exists(full):
            return None
        return cv2.imread(full)

    def __len__(self):
        return len(self.samples)

    def _future_targets(self, sample_token):
        if not self.future_target_entries:
            return None
        entry = self.future_target_entries[sample_token]
        shard_name = entry["shard"]
        shard = self._future_shard_cache.get(shard_name)
        if shard is None:
            path = os.path.join(self.future_target_root, shard_name)
            loaded = np.load(path, allow_pickle=False)
            shard = {key: loaded[key] for key in loaded.files}
            loaded.close()
            self._future_shard_cache = {shard_name: shard}
        index = int(entry["index"])
        return {
            "future_occupancy_target": torch.from_numpy(
                shard["occupancy"][index].astype(np.float32, copy=False)
            ),
            "future_ego_pose": torch.from_numpy(
                shard["ego_pose"][index].astype(np.float32, copy=False)
            ),
            "future_valid": torch.from_numpy(
                shard["valid"][index].astype(np.bool_, copy=False)
            ),
        }

    def _history_poses(self, sample_token):
        if not self.history_pose_entries:
            return None
        entry = self.history_pose_entries[sample_token]
        shard_name = entry["shard"]
        shard = self._history_pose_shard_cache.get(shard_name)
        if shard is None:
            path = os.path.join(self.history_pose_root, shard_name)
            loaded = np.load(path, allow_pickle=False)
            shard = {key: loaded[key] for key in loaded.files}
            loaded.close()
            self._history_pose_shard_cache = {shard_name: shard}
        index = int(entry["index"])
        return torch.from_numpy(
            shard["ego_pose"][index].astype(np.float32, copy=False)
        )

    def __getitem__(self, idx):
        s = self.samples[idx]
        imgs_paths = s["imgs"]
        future_poses = s["future_poses"]



        traj = _interp_future_poses_to_33(future_poses)


        imgs = []
        for p in imgs_paths:
            img = self._get_cv2_image(p)
            if img is None:
                full = os.path.join(self.img_root, p) if not os.path.isabs(p) else p
                raise FileNotFoundError(f"[NuScenes] 图像不存在或无法读取: {full}")
            imgs.append(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))

        if self.view_transform and "camera_intrinsic" in s and "camera_rotation_matrix_inv" in s:
            from view_transform import calibration
            cam_K = np.array(s["camera_intrinsic"])
            R_inv = np.array(s["camera_rotation_matrix_inv"])
            t_inv = np.array(s["camera_translation_inv"])
            R = np.linalg.inv(R_inv)
            t = -t_inv
            ext = np.linalg.inv(np.vstack((np.hstack((R, t.reshape(3, 1))), [0, 0, 0, 1])))
            warp_M = calibration(ext, cam_K)
            imgs = [cv2.warpPerspective(x, warp_M, (480, 224), flags=cv2.WARP_INVERSE_MAP) for x in imgs]

        imgs = [self.transforms(Image.fromarray(x)) for x in imgs]
        seq_input_img = torch.stack(imgs, dim=0)
        seq_future_poses = torch.tensor(traj, dtype=torch.float32)

        out = {
            "seq_input_img": seq_input_img,
            "seq_future_poses": seq_future_poses,
        }
        future_targets = self._future_targets(s.get("sample_token"))
        if future_targets is not None:
            out.update(future_targets)
        history_poses = self._history_poses(s.get("sample_token"))
        if history_poses is not None:
            out["history_ego_pose"] = history_poses
            out["history_time_s"] = _history_timestamps_seconds(imgs_paths)

        route_id = int(s.get("route_command_id", ROUTE_COMMAND_TO_ID.get(s.get("route_command", "unknown"), 4)))
        oracle_route_id = int(s.get("oracle_route_command_id", 4))
        out["route_command_id"] = torch.tensor(route_id, dtype=torch.long)
        out["oracle_route_command_id"] = torch.tensor(oracle_route_id, dtype=torch.long)
        out["route_command_confidence"] = torch.tensor(
            float(s.get("route_command_confidence", 0.0)), dtype=torch.float32
        )

        if "occupancy_obstacle_indices" in s and "occupancy_shape" in s:
            h, w = s["occupancy_shape"]
            occ = np.zeros((1, int(h), int(w)), dtype=np.float32)
            for rc in s["occupancy_obstacle_indices"]:
                r, c = int(rc[0]), int(rc[1])
                if 0 <= r < h and 0 <= c < w:
                    occ[0, r, c] = 1.0
            out["occupancy_target"] = torch.from_numpy(occ)
        if "bev_drivable_indices" in s and "occupancy_shape" in s:
            h, w = s["occupancy_shape"]
            bev = np.zeros((1, int(h), int(w)), dtype=np.float32)
            for rc in s["bev_drivable_indices"]:
                r, c = int(rc[0]), int(rc[1])
                if 0 <= r < h and 0 <= c < w:
                    bev[0, r, c] = 1.0
            out["bev_drivable_target"] = torch.from_numpy(bev)
        if "bev_lane_indices" in s and "occupancy_shape" in s:
            h, w = s["occupancy_shape"]
            bev = np.zeros((1, int(h), int(w)), dtype=np.float32)
            for rc in s["bev_lane_indices"]:
                r, c = int(rc[0]), int(rc[1])
                if 0 <= r < h and 0 <= c < w:
                    bev[0, r, c] = 1.0
            out["bev_lane_target"] = torch.from_numpy(bev)
        if "camera_intrinsic" in s and "camera_rotation_matrix_inv" in s and "camera_translation_inv" in s:
            cam_K = np.array(s["camera_intrinsic"], dtype=np.float32)
            R_inv = np.array(s["camera_rotation_matrix_inv"], dtype=np.float32)
            t_inv = np.array(s["camera_translation_inv"], dtype=np.float32)
            out["camera_intrinsic"] = torch.from_numpy(cam_K)
            out["camera_rotation_matrix_inv"] = torch.from_numpy(R_inv)
            out["camera_translation_inv"] = torch.from_numpy(t_inv)
            out["camera_to_ego_rotation"] = torch.from_numpy(
                np.array(s.get("camera_to_ego_rotation", np.linalg.inv(R_inv)), dtype=np.float32)
            )
            out["camera_to_ego_translation"] = torch.from_numpy(
                np.array(s.get("camera_to_ego_translation", -t_inv), dtype=np.float32)
            )
        return out
