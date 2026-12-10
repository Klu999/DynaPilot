import os
import io
import json
import torch
from math import pi
import numpy as np
from scipy.interpolate import interp1d
import cv2
cv2.setNumThreads(0)
cv2.ocl.setUseOpenCL(False)

from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms
from utils import warp, generate_random_params_for_warp
from view_transform import calibration

import utils_comma2k19.orientation as orient
import utils_comma2k19.coordinates as coord


class PlanningDataset(Dataset):
    def __init__(self, root='data', json_path_pattern='p3_%s.json', split='train'):
        self.samples = json.load(open(os.path.join(root, json_path_pattern % split)))
        print('PlanningDataset: %d samples loaded from %s' %
              (len(self.samples), os.path.join(root, json_path_pattern % split)))
        self.split = split

        self.img_root = os.path.join(root, 'nuscenes')
        self.transforms = transforms.Compose(
            [


                transforms.Resize((224, 480)),
                transforms.ToTensor(),
                transforms.Normalize([0.3890, 0.3937, 0.3851],
                                     [0.2172, 0.2141, 0.2209]),
            ]
        )

        self.enable_aug = False
        self.view_transform = False

        self.use_memcache = False
        if self.use_memcache:
            self._init_mc_()

    def _init_mc_(self):
        from petrel_client.client import Client
        self.client = Client('~/petreloss.conf')
        print('======== Initializing Memcache: Success =======')

    def _get_cv2_image(self, path):
        if self.use_memcache:
            img_bytes = self.client.get(str(path))
            assert(img_bytes is not None)
            img_mem_view = memoryview(img_bytes)
            img_array = np.frombuffer(img_mem_view, np.uint8)
            return cv2.imdecode(img_array, cv2.IMREAD_COLOR)

        else:
            return cv2.imread(path)

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        sample = self.samples[idx]
        imgs, future_poses = sample['imgs'], sample['future_poses']


        future_poses = torch.tensor(future_poses)
        future_poses[:, 0] = future_poses[:, 0].clamp(1e-2, )

        imgs = list(self._get_cv2_image(os.path.join(self.img_root, p)) for p in imgs)
        imgs = list(cv2.cvtColor(img, cv2.COLOR_BGR2RGB) for img in imgs)


        if self.enable_aug and self.split == 'train':


            w_offsets, h_offsets = generate_random_params_for_warp(imgs[0], random_rate=0.1)
            imgs = list(warp(img, w_offsets, h_offsets) for img in imgs)


            if np.random.rand() > 0.5:
                imgs = list(img[:, ::-1, :] for img in imgs)
                future_poses[:, 1] *= -1


        if self.view_transform:
            camera_rotation_matrix = np.linalg.inv(np.array(sample["camera_rotation_matrix_inv"]))
            camera_translation = -np.array(sample["camera_translation_inv"])
            camera_extrinsic = np.vstack((np.hstack((camera_rotation_matrix, camera_translation.reshape((3, 1)))), np.array([0, 0, 0, 1])))
            camera_extrinsic = np.linalg.inv(camera_extrinsic)
            warp_matrix = calibration(camera_extrinsic, np.array(sample["camera_intrinsic"]))
            imgs = list(cv2.warpPerspective(src = img, M = warp_matrix, dsize= (256,128), flags= cv2.WARP_INVERSE_MAP) for img in imgs)





        imgs = list(Image.fromarray(img) for img in imgs)
        imgs = list(self.transforms(img) for img in imgs)
        input_img = torch.cat(imgs, dim=0)

        return dict(
            input_img=input_img,
            future_poses=future_poses,
            camera_intrinsic=torch.tensor(sample['camera_intrinsic']),
            camera_extrinsic=torch.tensor(sample['camera_extrinsic']),
            camera_translation_inv=torch.tensor(sample['camera_translation_inv']),
            camera_rotation_matrix_inv=torch.tensor(sample['camera_rotation_matrix_inv']),
        )


class SequencePlanningDataset(PlanningDataset):
    def __init__(self, root='data', json_path_pattern='p3_%s.json', split='train'):
        print('Sequence', end='')
        self.fix_seq_length = 18
        super().__init__(root=root, json_path_pattern=json_path_pattern, split=split)

    def __getitem__(self, idx):
        seq_samples = self.samples[idx]
        seq_length = len(seq_samples)
        if seq_length < self.fix_seq_length:

            return self.__getitem__(np.random.randint(0, len(self.samples)))
        if seq_length > self.fix_seq_length:
            seq_length_delta = seq_length - self.fix_seq_length
            seq_length_delta = np.random.randint(0, seq_length_delta+1)
            seq_samples = seq_samples[seq_length_delta:self.fix_seq_length+seq_length_delta]

        seq_future_poses = list(smp['future_poses'] for smp in seq_samples)
        seq_imgs = list(smp['imgs'] for smp in seq_samples)

        seq_input_img = []
        for imgs in seq_imgs:
            imgs = list(self._get_cv2_image(os.path.join(self.img_root, p)) for p in imgs)
            imgs = list(cv2.cvtColor(img, cv2.COLOR_BGR2RGB) for img in imgs)
            imgs = list(Image.fromarray(img) for img in imgs)
            imgs = list(self.transforms(img) for img in imgs)
            input_img = torch.cat(imgs, dim=0)
            seq_input_img.append(input_img[None])
        seq_input_img = torch.cat(seq_input_img)

        return dict(
            seq_input_img=seq_input_img,
            seq_future_poses=torch.tensor(seq_future_poses),
            camera_intrinsic=torch.tensor(seq_samples[0]['camera_intrinsic']),
            camera_extrinsic=torch.tensor(seq_samples[0]['camera_extrinsic']),
            camera_translation_inv=torch.tensor(seq_samples[0]['camera_translation_inv']),
            camera_rotation_matrix_inv=torch.tensor(seq_samples[0]['camera_rotation_matrix_inv']),
        )


class Comma2k19SequenceDataset(PlanningDataset):
    def __init__(self, split_txt_path, prefix, mode, use_memcache=False, return_origin=False):
        self.split_txt_path = split_txt_path
        self.prefix = prefix


        self.samples = open(split_txt_path).readlines()
        self.samples = [i.strip() for i in self.samples if i.strip()]
        print(f"✅ 加载{mode}集split文件：{split_txt_path}，共{len(self.samples)}个segment")

        assert mode in ('train', 'val', 'demo')
        self.mode = mode
        self.fix_seq_length = 400 if mode == 'train' else 400


        self.transforms = transforms.Compose(
            [
                transforms.Resize((224, 480)),
                transforms.ToTensor(),
                transforms.Normalize([0.3890, 0.3937, 0.3851],
                                     [0.2172, 0.2141, 0.2209]),
            ]
        )


        self.warp_matrix = calibration(extrinsic_matrix=np.array([[ 0, -1,  0,    0],
                                                                  [ 0,  0, -1, 1.22],
                                                                  [ 1,  0,  0,    0],
                                                                  [ 0,  0,  0,    1]]),
                                       cam_intrinsics=np.array([[910, 0, 582],
                                                                [0, 910, 437],
                                                                [0,   0,   1]]),
                                       device_frame_from_road_frame=np.hstack((np.diag([1, -1, -1]), [[0], [0], [1.22]])))

        self.use_memcache = use_memcache
        if self.use_memcache:
            self._init_mc_()

        self.return_origin = return_origin


        self.num_pts = 33
        self.t_anchors = np.array(
            (0.        ,  0.00976562,  0.0390625 ,  0.08789062,  0.15625   ,
             0.24414062,  0.3515625 ,  0.47851562,  0.625     ,  0.79101562,
             0.9765625 ,  1.18164062,  1.40625   ,  1.65039062,  1.9140625 ,
             2.19726562,  2.5       ,  2.82226562,  3.1640625 ,  3.52539062,
             3.90625   ,  4.30664062,  4.7265625 ,  5.16601562,  5.625     ,
             6.10351562,  6.6015625 ,  7.11914062,  7.65625   ,  8.21289062,
             8.7890625 ,  9.38476562, 10.)
        )
        self.t_idx = np.linspace(0, 10, num=200)
        self.pose_horizon_frames = len(self.t_idx)


    def _get_cv2_vid(self, path):
        """读取视频（适配你的路径格式，增加容错）"""
        if self.use_memcache:
            try:
                path = self.client.generate_presigned_url(str(path), client_method='get_object', expires_in=3600)
            except Exception as e:
                print(f"⚠️ Memcache生成URL失败：{path}，错误：{str(e)}")
                return None

        if not os.path.exists(path):
            print(f"⚠️ 视频文件不存在：{path}")
            return None
        cap = cv2.VideoCapture(path)
        if not cap.isOpened():
            print(f"⚠️ 视频无法打开（可能是HEVC解码问题）：{path}")
        return cap


    def _get_numpy(self, path):
        """读取 npy 文件；损坏/缺失时返回 None，避免静默制造错误 GT。"""
        if not os.path.exists(path):
            print(f"⚠️ numpy文件不存在，跳过该segment：{path}")
            return None
        try:
            data = np.asarray(np.load(path), dtype=np.float32)
            if data.ndim != 2:
                print(f"⚠️ numpy文件维度错误，跳过该segment：{path}, shape={data.shape}")
                return None
            expected_cols = 4 if "frame_orientations" in path else 3
            if data.shape[1] < expected_cols:
                print(f"⚠️ numpy文件列数不足，跳过该segment：{path}, shape={data.shape}")
                return None
            return data[:, :expected_cols]
        except Exception as e:
            print(f"⚠️ numpy文件损坏，跳过该segment：{path}，错误：{str(e)}")
            return None

    def _retry_or_dummy(self, idx, reason, retry):
        """坏 segment 不应以全零轨迹混进训练；先尝试换下一个 segment。"""
        print(f"⚠️ {reason}")
        if retry < min(8, max(0, len(self.samples) - 1)):
            return self.__getitem__((idx + 1) % len(self.samples), retry + 1)
        return self._get_dummy_data()

    def _sanitize_quaternions(self, quats, seq_sample_path):
        quats = np.asarray(quats, dtype=np.float32)
        finite = np.isfinite(quats).all(axis=1)
        norms = np.linalg.norm(quats, axis=1)
        valid = finite & (norms > 1e-6)
        if not valid.all():
            bad_count = int((~valid).sum())
            print(f"⚠️ 四元数存在 {bad_count} 个无效值，使用单位四元数替换：{seq_sample_path}")
            quats = quats.copy()
            quats[~valid] = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)
            norms = np.linalg.norm(quats, axis=1)
        return quats / np.maximum(norms[:, None], 1e-6)


    def __getitem__(self, idx, retry=0):

        seq_sample_path = self.samples[idx % len(self.samples)]

        full_segment_path = os.path.join(self.prefix, seq_sample_path)


        video_path = os.path.join(full_segment_path, "video.hevc")
        cap = self._get_cv2_vid(video_path)
        if cap is None or not cap.isOpened():
            cap.release() if cap is not None else None
            return self._retry_or_dummy(idx, f"视频读取失败，跳过该segment：{seq_sample_path}", retry)


        imgs = []
        origin_imgs = []
        while cap.isOpened():
            ret, frame = cap.read()
            if ret:
                imgs.append(frame)
                if self.return_origin:
                    origin_imgs.append(frame)
            else:
                break
        cap.release()


        seq_length = len(imgs)
        required_len = self.fix_seq_length + self.pose_horizon_frames
        if seq_length < required_len:
            return self._retry_or_dummy(
                idx,
                f"segment帧数不足：{seq_sample_path}（实际{seq_length}帧 < 需求{required_len}帧）",
                retry,
            )


        seq_length_delta = seq_length - required_len
        if self.mode == "train":
            seq_length_delta = np.random.randint(0, seq_length_delta + 1) if seq_length_delta > 0 else 0
        else:
            seq_length_delta = seq_length_delta // 2 if seq_length_delta > 0 else 0
        seq_start_idx = seq_length_delta
        seq_end_idx = seq_length_delta + self.fix_seq_length


        imgs = imgs[seq_start_idx: seq_end_idx]
        imgs = [cv2.warpPerspective(src=img, M=self.warp_matrix, dsize=(480, 224), flags=cv2.WARP_INVERSE_MAP) for img in imgs]
        imgs = [cv2.cvtColor(img, cv2.COLOR_BGR2RGB) for img in imgs]
        imgs = [Image.fromarray(img) for img in imgs]
        imgs = [self.transforms(img)[None] for img in imgs]
        input_img = torch.cat(imgs, dim=0)


        pose_dir = os.path.join(full_segment_path, "global_pose")
        pos_all = self._get_numpy(os.path.join(pose_dir, "frame_positions"))
        quat_all = self._get_numpy(os.path.join(pose_dir, "frame_orientations"))
        if pos_all is None or quat_all is None:
            return self._retry_or_dummy(idx, f"姿态文件缺失或损坏，跳过该segment：{seq_sample_path}", retry)

        pose_end_idx = seq_end_idx + self.pose_horizon_frames
        frame_positions = pos_all[seq_start_idx:pose_end_idx]
        frame_orientations = quat_all[seq_start_idx:pose_end_idx]


        pos_len = self.fix_seq_length + self.pose_horizon_frames
        if len(frame_positions) < pos_len or len(frame_orientations) < pos_len:
            return self._retry_or_dummy(idx, f"姿态数据不完整，跳过该segment：{seq_sample_path}", retry)
        if not np.isfinite(frame_positions).all():
            return self._retry_or_dummy(idx, f"位置数据包含 NaN/Inf，跳过该segment：{seq_sample_path}", retry)
        frame_orientations = self._sanitize_quaternions(frame_orientations, seq_sample_path)


        future_poses = []
        for i in range(self.fix_seq_length):
            ecef_from_local = orient.rot_from_quat(frame_orientations[i])
            local_from_ecef = ecef_from_local.T
            frame_positions_local = np.einsum('ij,kj->ki', local_from_ecef, frame_positions - frame_positions[i]).astype(np.float32)


            fs = []
            for j in range(3):

                y = frame_positions_local[i: i + len(self.t_idx), j]
                if len(y) != len(self.t_idx):
                    return self._retry_or_dummy(idx, f"轨迹窗口长度异常，跳过该segment：{seq_sample_path}", retry)

                fs.append(interp1d(self.t_idx, y))

            interp_positions = [fs[j](self.t_anchors)[:, None] for j in range(3)]
            future_poses.append(np.concatenate(interp_positions, axis=1))
        future_poses_np = np.array(future_poses, dtype=np.float32)
        if (not np.isfinite(future_poses_np).all()) or np.max(np.abs(future_poses_np[..., :2])) > 500.0:
            return self._retry_or_dummy(idx, f"生成轨迹存在异常值，跳过该segment：{seq_sample_path}", retry)
        future_poses = torch.tensor(future_poses_np, dtype=torch.float32)


        rtn_dict = {
            "seq_input_img": input_img,
            "seq_future_poses": future_poses
        }


        if self.return_origin:
            if len(origin_imgs) >= seq_end_idx:
                origin_imgs = origin_imgs[seq_start_idx: seq_end_idx]
                origin_imgs = [torch.tensor(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))[None] for img in origin_imgs]
                origin_imgs = torch.cat(origin_imgs, dim=0)
            else:
                origin_imgs = torch.zeros((self.fix_seq_length, 1080, 1920, 3))
            rtn_dict["origin_imgs"] = origin_imgs

        return rtn_dict


    def _get_dummy_data(self, has_origin=False):
        """生成填充数据，避免训练中断"""
        dummy_img = torch.zeros((self.fix_seq_length, 3, 224, 480))
        dummy_poses = torch.zeros((self.fix_seq_length, self.num_pts, 3))
        rtn_dict = {"seq_input_img": dummy_img, "seq_future_poses": dummy_poses}
        if self.return_origin and has_origin:
            rtn_dict["origin_imgs"] = torch.zeros((self.fix_seq_length, 1080, 1920, 3))
        return rtn_dict
