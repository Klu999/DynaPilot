import os
import argparse
import copy
import inspect
import random
from contextlib import nullcontext

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Sampler, WeightedRandomSampler
from torch.utils.tensorboard import SummaryWriter
from torchvision import transforms
import numpy as np
from tqdm import tqdm


from data import Comma2k19SequenceDataset
from dynapilot_model import DynaPilotNetwork, interpolate_trajectory_at_time
from utils import compute_planning_metrics


class SceneBalancedSampler(Sampler):
    """Sample a rotating, no-replacement subset from every NuScenes scene."""
    def __init__(self, samples, samples_per_scene, seed=123):
        self.samples_per_scene = int(samples_per_scene)
        self.seed = int(seed)
        self.epoch = 0
        groups = {}
        for index, sample in enumerate(samples):
            groups.setdefault(sample.get("scene_token", f"sample-{index}"), []).append(index)
        self.groups = list(groups.values())
        self.length = sum(min(len(group), self.samples_per_scene) for group in self.groups)

    def __iter__(self):
        generator = torch.Generator().manual_seed(self.seed + self.epoch)
        selected = []
        for group in self.groups:
            count = min(len(group), self.samples_per_scene)
            order = torch.randperm(len(group), generator=generator)[:count].tolist()
            selected.extend(group[position] for position in order)
        if selected:
            order = torch.randperm(len(selected), generator=generator).tolist()
            selected = [selected[position] for position in order]
        self.epoch += 1
        return iter(selected)

    def __len__(self):
        return self.length


def parse_args():
    parser = argparse.ArgumentParser(description="DynaPilot Training Script")

    parser.add_argument("--data_root", type=str, default=None, help="数据集根路径（Comma2k19 含 sequence 的根路径；NuScenes 为 dataroot）")
    parser.add_argument("--split_txt_prefix", type=str, default="comma2k19", help="[Comma2k19] split 文件名前缀，如 comma2k19 -> comma2k19_train.txt")
    parser.add_argument("--dataset", type=str, choices=["comma2k19", "nuscenes"], required=True, help="数据集类型")

    parser.add_argument("--train_json", type=str, default=None, help="[NuScenes] 训练集 JSON（由 tools/prepare_nuscenes_dynapilot.py 生成）")
    parser.add_argument("--val_json", type=str, default=None, help="[NuScenes] 验证集 JSON")
    parser.add_argument(
        "--future_target_manifest", type=str, default=None,
        help="[NuScenes v11] compressed future occupancy/pose target manifest",
    )
    parser.add_argument(
        "--history_pose_manifest", type=str, default=None,
        help="[NuScenes v11b] compressed five-frame ego-pose manifest",
    )
    parser.add_argument("--nuscenes_view_transform", action="store_true", help="[NuScenes] 是否使用相机外参做 view transform")
    parser.add_argument("--train_phase", type=str, choices=["pretrain", "finetune", "both"], required=True, help="训练阶段")
    parser.add_argument("--output_dir", type=str, default="./dynapilot_pretrain", help="训练输出目录（模型+日志）")
    parser.add_argument("--resume", type=str, default=None, help="断点续训：加载之前的模型权重路径")
    parser.add_argument("--pretrain_weights", type=str, default=None, help="微调阶段：加载预训练权重路径（用于finetune阶段）")
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu", help="训练设备")
    parser.add_argument("--no_pretrained_backbone", action="store_true", help="Train without downloading ImageNet weights")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--threads", type=int, default=4)


    parser.add_argument("--M", type=int, default=5, help="候选轨迹数")
    parser.add_argument("--num_pts", type=int, default=33, help="每条轨迹的3D点数（Comma2k19/NuScenes 均使用 33）")
    parser.add_argument("--z_dim", type=int, default=32, help="潜在转移变量z的维度")


    parser.add_argument("--batch_size_pretrain", type=int, default=32, help="预训练批次大小（建议32，避免OOM）")
    parser.add_argument("--batch_size_finetune", type=int, default=64, help="微调批次大小")
    parser.add_argument("--epochs_pretrain", type=int, default=40, help="预训练轮次")
    parser.add_argument("--epochs_finetune", type=int, default=200, help="微调轮次")
    parser.add_argument("--lr_pretrain", type=float, default=1e-4, help="预训练学习率")
    parser.add_argument("--lr_finetune", type=float, default=1e-4, help="微调学习率")
    parser.add_argument("--new_module_lr_multiplier", type=float, default=1.0,
                        help="route predictor/BEV attention等新增模块的微调学习率倍数")
    parser.add_argument("--min_lr_ratio", type=float, default=0.01, help="最小学习率比例（相对于初始学习率）")
    parser.add_argument("--weight_decay", type=float, default=1e-4, help="权重衰减（L2正则化）")
    parser.add_argument("--betas", type=tuple, default=(0.9, 0.999), help="AdamW的betas参数")
    parser.add_argument("--grad_clip", type=float, default=1.0, help="梯度裁剪阈值")


    parser.add_argument("--lr_scheduler", type=str, default="warmup_cosine", choices=["cosine", "plateau", "step", "warmup_cosine"],
                        help="学习率调度策略：cosine=余弦退火, plateau=验证损失平台, step=阶梯衰减, warmup_cosine=预热+余弦")
    parser.add_argument("--warmup_epochs", type=int, default=5, help="预热轮次（仅warmup_cosine使用）")
    parser.add_argument("--warmup_start_lr_ratio", type=float, default=0.01, help="预热起始学习率比例")
    parser.add_argument("--plateau_patience", type=int, default=10, help="ReduceLROnPlateau的patience（验证损失不降多少轮后降低学习率）")
    parser.add_argument("--plateau_factor", type=float, default=0.5, help="ReduceLROnPlateau的衰减因子")
    parser.add_argument("--step_milestones", type=str, default="100,150", help="StepLR的里程碑epochs（逗号分隔，如'100,150'）")
    parser.add_argument("--step_gamma", type=float, default=0.1, help="StepLR的衰减因s子")


    parser.add_argument("--dyn_loss_coef", type=float, default=0.5, help="动力学损失系数")
    parser.add_argument("--mtp_cls_coef", type=float, default=0.5, help="MTP分类损失系数")
    parser.add_argument("--mtp_reg_coef", type=float, default=1.0, help="MTP SmoothL1轨迹回归损失系数")
    parser.add_argument("--finetune_aux_weight", type=float, default=0.0, help="微调阶段辅助动力学任务总权重")
    parser.add_argument("--mode_diversity_coef", type=float, default=0.05, help="模态多样性约束权重")
    parser.add_argument("--endpoint_coef", type=float, default=1.0, help="终点强约束损失权重")
    parser.add_argument("--goal_coef", type=float, default=0.5, help="Goal head预测端点的损失权重（min-over-M L2距离）")
    parser.add_argument("--z_ctrl_coef", type=float, default=0.5, help="z_ctrl 伪控制信号监督权重")
    parser.add_argument("--z_cycle_coef", type=float, default=0.25, help="动力学潜变量循环一致性损失权重")
    parser.add_argument("--no_soft_mtp", action="store_true", help="关闭 soft-MTP 回归，只回归 best mode；预测被拉直时建议打开")
    parser.add_argument("--soft_mtp_tau", type=float, default=2.0, help="soft-MTP温度，越大越容易让多mode一起贴GT")
    parser.add_argument("--mtp_target_source", type=str, default="pred", choices=["pred", "anchor"], help="MTP分类/硬回归目标来源；anchor可避免直行mode自我强化")
    parser.add_argument("--mtp_cls_balance", action="store_true", help="按batch内mode目标频率重加权MTP分类，缓解mode0塌缩")
    parser.add_argument("--mtp_cls_weight_clip", type=float, default=5.0, help="MTP分类类别权重上限")
    parser.add_argument("--mtp_target_horizon_s", type=float, default=6.0, help="mode标签分配使用的规划时间范围")
    parser.add_argument("--mtp_target_fde_weight", type=float, default=0.2, help="mode标签分配中FDE相对ADE的权重")
    parser.add_argument(
        "--horizon_weight_mode", type=str, default="time_balanced",
        choices=["time_balanced", "uniform", "front_heavy"],
        help="轨迹回归点权重；time_balanced按真实非均匀时间间隔积分",
    )
    parser.add_argument("--prob_reg_coef", type=float, default=0.05, help="按分类概率加权的轨迹回归损失系数")
    parser.add_argument("--top1_shape_coef", type=float, default=0.02, help="top1轨迹形状约束系数（方向+速度）")
    parser.add_argument("--turn_loss_weight", type=float, default=0.0, help="转弯样本额外权重；0关闭，建议0.5~1.0")
    parser.add_argument("--turn_loss_threshold", type=float, default=5.0, help="10s终点横向位移达到该阈值时吃满转弯额外权重")
    parser.add_argument("--heading_coef", type=float, default=0.0, help="2-6s轨迹航向损失权重")
    parser.add_argument("--curvature_coef", type=float, default=0.0, help="2-6s轨迹曲率损失权重")
    parser.add_argument("--progress_coef", type=float, default=0.0, help="2-6s物理速度/进度损失权重")
    parser.add_argument("--geometry_start_s", type=float, default=2.0)
    parser.add_argument("--geometry_horizon_s", type=float, default=6.0)
    parser.add_argument("--path_drivable_coef", type=float, default=0.0,
                        help="沿候选轨迹采样BEV可行驶概率的规划约束")
    parser.add_argument("--path_collision_coef", type=float, default=0.0,
                        help="沿候选轨迹采样BEV动态占用概率的碰撞约束")
    parser.add_argument("--path_bev_horizon_s", type=float, default=6.0)
    parser.add_argument("--dropout", type=float, default=0.25, help="模型dropout率；过拟合时建议增大到0.3")
    parser.add_argument("--no_dynamics", action="store_true", help="禁用动力学模块（IDM/FDM），仅用静态场景+锚点做轨迹预测；用于z消融实验")
    parser.add_argument("--backbone", type=str, default="resnet50", choices=["resnet18", "resnet50"], help="视觉骨干网络")
    parser.add_argument("--traj_d_model", type=int, default=384, help="轨迹Transformer head隐藏维度；过拟合时可降到256")
    parser.add_argument("--traj_num_layers", type=int, default=6, help="轨迹Transformer decoder层数；过拟合时可降到3或4")
    parser.add_argument("--traj_nhead", type=int, default=8, help="轨迹Transformer注意力头数")
    parser.add_argument("--anchor_set", type=str, default="legacy", choices=["legacy", "turn"], help="轨迹锚点模板；turn 增加大曲率左右转锚点")
    parser.add_argument("--candidate_generator", choices=["fixed_anchor", "intention_bank"], default="fixed_anchor")
    parser.add_argument("--intention_bank_path", default=None)
    parser.add_argument("--num_intentions", type=int, default=64)
    parser.add_argument("--proposal_horizon_s", type=float, default=6.0)
    parser.add_argument("--proposal_topk", type=int, default=6)
    parser.add_argument("--proposal_teacher_force_schedule", default="1.0,0.75,0.5,0.25,0.0")
    parser.add_argument("--proposal_cls_coef", type=float, default=1.0)
    parser.add_argument("--proposal_residual_coef", type=float, default=1.0)
    parser.add_argument("--proposal_label_smoothing", type=float, default=0.05)
    parser.add_argument("--proposal_hierarchical_scoring", action="store_true")
    parser.add_argument("--proposal_factorized_context", action="store_true",
                        help="分别编码时序/空间/运动表征并学习逐样本可靠性融合")
    parser.add_argument("--proposal_dual_head", action="store_true",
                        help="legacy头排Top-1，visual头补齐其余不重复候选")
    parser.add_argument("--proposal_dual_rank_slots", type=int, default=1,
                        help="dual proposal中scene/route rank头占用的候选槽位数")
    parser.add_argument("--use_proposal_reranker", action="store_true",
                        help="对冻结的六候选集合做独立endpoint排序")
    parser.add_argument("--proposal_reranker_dim", type=int, default=256)
    parser.add_argument("--proposal_reranker_layers", type=int, default=2)
    parser.add_argument(
        "--proposal_reranker_variant",
        choices=["independent", "switcher", "tube_cost", "counterfactual_future"],
        default="independent",
    )
    parser.add_argument("--proposal_switcher_bev_path", action="store_true")
    parser.add_argument("--proposal_switcher_image_attention", action="store_true")
    parser.add_argument("--proposal_switch_threshold", type=float, default=0.5)
    parser.add_argument("--proposal_delta_scale", type=float, default=2.0)
    parser.add_argument("--proposal_path_samples", type=int, default=12)
    parser.add_argument("--proposal_tube_sparse_tokens", action="store_true")
    parser.add_argument(
        "--proposal_tube_denoiser_mode", choices=["none", "post", "replace"],
        default="none",
    )
    parser.add_argument("--proposal_tube_denoiser_steps", type=int, default=0)
    parser.add_argument("--proposal_tube_factorized_costs", action="store_true")
    parser.add_argument("--proposal_tube_gain_quantile", type=float, default=0.1)
    parser.add_argument("--proposal_tube_dim", type=int, default=128)
    parser.add_argument("--proposal_future_alpha", type=float, default=0.05)
    parser.add_argument("--proposal_future_bev_history", action="store_true")
    parser.add_argument(
        "--v11_selector_blend", type=float, default=0.0,
        help=("Blend of direct six-second FDE score into the legacy v11 proxy "
              "selector.  Keep 0 for legacy compatibility; use 0.2-0.4 only "
              "after a v11_selector calibration stage."),
    )
    parser.add_argument(
        "--v11_scene_goal_blend", type=float, default=0.0,
        help=("Blend of scene-predicted six-second endpoint distance into the "
              "v11 selector. Start with a small blend for v11_scene_selector."),
    )
    parser.add_argument("--v11_affordance_coef", type=float, default=1.0)
    parser.add_argument("--v11_gain_mean_coef", type=float, default=1.0)
    parser.add_argument("--v11_quantile_coef", type=float, default=1.0)
    parser.add_argument("--v11_pairwise_coef", type=float, default=0.5)
    parser.add_argument("--v11_switch_coef", type=float, default=0.5)
    parser.add_argument("--v11_hazard_coef", type=float, default=0.5)
    parser.add_argument("--v11_consistency_coef", type=float, default=0.2)
    parser.add_argument("--v11_crossing_coef", type=float, default=0.1)
    parser.add_argument("--v11_listwise_coef", type=float, default=0.0)
    parser.add_argument("--v11_alt_listwise_coef", type=float, default=0.0,
                        help="v11 listwise ranking coefficient among non-anchor candidates")
    parser.add_argument("--v11_alt_listwise_temperature", type=float, default=1.0,
                        help="temperature for non-anchor v11 listwise target")
    parser.add_argument("--v11_alt_hard_ce_coef", type=float, default=0.0,
                        help="hard oracle CE coefficient among non-anchor candidates")
    parser.add_argument("--v11_hard_ce_coef", type=float, default=0.0,
                        help="v11 hard oracle candidate cross-entropy coefficient")
    parser.add_argument("--v11_expected_regret_coef", type=float, default=0.0,
                        help="v11 differentiable expected endpoint regret coefficient")
    parser.add_argument("--v11_expected_regret_temperature", type=float, default=0.5,
                        help="temperature for v11 expected-regret softmax")
    parser.add_argument("--v11_oracle_margin_coef", type=float, default=0.0,
                        help="gap-aware oracle candidate ranking coefficient")
    parser.add_argument("--v11_hard_negative_coef", type=float, default=0.0,
                        help="cost-weighted highest-scoring negative ranking coefficient")
    parser.add_argument("--v11_oracle_margin_min_gap", type=float, default=0.5,
                        help="ignore v11 candidate pairs closer than this FDE gap")
    parser.add_argument("--v11_oracle_margin_max", type=float, default=6.0,
                        help="maximum score margin used by v11 oracle ranking")
    parser.add_argument("--v11_candidate_fde_coef", type=float, default=1.0,
                        help="direct candidate six-second FDE regression coefficient")
    parser.add_argument("--v11_candidate_fde_pairwise_coef", type=float, default=1.0,
                        help="direct candidate-FDE pairwise ranking coefficient")
    parser.add_argument("--v11_candidate_fde_ce_coef", type=float, default=0.5,
                        help="oracle candidate CE coefficient for direct FDE scores")
    parser.add_argument("--v11_gate_coef", type=float, default=0.0,
                        help="anchor-replacement gate BCE coefficient")
    parser.add_argument("--v11_wrong_switch_coef", type=float, default=0.0,
                        help="asymmetric soft wrong-switch cost coefficient")
    parser.add_argument("--v11_wrong_switch_margin", type=float, default=0.5,
                        help="required improvement over anchor in metres")
    parser.add_argument("--v11_gate_temperature", type=float, default=1.0,
                        help="positive temperature for gate and soft switch losses")
    parser.add_argument("--v11_scene_endpoint_coef", type=float, default=1.0,
                        help="six-second scene-endpoint regression weight for v11_scene_selector")
    parser.add_argument("--v10_denoise_coef", type=float, default=1.0)
    parser.add_argument("--v10_endpoint_coef", type=float, default=2.0)
    parser.add_argument("--v10_gain_mean_coef", type=float, default=1.0)
    parser.add_argument("--v10_quantile_coef", type=float, default=1.0)
    parser.add_argument("--v10_crossing_coef", type=float, default=0.1)
    parser.add_argument("--v10_listwise_coef", type=float, default=0.2)
    parser.add_argument("--v10_smoothness_coef", type=float, default=0.05)
    parser.add_argument("--v10_delta_l2_coef", type=float, default=0.01)
    parser.add_argument("--v10_offroad_coef", type=float, default=0.0)
    parser.add_argument("--v10_lane_coef", type=float, default=0.0)
    parser.add_argument("--proposal_rank_temperature", type=float, default=1.5)
    parser.add_argument("--proposal_rank_margin", type=float, default=0.2)
    parser.add_argument("--proposal_rank_pair_coef", type=float, default=0.2)
    parser.add_argument("--proposal_score_temperature", type=float, default=0.75)
    parser.add_argument("--proposal_expected_regret_coef", type=float, default=1.0)
    parser.add_argument("--proposal_switch_loss_coef", type=float, default=0.5)
    parser.add_argument("--proposal_listwise_coef", type=float, default=0.2)
    parser.add_argument("--proposal_delta_l2_coef", type=float, default=0.01)
    parser.add_argument("--proposal_switch_min_gain", type=float, default=0.5)
    parser.add_argument(
        "--proposal_maneuver_weights",
        default="1.0,1.0,1.0,1.0",
        help="straight,left,right,stop loss weights",
    )
    parser.add_argument("--proposal_route_gate", action="store_true",
                        help="按场景学习map route与视觉route预测之间的可靠性门控")
    parser.add_argument("--proposal_soft_target_sigma", type=float, default=0.0)
    parser.add_argument("--proposal_soft_target_topn", type=int, default=8)
    parser.add_argument("--proposal_coverage_coef", type=float, default=0.0)
    parser.add_argument("--proposal_coverage_radius", type=float, default=4.0)
    parser.add_argument("--proposal_coverage_margin", type=float, default=0.5)
    parser.add_argument("--proposal_maneuver_coef", type=float, default=0.0)
    parser.add_argument(
        "--turn_oversample_factor", type=float, default=1.0,
        help="NuScenes中6秒横向位移超过阈值的转弯样本采样倍数",
    )
    parser.add_argument(
        "--samples_per_scene_per_epoch", type=int, default=0,
        help="每轮每个scene无放回抽取的最大窗口数；0使用全部样本",
    )
    parser.add_argument("--v7_fde_coef", type=float, default=0.5)
    parser.add_argument("--v7_tail_coef", type=float, default=0.1)
    parser.add_argument("--v7_goal_consistency_coef", type=float, default=0.2)
    parser.add_argument(
        "--v7_anchor_fde_coef", type=float, default=0.0,
        help="额外监督 goal_decoder 的 candidate-0 在6秒点的FDE",
    )
    parser.add_argument(
        "--time_aligned_trajectory", action="store_true",
        help="按真实非均匀时间锚点生成轨迹模板，并约束残差从ego原点增长",
    )
    parser.add_argument("--use_route_command", action="store_true", help="启用导航/地图route command条件化")
    parser.add_argument("--use_route_predictor", action="store_true", help="从场景特征预测route分布")
    parser.add_argument("--route_dropout_prob", type=float, default=0.0,
                        help="训练时用场景route预测替换已知command的概率")
    parser.add_argument("--marginalize_unknown_route", action="store_true",
                        help="unknown route使用场景预测的软route嵌入")
    parser.add_argument("--hard_route_hypothesis", action="store_true",
                        help="unknown/dropout route使用直通离散场景假设，避免相反转向embedding互相抵消")
    parser.add_argument("--route_aux_coef", type=float, default=0.0,
                        help="已知route辅助分类损失权重")
    parser.add_argument(
        "--route_mismatch_weight", type=float, default=1.0,
        help="route辅助损失中地图route与oracle future route不一致样本的权重",
    )
    parser.add_argument("--route_mode_consistency_coef", type=float, default=0.0,
                        help="可靠route命令与候选mode概率质量的一致性损失")
    parser.add_argument("--route_confidence_threshold", type=float, default=0.8,
                        help="启用route-mode一致性监督的最低地图命令置信度")
    parser.add_argument("--use_lss_bev", action="store_true", help="启用轻量Lift-Splat-Shoot BEV分支")
    parser.add_argument("--separate_spatial_attention", action="store_true",
                        help="每层分别对图像和BEV做cross-attention并学习可靠性门控")
    parser.add_argument("--scene_shortcut_scale", type=float, default=1.0,
                        help="全局轨迹残差旁路缩放；新结构建议0.25~0.5")
    parser.add_argument("--spatial_shortcut_scale", type=float, default=1.0,
                        help="空间全局池化进入goal/scene/classifier旁路的缩放；v4建议0.15~0.25")
    parser.add_argument("--modality_dropout_prob", type=float, default=0.0,
                        help="训练时随机屏蔽图像或BEV分支的概率；v4建议0.10")
    parser.add_argument("--enable_attention_grounding", action="store_true",
                        help="返回BEV attention并启用轨迹/可行驶区域grounding loss")
    parser.add_argument("--bev_h", type=int, default=64, help="BEV网格高度")
    parser.add_argument("--bev_w", type=int, default=64, help="BEV网格宽度")
    parser.add_argument("--depth_bins", type=int, default=32, help="LSS深度bin数量")
    parser.add_argument("--occ_bev_coef", type=float, default=0.0, help="BEV动态障碍occupancy辅助损失权重")
    parser.add_argument("--drivable_bev_coef", type=float, default=0.0, help="BEV可行驶区域辅助损失权重")
    parser.add_argument("--lane_bev_coef", type=float, default=0.0, help="BEV车道/中心线辅助损失权重")
    parser.add_argument("--bev_dice_weight", type=float, default=0.5, help="BEV辅助监督Dice损失权重")
    parser.add_argument("--bev_pos_weight_clip", type=float, default=20.0, help="BEV稀疏正样本BCE权重上限")
    parser.add_argument("--attention_path_coef", type=float, default=0.0,
                        help="BEV attention对GT future path的交叉熵监督权重")
    parser.add_argument("--attention_drivable_coef", type=float, default=0.0,
                        help="BEV attention落在不可行驶区域的惩罚权重")
    parser.add_argument("--attention_entropy_coef", type=float, default=0.0,
                        help="BEV attention归一化熵正则权重；不要设置过大")
    parser.add_argument("--attention_grounding_layers", type=int, default=2,
                        help="用于grounding loss的最后N个decoder层")
    parser.add_argument("--use_path_aware_scorer", action="store_true",
                        help="使用沿候选轨迹采样BEV的cross-mode质量排序器")
    parser.add_argument("--scorer_num_layers", type=int, default=2,
                        help="path-aware scorer的mode Transformer层数")
    parser.add_argument("--use_quality_ranking_loss", action="store_true",
                        help="用当前预测轨迹真实误差的soft listwise标签训练排序器")
    parser.add_argument("--quality_temperature", type=float, default=0.5)
    parser.add_argument("--quality_rank_margin", type=float, default=0.2)
    parser.add_argument("--quality_rank_coef", type=float, default=0.2)
    parser.add_argument("--scorer_only_training", action="store_true",
                        help="冻结候选生成网络，只训练v5 path-aware scorer")
    parser.add_argument("--use_risk_residual_scorer", action="store_true",
                        help="在冻结v5 logits上叠加轻量风险感知残差排序器")
    parser.add_argument(
        "--training_scope", type=str, default="full",
        choices=["full", "bev_calibration", "residual_scorer", "candidate_ablation", "v6_joint",
                 "proposal_head", "proposal_adapt", "proposal_scorer",
                 "proposal_switcher",
                 "proposal_tube", "proposal_cost", "proposal_tube_joint",
                 "future_tube",
                 "goal_decoder", "goal_scorer", "goal_joint", "v11_anchor",
                 "v11_selector", "v11_pair_selector", "v11_motion_selector",
                 "v11_decision_gate", "v11_scene_selector"],
        help="v6参数冻结和损失组合范围",
    )
    parser.add_argument("--quality_regret_coef", type=float, default=0.3)
    parser.add_argument("--quality_delta_l2_coef", type=float, default=0.01)
    parser.add_argument("--quality_occ_cost_coef", type=float, default=2.0)
    parser.add_argument("--quality_offroad_cost_coef", type=float, default=1.0)
    parser.add_argument("--lss_density_normalization", action="store_true")
    parser.add_argument("--reset_bev_head", action="store_true",
                        help="加载finetune初始权重后重置LSS BEV分类头")
    parser.add_argument(
        "--decoder_spatial_source", type=str, default="image_bev",
        choices=["image_bev", "bev"],
    )
    parser.add_argument("--time_aligned_attention_grounding", action="store_true")
    parser.add_argument("--keep_last_checkpoints", type=int, default=1,
                        help="除best外保留最近N个epoch checkpoint；0表示全部保留")
    parser.add_argument("--joint_scorer_lr", type=float, default=2e-5,
                        help="v6_joint中residual/quality head的学习率")
    parser.add_argument("--resolution", type=str, default="224,480", help="输入分辨率 H,W（逗号分隔），如 224,480 或 128,256")
    parser.add_argument(
        "--freeze_backbone_until",
        type=str,
        default="layer2",
        choices=["none", "stem", "layer1", "layer2", "layer3", "all"],
        help="微调时冻结ResNet backbone到指定层，降低过拟合；默认冻结到layer2"
    )


    parser.add_argument("--accumulate_grad_batches", type=int, default=1, help="梯度累积批次（模拟更大batch size）")
    parser.add_argument("--amp", action="store_true", default=True, help="启用自动混合精度训练（默认开启，A6000 约 1.5-2x 加速）")
    parser.add_argument("--no_amp", action="store_true", help="禁用 AMP，使用 FP32 全精度")
    parser.add_argument("--amp_init_scale", type=float, default=65536.0)
    parser.add_argument("--num_workers", type=int, default=4, help="DataLoader worker 进程数（Comma2k19 视频解码建议 4-8）")
    parser.add_argument("--label_smoothing", type=float, default=0.1, help="标签平滑系数（0=无平滑，0.1=常用值）")
    parser.add_argument("--early_stop_patience", type=int, default=200, help="早停：验证指标连续多少轮不改善则停止（0=关闭早停）")
    parser.add_argument(
        "--skip_finetune_validation", action="store_true",
        help="固定epoch全量重训时跳过验证；每轮checkpoint均视为最新最终权重",
    )
    parser.add_argument(
        "--best_metric",
        type=str,
        default="planning_score",
        choices=["planning_score", "top1_planning_score", "minADE", "minFDE", "top1ADE", "top1FDE", "total_loss",
                 "proposal_topk_fde", "proposal_top1_fde", "v10_top1_fde",
                 "v11_exact_top1_fde", "v11_exact_topk_fde", "v11_legacy_fde"],
        help="微调阶段保存best模型和早停使用的指标；top1_planning_score=top1ADE+0.2*top1FDE+0.3*minADE"
    )
    parser.add_argument("--planning_fde_weight", type=float, default=0.2, help="planning_score中minFDE的权重")


    parser.add_argument("--log_per_n_batch", type=int, default=50, help="每N个batch记录一次tensorboard日志")


    parser.add_argument("--use_aug", action="store_true", help="启用数据增强（随机水平翻转+颜色抖动），减少过拟合")
    parser.add_argument(
        "--no_aug", action="store_true",
        help="显式关闭训练增强；用于只校准 v11 anchor/selector 的小头，避免翻转改变固定候选几何",
    )
    parser.add_argument("--aug_flip_prob", type=float, default=0.5, help="随机水平翻转概率")
    parser.add_argument("--aug_color_jitter", type=float, default=0.2, help="颜色抖动强度（亮度/对比度/饱和度）")


    parser.add_argument("--sample_stride", type=int, default=3, help="从序列中采样时的步长（越小采样越多，显存占用越大）")
    parser.add_argument("--metric_horizon_s", type=float, default=6.0, help="验证ADE/FDE评估时间范围；NuScenes常用6s，设为10则评估全轨迹")

    args = parser.parse_args()





    if args.no_aug:
        args.use_aug = False
    if args.training_scope in {"residual_scorer", "v6_joint"} and not args.use_risk_residual_scorer:
        parser.error(f"--training_scope {args.training_scope} requires --use_risk_residual_scorer")
    if args.use_risk_residual_scorer and not args.use_path_aware_scorer:
        parser.error("--use_risk_residual_scorer requires --use_path_aware_scorer")
    if args.decoder_spatial_source == "bev" and not args.use_lss_bev:
        parser.error("--decoder_spatial_source bev requires --use_lss_bev")
    if args.training_scope == "bev_calibration" and not args.use_lss_bev:
        parser.error("--training_scope bev_calibration requires --use_lss_bev")
    if args.reset_bev_head and args.training_scope != "bev_calibration":
        parser.error("--reset_bev_head is only supported with bev_calibration")
    if args.time_aligned_attention_grounding and not args.enable_attention_grounding:
        parser.error("--time_aligned_attention_grounding requires --enable_attention_grounding")
    if args.training_scope == "residual_scorer" and args.prob_reg_coef != 0.0:
        parser.error("residual_scorer requires --prob_reg_coef 0 to avoid duplicate expected-error loss")
    if args.training_scope == "candidate_ablation" and args.mtp_cls_coef != 0.0:
        parser.error("candidate_ablation requires --mtp_cls_coef 0 so scorer loss cannot train candidates")
    if args.candidate_generator == "intention_bank":
        if not args.intention_bank_path or not os.path.exists(args.intention_bank_path):
            parser.error("intention_bank requires an existing --intention_bank_path")
        if args.proposal_topk != args.M:
            parser.error("--proposal_topk must equal --M")
    if args.training_scope in {"proposal_head", "proposal_adapt", "proposal_scorer",
                                "proposal_switcher", "proposal_tube", "proposal_cost",
                                "proposal_tube_joint", "future_tube",
                                "goal_decoder", "goal_scorer", "goal_joint", "v11_anchor",
                                "v11_selector", "v11_pair_selector", "v11_motion_selector",
                                "v11_decision_gate", "v11_scene_selector"}\
            and args.candidate_generator != "intention_bank":
        parser.error(f"{args.training_scope} requires --candidate_generator intention_bank")
    if args.turn_oversample_factor < 1.0:
        parser.error("--turn_oversample_factor must be >= 1")
    if args.samples_per_scene_per_epoch < 0:
        parser.error("--samples_per_scene_per_epoch must be >= 0")
    if args.proposal_route_gate and not args.use_route_predictor:
        parser.error("--proposal_route_gate requires --use_route_predictor")
    if args.training_scope == "v11_scene_selector" and not args.use_route_predictor:
        parser.error("v11_scene_selector requires --use_route_predictor")
    if args.proposal_dual_head and not args.proposal_factorized_context:
        parser.error("--proposal_dual_head requires --proposal_factorized_context")
    if not 1 <= args.proposal_dual_rank_slots <= args.M:
        parser.error("--proposal_dual_rank_slots must be in [1, M]")
    if args.training_scope == "proposal_scorer" and not args.use_proposal_reranker:
        parser.error("--training_scope proposal_scorer requires --use_proposal_reranker")
    if args.training_scope == "proposal_switcher":
        if not args.use_proposal_reranker:
            parser.error("proposal_switcher requires --use_proposal_reranker")
        if args.proposal_reranker_variant != "switcher":
            parser.error("proposal_switcher requires --proposal_reranker_variant switcher")
    if args.training_scope in {"proposal_tube", "proposal_cost", "proposal_tube_joint"}:
        if not args.use_proposal_reranker:
            parser.error(f"{args.training_scope} requires --use_proposal_reranker")
        if args.proposal_reranker_variant != "tube_cost":
            parser.error(f"{args.training_scope} requires --proposal_reranker_variant tube_cost")
        if not args.use_lss_bev:
            parser.error(f"{args.training_scope} requires --use_lss_bev")
    if args.training_scope == "proposal_cost" and not args.proposal_tube_factorized_costs:
        parser.error("proposal_cost requires --proposal_tube_factorized_costs")
    if args.training_scope == "future_tube":
        if not args.use_proposal_reranker:
            parser.error("future_tube requires --use_proposal_reranker")
        if args.proposal_reranker_variant != "counterfactual_future":
            parser.error("future_tube requires --proposal_reranker_variant counterfactual_future")
        if not args.use_lss_bev:
            parser.error("future_tube requires --use_lss_bev")
        if not args.future_target_manifest or not os.path.exists(args.future_target_manifest):
            parser.error("future_tube requires an existing --future_target_manifest")
    if args.training_scope in {"v11_selector", "v11_pair_selector", "v11_motion_selector", "v11_decision_gate"}:
        if not args.use_proposal_reranker:
            parser.error(f"{args.training_scope} requires --use_proposal_reranker")
        if args.proposal_reranker_variant != "counterfactual_future":
            parser.error(f"{args.training_scope} requires --proposal_reranker_variant counterfactual_future")
        if not args.use_lss_bev:
            parser.error(f"{args.training_scope} requires --use_lss_bev")
        if args.training_scope == "v11_selector" and args.v11_selector_blend <= 0.0:
            parser.error(
                "v11_selector requires --v11_selector_blend > 0 so the "
                "trained direct-FDE head is actually deployed"
            )
    if args.training_scope == "v11_scene_selector":
        if not args.use_proposal_reranker:
            parser.error("v11_scene_selector requires --use_proposal_reranker")
        if args.proposal_reranker_variant != "counterfactual_future":
            parser.error("v11_scene_selector requires --proposal_reranker_variant counterfactual_future")
        if not args.use_lss_bev:
            parser.error("v11_scene_selector requires --use_lss_bev")
        if args.v11_scene_goal_blend <= 0.0:
            parser.error(
                "v11_scene_selector requires --v11_scene_goal_blend > 0 so "
                "the trained scene endpoint head is actually deployed"
            )
    if args.training_scope == "v11_anchor" and args.best_metric != "v11_legacy_fde":
        parser.error(
            "v11_anchor must select checkpoints with --best_metric v11_legacy_fde "
            "(the official candidate-0 six-second FDE)"
        )
    if not 0.0 <= args.v11_selector_blend <= 1.0:
        parser.error("--v11_selector_blend must be in [0, 1]")
    if not 0.0 <= args.v11_scene_goal_blend <= 1.0:
        parser.error("--v11_scene_goal_blend must be in [0, 1]")
    if args.v11_gate_temperature <= 0.0:
        parser.error("--v11_gate_temperature must be positive")
    for name in ("v11_gate_coef", "v11_wrong_switch_coef", "v11_wrong_switch_margin",
                 "v11_hard_negative_coef"):
        if getattr(args, name) < 0.0:
            parser.error(f"--{name} must be non-negative")
    if args.proposal_tube_denoiser_steps not in {0, 1, 2}:
        parser.error("--proposal_tube_denoiser_steps must be 0, 1 or 2")
    if not 0.0 < args.proposal_tube_gain_quantile < 0.5:
        parser.error("--proposal_tube_gain_quantile must be in (0, 0.5)")
    try:
        args.proposal_maneuver_weights = tuple(
            float(value.strip())
            for value in args.proposal_maneuver_weights.split(",")
        )
    except ValueError:
        parser.error("--proposal_maneuver_weights must contain four numbers")
    if len(args.proposal_maneuver_weights) != 4 or any(
        not 0.5 <= value <= 2.0 for value in args.proposal_maneuver_weights
    ):
        parser.error("proposal maneuver weights must contain four values in [0.5, 2.0]")
    return args


def get_comma2k19_dataloaders(args):
    """加载数据（严格适配你的split文件和路径）"""

    prefix = args.data_root
    train_split_path = os.path.join(args.data_root, f"{args.split_txt_prefix}_train.txt")
    val_split_path = os.path.join(args.data_root, f"{args.split_txt_prefix}_val.txt")


    if not os.path.exists(train_split_path):
        raise FileNotFoundError(f"❌ 训练split文件不存在：{train_split_path}")
    if not os.path.exists(val_split_path):
        print(f"⚠️ 验证split文件不存在，使用训练split文件替代")
        val_split_path = train_split_path


    train_dataset = Comma2k19SequenceDataset(
        split_txt_path=train_split_path,
        prefix=prefix,
        mode="train",
        use_memcache=False,
        return_origin=False
    )
    val_dataset = Comma2k19SequenceDataset(
        split_txt_path=val_split_path,
        prefix=prefix,
        mode="val",
        use_memcache=False,
        return_origin=False
    )


    class ModelInputAdapter:
        def __init__(self, dataset, window_size=5, sample_stride=10):
            self.dataset = dataset
            self.window_size = window_size
            self.seq_length = dataset.fix_seq_length
            self.sample_stride = sample_stride
            assert self.window_size == 5, "window_size必须为5，才能拼接成15通道"

        def __len__(self):

            samples_per_seq = max(0, self.seq_length - self.window_size + 1) // self.sample_stride
            return len(self.dataset) * max(1, samples_per_seq)

        def __getitem__(self, idx):
            samples_per_seq = max(1, (self.seq_length - self.window_size + 1) // self.sample_stride)
            seq_idx = idx // samples_per_seq
            frame_start = (idx % samples_per_seq) * self.sample_stride


            seq_data = self.dataset[seq_idx]
            seq_input_img = seq_data["seq_input_img"]
            seq_future_poses = seq_data["seq_future_poses"]


            frame_end = frame_start + self.window_size
            if frame_end > len(seq_input_img):

                frame_start = len(seq_input_img) - self.window_size
                frame_end = len(seq_input_img)

            selected_frames = seq_input_img[frame_start:frame_end]


            input_img = torch.cat([frame for frame in selected_frames], dim=0)


            assert input_img.shape[0] == 15, f"通道数错误：{input_img.shape[0]}，需为15"
            assert input_img.shape[1] % 32 == 0 and input_img.shape[2] % 32 == 0,\
                f"分辨率需为32的倍数：{input_img.shape[1:]}"


            annotate_idx = frame_start + 2
            if annotate_idx >= len(seq_future_poses):
                annotate_idx = len(seq_future_poses) - 1
            traj = seq_future_poses[annotate_idx]

            return input_img, traj



    train_adapter = ModelInputAdapter(train_dataset, sample_stride=args.sample_stride)
    val_adapter = ModelInputAdapter(val_dataset, sample_stride=args.sample_stride)


    pin_memory = args.device.startswith('cuda') and torch.cuda.is_available()
    batch_size = args.batch_size_finetune if args.train_phase == "finetune" else args.batch_size_pretrain
    persistent_workers = bool(pin_memory and args.num_workers > 0)
    train_loader = DataLoader(
        train_adapter, batch_size=batch_size, shuffle=True,
        num_workers=args.num_workers, pin_memory=pin_memory, persistent_workers=persistent_workers
    )
    val_loader = DataLoader(
        val_adapter, batch_size=batch_size, shuffle=False,
        num_workers=args.num_workers, pin_memory=pin_memory, persistent_workers=persistent_workers
    )


    sample_img, sample_traj = train_adapter[0]
    img_size_mb = (sample_img.numel() * 4) / (1024**2)
    batch_size_mb = img_size_mb * batch_size
    print(f"✅ 数据加载完成：训练样本数={len(train_adapter)}，验证样本数={len(val_adapter)}")
    print(f"📊 显存估算：单个样本={img_size_mb:.2f}MB，批次({batch_size})={batch_size_mb:.2f}MB")
    print(f"💡 提示：如果显存使用率低，可以尝试：")
    print(f"   1. 增大batch_size（当前：{batch_size}）")
    print(f"   2. 减小sample_stride（当前：{args.sample_stride}，越小采样越多）")
    return train_loader, val_loader


def get_nuscenes_dataloaders(args):
    """使用 data_nuscenes.NuScenesSequenceDataset 加载 NuScenes（5 帧 + 33 点轨迹）。"""
    from data_nuscenes import NuScenesSequenceDataset

    if not args.data_root:
        raise FileNotFoundError("使用 --dataset nuscenes 时须指定 --data_root（NuScenes dataroot，即图片根目录）")
    if not args.train_json or not os.path.exists(args.train_json):
        raise FileNotFoundError("使用 --dataset nuscenes 时须指定存在 train JSON，例如 --train_json data/nuscenes_dynapilot/train.json")
    if not args.val_json:
        raise ValueError("NuScenes training requires an explicit --val_json from separate scenes")
    val_json = args.val_json
    from runtime import validate_splits
    validate_splits(args.train_json, val_json)

    train_dataset = NuScenesSequenceDataset(
        split_json_path=args.train_json,
        img_root=args.data_root,
        mode="train",
        use_memcache=False,
        view_transform=getattr(args, "nuscenes_view_transform", False),
        future_target_manifest=getattr(args, "future_target_manifest", None),
        history_pose_manifest=getattr(args, "history_pose_manifest", None),
    )
    val_dataset = NuScenesSequenceDataset(
        split_json_path=val_json,
        img_root=args.data_root,
        mode="val",
        use_memcache=False,
        view_transform=getattr(args, "nuscenes_view_transform", False),
        future_target_manifest=getattr(args, "future_target_manifest", None),
        history_pose_manifest=getattr(args, "history_pose_manifest", None),
    )



    class NuScenesModelInputAdapter:
        def __init__(self, dataset, use_aug=False, flip_prob=0.5, color_jitter=0.2):
            self.dataset = dataset
            self.window_size = 5
            self.use_aug = use_aug
            self.flip_prob = flip_prob
            self.color_jitter = color_jitter
            assert dataset.fix_seq_length == 5, "NuScenes样本必须为5帧"

        @staticmethod
        def _flip_route_cmd(route_id):
            if route_id == 1:
                return 2
            if route_id == 2:
                return 1
            return route_id

        def __len__(self):
            return len(self.dataset)

        def _apply_horizontal_flip(self, img_5ch, traj):
            """随机水平翻转：翻转所有5帧图像，同时取反轨迹的Y坐标"""
            if torch.rand(1).item() < self.flip_prob:

                imgs = img_5ch.view(5, 3, -1, img_5ch.shape[-1])
                imgs = torch.flip(imgs, dims=[-1])
                img_5ch = imgs.reshape(15, img_5ch.shape[-2], img_5ch.shape[-1])

                traj = traj.clone()
                traj[:, 1] = -traj[:, 1]
                flipped = True
            else:
                flipped = False
            return img_5ch, traj, flipped

        def _apply_color_jitter(self, img_5ch):
            """对整段5帧施加一致的亮度和对比度抖动。

            关键修正：图像已经被 Normalize(μ, σ)，直接乘以 brightness 会导致分布偏移。
            正确等效公式：若原始像素 p → 亮度 f*p，则归一化后为 f*n + (f-1)*μ/σ。
            同一序列共享增强参数，避免制造会污染时序差分特征的人工闪烁。
            """
            cj = self.color_jitter
            if cj <= 0:
                return img_5ch
            imgs = img_5ch.view(5, 3, img_5ch.shape[-2], img_5ch.shape[-1])

            mean = torch.tensor(
                [0.3890, 0.3937, 0.3851], device=img_5ch.device, dtype=img_5ch.dtype
            ).view(1, 3, 1, 1)
            std = torch.tensor(
                [0.2172, 0.2141, 0.2209], device=img_5ch.device, dtype=img_5ch.dtype
            ).view(1, 3, 1, 1)
            brightness = 1.0 + (torch.rand(1, device=img_5ch.device) * 2 - 1) * cj
            b = brightness.to(dtype=img_5ch.dtype).view(1, 1, 1, 1)

            imgs = imgs * b + (b - 1.0) * mean / std.clamp_min(1e-6)

            contrast = 1.0 + (torch.rand(1, device=img_5ch.device) * 2 - 1) * cj * 0.5
            c = contrast.to(dtype=img_5ch.dtype).view(1, 1, 1, 1)
            imgs = imgs * c
            img_5ch = imgs.reshape(15, img_5ch.shape[-2], img_5ch.shape[-1])
            return img_5ch

        @staticmethod
        def _flip_calibration(calib):
            """Reflect camera geometry into the horizontally mirrored ego frame."""
            if calib.get("camera_to_ego_rotation") is None:
                return calib
            out = dict(calib)
            dtype = calib["camera_to_ego_rotation"].dtype
            s_ego = torch.diag(torch.tensor([1.0, -1.0, 1.0], dtype=dtype))
            s_cam = torch.diag(torch.tensor([-1.0, 1.0, 1.0], dtype=dtype))
            out["camera_to_ego_rotation"] = (
                s_ego @ calib["camera_to_ego_rotation"] @ s_cam
            )
            if calib.get("camera_to_ego_translation") is not None:
                out["camera_to_ego_translation"] = s_ego @ calib["camera_to_ego_translation"]
            if calib.get("camera_rotation_matrix_inv") is not None:
                out["camera_rotation_matrix_inv"] = (
                    s_cam @ calib["camera_rotation_matrix_inv"] @ s_ego
                )
            if calib.get("camera_translation_inv") is not None:
                out["camera_translation_inv"] = s_ego @ calib["camera_translation_inv"]
            return out

        def __getitem__(self, idx):
            seq_data = self.dataset[idx]
            seq_input_img = seq_data["seq_input_img"]
            traj = seq_data["seq_future_poses"]
            occ = seq_data.get("occupancy_target", None)
            occupancy_valid = occ is not None
            route_cmd = seq_data.get("route_command_id", torch.tensor(4, dtype=torch.long))
            oracle_route_cmd = seq_data.get("oracle_route_command_id", torch.tensor(4, dtype=torch.long))
            route_confidence = seq_data.get(
                "route_command_confidence", torch.tensor(0.0, dtype=torch.float32)
            )
            bev_drivable = seq_data.get("bev_drivable_target", None)
            bev_lane = seq_data.get("bev_lane_target", None)
            future_occupancy = seq_data.get("future_occupancy_target", None)
            future_ego_pose = seq_data.get("future_ego_pose", None)
            future_valid = seq_data.get("future_valid", None)
            history_ego_pose = seq_data.get("history_ego_pose", None)
            history_time_s = seq_data.get("history_time_s", None)
            drivable_valid = bev_drivable is not None
            lane_valid = bev_lane is not None
            calib = {
                "camera_intrinsic": seq_data.get("camera_intrinsic", None),
                "camera_rotation_matrix_inv": seq_data.get("camera_rotation_matrix_inv", None),
                "camera_translation_inv": seq_data.get("camera_translation_inv", None),
                "camera_to_ego_rotation": seq_data.get("camera_to_ego_rotation", None),
                "camera_to_ego_translation": seq_data.get("camera_to_ego_translation", None),
            }


            if history_ego_pose is not None:
                calib["history_ego_pose"] = history_ego_pose
                calib["history_time_s"] = history_time_s

            assert seq_input_img.shape[0] == 5, f"NuScenes样本必须为5帧，实际为{seq_input_img.shape[0]}"
            if occ is None:
                occ = torch.zeros(1, 64, 64, dtype=torch.float32)
            if bev_drivable is None:
                bev_drivable = torch.zeros_like(occ)
            if bev_lane is None:
                bev_lane = torch.zeros_like(occ)

            input_img = torch.cat([seq_input_img[i] for i in range(5)], dim=0)
            assert input_img.shape[0] == 15, f"通道数错误：{input_img.shape[0]}，需为15"
            assert input_img.shape[1] % 32 == 0 and input_img.shape[2] % 32 == 0,\
                f"分辨率需为32的倍数：{input_img.shape[1:]}"


            if self.use_aug and self.dataset.mode == "train":
                input_img, traj, flipped = self._apply_horizontal_flip(input_img, traj)
                input_img = self._apply_color_jitter(input_img)
                if flipped:
                    route_cmd = torch.tensor(self._flip_route_cmd(int(route_cmd)), dtype=torch.long)
                    oracle_route_cmd = torch.tensor(self._flip_route_cmd(int(oracle_route_cmd)), dtype=torch.long)
                    occ = torch.flip(occ, dims=[-1])
                    if bev_drivable is not None:
                        bev_drivable = torch.flip(bev_drivable, dims=[-1])
                    if bev_lane is not None:
                        bev_lane = torch.flip(bev_lane, dims=[-1])
                    if future_occupancy is not None:
                        future_occupancy = torch.flip(future_occupancy, dims=[-1])
                    if future_ego_pose is not None:
                        reflect = torch.diag(
                            torch.tensor([1.0, -1.0, 1.0, 1.0], dtype=future_ego_pose.dtype)
                        )
                        future_ego_pose = reflect @ future_ego_pose @ reflect
                    calib = self._flip_calibration(calib)
                    if history_ego_pose is not None:
                        reflect = torch.diag(torch.tensor(
                            [1.0, -1.0, 1.0, 1.0], dtype=history_ego_pose.dtype
                        ))
                        calib["history_ego_pose"] = (
                            reflect @ history_ego_pose @ reflect
                        )

            assert traj.shape == (33, 3), f"轨迹形状错误：{traj.shape}，需为(33,3)"
            bev_targets = {}
            if bev_drivable is not None:
                bev_targets["drivable"] = bev_drivable
            if bev_lane is not None:
                bev_targets["lane"] = bev_lane
            bev_targets["route_command_id"] = route_cmd
            bev_targets["oracle_route_command_id"] = oracle_route_cmd
            bev_targets["route_command_confidence"] = route_confidence
            bev_targets["occupancy_valid"] = torch.tensor(occupancy_valid, dtype=torch.bool)
            bev_targets["drivable_valid"] = torch.tensor(drivable_valid, dtype=torch.bool)
            bev_targets["lane_valid"] = torch.tensor(lane_valid, dtype=torch.bool)
            if future_occupancy is not None:
                bev_targets["future_occupancy"] = future_occupancy
                bev_targets["future_ego_pose"] = future_ego_pose
                bev_targets["future_valid"] = future_valid
            return input_img, traj, occ, route_cmd, calib, bev_targets

    use_aug = getattr(args, "use_aug", False)
    flip_prob = getattr(args, "aug_flip_prob", 0.5)
    cj_strength = getattr(args, "aug_color_jitter", 0.2)
    train_adapter = NuScenesModelInputAdapter(train_dataset, use_aug=use_aug, flip_prob=flip_prob, color_jitter=cj_strength)
    val_adapter = NuScenesModelInputAdapter(val_dataset, use_aug=False)
    pin_memory = args.device.startswith("cuda") and torch.cuda.is_available()


    total_samples = len(train_adapter) + len(val_adapter)
    train_ratio = len(train_adapter) / total_samples if total_samples > 0 else 0

    batch_size = args.batch_size_finetune if args.train_phase == "finetune" else args.batch_size_pretrain
    persistent_workers = bool(pin_memory and args.num_workers > 0)
    train_sampler = None
    turn_factor = float(getattr(args, "turn_oversample_factor", 1.0))
    per_scene = int(getattr(args, "samples_per_scene_per_epoch", 0))
    if per_scene > 0:
        train_sampler = SceneBalancedSampler(
            train_dataset.samples, samples_per_scene=per_scene,
            seed=int(getattr(args, "seed", 123)),
        )
        print(
            f"Scene-balanced sampling: {len(train_sampler)}/{len(train_dataset)} "
            f"windows per epoch, at most {per_scene} per scene (no replacement)"
        )
        if turn_factor > 1.0:
            print("Warning: turn_oversample_factor is ignored with scene-balanced sampling")
    elif turn_factor > 1.0:
        from data_nuscenes import _interp_future_poses_to_33

        sample_weights = []
        turn_count = 0
        for sample_meta in train_dataset.samples:
            trajectory = _interp_future_poses_to_33(sample_meta["future_poses"])
            is_turn = abs(float(trajectory[24, 1])) > 3.0
            turn_count += int(is_turn)
            sample_weights.append(turn_factor if is_turn else 1.0)
        train_sampler = WeightedRandomSampler(
            torch.as_tensor(sample_weights, dtype=torch.double),
            num_samples=len(sample_weights), replacement=True,
        )
        print(
            f"🔄 6秒转弯均衡采样：原始 {turn_count}/{len(sample_weights)}，"
            f"采样权重={turn_factor:.2f}x"
        )
    train_loader = DataLoader(
        train_adapter, batch_size=batch_size, shuffle=train_sampler is None,
        sampler=train_sampler,
        num_workers=args.num_workers, pin_memory=pin_memory, persistent_workers=persistent_workers,
    )
    val_loader = DataLoader(
        val_adapter, batch_size=batch_size, shuffle=False,
        num_workers=args.num_workers, pin_memory=pin_memory, persistent_workers=persistent_workers,
    )

    sample = train_adapter[0]
    sample_img = sample[0]
    img_mb = (sample_img.numel() * 4) / (1024 ** 2)
    batch_mb = img_mb * batch_size

    print(f"✅ [NuScenes] 数据加载完成：")
    print(f"   训练样本数={len(train_adapter):,}，验证样本数={len(val_adapter):,}")
    print(f"   总样本数={total_samples:,}，训练比例={train_ratio:.1%}")
    print(f"   单样本≈{img_mb:.2f} MB，批次({batch_size})≈{batch_mb:.2f} MB")
    print(f"   每个epoch训练步数={len(train_loader):,}，验证步数={len(val_loader):,}")
    print(f"   ⚠️  注意：NuScenes每个样本已经是5帧（数据准备时已做滑动窗口），")
    print(f"      训练时直接使用，无需再次滑动窗口，数据利用率：100%")
    print(f"   💡 提示：如需更多数据，可重新运行prepare_nuscenes_dynapilot.py")
    print(f"      减小滑动窗口步长（当前为1，即每个位置都采样）")

    return train_loader, val_loader


def get_dataloaders(args):
    """按 args.dataset 选择数据源，返回 (train_loader, val_loader)。"""
    if args.dataset == "comma2k19":
        if not args.data_root:
            raise FileNotFoundError("使用 Comma2k19 时须指定 --data_root")
        return get_comma2k19_dataloaders(args)
    if args.dataset == "nuscenes":
        return get_nuscenes_dataloaders(args)
    raise ValueError("--dataset 须为 comma2k19 或 nuscenes")


def freeze_backbone_until(model, until="layer2"):
    if until == "none":
        print("🔓 Backbone 不额外冻结")
        return

    order = ["stem", "layer1", "layer2", "layer3", "all"]
    max_idx = order.index(until)
    freeze_names = []
    if max_idx >= order.index("stem"):
        freeze_names.extend(["conv1", "bn1"])
    if max_idx >= order.index("layer1"):
        freeze_names.append("layer1")
    if max_idx >= order.index("layer2"):
        freeze_names.append("layer2")
    if max_idx >= order.index("layer3"):
        freeze_names.append("layer3")
    if until == "all":
        freeze_names.append("layer4")

    for name in freeze_names:
        module = getattr(model.backbone, name, None)
        if module is None:
            continue
        module.eval()
        for p in module.parameters():
            p.requires_grad_(False)
    frozen = sum(p.numel() for p in model.backbone.parameters() if not p.requires_grad)
    total = sum(p.numel() for p in model.backbone.parameters())
    print(f"🧊 冻结 backbone 到 {until}: frozen={frozen/1e6:.2f}M / {total/1e6:.2f}M")


def freeze_for_scorer_only(model):
    scorer_prefixes = (
        "traj_head.path_feature_encoder",
        "traj_head.path_scorer_fusion",
        "traj_head.cross_mode_scorer",
        "traj_head.quality_head",
    )
    for name, parameter in model.named_parameters():
        parameter.requires_grad_(name.startswith(scorer_prefixes))
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    print(f"🎯 Scorer-only: trainable={trainable/1e6:.2f}M / {total/1e6:.2f}M")


def configure_v6_training_scope(model, scope):
    """Select the exact trainable v6 modules for each staged experiment."""
    if scope == "full":
        return
    for parameter in model.parameters():
        parameter.requires_grad_(False)

    residual_prefixes = (
        "traj_head.risk_feature_encoder",
        "traj_head.residual_path_proj",
        "traj_head.residual_cross_mode",
        "traj_head.residual_delta_head",
    )
    candidate_prefixes = (
        f"traj_head.layers.{len(model.traj_head.layers) - 1}",
        "traj_head.coord_mu_head",
        "traj_head.scene_traj_head",
        "lss_bev.bev_encoder.3",
        "lss_bev.bev_encoder.4",
        "lss_bev.bev_head",
    )
    bev_calibration_prefixes = ("lss_bev.bev_head",)
    joint_scorer_prefixes = residual_prefixes + ("traj_head.quality_head",)
    proposal_prefixes = (
        "traj_head.intention_scene_proj", "traj_head.intention_route_proj",
        "traj_head.intention_classifier", "traj_head.intention_residual_head",
        "traj_head.intention_coverage_classifier",
        "traj_head.intention_coverage_route_proj",
        "traj_head.intention_coverage_maneuver_classifier",
        "traj_head.intention_coverage_maneuver_logit_scale",
        "traj_head.intention_maneuver_classifier",
        "traj_head.intention_maneuver_logit_scale",
        "traj_head.intention_image_proj", "traj_head.intention_bev_proj",
        "traj_head.intention_context_gate",
    )
    proposal_adapt_prefixes = proposal_prefixes + (
        "route_predictor", "route_reliability_gate",
        "temporal.encoder.layers.1", "temporal.norm",
        "traj_head.temporal_attn_pool", "traj_head.temporal_query",
        "traj_head.frame_diff_proj", "traj_head.z_proj",
        "traj_head.bev_ctx_proj",
    )
    proposal_scorer_prefixes = (
        "traj_head.proposal_reranker_id_embed",
        "traj_head.proposal_reranker_candidate_encoder",
        "traj_head.proposal_reranker_image_proj",
        "traj_head.proposal_reranker_bev_proj",
        "traj_head.proposal_reranker_route_proj",
        "traj_head.proposal_reranker_fusion",
        "traj_head.proposal_reranker",
        "traj_head.proposal_reranker_head",
    )
    proposal_switcher_prefixes = (
        "traj_head.proposal_switcher",
        "traj_head.proposal_reranker",
    )
    proposal_tube_prefixes = ("traj_head.proposal_tube",)
    future_tube_prefixes = ("traj_head.proposal_future_tube",)
    proposal_cost_prefixes = (
        "traj_head.proposal_tube.offroad_head",
        "traj_head.proposal_tube.lane_head",
        "traj_head.proposal_tube.offroad_penalty_raw",
        "traj_head.proposal_tube.lane_penalty_raw",
    )
    goal_query_prefixes = (
        "traj_head.intention_id_embed", "traj_head.proposal_rank_embed",
        "traj_head.intention_seed_encoder", "traj_head.goal_encoder",
    )
    last_two = tuple(
        f"traj_head.layers.{index}"
        for index in range(max(0, len(model.traj_head.layers) - 2), len(model.traj_head.layers))
    )
    goal_decoder_prefixes = goal_query_prefixes + last_two + (
        "traj_head.coord_mu_head", "traj_head.coord_logvar_head",
        "traj_head.anchor_endpoint_head", "traj_head.anchor_geometry_proj",
    )
    anchor_endpoint_prefixes = (
        "traj_head.anchor_endpoint_head", "traj_head.anchor_geometry_proj",
    )
    selector_fde_prefixes = (
        "traj_head.proposal_future_tube.candidate_fde_head",
        "traj_head.proposal_future_tube.candidate_geometry_proj",
        "traj_head.proposal_future_tube.candidate_fde_geometry_head",
        "traj_head.proposal_future_tube.candidate_gate_head",
    )
    pair_rank_prefixes = (
        "traj_head.proposal_future_tube.candidate_pair_rank_head",
    )
    motion_rank_prefixes = tuple(
        "traj_head.proposal_future_tube.candidate_pair_rank_head." + name
        for name in ("temporal_proj", "motion_proj", "time_proj", "temporal_attention",
                     "temporal_norm", "temporal_residual_scale")
    )
    decision_gate_prefixes = (
        "traj_head.proposal_future_tube.anchor_decision_gate",
    )
    scene_selector_prefixes = (


        "traj_head.proposal_future_tube.scene_route_proj",
        "traj_head.proposal_future_tube.scene_context_proj",
        "traj_head.proposal_future_tube.scene_endpoint_head",
    )
    goal_scorer_prefixes = (
        "traj_head.path_feature_encoder", "traj_head.path_scorer_fusion",
        "traj_head.cross_mode_scorer", "traj_head.quality_head",
    )
    goal_joint_decoder = (
        f"traj_head.layers.{len(model.traj_head.layers) - 1}",
        "traj_head.coord_mu_head", "traj_head.coord_logvar_head",
    )
    if scope == "bev_calibration":
        prefixes = bev_calibration_prefixes
    elif scope == "residual_scorer":
        prefixes = residual_prefixes
    elif scope == "candidate_ablation":
        prefixes = candidate_prefixes
    elif scope == "v6_joint":
        prefixes = joint_scorer_prefixes + candidate_prefixes
    elif scope == "proposal_head":
        prefixes = proposal_prefixes
    elif scope == "proposal_adapt":
        prefixes = proposal_adapt_prefixes
    elif scope == "proposal_scorer":
        prefixes = proposal_scorer_prefixes
    elif scope == "proposal_switcher":
        prefixes = proposal_switcher_prefixes
    elif scope in {"proposal_tube", "proposal_tube_joint"}:
        prefixes = proposal_tube_prefixes
    elif scope == "future_tube":
        prefixes = future_tube_prefixes
    elif scope == "proposal_cost":
        prefixes = proposal_cost_prefixes
    elif scope == "goal_decoder":
        prefixes = goal_decoder_prefixes
    elif scope == "v11_anchor":
        prefixes = anchor_endpoint_prefixes
    elif scope == "v11_selector":
        prefixes = selector_fde_prefixes
    elif scope == "v11_pair_selector":
        prefixes = pair_rank_prefixes
    elif scope == "v11_motion_selector":
        prefixes = motion_rank_prefixes
    elif scope == "v11_decision_gate":
        prefixes = decision_gate_prefixes
    elif scope == "v11_scene_selector":
        prefixes = scene_selector_prefixes
    elif scope == "goal_scorer":
        prefixes = goal_scorer_prefixes
    elif scope == "goal_joint":
        prefixes = goal_scorer_prefixes + goal_joint_decoder
    else:
        raise ValueError(f"Unsupported training scope: {scope}")
    for name, parameter in model.named_parameters():
        parameter.requires_grad_(name.startswith(prefixes))
    if scope in {"future_tube", "v11_selector", "v11_pair_selector", "v11_motion_selector", "v11_decision_gate", "v11_scene_selector"} and hasattr(model.traj_head, "proposal_future_tube"):




        unused_future = (
            "denoiser_head", "step_embed", "gain_head", "offroad_head",
            "lane_head", "offroad_penalty_raw", "lane_penalty_raw",
            "token_type_embed", "token_pos", "token_value", "token_relative",
            "token_attention", "token_norm",
        )
        for name, parameter in model.traj_head.proposal_future_tube.named_parameters():
            if name.startswith(unused_future):
                parameter.requires_grad_(False)
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    print(f"🎯 v6 scope={scope}: trainable={trainable/1e6:.2f}M / {total/1e6:.2f}M")


def v11_required_prefixes(scope):
    """State-dict prefixes that must exist for the dedicated v11 stages.

    Keep this in one place and use it both before optimization and when a
    checkpoint is written.  Older v11 checkpoints intentionally do not have
    these heads, so the check is scoped to the new calibration stages only.
    """
    return {
        "v11_anchor": (
            "traj_head.anchor_endpoint_head",
            "traj_head.anchor_geometry_proj",
        ),
        "v11_selector": (
            "traj_head.proposal_future_tube.candidate_fde_head",
            "traj_head.proposal_future_tube.candidate_geometry_proj",
            "traj_head.proposal_future_tube.candidate_fde_geometry_head",
            "traj_head.proposal_future_tube.candidate_gate_head",
        ),
        "v11_pair_selector": (
            "traj_head.proposal_future_tube.candidate_pair_rank_head",
        ),
        "v11_motion_selector": tuple(
            "traj_head.proposal_future_tube.candidate_pair_rank_head." + name
            for name in ("temporal_proj", "motion_proj", "time_proj", "temporal_attention",
                         "temporal_norm", "temporal_residual_scale")
        ),
        "v11_decision_gate": (
            "traj_head.proposal_future_tube.anchor_decision_gate",
        ),
        "v11_scene_selector": (
            "traj_head.proposal_future_tube.scene_route_proj",
            "traj_head.proposal_future_tube.scene_context_proj",
            "traj_head.proposal_future_tube.scene_endpoint_head",
        ),
    }.get(scope, ())


def validate_v11_model_structure(model, scope, where="model"):
    """Fail early when a requested v11 stage has no corresponding head."""
    required = v11_required_prefixes(scope)
    if not required:
        return
    names = tuple(name for name, _ in model.named_parameters())
    missing = [
        prefix for prefix in required
        if not any(name.startswith(prefix) for name in names)
    ]
    if missing:
        raise RuntimeError(
            f"{where}: training_scope={scope} is missing required v11 heads: "
            f"{missing}. This usually means train_core.py and the "
            "checkpoint/model definition are from different revisions."
        )


def validate_v11_gradients(model, scope, where="optimizer step"):
    """Verify that a dedicated v11 loss reaches every requested head."""
    required = v11_required_prefixes(scope)
    if not required:
        return {}
    validate_v11_model_structure(model, scope, where=where)




    gradient_prefixes = {
        "v11_anchor": ("traj_head.anchor_endpoint_head",),
        "v11_selector": (
            "traj_head.proposal_future_tube.candidate_fde_head",
            "traj_head.proposal_future_tube.candidate_fde_geometry_head",
            "traj_head.proposal_future_tube.candidate_gate_head",
        ),
        "v11_scene_selector": (
            "traj_head.proposal_future_tube.scene_endpoint_head",
        ),
        "v11_pair_selector": (
            "traj_head.proposal_future_tube.candidate_pair_rank_head.pair_head",
        ),
        "v11_motion_selector": (
            "traj_head.proposal_future_tube.candidate_pair_rank_head.temporal_residual_scale",
        ),
        "v11_decision_gate": (
            "traj_head.proposal_future_tube.anchor_decision_gate.head",
        ),
    }[scope]
    norms = {}
    missing = []
    nonfinite = []
    for prefix in gradient_prefixes:
        matched = [
            (name, parameter) for name, parameter in model.named_parameters()
            if name.startswith(prefix)
        ]
        prefix_norm = 0.0
        prefix_has_grad = False
        for name, parameter in matched:
            if parameter.grad is None:
                continue
            prefix_has_grad = True
            if not torch.isfinite(parameter.grad).all():
                nonfinite.append(name)
            prefix_norm += float(parameter.grad.detach().float().norm().item() ** 2)
        prefix_norm = prefix_norm ** 0.5
        norms[prefix] = prefix_norm
        if not prefix_has_grad or prefix_norm <= 0.0:
            missing.append(prefix)
    if nonfinite:
        raise RuntimeError(
            f"{where}: non-finite gradients in v11 heads: {nonfinite[:8]}"
        )
    if missing:
        raise RuntimeError(
            f"{where}: v11 loss did not reach required heads {missing}; "
            "check model forward graph, detach/no_grad usage, and loss scope."
        )
    print(
        "✅ v11 首步梯度闭环通过："
        + ", ".join(f"{prefix}={value:.3e}" for prefix, value in norms.items())
    )
    return norms


def keep_frozen_modules_in_eval(model):
    """Disable dropout/state updates in the frozen candidate generator."""
    model.eval()
    scorer_modules = (
        model.traj_head.path_feature_encoder,
        model.traj_head.path_scorer_fusion,
        model.traj_head.cross_mode_scorer,
        model.traj_head.quality_head,
    )
    for module in scorer_modules:
        module.train()


def set_v6_train_mode(model, scope):
    """Keep every frozen dropout/normalization layer deterministic."""
    if scope == "full":
        model.train()
        return
    model.eval()
    residual_modules = (
        model.traj_head.risk_feature_encoder,
        model.traj_head.residual_path_proj,
        model.traj_head.residual_cross_mode,
        model.traj_head.residual_delta_head,
    ) if model.traj_head.use_risk_residual_scorer else ()
    candidate_modules = (
        model.traj_head.layers[-1],
        model.traj_head.coord_mu_head,
        model.traj_head.scene_traj_head,
        model.lss_bev.bev_encoder[3],
        model.lss_bev.bev_encoder[4],
        model.lss_bev.bev_head,
    ) if model.lss_bev is not None else ()
    proposal_modules = (
        model.traj_head.intention_scene_proj, model.traj_head.intention_route_proj,
        model.traj_head.intention_classifier, model.traj_head.intention_residual_head,
    ) if model.traj_head.candidate_generator == "intention_bank" else ()
    if scope in {"proposal_head", "proposal_adapt"} and getattr(model.traj_head, "proposal_hierarchical_scoring", False):
        proposal_modules = proposal_modules + (model.traj_head.intention_maneuver_classifier,)
    if scope in {"proposal_head", "proposal_adapt"} and getattr(
        model.traj_head, "proposal_factorized_context", False
    ):
        proposal_modules = proposal_modules + (
            model.traj_head.intention_image_proj,
            model.traj_head.intention_bev_proj,
            model.traj_head.intention_context_gate,
        )
    goal_query_modules = (
        model.traj_head.intention_id_embed, model.traj_head.proposal_rank_embed,
        model.traj_head.intention_seed_encoder, model.traj_head.goal_encoder,
    ) if model.traj_head.candidate_generator == "intention_bank" else ()
    proposal_scorer_modules = ()
    proposal_switcher_modules = ()
    proposal_tube_modules = ()
    proposal_cost_modules = ()
    if getattr(model.traj_head, "use_proposal_reranker", False):
        if getattr(model.traj_head, "proposal_reranker_variant", "independent") == "switcher":
            switcher_names = (
                "proposal_switcher_id_embed", "proposal_switcher_candidate_encoder",
                "proposal_switcher_fusion", "proposal_switcher_path_encoder",
                "proposal_switcher_image_kv", "proposal_switcher_image_attention",
                "proposal_switcher_image_norm", "proposal_reranker",
                "proposal_switcher_delta_head", "proposal_switcher_switch_head",
            )
            proposal_switcher_modules = tuple(
                getattr(model.traj_head, name) for name in switcher_names
                if hasattr(model.traj_head, name)
            )
        elif getattr(model.traj_head, "proposal_reranker_variant", "independent") == "tube_cost":
            proposal_tube_modules = (model.traj_head.proposal_tube,)
            proposal_cost_modules = (
                model.traj_head.proposal_tube.offroad_head,
                model.traj_head.proposal_tube.lane_head,
            )
        elif getattr(model.traj_head, "proposal_reranker_variant", "independent") == "counterfactual_future":
            proposal_tube_modules = (model.traj_head.proposal_future_tube,)
        else:
            proposal_scorer_modules = (
                model.traj_head.proposal_reranker_id_embed,
                model.traj_head.proposal_reranker_candidate_encoder,
                model.traj_head.proposal_reranker_image_proj,
                model.traj_head.proposal_reranker_bev_proj,
                model.traj_head.proposal_reranker_route_proj,
                model.traj_head.proposal_reranker_fusion,
                model.traj_head.proposal_reranker,
                model.traj_head.proposal_reranker_head,
            )
    goal_decoder_modules = goal_query_modules + tuple(model.traj_head.layers[-2:]) + (
        model.traj_head.coord_mu_head, model.traj_head.coord_logvar_head,
        model.traj_head.anchor_endpoint_head, model.traj_head.anchor_geometry_proj,
    )
    goal_scorer_modules = (
        model.traj_head.path_feature_encoder, model.traj_head.path_scorer_fusion,
        model.traj_head.cross_mode_scorer, model.traj_head.quality_head,
    ) if model.traj_head.use_path_aware_scorer else ()
    if scope == "bev_calibration":
        modules = (model.lss_bev.bev_head,) if model.lss_bev is not None else ()
    elif scope == "residual_scorer":
        modules = residual_modules
    elif scope == "candidate_ablation":
        modules = candidate_modules
    elif scope == "v6_joint":
        modules = residual_modules + candidate_modules + (model.traj_head.quality_head,)
    elif scope == "proposal_head":
        modules = proposal_modules
    elif scope == "proposal_adapt":
        adapt_modules = (
            model.temporal.encoder.layers[-1], model.temporal.norm,
            model.traj_head.temporal_attn_pool, model.traj_head.frame_diff_proj,
            model.traj_head.z_proj, model.traj_head.bev_ctx_proj,
        )
        if model.route_predictor is not None:
            adapt_modules = adapt_modules + (model.route_predictor,)
        if getattr(model, "proposal_route_gate", False):
            adapt_modules = adapt_modules + (model.route_reliability_gate,)
        modules = proposal_modules + adapt_modules
    elif scope == "proposal_scorer":
        modules = proposal_scorer_modules
    elif scope == "proposal_switcher":
        modules = proposal_switcher_modules
    elif scope in {"proposal_tube", "proposal_tube_joint"}:
        modules = proposal_tube_modules
    elif scope == "future_tube":
        modules = proposal_tube_modules
    elif scope in {"v11_selector", "v11_pair_selector", "v11_motion_selector", "v11_decision_gate", "v11_scene_selector"}:





        if scope == "v11_pair_selector":
            modules = (model.traj_head.proposal_future_tube.candidate_pair_rank_head,)
        elif scope == "v11_motion_selector":
            pair_head = model.traj_head.proposal_future_tube.candidate_pair_rank_head
            modules = (pair_head.temporal_proj, pair_head.motion_proj, pair_head.time_proj,
                       pair_head.temporal_attention, pair_head.temporal_norm)
        elif scope == "v11_decision_gate":
            modules = (model.traj_head.proposal_future_tube.anchor_decision_gate,)
        elif scope == "v11_selector":
            modules = (
                model.traj_head.proposal_future_tube.candidate_fde_head,
                model.traj_head.proposal_future_tube.candidate_geometry_proj,
                model.traj_head.proposal_future_tube.candidate_fde_geometry_head,
                model.traj_head.proposal_future_tube.candidate_gate_head,
            )
        else:
            modules = (
                model.traj_head.proposal_future_tube.scene_route_proj,
                model.traj_head.proposal_future_tube.scene_context_proj,
                model.traj_head.proposal_future_tube.scene_endpoint_head,
            )
    elif scope == "proposal_cost":
        modules = proposal_cost_modules
    elif scope == "goal_decoder":
        modules = goal_decoder_modules
    elif scope == "v11_anchor":
        modules = (model.traj_head.anchor_endpoint_head, model.traj_head.anchor_geometry_proj)
    elif scope == "goal_scorer":
        modules = goal_scorer_modules
    elif scope == "goal_joint":
        modules = goal_scorer_modules + (model.traj_head.layers[-1], model.traj_head.coord_mu_head,
                                         model.traj_head.coord_logvar_head)
    else:
        modules = ()
    for module in modules:
        module.train()
    if scope == "v11_anchor":
        trainable = [
            name for name, parameter in model.named_parameters()
            if parameter.requires_grad
        ]
        if not trainable or not all(
            name.startswith(("traj_head.anchor_endpoint_head", "traj_head.anchor_geometry_proj"))
            for name in trainable
        ):
            raise RuntimeError(
                "v11_anchor must train only traj_head.anchor_endpoint_head; "
                f"got {trainable[:12]}"
            )
    if scope == "v11_selector":
        trainable = [
            name for name, parameter in model.named_parameters()
            if parameter.requires_grad
        ]
        if not trainable or not all(
            name.startswith((
                "traj_head.proposal_future_tube.candidate_fde_head",
                "traj_head.proposal_future_tube.candidate_geometry_proj",
                "traj_head.proposal_future_tube.candidate_fde_geometry_head",
                "traj_head.proposal_future_tube.candidate_gate_head",
            )) for name in trainable
        ):
            raise RuntimeError(
                "v11_selector must train only selector calibration heads; "
                f"got {trainable[:12]}"
            )
    if scope == "v11_scene_selector":
        trainable = [
            name for name, parameter in model.named_parameters()
            if parameter.requires_grad
        ]
        if not trainable or not all(
            name.startswith((
                "traj_head.proposal_future_tube.scene_route_proj",
                "traj_head.proposal_future_tube.scene_context_proj",
                "traj_head.proposal_future_tube.scene_endpoint_head",
            ))
            for name in trainable
        ):
            raise RuntimeError(
                "v11_scene_selector must train route-aware scene selector heads; "
                f"got {trainable[:12]}"
            )


def _unpack_batch(batch):
    if isinstance(batch, (tuple, list)):
        if len(batch) == 6:
            return batch[0], batch[1], batch[2], batch[3], batch[4], batch[5]
        if len(batch) == 3:
            return batch[0], batch[1], batch[2], None, None, None
        if len(batch) == 2:
            return batch[0], batch[1], None, None, None, None
    raise ValueError(f"Unexpected batch format: {type(batch)}")


def _move_optional_to_device(x, device, non_blocking=False):
    if x is None:
        return None
    if isinstance(x, torch.Tensor):
        return x.to(device, non_blocking=non_blocking)
    if isinstance(x, dict):
        return {k: _move_optional_to_device(v, device, non_blocking=non_blocking) for k, v in x.items() if v is not None}
    return x


def proposal_teacher_force_ratio(args, epoch_index):
    if args.training_scope != "goal_decoder":
        return 0.0
    values = [float(value.strip()) for value in args.proposal_teacher_force_schedule.split(",") if value.strip()]
    if not values or any(value < 0.0 or value > 1.0 for value in values):
        raise ValueError("proposal teacher-force schedule must contain values in [0,1]")
    return values[min(epoch_index, len(values) - 1)]



def create_lr_scheduler(optimizer, args, num_epochs, phase="pretrain"):
    """创建学习率调度器"""
    initial_lr = args.lr_pretrain if phase == "pretrain" else args.lr_finetune
    min_lr = initial_lr * args.min_lr_ratio

    if args.lr_scheduler == "cosine":
        scheduler = optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=num_epochs, eta_min=min_lr
        )
        print(f"✅ 使用余弦退火调度器：初始LR={initial_lr:.2e}，最小LR={min_lr:.2e}")

    elif args.lr_scheduler == "warmup_cosine":

        def lr_lambda(epoch):
            if epoch < args.warmup_epochs:

                warmup_start_lr = initial_lr * args.warmup_start_lr_ratio
                return args.warmup_start_lr_ratio + (1 - args.warmup_start_lr_ratio) * (epoch / args.warmup_epochs)
            else:

                progress = (epoch - args.warmup_epochs) / (num_epochs - args.warmup_epochs)
                return min_lr / initial_lr + (1 - min_lr / initial_lr) * 0.5 * (1 + np.cos(np.pi * progress))

        scheduler = optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
        print(f"✅ 使用预热+余弦调度器：预热{args.warmup_epochs}轮，初始LR={initial_lr:.2e}，最小LR={min_lr:.2e}")

    elif args.lr_scheduler == "plateau":
        scheduler = optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, mode='min', factor=args.plateau_factor,
            patience=args.plateau_patience, verbose=True, min_lr=min_lr
        )
        print(f"✅ 使用平台调度器：patience={args.plateau_patience}，factor={args.plateau_factor}，最小LR={min_lr:.2e}")

    elif args.lr_scheduler == "step":
        milestones = [int(x.strip()) for x in args.step_milestones.split(',')]
        scheduler = optim.lr_scheduler.MultiStepLR(
            optimizer, milestones=milestones, gamma=args.step_gamma
        )
        print(f"✅ 使用阶梯调度器：milestones={milestones}，gamma={args.step_gamma}")

    else:
        scheduler = None
        print("⚠️ 未使用学习率调度器")

    return scheduler


def save_checkpoint(args, epoch, model, optimizer, scheduler, loss_dict, is_best, save_path):
    validate_v11_model_structure(model, args.training_scope, where="save_checkpoint")
    required_v11 = v11_required_prefixes(args.training_scope)
    checkpoint = {
        "epoch": epoch,
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "scheduler_state_dict": scheduler.state_dict() if scheduler is not None else None,
        "loss_dict": loss_dict,
        "args": vars(args).copy(),
        "format_version": 2,
        "network_config": {
            name: (False if name == "use_pretrained_backbone" else
                   not args.no_dynamics if name == "use_dynamics" else
                   args.backbone if name == "backbone_name" else
                   None if name == "intention_bank_path" else
                   getattr(args, name, parameter.default))
            for name, parameter in inspect.signature(DynaPilotNetwork).parameters.items()
        },



        "training_scope": args.training_scope,
        "v11_required_prefixes": required_v11,
    }
    epoch_path = os.path.join(save_path, f"checkpoint_epoch_{epoch}.pth")
    torch.save(checkpoint, epoch_path)
    if is_best:
        torch.save(checkpoint, os.path.join(save_path, "best_model.pth"))
    keep_last = max(0, int(getattr(args, "keep_last_checkpoints", 0)))
    if keep_last > 0:
        epoch_files = []
        for name in os.listdir(save_path):
            if not name.startswith("checkpoint_epoch_") or not name.endswith(".pth"):
                continue
            try:
                number = int(name[len("checkpoint_epoch_"):-len(".pth")])
            except ValueError:
                continue
            epoch_files.append((number, os.path.join(save_path, name)))
        for _, stale_path in sorted(epoch_files)[:-keep_last]:
            os.remove(stale_path)

def load_checkpoint(model, optimizer, scheduler, checkpoint_path, device):
    checkpoint = torch.load(checkpoint_path, map_location=device)
    model.load_state_dict(checkpoint["model_state_dict"])
    optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
    if scheduler is not None and "scheduler_state_dict" in checkpoint and checkpoint["scheduler_state_dict"] is not None:
        scheduler.load_state_dict(checkpoint["scheduler_state_dict"])
    epoch = checkpoint["epoch"]
    loss_dict = checkpoint.get("loss_dict", {})
    best_score = loss_dict.get("best_selection_score", loss_dict.get("selection_score", loss_dict.get("val_total_loss", float("inf"))))
    print(f"✅ 加载断点：epoch={epoch}，最优选择指标={best_score:.4f}")
    return model, optimizer, scheduler, epoch, best_score, loss_dict


def load_state_dict_flexible(model, state_dict, tag="checkpoint"):
    """Load state dict while skipping incompatible tensor shapes."""
    model_state = model.state_dict()
    filtered = {}
    skipped = []
    for k, v in state_dict.items():
        if k in model_state and hasattr(v, "shape") and hasattr(model_state[k], "shape"):
            if tuple(v.shape) != tuple(model_state[k].shape):
                skipped.append((k, tuple(v.shape), tuple(model_state[k].shape)))
                continue
        filtered[k] = v

    missing, unexpected = model.load_state_dict(filtered, strict=False)
    if skipped:
        print(f"⚠️ [{tag}] 跳过 {len(skipped)} 个shape不兼容参数：")
        for name, src_shape, dst_shape in skipped[:8]:
            print(f"   - {name}: {src_shape} -> {dst_shape}")
        if len(skipped) > 8:
            print(f"   ... 其余 {len(skipped) - 8} 个")
    if missing:
        print(f"ℹ️ [{tag}] missing keys: {len(missing)}")
    if unexpected:
        print(f"ℹ️ [{tag}] unexpected keys: {len(unexpected)}")


def pretrain(args, model, criterion, train_loader, val_loader, optimizer, scheduler, writer, output_dir, scaler=None):
    device = torch.device(args.device)
    use_amp = scaler is not None

    if device.type == 'cuda' and not torch.cuda.is_available():
        print("⚠️ 警告：CUDA不可用，切换到CPU")
        device = torch.device('cpu')
    best_val_loss = float("inf")
    start_epoch = 0
    global_step = 0
    epochs_no_improve = 0

    if args.resume:
        model, optimizer, scheduler, start_epoch, best_val_loss, _ = load_checkpoint(model, optimizer, scheduler, args.resume, device)


    for epoch in range(start_epoch, args.epochs_pretrain):
        model.train()
        train_loss_dict = {k: 0.0 for k in [
            "total_loss", "dyn_loss", "z_ctrl_loss", "z_cycle_loss", "goal_loss", "route_aux_loss",
            "bev_occ_loss", "bev_drivable_loss", "bev_lane_loss",
            "attention_path_loss", "attention_drivable_loss", "attention_entropy_loss",
        ]}
        train_bar = tqdm(train_loader, desc=f"📌 预训练Epoch {epoch+1}/{args.epochs_pretrain}")
        optimizer.zero_grad()

        for batch_idx, batch in enumerate(train_bar):
            img, traj, occ, route_cmd, calib, bev_targets = _unpack_batch(batch)

            img = img.to(device, non_blocking=True)
            traj = traj.to(device, non_blocking=True)
            occ = _move_optional_to_device(occ, device, non_blocking=True)
            route_cmd = _move_optional_to_device(route_cmd, device, non_blocking=True)
            calib = _move_optional_to_device(calib, device, non_blocking=True)
            bev_targets = _move_optional_to_device(bev_targets, device, non_blocking=True)

            if batch_idx == 0 and epoch == start_epoch:
                print(f"✅ 数据设备验证：输入图像在 {img.device}")

            amp_ctx = torch.amp.autocast('cuda') if use_amp else nullcontext()
            with amp_ctx:
                pred_cls, pred_mu, pred_logvar, hidden, dyn_outputs = model(
                    img,
                    route_cmd=route_cmd,
                    calib=calib,
                )
                total_loss, loss_dict = criterion(
                    (pred_cls, pred_mu, pred_logvar, hidden, dyn_outputs),
                    gt_trajectory=traj,
                    train_phase="pretrain",
                    gt_occupancy=occ,
                    gt_bev_targets=bev_targets,
                )


            if torch.isnan(total_loss) or torch.isinf(total_loss):
                print(f"\n⚠️ [Pretrain] NaN/Inf loss detected at epoch {epoch+1}, batch {batch_idx}! Skipping update.")
                optimizer.zero_grad()
                continue


            total_loss = total_loss / args.accumulate_grad_batches

            if use_amp:
                scaler.scale(total_loss).backward()
            else:
                total_loss.backward()


            if (batch_idx + 1) % args.accumulate_grad_batches == 0 or (batch_idx + 1) == len(train_loader):
                if use_amp:
                    scaler.unscale_(optimizer)

                    grad_nonfinite = any(
                        (not torch.isfinite(p.grad).all()) for p in model.parameters() if p.grad is not None
                    )
                    if grad_nonfinite:
                        print(f"\n⚠️ [Pretrain] NaN/Inf gradient detected at epoch {epoch+1}, batch {batch_idx}! Skipping step.")
                        optimizer.zero_grad()
                        scaler.update()
                        continue
                    torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    grad_nonfinite = any(
                        (not torch.isfinite(p.grad).all()) for p in model.parameters() if p.grad is not None
                    )
                    if grad_nonfinite:
                        print(f"\n⚠️ [Pretrain] NaN/Inf gradient detected at epoch {epoch+1}, batch {batch_idx}! Skipping step.")
                        optimizer.zero_grad()
                        continue
                    torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
                    optimizer.step()
                optimizer.zero_grad()

            global_step += 1

            for k in train_loss_dict.keys():
                if k in loss_dict:

                    val = loss_dict[k]
                    if isinstance(val, torch.Tensor):
                        train_loss_dict[k] += val.item() * img.size(0)
                    else:
                        train_loss_dict[k] += val * img.size(0)


            if global_step % args.log_per_n_batch == 0:
                for k, v in loss_dict.items():

                    if isinstance(v, torch.Tensor):
                        writer.add_scalar(f"pretrain/batch_{k}", v.item(), global_step)
                    else:
                        writer.add_scalar(f"pretrain/batch_{k}", v, global_step)
                writer.add_scalar("pretrain/lr", optimizer.param_groups[0]['lr'], global_step)
                writer.flush()

            train_bar.set_postfix({
                "total_loss": f"{loss_dict['total_loss'].item():.4f}",
                "dyn_loss": f"{loss_dict['dyn_loss'].item():.4f}"
            })

        for k in train_loss_dict.keys():
            train_loss_dict[k] /= len(train_loader.dataset)


        model.eval()
        val_loss_dict = {k: 0.0 for k in [
            "total_loss", "dyn_loss", "z_ctrl_loss", "z_cycle_loss", "goal_loss", "route_aux_loss",
            "bev_occ_loss", "bev_drivable_loss", "bev_lane_loss",
        ]}
        with torch.no_grad():
            for batch in val_loader:
                img, traj, occ, route_cmd, calib, bev_targets = _unpack_batch(batch)
                img = img.to(device)
                traj = traj.to(device)
                occ = _move_optional_to_device(occ, device)
                route_cmd = _move_optional_to_device(route_cmd, device)
                calib = _move_optional_to_device(calib, device)
                bev_targets = _move_optional_to_device(bev_targets, device)
                pred_cls, pred_mu, pred_logvar, hidden, dyn_outputs = model(
                    img,
                    route_cmd=route_cmd,
                    calib=calib,
                )
                _, loss_dict = criterion(
                    (pred_cls, pred_mu, pred_logvar, hidden, dyn_outputs),
                    gt_trajectory=traj,
                    train_phase="pretrain",
                    gt_occupancy=occ,
                    gt_bev_targets=bev_targets,
                )
                for k in val_loss_dict.keys():
                    val_loss_dict[k] += loss_dict[k].item() * img.size(0)

        for k in val_loss_dict.keys():
            val_loss_dict[k] /= len(val_loader.dataset)


        current_lr = optimizer.param_groups[0]['lr']
        if scheduler is not None:
            if args.lr_scheduler == "plateau":
                scheduler.step(val_loss_dict["total_loss"])
            else:
                scheduler.step()
            new_lr = optimizer.param_groups[0]['lr']
            if new_lr != current_lr:
                print(f"📉 学习率更新：{current_lr:.2e} → {new_lr:.2e}")


        print(f"\n📊 预训练Epoch {epoch+1}：")
        print(f"  训练损失：total={train_loss_dict['total_loss']:.4f}，dyn={train_loss_dict['dyn_loss']:.4f}")
        print(f"  验证损失：total={val_loss_dict['total_loss']:.4f}，dyn={val_loss_dict['dyn_loss']:.4f}")
        print(f"  当前学习率：{optimizer.param_groups[0]['lr']:.2e}")


        for k, v in train_loss_dict.items():
            writer.add_scalar(f"pretrain/epoch_train_{k}", v, epoch+1)
        for k, v in val_loss_dict.items():
            writer.add_scalar(f"pretrain/epoch_val_{k}", v, epoch+1)
        writer.add_scalar("pretrain/epoch_lr", optimizer.param_groups[0]['lr'], epoch+1)
        writer.flush()

        is_best = val_loss_dict["total_loss"] < best_val_loss
        if is_best:
            best_val_loss = val_loss_dict["total_loss"]
            epochs_no_improve = 0
        else:
            epochs_no_improve += 1
        save_checkpoint(
            args, epoch+1, model, optimizer, scheduler,
            {"train_total_loss": train_loss_dict["total_loss"], "val_total_loss": val_loss_dict["total_loss"]},
            is_best, output_dir
        )

        if args.early_stop_patience > 0 and epochs_no_improve >= args.early_stop_patience:
            print(f"\n⏹ 早停：验证损失连续 {args.early_stop_patience} 轮未改善，停止预训练（最优 val_loss={best_val_loss:.4f}）")
            break

    torch.save(model.state_dict(), os.path.join(output_dir, "pretrain_final_model.pth"))
    print("🎉 预训练完成！")
    return model

def get_finetune_selection_score(args, val_loss_dict, val_metric_dict):
    if args.best_metric == "planning_score":
        return val_metric_dict["minADE"] + args.planning_fde_weight * val_metric_dict["minFDE"]
    if args.best_metric == "top1_planning_score":
        return (
            val_metric_dict["top1ADE"]
            + args.planning_fde_weight * val_metric_dict["top1FDE"]
            + 0.3 * val_metric_dict["minADE"]
        )
    if args.best_metric == "total_loss":
        return val_loss_dict["total_loss"]
    if args.best_metric == "proposal_topk_fde":
        return val_loss_dict["proposal_topk_fde"]
    if args.best_metric == "proposal_top1_fde":
        return val_loss_dict["proposal_reranked_top1_fde"]
    if args.best_metric == "v10_top1_fde":
        return val_loss_dict["v10_top1_fde"]
    if args.best_metric == "v11_exact_top1_fde":
        return val_loss_dict["v11_exact_top1_fde"]
    if args.best_metric == "v11_exact_topk_fde":
        return val_loss_dict["v11_exact_topk_fde"]
    if args.best_metric == "v11_legacy_fde":
        return val_loss_dict["v11_legacy_fde"]
    return val_metric_dict[args.best_metric]


@torch.no_grad()
def evaluate_v11_calibration_baseline(model, loader, device):
    """Measure the initial calibration policy on the same exact-6s metric."""
    model.eval()
    totals = {"v11_legacy_fde": 0.0, "v11_exact_top1_fde": 0.0,
              "v11_exact_topk_fde": 0.0}
    count = 0
    for batch in tqdm(loader, desc="📏 校准前基线验证"):
        image, trajectory, _, route, calib, _ = _unpack_batch(batch)
        image = image.to(device)
        trajectory = trajectory.to(device)
        output = model(
            image, route_cmd=_move_optional_to_device(route, device),
            calib=_move_optional_to_device(calib, device),
        )
        dynamics = output[-1]
        endpoint = interpolate_trajectory_at_time(
            dynamics["v10_refined_trajectories"][..., :2], 6.0
        )
        target = interpolate_trajectory_at_time(trajectory[..., :2], 6.0)
        error = torch.linalg.vector_norm(endpoint - target[:, None], dim=-1)
        selected = dynamics["v11_selection_logits"].argmax(dim=1)
        values = {
            "v11_legacy_fde": error[:, 0],
            "v11_exact_top1_fde": error.gather(1, selected[:, None]).squeeze(1),
            "v11_exact_topk_fde": error.min(dim=1).values,
        }
        for name, value in values.items():
            totals[name] += value.double().sum().item()
        count += image.size(0)
    if count == 0:
        raise ValueError("calibration baseline requires a nonempty validation split")
    metrics = {name: value / count for name, value in totals.items()}
    if not all(np.isfinite(value) for value in metrics.values()):
        raise RuntimeError("nonfinite exact-6s calibration baseline")
    return metrics



def finetune(args, model, criterion, train_loader, val_loader, optimizer, scheduler, writer, output_dir, pretrain_weights=None, scaler=None):
    device = torch.device(args.device)
    use_amp = scaler is not None

    if device.type == 'cuda' and not torch.cuda.is_available():
        print("⚠️ 警告：CUDA不可用，切换到CPU")
        device = torch.device('cpu')
    best_selection_score = float("inf")
    best_minade_score = float("inf")
    best_top1ade_score = float("inf")
    start_epoch = 0
    global_step = 0
    epochs_no_improve = 0
    v11_gradient_checked = False

    if pretrain_weights:
        ckpt = torch.load(pretrain_weights, map_location=device)
        state_dict = ckpt["model_state_dict"] if isinstance(ckpt, dict) and "model_state_dict" in ckpt else ckpt
        load_state_dict_flexible(model, state_dict, tag="pretrain_weights")
        print(f"✅ 加载预训练权重（flexible）：{pretrain_weights}")
        if args.reset_bev_head:
            model.lss_bev.bev_head.reset_parameters()
            print("✅ 已重置 LSS BEV head，将在修正后的标签上重新校准")

    if args.resume:
        model, optimizer, scheduler, start_epoch, loaded_best, loaded_loss = load_checkpoint(model, optimizer, scheduler, args.resume, device)
        best_selection_score = loaded_best
        best_minade_score = loaded_loss.get("best_minADE", loaded_loss.get("val_minADE", best_minade_score))
        best_top1ade_score = loaded_loss.get("best_top1ADE", loaded_loss.get("val_top1ADE", best_top1ade_score))




    if (not args.resume and not args.skip_finetune_validation
            and args.training_scope in {"v11_anchor", "v11_selector", "v11_pair_selector", "v11_motion_selector", "v11_decision_gate", "v11_scene_selector"}
            and args.best_metric in {
                "v11_legacy_fde", "v11_exact_top1_fde", "v11_exact_topk_fde",
            }):
        baseline = evaluate_v11_calibration_baseline(model, val_loader, device)
        baseline_args = copy.copy(args)
        tube = model.traj_head.proposal_future_tube
        if args.training_scope == "v11_selector":
            configured_blend = tube.selector_blend
            tube.selector_blend = 0.0
            parent_baseline = evaluate_v11_calibration_baseline(
                model, val_loader, device
            )
            tube.selector_blend = configured_blend
            if parent_baseline[args.best_metric] <= baseline[args.best_metric]:
                baseline = parent_baseline
                baseline_args.v11_selector_blend = 0.0
        elif args.training_scope == "v11_scene_selector":
            configured_blend = tube.scene_goal_blend
            tube.scene_goal_blend = 0.0
            parent_baseline = evaluate_v11_calibration_baseline(
                model, val_loader, device
            )
            tube.scene_goal_blend = configured_blend
            if parent_baseline[args.best_metric] <= baseline[args.best_metric]:
                baseline = parent_baseline
                baseline_args.v11_scene_goal_blend = 0.0
        best_selection_score = baseline[args.best_metric]
        print(
            f"📏 校准前基线：anchor={baseline['v11_legacy_fde']:.4f}m, "
            f"selected={baseline['v11_exact_top1_fde']:.4f}m; "
            "只有优于此基线才更新 best_model.pth"
        )
        for name, value in baseline.items():
            writer.add_scalar(f"finetune/epoch_val_{name}", value, 0)
        save_checkpoint(
            baseline_args, 0, model, optimizer, scheduler,
            {**baseline, "selection_metric": args.best_metric,
             "selection_score": best_selection_score,
             "best_selection_score": best_selection_score,
             "calibration_baseline": True},
            True, output_dir,
        )

    for epoch in range(start_epoch, args.epochs_finetune):
        set_v6_train_mode(model, args.training_scope)
        if args.scorer_only_training and args.training_scope == "full":
            keep_frozen_modules_in_eval(model)
        train_loss_dict = {
            "total_loss": 0.0, "dyn_loss": 0.0,
            "mtp_cls_loss": 0.0, "mtp_reg_loss": 0.0,
            "endpoint_loss": 0.0, "goal_loss": 0.0,
            "prob_reg_loss": 0.0, "top1_shape_loss": 0.0,
            "route_aux_loss": 0.0, "route_aux_acc": 0.0,
            "route_mode_consistency_loss": 0.0,
            "route_consistency_valid_frac": 0.0,
            "heading_loss": 0.0,
            "curvature_loss": 0.0, "progress_loss": 0.0,
            "path_drivable_loss": 0.0, "path_collision_loss": 0.0,
            "attention_path_loss": 0.0, "attention_drivable_loss": 0.0,
            "attention_entropy_loss": 0.0,
            "bev_occ_loss": 0.0, "bev_drivable_loss": 0.0, "bev_lane_loss": 0.0,
            "mode_diversity_loss": 0.0, "z_ctrl_loss": 0.0, "z_cycle_loss": 0.0,
            "mode_cls_acc": 0.0,
            "quality_regret_loss": 0.0, "quality_delta_l2_loss": 0.0,
            "quality_delta_abs_mean": 0.0, "risk_target_valid_fraction": 0.0,
            "proposal_cls_loss": 0.0, "proposal_residual_loss": 0.0,
            "proposal_coverage_loss": 0.0, "proposal_maneuver_loss": 0.0,
            "proposal_topk_fde": 0.0, "proposal_top1_fde": 0.0,
            "proposal_recall4": 0.0, "v7_reg_loss": 0.0,
            "proposal_rank_loss": 0.0,
            "proposal_reranked_top1_fde": 0.0,
            "proposal_rank_regret": 0.0, "proposal_rank_top1_acc": 0.0,
            "proposal_expected_regret": 0.0,
            "proposal_switch_loss": 0.0,
            "proposal_listwise_loss": 0.0,
            "proposal_delta_l2": 0.0,
            "proposal_switch_rate": 0.0,
            "proposal_correct_switch_rate": 0.0,
            "proposal_false_switch_cost": 0.0,
            "v10_denoise": 0.0, "v10_endpoint": 0.0,
            "v10_gain_mean": 0.0, "v10_quantile": 0.0,
            "v10_crossing": 0.0, "v10_listwise": 0.0,
            "v10_smoothness": 0.0, "v10_delta_l2": 0.0,
            "v10_offroad": 0.0, "v10_lane": 0.0,
            "v10_top1_fde": 0.0, "v10_topk_fde": 0.0,
            "v10_recall4": 0.0, "v10_regret": 0.0,
            "v10_switch_rate": 0.0, "v10_correct_switch_rate": 0.0,
            "v10_false_switch_cost": 0.0,
            "v11_affordance": 0.0, "v11_gain_mean": 0.0,
            "v11_quantile": 0.0, "v11_pairwise": 0.0, "v11_listwise": 0.0,
            "v11_alt_listwise": 0.0,
            "v11_alt_hard_ce": 0.0,
            "v11_hard_ce": 0.0, "v11_expected_regret": 0.0,
            "v11_oracle_margin": 0.0, "v11_hard_negative": 0.0,
            "v11_candidate_fde": 0.0,
            "v11_candidate_fde_pairwise": 0.0,
            "v11_candidate_fde_ce": 0.0,
            "v11_gate": 0.0, "v11_wrong_switch": 0.0, "v11_decision_gate": 0.0,
            "v11_scene_endpoint": 0.0,
            "v11_switch": 0.0, "v11_hazard": 0.0,
            "v11_consistency": 0.0, "v11_crossing": 0.0,
            "v11_exact_top1_fde": 0.0, "v11_exact_topk_fde": 0.0,
            "v11_legacy_fde": 0.0, "v11_recall4": 0.0,
            "v11_regret": 0.0, "v11_switch_rate": 0.0,
            "v11_wrong_switch_rate": 0.0,
            "v7_fde_loss": 0.0, "v7_tail_loss": 0.0,
            "v7_goal_consistency_loss": 0.0, "v7_anchor_fde_loss": 0.0,
            "v7_final_anchor_fde_loss": 0.0,
        }
        for mi in range(args.M):
            train_loss_dict[f"mode_target_frac_{mi}"] = 0.0
            train_loss_dict[f"mode_pred_frac_{mi}"] = 0.0
        train_sample_count = 0
        train_bar = tqdm(train_loader, desc=f"📌 微调Epoch {epoch+1}/{args.epochs_finetune}")
        teacher_force_ratio = proposal_teacher_force_ratio(args, epoch)
        if args.training_scope == "goal_decoder":
            print(f"🎯 proposal teacher-force ratio={teacher_force_ratio:.2f}")
        optimizer.zero_grad()

        for batch_idx, batch in enumerate(train_bar):
            img, traj, occ, route_cmd, calib, bev_targets = _unpack_batch(batch)

            img = img.to(device, non_blocking=True)
            traj = traj.to(device, non_blocking=True)
            occ = _move_optional_to_device(occ, device, non_blocking=True)
            route_cmd = _move_optional_to_device(route_cmd, device, non_blocking=True)
            calib = _move_optional_to_device(calib, device, non_blocking=True)
            bev_targets = _move_optional_to_device(bev_targets, device, non_blocking=True)

            if batch_idx == 0 and epoch == start_epoch:
                print(f"✅ 数据设备验证：输入图像在 {img.device}，轨迹在 {traj.device}")

            amp_ctx = torch.amp.autocast('cuda') if use_amp else nullcontext()
            with amp_ctx:
                pred_cls, pred_mu, pred_logvar, hidden, dyn_outputs = model(
                    img,
                    route_cmd=route_cmd,
                    calib=calib,
                    gt_trajectory=traj if args.training_scope == "goal_decoder" else None,
                    proposal_teacher_force_ratio=teacher_force_ratio,
                )
                total_loss, loss_dict = criterion(
                    (pred_cls, pred_mu, pred_logvar, hidden, dyn_outputs),
                    gt_trajectory=traj,
                    train_phase="finetune",
                    gt_occupancy=occ,
                    gt_bev_targets=bev_targets,
                )


            if torch.isnan(total_loss) or torch.isinf(total_loss):
                print(f"\n⚠️ [Finetune] NaN/Inf loss detected at epoch {epoch+1}, batch {batch_idx}! Skipping update.")
                optimizer.zero_grad()
                continue


            total_loss = total_loss / args.accumulate_grad_batches

            if use_amp:
                scaler.scale(total_loss).backward()
            else:
                total_loss.backward()


            if (batch_idx + 1) % args.accumulate_grad_batches == 0 or (batch_idx + 1) == len(train_loader):
                if use_amp:
                    scaler.unscale_(optimizer)

                    nonfinite_grad_names = [
                        name for name, parameter in model.named_parameters()
                        if parameter.grad is not None
                        and not torch.isfinite(parameter.grad).all()
                    ]
                    grad_nonfinite = bool(nonfinite_grad_names)
                    if grad_nonfinite:
                        print(
                            f"\n⚠️ [Finetune] NaN/Inf gradient detected at epoch "
                            f"{epoch+1}, batch {batch_idx}; parameters="
                            f"{nonfinite_grad_names[:8]}! Skipping step."
                        )
                        optimizer.zero_grad()
                        scaler.update()
                        continue
                    if not v11_gradient_checked:
                        validate_v11_gradients(
                            model, args.training_scope,
                            where=f"epoch {epoch + 1}, batch {batch_idx}",
                        )
                        v11_gradient_checked = True
                    torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    nonfinite_grad_names = [
                        name for name, parameter in model.named_parameters()
                        if parameter.grad is not None
                        and not torch.isfinite(parameter.grad).all()
                    ]
                    grad_nonfinite = bool(nonfinite_grad_names)
                    if grad_nonfinite:
                        print(
                            f"\n⚠️ [Finetune] NaN/Inf gradient detected at epoch "
                            f"{epoch+1}, batch {batch_idx}; parameters="
                            f"{nonfinite_grad_names[:8]}! Skipping step."
                        )
                        optimizer.zero_grad()
                        continue
                    if not v11_gradient_checked:
                        validate_v11_gradients(
                            model, args.training_scope,
                            where=f"epoch {epoch + 1}, batch {batch_idx}",
                        )
                        v11_gradient_checked = True
                    torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
                    optimizer.step()
                optimizer.zero_grad()

            global_step += 1

            for k in train_loss_dict.keys():
                if k in loss_dict:

                    val = loss_dict[k]
                    if isinstance(val, torch.Tensor):
                        train_loss_dict[k] += val.item() * img.size(0)
                    else:
                        train_loss_dict[k] += val * img.size(0)
            train_sample_count += img.size(0)


            if global_step % args.log_per_n_batch == 0:
                for k, v in loss_dict.items():

                    if isinstance(v, torch.Tensor):
                        writer.add_scalar(f"finetune/batch_{k}", v.item(), global_step)
                    else:
                        writer.add_scalar(f"finetune/batch_{k}", v, global_step)
                writer.add_scalar("finetune/lr", optimizer.param_groups[0]['lr'], global_step)
                writer.flush()

            train_bar.set_postfix({
                "total_loss": f"{loss_dict['total_loss'].item():.4f}",
                "mtp_reg": f"{loss_dict['mtp_reg_loss'].item():.4f}",
                "dyn": f"{loss_dict['dyn_loss'].item():.4f}"
            })

        if v11_required_prefixes(args.training_scope) and not v11_gradient_checked:
            raise RuntimeError(
                f"training_scope={args.training_scope} completed epoch {epoch + 1} "
                "without a successful optimizer step; all updates were skipped."
            )

        for k in train_loss_dict.keys():
            train_loss_dict[k] /= max(1, train_sample_count)

        if args.skip_finetune_validation:
            if scheduler is not None:
                if args.lr_scheduler == "plateau":
                    raise ValueError("plateau scheduler requires validation")
                scheduler.step()
            print(f"\n📊 固定轮数微调Epoch {epoch+1}：")
            print(
                f"  训练损失：total={train_loss_dict['total_loss']:.4f}，"
                f"mtp_reg={train_loss_dict['mtp_reg_loss']:.4f}"
            )
            print("  验证：按固定epoch全量重训协议跳过")
            print(f"  当前学习率：{optimizer.param_groups[0]['lr']:.2e}")
            for k, value in train_loss_dict.items():
                writer.add_scalar(f"finetune/epoch_train_{k}", value, epoch + 1)
            writer.add_scalar("finetune/epoch_lr", optimizer.param_groups[0]["lr"], epoch + 1)
            writer.flush()
            save_checkpoint(
                args, epoch + 1, model, optimizer, scheduler,
                {
                    "train_total_loss": train_loss_dict["total_loss"],
                    "selection_metric": "fixed_epoch",
                    "selection_score": train_loss_dict["total_loss"],
                    "best_selection_score": train_loss_dict["total_loss"],
                },
                True, output_dir,
            )
            continue


        model.eval()
        val_loss_dict = {k: 0.0 for k in train_loss_dict.keys()}
        val_metric_dict = {
            "minADE": 0.0,
            "minFDE": 0.0,
            "top1ADE": 0.0,
            "top1FDE": 0.0,
            "turn_minADE": 0.0,
            "turn_minFDE": 0.0,
            "turn_top1ADE": 0.0,
            "turn_top1FDE": 0.0,
            "known_top1ADE": 0.0,
            "known_top1FDE": 0.0,
            "unknown_top1ADE": 0.0,
            "unknown_top1FDE": 0.0,
        }
        turn_val_count = 0
        route_val_counts = {"known": 0, "unknown": 0}
        with torch.no_grad():
            for batch in val_loader:
                img, traj, occ, route_cmd, calib, bev_targets = _unpack_batch(batch)
                img = img.to(device)
                traj = traj.to(device)
                occ = _move_optional_to_device(occ, device)
                route_cmd = _move_optional_to_device(route_cmd, device)
                calib = _move_optional_to_device(calib, device)
                bev_targets = _move_optional_to_device(bev_targets, device)
                pred_cls, pred_mu, pred_logvar, hidden, dyn_outputs = model(
                    img,
                    route_cmd=route_cmd,
                    calib=calib,
                )
                _, loss_dict = criterion(
                    (pred_cls, pred_mu, pred_logvar, hidden, dyn_outputs),
                    gt_trajectory=traj,
                    train_phase="finetune",
                    gt_occupancy=occ,
                    gt_bev_targets=bev_targets,
                )
                for k in val_loss_dict.keys():
                    val_loss_dict[k] += loss_dict[k].item() * img.size(0)
                metrics = compute_planning_metrics(
                    pred_cls,
                    pred_mu,
                    traj,
                    horizon_s=args.metric_horizon_s,
                    xy_only=True,
                )
                for k in val_metric_dict.keys():
                    if k in metrics:
                        val_metric_dict[k] += metrics[k].item() * img.size(0)
                turn_mask = traj[:, -1, 1].abs() > args.turn_loss_threshold
                if turn_mask.any():
                    turn_metrics = compute_planning_metrics(
                        pred_cls[turn_mask],
                        pred_mu[turn_mask],
                        traj[turn_mask],
                        horizon_s=args.metric_horizon_s,
                        xy_only=True,
                    )
                    n_turn = int(turn_mask.sum().item())
                    turn_val_count += n_turn
                    val_metric_dict["turn_minADE"] += turn_metrics["minADE"].item() * n_turn
                    val_metric_dict["turn_minFDE"] += turn_metrics["minFDE"].item() * n_turn
                    val_metric_dict["turn_top1ADE"] += turn_metrics["top1ADE"].item() * n_turn
                    val_metric_dict["turn_top1FDE"] += turn_metrics["top1FDE"].item() * n_turn
                if route_cmd is not None:
                    route_groups = {
                        "known": route_cmd.lt(4),
                        "unknown": route_cmd.eq(4),
                    }
                    for group_name, group_mask in route_groups.items():
                        if not group_mask.any():
                            continue
                        group_metrics = compute_planning_metrics(
                            pred_cls[group_mask], pred_mu[group_mask], traj[group_mask],
                            horizon_s=args.metric_horizon_s, xy_only=True,
                        )
                        n_group = int(group_mask.sum().item())
                        route_val_counts[group_name] += n_group
                        val_metric_dict[f"{group_name}_top1ADE"] += group_metrics["top1ADE"].item() * n_group
                        val_metric_dict[f"{group_name}_top1FDE"] += group_metrics["top1FDE"].item() * n_group

        for k in val_loss_dict.keys():
            val_loss_dict[k] /= len(val_loader.dataset)
        for k in val_metric_dict.keys():
            if k.startswith("turn_"):
                denom = turn_val_count
            elif k.startswith("known_"):
                denom = route_val_counts["known"]
            elif k.startswith("unknown_"):
                denom = route_val_counts["unknown"]
            else:
                denom = len(val_loader.dataset)
            val_metric_dict[k] /= max(1, denom)
        planning_score = val_metric_dict["minADE"] + args.planning_fde_weight * val_metric_dict["minFDE"]
        top1_planning_score = (
            val_metric_dict["top1ADE"]
            + args.planning_fde_weight * val_metric_dict["top1FDE"]
            + 0.3 * val_metric_dict["minADE"]
        )
        val_metric_dict["planning_score"] = planning_score
        val_metric_dict["top1_planning_score"] = top1_planning_score
        selection_score = get_finetune_selection_score(args, val_loss_dict, val_metric_dict)
        scheduler_monitor = selection_score


        current_lr = optimizer.param_groups[0]['lr']
        if scheduler is not None:
            if args.lr_scheduler == "plateau":
                scheduler.step(scheduler_monitor)
            else:
                scheduler.step()
            new_lr = optimizer.param_groups[0]['lr']
            if new_lr != current_lr:
                print(f"📉 学习率更新：{current_lr:.2e} → {new_lr:.2e}")


        print(f"\n📊 微调Epoch {epoch+1}：")
        print(f"  训练损失：total={train_loss_dict['total_loss']:.4f}，mtp_reg={train_loss_dict['mtp_reg_loss']:.4f}")
        print(f"  验证损失：total={val_loss_dict['total_loss']:.4f}，mtp_reg={val_loss_dict['mtp_reg_loss']:.4f}")
        print(
            f"  验证指标：minADE={val_metric_dict['minADE']:.4f}m，"
            f"minFDE={val_metric_dict['minFDE']:.4f}m，"
            f"top1ADE={val_metric_dict['top1ADE']:.4f}m，"
            f"top1FDE={val_metric_dict['top1FDE']:.4f}m"
        )
        print(
            f"  转弯子集(|y_end|>{args.turn_loss_threshold:.1f}m, n={turn_val_count})："
            f"minADE={val_metric_dict['turn_minADE']:.4f}m，"
            f"top1ADE={val_metric_dict['turn_top1ADE']:.4f}m，"
            f"top1FDE={val_metric_dict['turn_top1FDE']:.4f}m"
        )
        print(
            f"  Route子集：known(n={route_val_counts['known']}) top1FDE={val_metric_dict['known_top1FDE']:.4f}m，"
            f"unknown(n={route_val_counts['unknown']}) top1FDE={val_metric_dict['unknown_top1FDE']:.4f}m"
        )
        pred_fracs = [val_loss_dict.get(f"mode_pred_frac_{mi}", 0.0) for mi in range(args.M)]
        target_fracs = [val_loss_dict.get(f"mode_target_frac_{mi}", 0.0) for mi in range(args.M)]
        print(
            "  Mode诊断："
            f"cls_acc={val_loss_dict.get('mode_cls_acc', 0.0):.3f}，"
            f"target={['%.2f' % x for x in target_fracs]}，"
            f"pred={['%.2f' % x for x in pred_fracs]}"
        )
        if args.training_scope in {"residual_scorer", "v6_joint"}:
            print(
                "  v6排序诊断："
                f"regret={val_loss_dict.get('quality_regret_loss', 0.0):.4f}，"
                f"delta_l2={val_loss_dict.get('quality_delta_l2_loss', 0.0):.4f}，"
                f"|delta|={val_loss_dict.get('quality_delta_abs_mean', 0.0):.4f}，"
                f"risk_valid={val_loss_dict.get('risk_target_valid_fraction', 0.0):.3f}"
            )
        if args.candidate_generator == "intention_bank":
            print(
                "  v7 proposal: "
                f"top6_FDE={val_loss_dict.get('proposal_topk_fde', 0.0):.4f}m, "
                f"top1_FDE={val_loss_dict.get('proposal_top1_fde', 0.0):.4f}m, "
                f"recall@4m={val_loss_dict.get('proposal_recall4', 0.0):.2%}, "
                f"coverage={val_loss_dict.get('proposal_coverage_loss', 0.0):.4f}, "
                f"maneuver={val_loss_dict.get('proposal_maneuver_loss', 0.0):.4f}"
            )
            if args.use_proposal_reranker:
                if args.proposal_reranker_variant == "tube_cost":
                    print(
                        "  v10 tube: "
                        f"top1_FDE={val_loss_dict.get('v10_top1_fde', 0.0):.4f}m, "
                        f"top6_FDE={val_loss_dict.get('v10_topk_fde', 0.0):.4f}m, "
                        f"recall@4m={val_loss_dict.get('v10_recall4', 0.0):.2%}, "
                        f"regret={val_loss_dict.get('v10_regret', 0.0):.4f}m, "
                        f"switch={val_loss_dict.get('v10_switch_rate', 0.0):.2%}, "
                        f"false_cost={val_loss_dict.get('v10_false_switch_cost', 0.0):.4f}m"
                    )
                elif args.proposal_reranker_variant == "counterfactual_future":
                    print(
                        "  v11 selector: "
                        f"top1_FDE={val_loss_dict.get('v11_exact_top1_fde', 0.0):.4f}m, "
                        f"oracle_FDE={val_loss_dict.get('v11_exact_topk_fde', 0.0):.4f}m, "
                        f"anchor_FDE={val_loss_dict.get('v11_legacy_fde', 0.0):.4f}m, "
                        f"regret={val_loss_dict.get('v11_regret', 0.0):.4f}m, "
                        f"switch={val_loss_dict.get('v11_switch_rate', 0.0):.2%}, "
                        f"wrong_switch={val_loss_dict.get('v11_wrong_switch_rate', 0.0):.2%}, "
                        f"altCE={val_loss_dict.get('v11_alt_hard_ce', 0.0):.4f}, "
                        f"hardCE={val_loss_dict.get('v11_hard_ce', 0.0):.4f}, "
                        f"expReg={val_loss_dict.get('v11_expected_regret', 0.0):.4f}m, "
                        f"oracleMargin={val_loss_dict.get('v11_oracle_margin', 0.0):.4f}, "
                        f"hardNeg={val_loss_dict.get('v11_hard_negative', 0.0):.4f}, "
                        f"decisionGate={val_loss_dict.get('v11_decision_gate', 0.0):.4f}, "
                        f"fdeHead={val_loss_dict.get('v11_candidate_fde', 0.0):.4f}, "
                        f"fdeRank={val_loss_dict.get('v11_candidate_fde_pairwise', 0.0):.4f}, "
                        f"gate={val_loss_dict.get('v11_gate', 0.0):.4f}, "
                        f"wrongSoft={val_loss_dict.get('v11_wrong_switch', 0.0):.4f}, "
                        f"sceneEndpoint={val_loss_dict.get('v11_scene_endpoint', 0.0):.4f}"
                    )
                else:
                    print(
                        "  proposal reranker: "
                        f"top1_FDE={val_loss_dict.get('proposal_reranked_top1_fde', 0.0):.4f}m, "
                        f"regret={val_loss_dict.get('proposal_rank_regret', 0.0):.4f}m, "
                        f"top1_acc={val_loss_dict.get('proposal_rank_top1_acc', 0.0):.2%}, "
                        f"switch={val_loss_dict.get('proposal_switch_rate', 0.0):.2%}, "
                        f"false_cost={val_loss_dict.get('proposal_false_switch_cost', 0.0):.4f}m, "
                        f"loss={val_loss_dict.get('proposal_rank_loss', 0.0):.4f}"
                    )
        print(
            f"  选择指标：{args.best_metric}={selection_score:.4f}，"
            f"planning_score={planning_score:.4f}，"
            f"top1_planning_score={top1_planning_score:.4f}，"
            f"best={best_selection_score:.4f}"
        )
        print(f"  当前学习率：{optimizer.param_groups[0]['lr']:.2e}")


        for k, v in train_loss_dict.items():
            writer.add_scalar(f"finetune/epoch_train_{k}", v, epoch+1)
        for k, v in val_loss_dict.items():
            writer.add_scalar(f"finetune/epoch_val_{k}", v, epoch+1)
        for k, v in val_metric_dict.items():
            writer.add_scalar(f"finetune/epoch_val_{k}", v, epoch+1)
        writer.add_scalar("finetune/epoch_lr", optimizer.param_groups[0]['lr'], epoch+1)
        writer.add_scalar(f"finetune/selection_{args.best_metric}", selection_score, epoch+1)
        writer.flush()

        is_best = selection_score < best_selection_score
        is_best_minade = val_metric_dict["minADE"] < best_minade_score
        is_best_top1ade = val_metric_dict["top1ADE"] < best_top1ade_score

        if is_best:
            best_selection_score = selection_score
            epochs_no_improve = 0
        else:
            epochs_no_improve += 1

        if is_best_minade:
            best_minade_score = val_metric_dict["minADE"]
            if args.keep_last_checkpoints == 0:
                torch.save(model.state_dict(), os.path.join(output_dir, "best_minADE_model.pth"))

        if is_best_top1ade:
            best_top1ade_score = val_metric_dict["top1ADE"]
            if args.keep_last_checkpoints == 0:
                torch.save(model.state_dict(), os.path.join(output_dir, "best_top1ADE_model.pth"))

        save_checkpoint(
            args, epoch+1, model, optimizer, scheduler,
            {
                "train_total_loss": train_loss_dict["total_loss"],
                "val_total_loss": val_loss_dict["total_loss"],
                "val_minADE": val_metric_dict["minADE"],
                "val_minFDE": val_metric_dict["minFDE"],
                "val_top1ADE": val_metric_dict["top1ADE"],
                "val_top1FDE": val_metric_dict["top1FDE"],
                "val_turn_minADE": val_metric_dict["turn_minADE"],
                "val_turn_minFDE": val_metric_dict["turn_minFDE"],
                "val_turn_top1ADE": val_metric_dict["turn_top1ADE"],
                "val_turn_top1FDE": val_metric_dict["turn_top1FDE"],
                "val_planning_score": val_metric_dict["planning_score"],
                "val_top1_planning_score": val_metric_dict["top1_planning_score"],
                "val_mode_cls_acc": val_loss_dict.get("mode_cls_acc", 0.0),
                "val_quality_regret_loss": val_loss_dict.get("quality_regret_loss", 0.0),
                "val_quality_delta_l2_loss": val_loss_dict.get("quality_delta_l2_loss", 0.0),
                "val_quality_delta_abs_mean": val_loss_dict.get("quality_delta_abs_mean", 0.0),
                "val_risk_target_valid_fraction": val_loss_dict.get("risk_target_valid_fraction", 0.0),
                "val_proposal_topk_fde": val_loss_dict.get("proposal_topk_fde", 0.0),
                "val_proposal_top1_fde": val_loss_dict.get("proposal_top1_fde", 0.0),
                "val_proposal_reranked_top1_fde": val_loss_dict.get(
                    "proposal_reranked_top1_fde", 0.0
                ),
                "val_proposal_switch_rate": val_loss_dict.get(
                    "proposal_switch_rate", 0.0
                ),
                "val_proposal_false_switch_cost": val_loss_dict.get(
                    "proposal_false_switch_cost", 0.0
                ),
                "val_proposal_recall4": val_loss_dict.get("proposal_recall4", 0.0),
                "val_proposal_coverage_loss": val_loss_dict.get("proposal_coverage_loss", 0.0),
                "val_proposal_maneuver_loss": val_loss_dict.get("proposal_maneuver_loss", 0.0),
                "selection_metric": args.best_metric,
                "selection_score": selection_score,
                "best_selection_score": best_selection_score,
                "best_minADE": best_minade_score,
                "best_top1ADE": best_top1ade_score,
            },
            is_best, output_dir
        )

        if args.early_stop_patience > 0 and epochs_no_improve >= args.early_stop_patience:
            print(
                f"\n⏹ 早停：{args.best_metric} 连续 {args.early_stop_patience} 轮未改善，"
                f"停止微调（最优选择指标={best_selection_score:.4f}）"
            )
            break

    if args.keep_last_checkpoints == 0:
        torch.save(model.state_dict(), os.path.join(output_dir, "finetune_final_model.pth"))
    print("🎉 微调完成！")
    return model


def main(criterion=None):
    args = parse_args()
    if not callable(criterion):
        raise RuntimeError("A training objective callable is required.")
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.set_num_threads(args.threads)
    if os.path.isfile(os.path.join(args.output_dir, "best_model.pth")) and not args.resume:
        raise FileExistsError("Choose a new output directory or explicitly use --resume")
    os.makedirs(args.output_dir, exist_ok=True)
    import json
    with open(os.path.join(args.output_dir, "config.json"), "w", encoding="utf-8") as handle:
        json.dump(vars(args), handle, indent=2)
    tb_dir = os.path.join(args.output_dir, "tensorboard")
    tb_dir_abs = os.path.abspath(tb_dir)
    writer = SummaryWriter(log_dir=tb_dir)
    print(f"📂 TensorBoard 日志目录: {tb_dir_abs}")
    print(f"   实时查看曲线请另开终端执行: tensorboard --logdir {tb_dir_abs}")
    print(f"   或在项目根目录执行: tensorboard --logdir {args.output_dir}")
    print()


    print(f"🔍 正在加载 {args.dataset} 数据集...")
    train_loader, val_loader = get_dataloaders(args)


    print("🔧 初始化模型...")

    device = torch.device(args.device)
    if device.type == 'cuda' and not torch.cuda.is_available():
        print("⚠️ 警告：CUDA不可用，切换到CPU")
        device = torch.device('cpu')
        args.device = 'cpu'

    if isinstance(criterion, nn.Module):
        criterion = criterion.to(device)

    model = DynaPilotNetwork(
        M=args.M,
        use_pretrained_backbone=not args.no_pretrained_backbone,
        num_pts=args.num_pts,
        z_dim=args.z_dim,
        dropout=args.dropout,
        use_dynamics=not args.no_dynamics,
        backbone_name=args.backbone,
        traj_d_model=args.traj_d_model,
        traj_num_layers=args.traj_num_layers,
        traj_nhead=args.traj_nhead,
        anchor_set=args.anchor_set,
        use_route_command=args.use_route_command,
        use_lss_bev=args.use_lss_bev,
        bev_h=args.bev_h,
        bev_w=args.bev_w,
        depth_bins=args.depth_bins,
        time_aligned_trajectory=args.time_aligned_trajectory,
        use_route_predictor=args.use_route_predictor,
        route_dropout_prob=args.route_dropout_prob,
        marginalize_unknown_route=args.marginalize_unknown_route,
        hard_route_hypothesis=args.hard_route_hypothesis,
        separate_spatial_attention=args.separate_spatial_attention,
        scene_shortcut_scale=args.scene_shortcut_scale,
        spatial_shortcut_scale=args.spatial_shortcut_scale,
        modality_dropout_prob=args.modality_dropout_prob,
        enable_attention_grounding=args.enable_attention_grounding,
        use_path_aware_scorer=args.use_path_aware_scorer,
        scorer_num_layers=args.scorer_num_layers,
        use_risk_residual_scorer=args.use_risk_residual_scorer,
        lss_density_normalization=args.lss_density_normalization,
        decoder_spatial_source=args.decoder_spatial_source,
        candidate_generator=args.candidate_generator,
        intention_bank_path=args.intention_bank_path,
        num_intentions=args.num_intentions,
        proposal_horizon_s=args.proposal_horizon_s,
        proposal_topk=args.proposal_topk,
        proposal_hierarchical_scoring=args.proposal_hierarchical_scoring,
        proposal_factorized_context=args.proposal_factorized_context,
        proposal_route_gate=args.proposal_route_gate,
        proposal_dual_head=args.proposal_dual_head,
        proposal_dual_rank_slots=args.proposal_dual_rank_slots,
        use_proposal_reranker=args.use_proposal_reranker,
        proposal_reranker_dim=args.proposal_reranker_dim,
        proposal_reranker_layers=args.proposal_reranker_layers,
        proposal_reranker_variant=args.proposal_reranker_variant,
        proposal_switcher_bev_path=args.proposal_switcher_bev_path,
        proposal_switcher_image_attention=args.proposal_switcher_image_attention,
        proposal_switch_threshold=args.proposal_switch_threshold,
        proposal_delta_scale=args.proposal_delta_scale,
        proposal_path_samples=args.proposal_path_samples,
        proposal_tube_sparse_tokens=args.proposal_tube_sparse_tokens,
        proposal_tube_denoiser_mode=args.proposal_tube_denoiser_mode,
        proposal_tube_denoiser_steps=args.proposal_tube_denoiser_steps,
        proposal_tube_factorized_costs=args.proposal_tube_factorized_costs,
        proposal_tube_gain_quantile=args.proposal_tube_gain_quantile,
        proposal_tube_dim=args.proposal_tube_dim,
        proposal_future_alpha=args.proposal_future_alpha,
        proposal_future_bev_history=args.proposal_future_bev_history,
        v11_selector_blend=args.v11_selector_blend,
        v11_scene_goal_blend=args.v11_scene_goal_blend,
    ).to(device)
    freeze_backbone_until(model, args.freeze_backbone_until)
    if args.scorer_only_training:
        freeze_for_scorer_only(model)
    if args.training_scope != "full":
        configure_v6_training_scope(model, args.training_scope)
    print(f"🎯 最终 training_scope={args.training_scope}")
    if args.training_scope == "v11_anchor":
        anchor_names = [
            name for name, parameter in model.named_parameters()
            if parameter.requires_grad
        ]
        print(f"🎯 v11_anchor trainable={anchor_names}")
        if not anchor_names or not all(
            name.startswith((
                "traj_head.anchor_endpoint_head",
                "traj_head.anchor_geometry_proj",
            ))
            for name in anchor_names
        ):
            raise RuntimeError(
                "training_scope=v11_anchor did not isolate anchor calibration heads"
            )
    if args.training_scope in {"v11_selector", "v11_pair_selector", "v11_motion_selector", "v11_decision_gate"}:
        selector_names = [
            name for name, parameter in model.named_parameters()
            if parameter.requires_grad
        ]
        print(
            f"🎯 {args.training_scope} "
            f"blend={args.v11_selector_blend:.2f}, trainable={selector_names}"
        )
    if args.training_scope == "v11_scene_selector":
        scene_names = [
            name for name, parameter in model.named_parameters()
            if parameter.requires_grad
        ]
        print(
            "🎯 v11_scene_selector "
            f"scene_blend={args.v11_scene_goal_blend:.2f}, trainable={scene_names}"
        )


    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    model_size_mb = (total_params * 4) / (1024**2)
    print(f"📊 模型信息：总参数={total_params/1e6:.2f}M，可训练参数={trainable_params/1e6:.2f}M，模型大小≈{model_size_mb:.2f}MB")


    print(f"🔧 设备设置：{args.device}")
    if args.device.startswith('cuda'):
        if not torch.cuda.is_available():
            print("⚠️ 警告：指定了CUDA但CUDA不可用，将使用CPU")
            args.device = 'cpu'
        else:
            print(f"🎮 GPU信息：{torch.cuda.get_device_name(0)}，总显存={torch.cuda.get_device_properties(0).total_memory/1024**3:.2f}GB")

            model_device = next(model.parameters()).device
            print(f"✅ 模型设备：{model_device}")
            if model_device.type != 'cuda':
                print("❌ 错误：模型未在GPU上！正在重新移动到GPU...")
                model = model.to(device)

            test_tensor = torch.randn(1, 1).to(device)
            _ = test_tensor * 2
            print(f"✅ GPU计算测试通过")

            if torch.cuda.is_available():
                print(f"📊 GPU显存：已分配={torch.cuda.memory_allocated(0)/1024**3:.2f}GB，已缓存={torch.cuda.memory_reserved(0)/1024**3:.2f}GB")


    trainable_parameters = [p for p in model.parameters() if p.requires_grad]
    optimizer_pretrain = optim.AdamW(
        trainable_parameters,
        lr=args.lr_pretrain,
        weight_decay=args.weight_decay,
        betas=args.betas
    )
    new_module_names = (
        "route_predictor", "bev_attn", "spatial_reliability_gate",
        "intention_scene_proj", "intention_route_proj", "intention_classifier",
        "intention_residual_head", "intention_id_embed", "proposal_rank_embed",
        "intention_seed_encoder", "intention_maneuver_classifier",
        "intention_maneuver_logit_scale",
        "intention_image_proj", "intention_bev_proj", "intention_context_gate",
        "intention_coverage_classifier",
        "intention_coverage_route_proj",
        "intention_coverage_maneuver_classifier",
        "intention_coverage_maneuver_logit_scale",
        "route_reliability_gate",
        "proposal_reranker",
        "proposal_tube", "anchor_endpoint_head",




        "candidate_fde_head",
        "candidate_geometry_proj",
        "candidate_fde_geometry_head",
        "candidate_gate_head",
        "scene_route_proj",
        "scene_context_proj",
        "scene_endpoint_head",
    )
    v6_scorer_names = (
        "risk_feature_encoder", "residual_path_proj",
        "residual_cross_mode", "residual_delta_head", "quality_head",
    )
    goal_scorer_names = (
        "path_feature_encoder", "path_scorer_fusion", "cross_mode_scorer", "quality_head",
    )
    new_module_params = []
    v6_scorer_params = []
    base_params = []
    for name, parameter in model.named_parameters():
        if not parameter.requires_grad:
            continue
        if (
            (args.training_scope == "v6_joint" and any(key in name for key in v6_scorer_names))
            or (args.training_scope == "goal_joint" and any(key in name for key in goal_scorer_names))
        ):
            v6_scorer_params.append(parameter)
        elif any(key in name for key in new_module_names):
            new_module_params.append(parameter)
        else:
            base_params.append(parameter)
    finetune_groups = []
    if base_params:
        finetune_groups.append({"params": base_params, "lr": args.lr_finetune})
    if new_module_params:
        finetune_groups.append({
            "params": new_module_params,
            "lr": args.lr_finetune * args.new_module_lr_multiplier,
        })
        print(
            f"✅ 新模块差分学习率：{len(new_module_params)} tensors，"
            f"lr={args.lr_finetune * args.new_module_lr_multiplier:.2e}"
        )
    if v6_scorer_params:
        finetune_groups.append({"params": v6_scorer_params, "lr": args.joint_scorer_lr})
        print(
            f"✅ v6 scorer差分学习率：{len(v6_scorer_params)} tensors，"
            f"lr={args.joint_scorer_lr:.2e}"
        )
    optimizer_finetune = optim.AdamW(
        finetune_groups,
        lr=args.lr_finetune,
        weight_decay=args.weight_decay,
        betas=args.betas
    )


    scheduler_pretrain = create_lr_scheduler(optimizer_pretrain, args, args.epochs_pretrain, phase="pretrain")
    scheduler_finetune = create_lr_scheduler(optimizer_finetune, args, args.epochs_finetune, phase="finetune")


    use_amp = args.amp and not args.no_amp and args.device.startswith("cuda")
    scaler = torch.amp.GradScaler(
        'cuda', init_scale=args.amp_init_scale
    ) if use_amp else None
    if use_amp:
        print("⚡ 启用 AMP 混合精度训练")


    if args.train_phase in ["pretrain", "both"]:
        print("\n" + "="*50)
        print("🚀 开始预训练...")
        print("="*50)
        model = pretrain(
            args, model, criterion,
            train_loader, val_loader,
            optimizer_pretrain, scheduler_pretrain, writer, args.output_dir,
            scaler=scaler,
        )

    if args.train_phase in ["finetune", "both"]:
        if args.train_phase == "both" and args.batch_size_finetune != args.batch_size_pretrain:


            original_phase = args.train_phase
            args.train_phase = "finetune"
            train_loader, val_loader = get_dataloaders(args)
            args.train_phase = original_phase
        print("\n" + "="*50)
        print("🚀 开始微调...")
        print("="*50)

        if args.pretrain_weights:
            pretrain_weights = args.pretrain_weights
        elif args.train_phase == "both":
            pretrain_weights = os.path.join(args.output_dir, "pretrain_final_model.pth")
        else:
            pretrain_weights = args.resume


        if pretrain_weights is None or not os.path.exists(str(pretrain_weights)):
            print("\n" + "!" * 60)
            print("❌ 错误：finetune 阶段未找到预训练权重！")
            print(f"   pretrain_weights = {pretrain_weights}")
            print("   从随机权重开始 finetune 会产生巨大 loss，在 AMP/FP16 下必然溢出为 NaN。")
            print("   请使用以下方式之一：")
            print("   1) --train_phase both     （先预训练再微调）")
            print("   2) --pretrain_weights <path>  （指定预训练权重路径）")
            print("   3) --no_amp               （用 FP32 从零开始，但不推荐）")
            print("!" * 60)
            import sys
            sys.exit(1)
        model = finetune(
            args, model, criterion,
            train_loader, val_loader,
            optimizer_finetune, scheduler_finetune, writer, args.output_dir,
            pretrain_weights=pretrain_weights,
            scaler=scaler,
        )

    writer.close()
    print("\n" + "="*50)
    print("🏆 所有训练完成！")
    print(f"📁 输出文件保存至：{args.output_dir}")

if __name__ == "__main__":
    main()
