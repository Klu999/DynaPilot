"""Draw camera input, candidate paths, selected path and ground truth."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
from tqdm.auto import tqdm

from dynapilot_model import interpolate_trajectory_at_time, trajectory_time_anchors
from runtime import common_parser, load_model, make_loader, to_device, trajectory_candidates


def main():
    parser = common_parser(__doc__)
    parser.add_argument("--split", required=True)
    parser.add_argument("--output", default="outputs/visualization")
    parser.add_argument("--start", type=int, default=0)
    parser.set_defaults(max_samples=20)
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    model, _ = load_model(args.checkpoint, args.device)
    loader = make_loader(args.split, args.data_root, args.batch_size, args.workers,
                         max_samples=args.max_samples, start=args.start)
    destination = Path(args.output)
    destination.mkdir(parents=True, exist_ok=True)
    with torch.no_grad():
        for batch in tqdm(loader, desc="Visualize", unit="batch"):
            batch = to_device(batch, args.device)
            result = model(batch["image"], route_cmd=batch["route"], calib=batch["calib"])
            candidates = trajectory_candidates(result).cpu()
            choices = result[0].argmax(1).cpu()
            gt = batch["gt"].cpu()
            times = trajectory_time_anchors(candidates.size(-2))
            mask = times < 6.
            candidates = torch.cat([candidates[..., mask, :],
                interpolate_trajectory_at_time(candidates, 6.).unsqueeze(-2)], -2)
            gt = torch.cat([gt[:, mask, :2],
                interpolate_trajectory_at_time(gt[..., :2], 6.).unsqueeze(-2)], -2)
            for i, selected in enumerate(choices.tolist()):
                image = batch["image"][i, -3:].cpu().permute(1, 2, 0)
                image = (image * torch.tensor([.2172, .2141, .2209])
                         + torch.tensor([.3890, .3937, .3851])).clamp(0, 1)
                fig, axes = plt.subplots(1, 2, figsize=(12, 5))
                axes[0].imshow(image.numpy())
                axes[0].set_title("Current camera frame")
                axes[0].axis("off")
                ax = axes[1]
                for j, path in enumerate(candidates[i].numpy()):
                    ax.plot(path[:, 1], path[:, 0], color="lightgray", linewidth=1,
                            label="Candidates" if j == 0 else None)
                path = candidates[i, selected].numpy()
                ax.plot(path[:, 1], path[:, 0], color="tab:blue", linewidth=2, label="Selected")
                ax.plot(gt[i, :, 1], gt[i, :, 0], color="tab:green", linewidth=2, label="Ground truth")
                ax.set(xlabel="Lateral (m)", ylabel="Forward (m)", title="Trajectories (0–6 s)")
                ax.axis("equal")
                ax.grid(alpha=.3)
                ax.legend()
                fig.tight_layout()
                index = int(batch["index"][i])
                fig.savefig(destination / f"sample_{index:06d}.png", dpi=150)
                plt.close(fig)
    print(f"Saved images to {destination}")


if __name__ == "__main__":
    main()
