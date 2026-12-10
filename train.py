"""Continue visual selector training from a native checkpoint."""
import json
import random
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F
from tqdm.auto import tqdm

from evaluate import evaluate
from objectives import candidate_labels
from pure_visual_experiment import candidate_geometry
from runtime import common_parser, load_model, make_loader, to_device, validate_splits


def train_epoch(model, loader, optimizer, args, epoch, objective=None):
    if not callable(objective):
        raise RuntimeError("A training objective callable is required.")
    model.parent.eval()
    model.selector.train()
    total, count = 0., 0
    progress = tqdm(loader, desc=f"Train {epoch}/{args.epochs}", unit="batch")
    for batch in progress:
        batch = to_device(batch, args.device)
        with torch.no_grad():
            output = model.parent(batch["image"], route_cmd=batch["route"], calib=batch["calib"])
            dynamics = output[-1]
            candidates = dynamics["v10_refined_trajectories"]
            geometry = candidate_geometry(candidates)
            bev = F.adaptive_avg_pool2d(dynamics["bev_feat"], (16, 16))
            visual = model.parent._experiment_visual
            fde, _ = candidate_labels(candidates, batch["gt"])
        optimizer.zero_grad(set_to_none=True)
        costs = model.selector(candidates, bev, visual, batch["route"], geometry)
        loss = objective(costs, {"fde": fde, "parent_logits": dynamics["v11_selection_logits"]}, args)
        if not torch.isfinite(loss):
            raise RuntimeError("Nonfinite loss; update cancelled")
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.selector.parameters(), 1., error_if_nonfinite=True)
        optimizer.step()
        n = len(candidates)
        total += float(loss.detach()) * n
        count += n
        progress.set_postfix(loss=f"{total / count:.4f}")
    return total / count


def main(objective=None):
    parser = common_parser(__doc__)
    parser.add_argument("--train-json", required=True)
    parser.add_argument("--val-json", required=True)
    parser.add_argument("--output", default="outputs/train")
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--regression-weight", type=float, default=.5)
    parser.add_argument("--pair-weight", type=float, default=.3)
    parser.add_argument("--rank3-weight", type=float, default=2.)
    parser.add_argument("--rank6-weight", type=float, default=.15)
    parser.add_argument("--hard-weight", type=float, default=.5)
    parser.add_argument("--wrong-weight", type=float, default=.2)
    args = parser.parse_args()
    if not callable(objective):
        raise RuntimeError("A training objective callable is required.")
    if args.epochs < 1 or args.lr <= 0:
        parser.error("epochs and lr must be positive")
    validate_splits(args.train_json, args.val_json)
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    if (output / "best_model.pth").exists():
        raise FileExistsError("Choose a new output directory")
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.set_num_threads(args.threads)
    model, payload = load_model(args.checkpoint, args.device)
    if payload["format_version"] != 1:
        raise ValueError("train.py fine-tunes the bundled visual selector. Use train_core.py for a core checkpoint.")
    (output / "config.json").write_text(json.dumps(vars(args), indent=2) + "\n")
    model.parent.requires_grad_(False)
    args.residual = model.residual
    optimizer = torch.optim.AdamW(model.selector.parameters(), lr=args.lr, weight_decay=.01)
    train_loader = make_loader(args.train_json, args.data_root, args.batch_size,
                               args.workers, train=True, max_samples=args.max_samples)
    val_loader = make_loader(args.val_json, args.data_root, args.batch_size,
                             args.workers, max_samples=args.max_samples)
    initial = evaluate(model, val_loader, args.device, "Initial validation")
    best = initial["metrics"]["FDE@3s"]
    # Retain the starting checkpoint if no update improves validation.
    torch.save(payload, output / "best_model.pth")
    history = [{"epoch": 0, "validation": initial}]
    (output / "history.json").write_text(json.dumps(history, indent=2) + "\n")
    for epoch in range(1, args.epochs + 1):
        loss = train_epoch(model, train_loader, optimizer, args, epoch, objective=objective)
        result = evaluate(model, val_loader, args.device, f"Validate {epoch}/{args.epochs}")
        payload["selector_state_dict"] = {key: value.detach().cpu().clone()
                                          for key, value in model.selector.state_dict().items()}
        torch.save(payload, output / "last_model.pth")
        if result["metrics"]["FDE@3s"] < best:
            best = result["metrics"]["FDE@3s"]
            torch.save(payload, output / "best_model.pth")
        history.append({"epoch": epoch, "loss": loss, "validation": result})
        (output / "history.json").write_text(json.dumps(history, indent=2) + "\n")
        print(f"Epoch {epoch}: loss={loss:.4f}, FDE@3s={result['metrics']['FDE@3s']:.4f}")
    print(f"Saved checkpoints to {output}")


if __name__ == "__main__":
    main()
