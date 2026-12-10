"""Evaluate a visual trajectory checkpoint on a prepared dataset."""
import csv
import json
from pathlib import Path

import torch
from tqdm.auto import tqdm

from objectives import candidate_labels
from runtime import common_parser, load_model, make_loader, to_device, trajectory_candidates


@torch.no_grad()
def evaluate(model, loader, device, description="Evaluate"):
    model.eval()
    values = []
    for batch in tqdm(loader, desc=description, unit="batch"):
        batch = to_device(batch, device)
        output = model(batch["image"], route_cmd=batch["route"], calib=batch["calib"])
        candidates = trajectory_candidates(output)
        choice = output[0].argmax(1)
        rows = torch.arange(len(choice), device=device)
        fde, ade = candidate_labels(candidates, batch["gt"])
        selected = fde[rows, choice]
        switched = choice.ne(0)
        wrong = switched & selected[:, 2].gt(fde[:, 0, 2])
        values.append(torch.cat([selected, ade[rows, choice, None],
            fde[:, 0, 2:3], fde.min(1).values, ade.min(1).values[:, None],
            (selected[:, 2] - fde[:, :, 2].min(1).values)[:, None],
            switched[:, None].float(), wrong[:, None].float()], 1).double().cpu())
    if not values:
        raise ValueError("Evaluation dataset is empty")
    values = torch.cat(values)
    names = ("FDE@1s", "FDE@3s", "FDE@6s", "ADE@6s", "Anchor FDE@6s",
             "Oracle FDE@1s", "Oracle FDE@3s", "Oracle FDE@6s", "minADE@6s",
             "Mean regret@6s", "Switch rate", "Wrong-switch rate@6s")
    return {"samples": len(values), "metrics": dict(zip(names, values.mean(0).tolist()))}


def main():
    parser = common_parser(__doc__)
    parser.add_argument("--split", required=True)
    parser.add_argument("--output", default="outputs/evaluation")
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    model, _ = load_model(args.checkpoint, args.device)
    loader = make_loader(args.split, args.data_root, args.batch_size, args.workers,
                         max_samples=args.max_samples)
    result = evaluate(model, loader, args.device)
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    (output / "metrics.json").write_text(json.dumps(result, indent=2) + "\n")
    with (output / "metrics.csv").open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["Metric", "Value"])
        writer.writerows(result["metrics"].items())
    print(f"Samples: {result['samples']}")
    print("\n".join(f"{name:26s} {value:.4f}" for name, value in result["metrics"].items()))


if __name__ == "__main__":
    main()
