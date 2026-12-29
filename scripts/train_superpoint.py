#!/usr/bin/env python3
"""Train or resume Stage 3 SuperPoint."""
import argparse
import json
from pathlib import Path
import uuid

from superpoint_open.training.checkpoint import load_full_checkpoint
from superpoint_open.cli_progress import Progress
from superpoint_open.training.stage3_recipe import resolve_stage3_recipe
from superpoint_open.training.stage3_training import train_superpoint


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", help="Frozen Stage 3 YAML recipe")
    parser.add_argument("--data-root", help="Source image directory")
    parser.add_argument("--teachers", help="Full-image teacher directory")
    parser.add_argument("--output", help="New run directory")
    parser.add_argument("--learning-rate", type=float)
    parser.add_argument("--batch-size", type=int)
    parser.add_argument("--seed", type=int)
    parser.add_argument("--updates", type=int)
    parser.add_argument("--workers", type=int,
                        help="DataLoader worker count (default: use the resolved recipe/config value)")
    parser.add_argument("--retain-threshold", type=float, help="For legacy teachers without retain metadata")
    parser.add_argument("--device", help="cpu or cuda[:index]")
    parser.add_argument("--formal", action=argparse.BooleanOptionalAction, default=None)
    parser.add_argument("--stage2-run", help="Completed Stage 2 run with selected/ output")
    parser.add_argument("--evidence", help="Directory containing calibration/ and pilot/")
    parser.add_argument("--fixed-coco-cohort", action="store_true", default=None,
                        help="Use the bundled Stage 3 COCO training split without formal selection receipts")
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--initialize", help="MagicPoint or SuperPoint .pth")
    group.add_argument("--resume", help="Full .pt checkpoint")
    parser.add_argument("--stop-after", type=int, help="Pause at this absolute update")
    args = parser.parse_args()
    progress = Progress()
    payload = None
    if args.resume:
        payload, _ = load_full_checkpoint(args.resume, expected={"stage": "stage3_superpoint"})
    formal = args.formal if args.formal is not None else (payload["formal_recipe"] if payload else False)
    fixed_coco_cohort = (args.fixed_coco_cohort if args.fixed_coco_cohort is not None else
                         (payload.get("fixed_coco_cohort", False) if payload else False))
    if formal and fixed_coco_cohort:
        parser.error("--fixed-coco-cohort is for normal training, not formal reproduction")
    if payload and args.fixed_coco_cohort is True and not payload.get("fixed_coco_cohort", False):
        parser.error("--fixed-coco-cohort differs from the saved checkpoint")
    if payload and formal != payload["formal_recipe"]:
        parser.error("--formal differs from checkpoint")
    if payload and not args.config:
        config = payload["config"]
        opt = config["optimizer"]
        for value, expected, name in ((args.seed, config["seed"], "seed"),
                (args.learning_rate, opt["learning_rate"], "learning-rate"),
                (args.batch_size, opt["batch_size"], "batch-size"),
                (args.updates, opt["target_updates"], "updates"),
                (args.workers, config["data"]["sampling"]["workers"], "workers")):
            if value is not None and value != expected:
                parser.error(f"--{name} differs from checkpoint")
    else:
        config = resolve_stage3_recipe(args.config, seed=args.seed, learning_rate=args.learning_rate,
            batch_size=args.batch_size, updates=args.updates, workers=args.workers)
    def option(name):
        return getattr(args, name) or (payload.get(name) if payload else None)
    root, teachers = option("data_root"), option("teachers")
    stage2_run, evidence = option("stage2_run"), option("evidence")
    device = args.device or (payload["device"] if payload else "cpu")
    initialize = args.initialize
    if formal and not initialize and not args.resume and stage2_run:
        initialize = str(Path(stage2_run) / "selected/magicpoint.pth")
    if not root or not teachers or not (initialize or args.resume):
        parser.error("data, teachers and initial weights or a checkpoint are required")
    output = args.output
    if not output:
        if not args.resume:
            parser.error("--output is required for a new run")
        parent = Path(args.resume).resolve().parent
        output = str(parent.with_name(parent.name + "-resumed-" + uuid.uuid4().hex[:8]))
    workers = config["data"]["sampling"]["workers"]
    progress.note(f"Starting Stage 3 SuperPoint training | DataLoader workers: {workers}\nOutput: {output}")
    result = train_superpoint(data_root=root, teachers=teachers, output=output, initialize=initialize,
        resume=args.resume, config=config, device=device, stop_after=args.stop_after, formal=formal,
        stage2_run=stage2_run, evidence=evidence,
        retain_threshold=args.retain_threshold if args.retain_threshold is not None else
        (payload.get("retain_threshold") if payload else None),
        fixed_coco_cohort=fixed_coco_cohort, progress=progress)
    print(json.dumps(dict(result, output=str(output)), indent=2))


if __name__ == "__main__":
    main()
