#!/usr/bin/env python3
"""Train or resume Stage 1 or Stage 2 MagicPoint."""
import argparse
import json
import os
from pathlib import Path
import uuid

from superpoint_open.storage import sha256_file
from superpoint_open.cli_progress import Progress
from superpoint_open.training.engine import resolve_recipe, train_magicpoint
from superpoint_open.training.resume_options import resume_config, resume_options


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", type=int, choices=(1, 2))
    parser.add_argument("--config", help="YAML recipe (defaults to the bundled recipe)")
    parser.add_argument("--teachers", help="Stage 2 teacher directory")
    parser.add_argument("--cohort", choices=("custom", "formal"))
    parser.add_argument("--teacher-parent-checkpoint", help="Legacy teacher's original parent weights")
    parser.add_argument("--data-root", help="Shapes or Stage 2 image directory")
    parser.add_argument("--output", help="New run directory; generated beside the checkpoint when resuming")
    parser.add_argument("--learning-rate", type=float)
    parser.add_argument("--batch-size", type=int)
    parser.add_argument("--seed", type=int)
    parser.add_argument("--updates", type=int)
    parser.add_argument("--workers", type=int, help="DataLoader worker count (default: use the resolved recipe/config value)")
    parser.add_argument("--deterministic", action=argparse.BooleanOptionalAction, default=None,
                        help="Use deterministic cuDNN algorithms on CUDA")
    parser.add_argument("--device", help="cpu or cuda[:index]")
    weights = parser.add_mutually_exclusive_group()
    weights.add_argument("--initialize", help="Compatible MagicPoint .pth; starts a new optimizer")
    weights.add_argument("--resume", help="Full training .pt checkpoint")
    parser.add_argument("--stop-after", type=int, help="Pause at this absolute update with a checkpoint")
    args = parser.parse_args()
    progress = Progress()
    payload, run = None, {}
    if args.resume:
        payload, run = resume_options(args.resume)
        if args.stage is not None and args.stage != payload["cli_stage"]:
            parser.error("--stage differs from the checkpoint")
        stage = payload["cli_stage"]
    else:
        stage = args.stage or 1
    device = args.device or (payload["device"] if payload else "cpu")
    deterministic = (args.deterministic if args.deterministic is not None
                     else payload.get("cudnn_deterministic", False) if payload else False)
    root = args.data_root or run.get("data_root")
    teachers = args.teachers or run.get("teachers")
    cohort = args.cohort or run.get("cohort") or (
        payload.get("data_identity", {}).get("cohort") if payload and stage == 2 else None) or "custom"
    output = args.output
    if not output:
        if not args.resume:
            parser.error("--output is required for a new run")
        parent = Path(args.resume).resolve().parent
        if parent.name == "checkpoints":
            parent = parent.parent
        output = str(parent.with_name(parent.name + "-resumed-" + uuid.uuid4().hex[:8]))
    if payload and not args.config:
        config = resume_config(payload, seed=args.seed, learning_rate=args.learning_rate,
                               batch_size=args.batch_size, updates=args.updates, workers=args.workers)
    else:
        if stage == 2:
            from superpoint_open.training.stage2_recipe import resolve_stage2_recipe
            resolver = resolve_stage2_recipe
        else:
            resolver = resolve_recipe
        config = resolver(args.config, seed=args.seed, learning_rate=args.learning_rate,
                          batch_size=args.batch_size, updates=args.updates, workers=args.workers)
    workers = config["data"]["sampling"]["workers"]
    if stage == 2:
        from superpoint_open.training.stage2 import train_stage2
        if not root or not teachers or not (args.initialize or args.resume):
            parser.error("Stage 2 requires image and teacher directories and initial weights or a checkpoint")
        progress.note(f"Starting Stage 2 MagicPoint training | DataLoader workers: {workers}\nOutput: {output}")
        result = train_stage2(data_root=root, teachers=teachers, output=output, config=config,
                              device=device, cohort=cohort, initialize=args.initialize, resume=args.resume,
                              stop_after=args.stop_after, deterministic=deterministic,
                              teacher_parent_checkpoint=args.teacher_parent_checkpoint, progress=progress)
        if args.resume:
            from superpoint_open.teacher_data import _json_new
            destination = Path(output).resolve()
            checkpoint = Path(args.resume).resolve()
            _json_new(destination / "resume_link.json", {
                "checkpoint": os.path.relpath(checkpoint, destination), "sha256": sha256_file(checkpoint),
                "update": payload["update"]})
    else:
        if args.teachers or args.teacher_parent_checkpoint or args.cohort:
            parser.error("Stage 2 arguments require --stage 2")
        root = root or (config["data"]["root"] if not payload else None)
        if not root:
            parser.error("checkpoint run metadata is missing; specify --data-root")
        progress.note(f"Starting Stage 1 MagicPoint training | DataLoader workers: {workers}\nOutput: {output}")
        result = train_magicpoint(data_root=root, output=output, config=config, device=device,
                                  initialize=args.initialize, resume=args.resume, stop_after=args.stop_after,
                                  deterministic=deterministic, progress=progress)
    print(json.dumps(dict(result, output=str(output)), indent=2))


if __name__ == "__main__":
    main()
