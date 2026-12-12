"""Small deterministic synthetic training example; not the nuPlan recipe."""

import argparse
import hashlib
import json
import os
import platform
import time
import uuid
from dataclasses import asdict
from datetime import datetime
from itertools import islice
from pathlib import Path

import torch

from .augmentation import make_causal_views, mask_agents, perturb_state
from .costmap import signed_distance_field
from .dataset import BatchManifest
from .model import Pluto
from .objective import contrastive_objective, supervised_objective
from .progress import estimate_progress
from .recipes import get_recipe, make_optimizer, make_scheduler
from .synthetic import sample_batch
from .tracking import Tracker


def run_training(
    out_dir,
    epochs=3,
    seed=123,
    resume=False,
    stop_after=None,
    cil=False,
    manifest=None,
    tracking_uri=None,
    recipe="smoke",
    accumulation_steps=1,
    device="cpu",
    precision="fp32",
    build_sdf=False,
    collision_mode="educational",
):
    if collision_mode not in ("educational", "released"):
        raise ValueError("collision_mode must be educational or released")
    if device not in ("cpu", "cuda"):
        raise ValueError("device must be cpu or cuda")
    if precision not in ("fp32", "bf16", "fp16"):
        raise ValueError("precision must be fp32, bf16, or fp16")
    if device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable")
    if device == "cpu" and precision == "fp16":
        raise ValueError("fp16 training requires CUDA")
    if device == "cuda" and precision == "bf16" and not torch.cuda.is_bf16_supported():
        raise RuntimeError("CUDA bfloat16 is not supported by this device")
    if accumulation_steps < 1:
        raise ValueError("accumulation_steps must be positive")
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    settings = get_recipe(recipe)
    cfg = settings.model
    data = BatchManifest(manifest) if manifest is not None else None
    if data is not None and data.provenance.get("kind") in (
        "nuplan-heuristic-single-window-v1",
        "compact-nuplan-heuristic-pilot-v1",
    ):
        if data.provenance.get("modes") != cfg.modes:
            raise ValueError("prepared mode count differs from the chosen recipe")
        if (
            data.provenance.get("future_samples") is not None
            and data.provenance["future_samples"] != cfg.future_steps
        ):
            raise ValueError("prepared future horizon differs from the chosen recipe")
    dataset_id = (
        {"manifest_sha256": data.identity, "split": data.split}
        if data
        else "synthetic-v1"
    )
    config = {
        "model": asdict(cfg),
        "epochs": epochs,
        "seed": seed,
        "dataset": dataset_id,
        "batch_size": 2 if data is None else "from_manifest",
        "lr": settings.learning_rate,
        "weight_decay": settings.weight_decay,
        "warmup_epochs": settings.warmup_epochs,
        "min_lr": settings.min_learning_rate,
        "optimizer_policy": "official-module-decay-v1",
        "recipe": recipe,
        "accumulation_steps": accumulation_steps,
        "device": device,
        "precision": precision,
        "build_sdf": build_sdf,
        "collision_mode": collision_mode,
        "cil": cil,
        "tracking_uri": tracking_uri,
    }
    implementation_files = (
        "train.py",
        "model.py",
        "losses.py",
        "objective.py",
        "augmentation.py",
        "synthetic.py",
        "dataset.py",
        "costmap.py",
        "recipes.py",
    )
    implementation = {
        name: hashlib.sha256((Path(__file__).parent / name).read_bytes()).hexdigest()
        for name in implementation_files
    }
    ckpt_path = out_dir / "checkpoint.pt"
    if ckpt_path.exists() and not resume:
        raise FileExistsError(
            "checkpoint exists; use --resume or a new output directory"
        )
    torch.manual_seed(seed)
    model = Pluto(cfg).to(device)
    scaler = torch.amp.GradScaler(
        "cuda", enabled=(device == "cuda" and precision == "fp16")
    )
    optimizer = make_optimizer(model, config["lr"], config["weight_decay"])
    scheduler = make_scheduler(
        optimizer, epochs, settings.warmup_epochs, min_lr=settings.min_learning_rate
    )
    start = 0
    run_id = None
    first_started = datetime.now().astimezone()
    previous_active = 0.0
    optimizer_steps = 0
    if resume:
        ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        if ckpt["config"] != config:
            raise ValueError("resume config differs from checkpoint config")
        if ckpt.get("implementation_sha256") != implementation:
            raise ValueError("resume implementation differs from checkpoint provenance")
        model.load_state_dict(ckpt["model"])
        optimizer.load_state_dict(ckpt["optimizer"])
        scheduler.load_state_dict(ckpt["scheduler"])
        scaler.load_state_dict(ckpt["scaler"])
        torch.set_rng_state(ckpt["rng"])
        if device == "cuda":
            torch.cuda.set_rng_state_all(ckpt["cuda_rng"])
        start = ckpt["epoch"]
        run_id = ckpt.get("run_id")
        first_started = datetime.fromisoformat(ckpt["first_started"])
        previous_active = ckpt["active_before_checkpoint"]
        optimizer_steps = ckpt["optimizer_steps"]
    tracker = Tracker(tracking_uri, config, run_id) if tracking_uri else None
    run_id = tracker.run_id if tracker else None
    session_dir = out_dir / "sessions"
    session_dir.mkdir(exist_ok=True)
    session = {
        "config": config,
        "resume_epoch": start,
        "run_id": run_id,
        "started_at": datetime.now().astimezone().isoformat(),
        "python": platform.python_version(),
        "torch": torch.__version__,
        "implementation_sha256": implementation,
    }
    (session_dir / (uuid.uuid4().hex + ".json")).write_text(
        json.dumps(session, indent=2) + "\n"
    )
    synthetic_batch = (
        sample_batch(batch_size=2, future_steps=cfg.future_steps, seed=seed)
        if data is None
        else None
    )
    start_time = time.monotonic()
    limit = min(epochs, stop_after if stop_after is not None else epochs)
    for epoch in range(start, limit):
        model.train()
        epoch_losses = []
        component_totals = {}
        batches = (
            (data[i] for i in range(len(data)))
            if data is not None
            else (synthetic_batch,)
        )
        iterator = iter(batches)
        gradient_norms = []
        while True:
            group = list(islice(iterator, accumulation_steps))
            if not group:
                break
            group_examples = sum(batch["target"].shape[0] for batch in group)
            if not group_examples:
                raise ValueError("empty accumulation group")
            optimizer.zero_grad()
            for batch in group:
                batch = {key: value.to(device) for key, value in batch.items()}
                if build_sdf:
                    if (
                        "sdf" in batch
                        or "drivable_mask" not in batch
                        or "obstacle_mask" not in batch
                    ):
                        raise ValueError(
                            "--build-sdf requires masks and no existing sdf"
                        )
                    batch["sdf"] = signed_distance_field(
                        batch["drivable_mask"], batch["obstacle_mask"]
                    )
                if batch["target"].shape[1] != cfg.future_steps:
                    raise ValueError(
                        "batch target horizon differs from the chosen recipe"
                    )
                if collision_mode == "released" and "sdf" not in batch:
                    raise ValueError(
                        "released collision mode requires an sdf or --build-sdf"
                    )
                amp_dtype = torch.bfloat16 if precision == "bf16" else torch.float16
                with torch.amp.autocast(
                    device_type=device, dtype=amp_dtype, enabled=precision != "fp32"
                ):
                    if cil:
                        if data is None:
                            positive = perturb_state(
                                batch, torch.randn_like(batch["ego_state"]) * 0.05
                            )
                            drop = torch.zeros_like(batch["agent_mask"][..., 0])
                            drop[:, -1] = True
                            negative = mask_agents(batch, drop)
                            contrast_valid = None  # Toy views, not validated causal nuPlan augmentation.
                        else:
                            if "interactive" not in batch or "leading" not in batch:
                                raise ValueError(
                                    "manifest CIL requires interactive and leading masks"
                                )
                            names = (
                                "insertion_donor_batch",
                                "insertion_donor_agent",
                                "insertion_slot",
                                "insertion_pose",
                            )
                            present = [name in batch for name in names]
                            if any(present) and not all(present):
                                raise ValueError(
                                    "all insertion metadata fields are required"
                                )
                            insertion = None
                            if all(present):
                                insertion = {
                                    "donor_batch": batch[names[0]],
                                    "donor_agent": batch[names[1]],
                                    "destination_slot": batch[names[2]],
                                    "poses": batch[names[3]],
                                }
                            positive, negative, contrast_valid = make_causal_views(
                                batch,
                                batch["interactive"],
                                batch["leading"],
                                batch.get("traffic_mask"),
                                batch.get("traffic_replacement"),
                                insertion,
                            )
                        components = contrastive_objective(
                            model,
                            batch,
                            positive,
                            negative,
                            sdf=batch.get("sdf"),
                            contrast_valid=contrast_valid,
                            collision_mode=collision_mode,
                        )
                    else:
                        components = supervised_objective(
                            model(batch),
                            batch,
                            sdf=batch.get("sdf"),
                            collision_mode=collision_mode,
                        )
                loss = components["total"]
                if not torch.isfinite(loss):
                    raise RuntimeError("non-finite loss")
                scaler.scale(
                    loss * (batch["target"].shape[0] / group_examples)
                ).backward()
                epoch_losses.append(loss.item())
                for name, value in components.items():
                    if name != "total":
                        component_totals[name] = (
                            component_totals.get(name, 0.0) + value.detach().item()
                        )
            scaler.unscale_(optimizer)
            gradient_norms.append(
                torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0).item()
            )
            old_scale = scaler.get_scale()
            scaler.step(optimizer)
            scaler.update()
            if scaler.get_scale() >= old_scale:
                optimizer_steps += 1
        component_totals["gradient_norm"] = (
            sum(gradient_norms) / len(gradient_norms) * len(epoch_losses)
        )
        scheduler.step()
        state = {
            "model": model.state_dict(),
            "implementation_sha256": implementation,
            "optimizer": optimizer.state_dict(),
            "scheduler": scheduler.state_dict(),
            "scaler": scaler.state_dict(),
            "cuda_rng": torch.cuda.get_rng_state_all() if device == "cuda" else None,
            "rng": torch.get_rng_state(),
            "epoch": epoch + 1,
            "optimizer_steps": optimizer_steps,
            "config": config,
            "run_id": run_id,
            "first_started": first_started.isoformat(),
            "active_before_checkpoint": previous_active + time.monotonic() - start_time,
        }
        temporary = out_dir / "checkpoint.pt.tmp"
        torch.save(state, temporary)
        os.replace(temporary, ckpt_path)
        timing = estimate_progress(
            epoch + 1,
            epochs,
            epoch + 1 - start,
            time.monotonic() - start_time,
            previous_active,
            first_started,
            datetime.now().astimezone(),
        )
        epoch_loss = sum(epoch_losses) / len(epoch_losses)
        if tracker:
            tracker.progress(
                epoch + 1,
                epochs,
                epoch_loss,
                optimizer.param_groups[0]["lr"],
                timing,
                {k: v / len(epoch_losses) for k, v in component_totals.items()},
            )
        print(
            json.dumps(
                {
                    "epoch": epoch + 1,
                    "epochs": epochs,
                    "loss": epoch_loss,
                    **timing,
                }
            )
        )
    if tracker and limit == epochs and start < epochs:
        tracker.finish()
    return ckpt_path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", default="runs/smoke")
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--seed", type=int, default=123)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    parser.add_argument(
        "--build-sdf",
        action="store_true",
        help="build distance fields from prepared boolean masks",
    )
    parser.add_argument("--precision", choices=["fp32", "bf16", "fp16"], default="fp32")
    parser.add_argument(
        "--accumulate", type=int, default=1, help="microbatches per optimizer update"
    )
    parser.add_argument("--stop-after", type=int)
    parser.add_argument(
        "--collision-mode",
        choices=["educational", "released"],
        default="educational",
        help="choose the SDF collision loss; released requires an SDF",
    )
    parser.add_argument(
        "--cil",
        action="store_true",
        help="enable diagnostic synthetic contrastive training",
    )
    parser.add_argument("--manifest", help="local preprocessed tensor-batch manifest")
    parser.add_argument(
        "--mlflow-uri",
        help="opt-in MLflow tracking URI (e.g. sqlite:///runs/mlflow.db)",
    )
    parser.add_argument(
        "--recipe", choices=["smoke", "practical", "paper_shape"], default="smoke"
    )
    args = parser.parse_args()
    if args.epochs < 1 or (args.stop_after is not None and args.stop_after < 1):
        parser.error("epochs and stop-after must be positive")
    run_training(
        args.out,
        args.epochs,
        args.seed,
        args.resume,
        args.stop_after,
        args.cil,
        args.manifest,
        args.mlflow_uri,
        args.recipe,
        args.accumulate,
        args.device,
        args.precision,
        args.build_sdf,
        args.collision_mode,
    )


if __name__ == "__main__":
    main()
