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
from functools import wraps
from pathlib import Path

import torch

from .augmentation import make_causal_views, mask_agents, perturb_state
from .costmap import signed_distance_field
from .dataset import BatchManifest
from .model import Pluto
from .objective import contrastive_objective, supervised_objective
from .progress import estimate_progress
from .provenance import source_identities
from .recipes import get_recipe, make_optimizer, make_scheduler
from .synthetic import sample_batch
from .tracking import Tracker


def weighted_epoch_mean(values):
    """Average batch means according to their represented example counts."""
    total = sum(weight for _, weight in values)
    if total <= 0:
        raise ValueError("epoch must have positive example count")
    return sum(value * weight for value, weight in values) / total


def _preserve_deterministic_state(function):
    """Restore process-wide PyTorch determinism, including on errors."""

    @wraps(function)
    def wrapped(*args, **kwargs):
        previous = torch.are_deterministic_algorithms_enabled()
        warn_only = torch.is_deterministic_algorithms_warn_only_enabled()
        try:
            return function(*args, **kwargs)
        finally:
            torch.use_deterministic_algorithms(previous, warn_only=warn_only)

    return wrapped


@_preserve_deterministic_state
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
    video_scenes=None,
    validation_manifest=None,
    loader_batch_size=1,
    loader_workers=0,
    shuffle_data=False,
    triplet_manifest=None,
    deterministic=False,
):
    deterministic = deterministic or torch.are_deterministic_algorithms_enabled()
    if (
        deterministic
        and device == "cuda"
        and os.environ.get("CUBLAS_WORKSPACE_CONFIG") not in (":4096:8", ":16:8")
    ):
        raise ValueError(
            "deterministic CUDA requires CUBLAS_WORKSPACE_CONFIG=:4096:8 or :16:8 before launch"
        )
    if deterministic:
        torch.use_deterministic_algorithms(True)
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
    if accumulation_steps < 1 or loader_batch_size < 1 or loader_workers < 0:
        raise ValueError("accumulation, loader batch size and workers must be valid")
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    settings = get_recipe(recipe)
    cfg = settings.model
    if manifest is not None and triplet_manifest is not None:
        raise ValueError("choose either a standard or triplet manifest")
    if triplet_manifest is not None:
        if not cil:
            raise ValueError("official triplets require contrastive training")
        from .official_store import TripletDataset

        dataset_format = json.loads(Path(triplet_manifest).read_text()).get("format")
        if dataset_format not in ("pluto-triplet-v1", "pluto-official-base-v1"):
            raise ValueError("unsupported official training format")
        if dataset_format != "pluto-official-base-v1" and (
            loader_batch_size != 1 or loader_workers or shuffle_data
        ):
            raise ValueError(
                "official-base supports ordered batching; other triplets require sequential batch size one"
            )
        data = TripletDataset(triplet_manifest, expected_format=dataset_format)
        data.split = data.provenance.get("split")
    else:
        data = BatchManifest(manifest) if manifest is not None else None
    if data is not None and data.provenance.get("kind") in (
        "nuplan-heuristic-single-window-v1",
        "compact-nuplan-heuristic-pilot-v1",
        "compact-nuplan-heuristic-pool-v1",
        "compact-nuplan-official-feature-v1",
    ):
        if data.provenance.get("modes") != cfg.modes:
            raise ValueError("prepared mode count differs from the chosen recipe")
        if (
            data.provenance.get("future_samples") is not None
            and data.provenance["future_samples"] != cfg.future_steps
        ):
            raise ValueError("prepared future horizon differs from the chosen recipe")
    clips = None
    video_identity = None
    if video_scenes is not None:
        if not tracking_uri or data is None:
            raise ValueError("videos require MLflow and an explicit training manifest")
        from .video import load_video_scenes

        if data.split != "train":
            raise ValueError("videos require a training split with source identity")
        train_sources = source_identities(data.provenance)
        clips = load_video_scenes(video_scenes, train_sources, cfg.future_steps)
        video_identity = {
            "manifest_sha256": hashlib.sha256(
                Path(video_scenes).read_bytes()
            ).hexdigest(),
            "clips": {name: clip.identity for name, clip, _ in clips},
        }
    if triplet_manifest and video_scenes:
        if any(
            clip.provenance.get("kind") != "compact-nuplan-official-feature-v1"
            for _, clip, _ in clips
        ):
            raise ValueError(
                "official training requires videos prepared with the same official feature builder"
            )
    validation = None
    validation_identity = None
    if validation_manifest is not None:
        if data is None or data.split != "train":
            raise ValueError("validation requires an explicit training manifest")
        validation = BatchManifest(validation_manifest)
        if (
            triplet_manifest
            and validation.provenance.get("kind")
            != "compact-nuplan-official-feature-v1"
        ):
            raise ValueError("official training requires official-feature validation")
        if validation.split != "validation":
            raise ValueError("training and validation need split and source identity")
        train_sources = source_identities(data.provenance)
        val_sources = source_identities(validation.provenance)
        if train_sources & val_sources:
            raise ValueError("training and validation sources overlap")
        validation_identity = validation.identity
    dataset_id = (
        {"manifest_sha256": data.identity, "split": data.split}
        if data
        else "synthetic-v1"
    )
    runtime_identity = None
    if triplet_manifest and data.format == "pluto-official-base-v1":
        from .runtime_identity import official_runtime_identity

        runtime_identity = official_runtime_identity()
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
        "video_identity": video_identity,
        "validation_identity": validation_identity,
        "loader_batch_size": loader_batch_size,
        "loader_workers": loader_workers,
        "shuffle_data": shuffle_data,
        "triplet_mode": triplet_manifest is not None,
    }
    if deterministic:
        config["deterministic"] = True
    if runtime_identity is not None:
        config["official_runtime_identity"] = runtime_identity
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
        "video.py",
        "tracking.py",
        "provenance.py",
        "fast_loader.py",
        "official_store.py",
        "official_preparation.py",
        "official_adapter.py",
    )
    if runtime_identity is not None:
        implementation_files += ("runtime_identity.py", "official_batch.py")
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

    @torch.no_grad()
    def validate():
        if validation is None:
            return None, {}
        modes = [(module, module.training) for module in model.modules()]
        cpu_rng = torch.get_rng_state()
        cuda_rng = (
            torch.cuda.get_rng_state_all() if torch.cuda.is_initialized() else None
        )
        try:
            model.eval()
            total = count = 0
            group_sum = {"with_reference": 0.0, "fallback": 0.0}
            group_count = {"with_reference": 0, "fallback": 0}
            for batch in validation:
                inputs = {key: value.to(device) for key, value in batch.items()}
                selected = model(inputs)["selected"]
                mask = inputs["target_mask"].bool()
                distance = (selected[..., :2] - inputs["target"][..., :2]).norm(dim=-1)
                total += distance[mask].sum().item()
                count += mask.sum().item()
                has_reference = inputs["reference_mask"].any(dim=-1).any(dim=-1)
                for name, rows in (
                    ("with_reference", has_reference),
                    ("fallback", ~has_reference),
                ):
                    group_mask = mask & rows[:, None]
                    group_sum[name] += distance[group_mask].sum().item()
                    group_count[name] += group_mask.sum().item()
            if not count:
                raise ValueError("validation has no valid target points")
            groups = {}
            for name in group_sum:
                groups[f"{name}_points"] = group_count[name]
                if group_count[name]:
                    groups[f"{name}_ade_m"] = group_sum[name] / group_count[name]
            return total / count, groups
        finally:
            torch.set_rng_state(cpu_rng)
            if cuda_rng is not None:
                torch.cuda.set_rng_state_all(cuda_rng)
            for module, training in modes:
                module.training = training

    def log_videos(epoch):
        if clips:
            from .video import render_videos

            for path in render_videos(model, clips, out_dir, device, epoch):
                tracker.client.log_artifact(
                    tracker.run_id,
                    str(path),
                    artifact_path=f"epochs/epoch_{epoch:03}/bev_videos",
                )

    try:
        if resume and ckpt.get("video_pending"):
            log_videos(start)
            tracker.client.log_metric(
                tracker.run_id, "train/loss", ckpt["epoch_loss"], step=start
            )
            tracker.client.log_metric(
                tracker.run_id, "train/lr", ckpt["epoch_lr"], step=start
            )
            for name, value in ckpt["epoch_components"].items():
                tracker.client.log_metric(
                    tracker.run_id, f"train/{name}", value, step=start
                )
            if ckpt["validation_ade"] is not None:
                tracker.client.log_metric(
                    tracker.run_id,
                    "validation/selected_ade_m",
                    ckpt["validation_ade"],
                    step=start,
                )
            for name, value in ckpt.get("validation_groups", {}).items():
                tracker.client.log_metric(
                    tracker.run_id, f"validation/{name}", value, step=start
                )
            tracker.client.set_tag(
                tracker.run_id, "progress/epoch", f"{start}/{epochs}"
            )
            tracker.client.set_tag(tracker.run_id, "progress/provisional", "true")
            ckpt["video_pending"] = False
            temporary = out_dir / "checkpoint.pt.tmp"
            torch.save(ckpt, temporary)
            os.replace(temporary, ckpt_path)

        start_time = time.monotonic()
        limit = min(epochs, stop_after if stop_after is not None else epochs)
        for epoch in range(start, limit):
            model.train()
            epoch_losses = []
            component_totals = {}
            metric_weight = 0
            batched_official = bool(
                triplet_manifest
                and data.format == "pluto-official-base-v1"
                and (loader_batch_size > 1 or loader_workers or shuffle_data)
            )
            if batched_official:
                from .official_batch import make_official_batch_loader

                batches = make_official_batch_loader(
                    data,
                    epoch=epoch,
                    seed=seed,
                    modes=cfg.modes,
                    batch_size=loader_batch_size,
                    workers=loader_workers,
                    shuffle=shuffle_data,
                )
            elif data is not None and (
                loader_batch_size > 1 or loader_workers or shuffle_data
            ):
                from .fast_loader import make_loader

                batches = make_loader(
                    data,
                    batch_size=loader_batch_size,
                    epoch=epoch,
                    seed=seed,
                    workers=loader_workers,
                    shuffle=shuffle_data,
                )
            else:
                batches = (
                    (data[i] for i in range(len(data)))
                    if data is not None
                    else (synthetic_batch,)
                )
            iterator = iter(batches)
            entry_index = 0
            gradient_norms = []
            while True:
                group = list(islice(iterator, accumulation_steps))
                if not group:
                    break
                group_examples = (
                    len(group)
                    if triplet_manifest
                    and data.format == "pluto-official-base-v1"
                    and not batched_official
                    else sum(
                        batch["orig.target" if triplet_manifest else "target"].shape[0]
                        for batch in group
                    )
                )
                if not group_examples:
                    raise ValueError("empty accumulation group")
                optimizer.zero_grad()
                for batch in group:
                    if (
                        triplet_manifest
                        and data.format == "pluto-official-base-v1"
                        and not batched_official
                    ):
                        from src.features.pluto_feature import PlutoFeature
                        from src.data_augmentation.contrastive_scenario_generator import (
                            ContrastiveScenarioGenerator,
                        )
                        from .official_preparation import (
                            prepare_official_triplet,
                            unflatten_official_feature,
                        )

                        arrays = {
                            key: value.cpu().numpy() for key, value in batch.items()
                        }
                        feature = unflatten_official_feature(arrays, PlutoFeature)
                        source = data.entries[entry_index][1]
                        derived = hashlib.sha256(
                            f"{seed}:{epoch}:{source}".encode()
                        ).digest()
                        batch = prepare_official_triplet(
                            feature,
                            ContrastiveScenarioGenerator(),
                            seed=int.from_bytes(derived[:4], "big"),
                            modes=cfg.modes,
                            radius=120.0,
                        )
                    batch = {key: value.to(device) for key, value in batch.items()}
                    if triplet_manifest:
                        views = {
                            prefix: {
                                key[len(prefix) + 1 :]: value
                                for key, value in batch.items()
                                if key.startswith(prefix + ".")
                            }
                            for prefix in ("orig", "pos", "neg")
                        }
                        positive, negative = views["pos"], views["neg"]
                        contrast_valid = batch["contrast_valid"]
                        batch = views["orig"]
                        if "sdf" in batch:
                            batch["sdf"] = batch["sdf"].float()
                        if "sdf" in positive:
                            positive["sdf"] = positive["sdf"].float()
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
                            if triplet_manifest:
                                pass
                            elif data is None:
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
                                    positive_removable=batch.get("positive_removable"),
                                )
                            components = contrastive_objective(
                                model,
                                batch,
                                positive,
                                negative,
                                sdf=batch.get("sdf"),
                                positive_sdf=positive.get("sdf")
                                if triplet_manifest
                                else None,
                                contrast_valid=contrast_valid,
                                collision_mode=collision_mode,
                                reduction="scene_mean"
                                if batched_official
                                else "combined",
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
                    entry_index += 1
                    weight = batch["target"].shape[0] if batched_official else 1
                    epoch_losses.append((loss.item(), weight))
                    metric_weight += weight
                    for name, value in components.items():
                        if name != "total":
                            component_totals[name] = (
                                component_totals.get(name, 0.0)
                                + value.detach().item() * weight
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
            validation_ade, validation_groups = validate()
            epoch_loss = weighted_epoch_mean(epoch_losses)
            epoch_components = {
                k: v / metric_weight for k, v in component_totals.items()
            }
            epoch_components["gradient_norm"] = sum(gradient_norms) / len(
                gradient_norms
            )
            scheduler.step()
            state = {
                "model": model.state_dict(),
                "implementation_sha256": implementation,
                "optimizer": optimizer.state_dict(),
                "scheduler": scheduler.state_dict(),
                "scaler": scaler.state_dict(),
                "cuda_rng": torch.cuda.get_rng_state_all()
                if device == "cuda"
                else None,
                "rng": torch.get_rng_state(),
                "epoch": epoch + 1,
                "optimizer_steps": optimizer_steps,
                "config": config,
                "run_id": run_id,
                "first_started": first_started.isoformat(),
                "active_before_checkpoint": previous_active
                + time.monotonic()
                - start_time,
                "video_pending": bool(clips),
                "validation_ade": validation_ade,
                "validation_groups": validation_groups,
                "epoch_loss": epoch_loss,
                "epoch_lr": optimizer.param_groups[0]["lr"],
                "epoch_components": epoch_components,
            }
            temporary = out_dir / "checkpoint.pt.tmp"
            torch.save(state, temporary)
            os.replace(temporary, ckpt_path)
            if clips:
                log_videos(epoch + 1)
            timing = estimate_progress(
                epoch + 1,
                epochs,
                epoch + 1 - start,
                time.monotonic() - start_time,
                previous_active,
                first_started,
                datetime.now().astimezone(),
            )
            if tracker:
                if validation_ade is not None:
                    tracker.client.log_metric(
                        tracker.run_id,
                        "validation/selected_ade_m",
                        validation_ade,
                        step=epoch + 1,
                    )
                for name, value in validation_groups.items():
                    tracker.client.log_metric(
                        tracker.run_id, f"validation/{name}", value, step=epoch + 1
                    )
                tracker.progress(
                    epoch + 1,
                    epochs,
                    epoch_loss,
                    optimizer.param_groups[0]["lr"],
                    timing,
                    epoch_components,
                )
            if clips:
                state["video_pending"] = False
                state["active_before_checkpoint"] = (
                    previous_active + time.monotonic() - start_time
                )
                torch.save(state, temporary)
                os.replace(temporary, ckpt_path)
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
        if (
            tracker
            and limit == epochs
            and (start < epochs or (resume and ckpt.get("video_pending") is False))
        ):
            tracker.finish()
        elif tracker and limit < epochs:
            tracker.client.set_terminated(tracker.run_id, status="KILLED")
    except BaseException:
        if tracker:
            tracker.client.set_terminated(tracker.run_id, status="FAILED")
        raise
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
        "--triplet-manifest",
        help="experimental fixed official contrastive triplet manifest",
    )
    parser.add_argument(
        "--loader-batch-size",
        type=int,
        default=1,
        help="prepared manifest entries per batch",
    )
    parser.add_argument("--loader-workers", type=int, default=0)
    parser.add_argument(
        "--deterministic",
        action="store_true",
        help="require deterministic operations; CUDA requires CUBLAS_WORKSPACE_CONFIG",
    )
    parser.add_argument(
        "--shuffle-data",
        action="store_true",
        help="deterministic epoch-seeded training shuffle",
    )
    parser.add_argument(
        "--validation-manifest",
        help="separate validation manifest with source identity",
    )
    parser.add_argument(
        "--video-scenes",
        help="three fixed validation clips for per-epoch MLflow BEV videos",
    )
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
        args.video_scenes,
        args.validation_manifest,
        args.loader_batch_size,
        args.loader_workers,
        args.shuffle_data,
        args.triplet_manifest,
        args.deterministic,
    )


if __name__ == "__main__":
    main()
