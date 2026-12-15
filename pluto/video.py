"""Fixed validation scenarios rendered as open-loop BEV videos."""

import json
import hashlib
import random
import re
import shutil
from pathlib import Path

import numpy as np
import torch

from .dataset import BatchManifest


def load_video_scenes(path, train_source=None, expected_future=None):
    """Validate three identity-pinned, consecutive validation clips."""
    path = Path(path).resolve()
    manifest = json.loads(path.read_text())
    if manifest.get("version") != 1 or manifest.get("fps") != 5:
        raise ValueError("expected version 1, 5 Hz scene manifest")
    clips = manifest.get("clips", [])
    if {c.get("id") for c in clips} != {
        "lane_following",
        "turn",
        "lateral_shift",
    } or len(clips) != 3:
        raise ValueError("expected the three fixed scenario categories")
    result = []
    seen_frames = set()
    for clip in clips:
        name = clip["id"]
        if not re.fullmatch(r"[a-z_]+", name):
            raise ValueError("invalid clip name")
        filename = (path.parent / clip["manifest"]).resolve()
        data = BatchManifest(filename)
        raw = json.loads(filename.read_text())
        provenance = data.provenance
        stamps = provenance.get("timestamps_us", [])
        windows = provenance.get("window_provenance", [])
        if data.split != "validation" or len(stamps) != len(data) or len(stamps) != 50:
            raise ValueError("clip requires consecutive validation frames")
        if any(not 150_000 <= b - a <= 250_000 for a, b in zip(stamps, stamps[1:])):
            raise ValueError("clip timestamps must be consecutive at 5 Hz")
        if len(windows) != len(stamps) or any(
            not isinstance(stamp, int)
            or entry.get("timestamp_us") != stamp
            or window.get("timestamp_us") != stamp
            for entry, window, stamp in zip(raw["batches"], windows, stamps)
        ):
            raise ValueError("video frame identity does not match timestamps")
        if len({digest for _, digest in data.entries}) != len(data):
            raise ValueError("duplicate video frames")
        for index in range(len(data)):
            batch = data[index]
            fingerprint = hashlib.sha256()
            for key, tensor in sorted(batch.items()):
                fingerprint.update(key.encode())
                fingerprint.update(str(tensor.dtype).encode())
                fingerprint.update(str(tuple(tensor.shape)).encode())
                fingerprint.update(
                    tensor.detach()
                    .cpu()
                    .contiguous()
                    .reshape(-1)
                    .view(torch.uint8)
                    .numpy()
                    .tobytes()
                )
            identity = fingerprint.digest()
            if identity in seen_frames:
                raise ValueError("duplicate video frames")
            seen_frames.add(identity)
            if batch["target"].ndim != 3 or batch["target"].shape[0] != 1:
                raise ValueError("each video frame must contain exactly one scene")
            if batch["target_mask"].shape != batch["target"].shape[:2]:
                raise ValueError("invalid video target mask")
            if (
                expected_future is not None
                and batch["target"].shape[1] != expected_future
            ):
                raise ValueError("video target horizon differs from model")
        if not provenance.get("source_sha256"):
            raise ValueError("video clip requires source identity")
        training_sources = (
            {train_source} if isinstance(train_source, str) else (train_source or set())
        )
        if provenance.get("source_sha256") in training_sources:
            raise ValueError("training and video clips must use separate logs")
        result.append((name, data, stamps))
    return result


def current_actor_render_data(batch):
    """Current actor validity and dimensions, with legacy pair-mask fallback."""
    valid = batch.get("agent_current_valid")
    dimensions = batch.get("agent_current_shape")
    if valid is None or dimensions is None:
        valid = batch["agent_mask"][:, :, -1]
        dimensions = batch["agents"][:, :, -1, 6:8]
    return valid[0].cpu().numpy().astype(bool), dimensions[0].cpu().numpy()


@torch.no_grad()
def render_videos(model, clips, output, device, epoch):
    """Render open-loop model-selected and recorded futures without changing RNG."""
    if not shutil.which("ffmpeg"):
        raise RuntimeError("FFmpeg is required for BEV videos")
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.animation import FFMpegWriter
    from matplotlib.collections import LineCollection
    from matplotlib.lines import Line2D
    from matplotlib.patches import Polygon

    destination = Path(output) / f"epoch_{epoch:03}_bev"
    destination.mkdir(parents=True, exist_ok=True)
    rng = (
        random.getstate(),
        np.random.get_state(),
        torch.get_rng_state(),
        torch.cuda.get_rng_state_all() if torch.cuda.is_initialized() else None,
    )
    modes = [(m, m.training) for m in model.modules()]
    result = []
    try:
        model.eval()
        for name, data, stamps in clips:
            target = destination / f"{name}.mp4"
            temporary = destination / f"{name}.partial.mp4"
            figure, axis = plt.subplots(figsize=(8, 8), dpi=100, facecolor="#090e16")
            try:
                writer = FFMpegWriter(
                    fps=5, codec="libx264", extra_args=["-pix_fmt", "yuv420p"]
                )
                with writer.saving(figure, str(temporary), dpi=100):
                    for i, stamp in enumerate(stamps):
                        batch = data[i]
                        inputs = {k: v.to(device) for k, v in batch.items()}
                        prediction = (
                            model(inputs)["selected"][0, :, :2].float().cpu().numpy()
                        )
                        truth = batch["target"][0, :, :2].numpy().copy()
                        truth[~batch["target_mask"][0].numpy().astype(bool)] = np.nan
                        axis.clear()
                        axis.set_facecolor("#090e16")
                        points = batch["map"][0, :, :, :2].numpy()
                        poses = batch.get("map_pose", torch.zeros(1, len(points), 3))[
                            0, :, :2
                        ].numpy()
                        mask = batch["map_mask"][0].numpy().astype(bool)
                        lines = [
                            (line + pose)[valid]
                            for line, pose, valid in zip(points, poses, mask)
                            if valid.sum() >= 2
                        ]
                        axis.add_collection(
                            LineCollection(lines, colors="#556579", linewidths=0.8)
                        )
                        agent_pose = batch.get("agent_pose")
                        if agent_pose is not None:
                            active, shapes = current_actor_render_data(batch)
                            poses = agent_pose[0].numpy()
                            for index in np.flatnonzero(active[1:]) + 1:
                                x, y, yaw = poses[index]
                                width, length = shapes[index]
                                if not (0.2 < width < 10 and 0.2 < length < 30):
                                    continue
                                corners = np.array(
                                    [
                                        [length / 2, width / 2],
                                        [length / 2, -width / 2],
                                        [-length / 2, -width / 2],
                                        [-length / 2, width / 2],
                                    ]
                                )
                                c, sine = np.cos(yaw), np.sin(yaw)
                                corners = corners @ np.array(
                                    [[c, sine], [-sine, c]]
                                ) + [x, y]
                                axis.add_patch(
                                    Polygon(
                                        corners,
                                        closed=True,
                                        facecolor="#7fbf8b",
                                        edgecolor="#b9e4b2",
                                        lw=0.6,
                                    )
                                )
                        for item, valid in zip(
                            batch["static"][0].numpy(), batch["static_mask"][0].numpy()
                        ):
                            if not valid:
                                continue
                            x, y, yaw, width, length = item
                            if not (0.2 < width < 10 and 0.2 < length < 30):
                                continue
                            corners = np.array(
                                [
                                    [length / 2, width / 2],
                                    [length / 2, -width / 2],
                                    [-length / 2, -width / 2],
                                    [-length / 2, width / 2],
                                ]
                            )
                            c, sine = np.cos(yaw), np.sin(yaw)
                            corners = corners @ np.array([[c, sine], [-sine, c]]) + [
                                x,
                                y,
                            ]
                            axis.add_patch(
                                Polygon(
                                    corners,
                                    closed=True,
                                    facecolor="#d8a35d",
                                    edgecolor="#f5c884",
                                    lw=0.6,
                                )
                            )
                        axis.scatter([0], [0], marker=">", c="white", s=40, zorder=5)
                        axis.plot(
                            prediction[:, 0], prediction[:, 1], color="#ff6b64", lw=2.5
                        )
                        axis.plot(truth[:, 0], truth[:, 1], color="#47e1a2", lw=2.5)
                        axis.set(
                            xlim=(-35, 85),
                            ylim=(-60, 60),
                            xlabel="Ego x (m)",
                            ylabel="Ego y (m)",
                        )
                        axis.set_aspect("equal")
                        axis.tick_params(colors="#9fb0c2")
                        axis.xaxis.label.set_color("#aebccc")
                        axis.yaxis.label.set_color("#aebccc")
                        axis.set_title(
                            f"{name.replace('_', ' ')} | epoch {epoch} | {(stamp - stamps[0]) / 1e6:.1f}s | open-loop",
                            color="white",
                        )
                        legend = axis.legend(
                            handles=[
                                Line2D([0], [0], color="#ff6b64", label="Predicted"),
                                Line2D([0], [0], color="#47e1a2", label="Recorded"),
                                Line2D(
                                    [0],
                                    [0],
                                    marker="s",
                                    color="#7fbf8b",
                                    lw=0,
                                    label="Agents",
                                ),
                                Line2D(
                                    [0],
                                    [0],
                                    marker="s",
                                    color="#d8a35d",
                                    lw=0,
                                    label="Static",
                                ),
                                Line2D(
                                    [0],
                                    [0],
                                    marker=">",
                                    color="white",
                                    lw=0,
                                    label="Ego rear axle",
                                ),
                            ],
                            loc="lower left",
                            facecolor="#111b29",
                            edgecolor="none",
                        )
                        for label in legend.get_texts():
                            label.set_color("white")
                        figure.tight_layout()
                        writer.grab_frame()
            finally:
                plt.close(figure)
            temporary.replace(target)
            result.append(target)
        return result
    finally:
        random.setstate(rng[0])
        np.random.set_state(rng[1])
        torch.set_rng_state(rng[2])
        if rng[3] is not None:
            torch.cuda.set_rng_state_all(rng[3])
        for module, training in modes:
            module.training = training
