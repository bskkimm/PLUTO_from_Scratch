"""Optional offline bridge to the pinned upstream PLUTO feature builder.

No upstream model or training framework is imported by the local model. The
upstream source and nuPlan SDK must be explicitly installed for preprocessing.
"""

import hashlib
import sqlite3
from pathlib import Path

import torch


from .official_adapter import convert_normalized_batch
from .official_preparation import prepare_official_triplet


class InvalidOfficialWindow(ValueError):
    """Known scene-specific upstream data failure."""


def classify_official_builder_error(exc):
    """Recognize only the pinned route search's missing start-edge failure."""
    if not isinstance(exc, AttributeError) or exc.name != "id" or exc.obj is not None:
        return False
    tb = exc.__traceback__
    while tb and tb.tb_next:
        tb = tb.tb_next
    return bool(
        tb
        and tb.tb_frame.f_code.co_name == "search"
        and tb.tb_frame.f_code.co_filename.endswith(
            "/src/scenario_manager/utils/bfs_roadblock.py"
        )
    )


def official_window(restored, map_root, timestamp, modes=12, *, seed=0, triplet=True):
    """Build one official-preprocessed normalized example for local model study."""
    from nuplan.common.actor_state.vehicle_parameters import get_pacifica_parameters
    from nuplan.planning.scenario_builder.nuplan_db.nuplan_scenario import (
        NuPlanScenario,
    )
    from src.feature_builders.pluto_feature_builder import PlutoFeatureBuilder

    with sqlite3.connect(
        Path(restored).resolve().as_uri() + "?mode=ro", uri=True
    ) as db:
        row = db.execute(
            "SELECT token FROM lidar_pc WHERE timestamp=?", (timestamp,)
        ).fetchone()
        log = db.execute("SELECT map_version FROM log").fetchone()
    if row is None or log is None:
        raise ValueError("anchor or map metadata missing")
    scenario = NuPlanScenario(
        data_root=str(Path(restored).resolve().parent),
        log_file_load_path=str(Path(restored).resolve()),
        initial_lidar_token=row[0].hex(),
        initial_lidar_timestamp=timestamp,
        scenario_type="unknown",
        map_root=str(map_root),
        map_version="nuplan-maps-v1.0",
        map_name=log[0],
        scenario_extraction_info=None,
        ego_vehicle_parameters=get_pacifica_parameters(),
    )
    try:
        feature = PlutoFeatureBuilder(
            radius=120, max_agents=48, build_reference_line=True
        ).get_features_from_scenario(scenario)
    except AttributeError as exc:
        if classify_official_builder_error(exc):
            raise InvalidOfficialWindow(
                "official route search could not resolve a map roadblock"
            ) from exc
        raise
    if triplet == "base":
        from .official_preparation import flatten_official_feature

        return {
            key: torch.from_numpy(value.copy())
            for key, value in flatten_official_feature(feature).items()
        }
    if triplet:
        from src.data_augmentation.contrastive_scenario_generator import (
            ContrastiveScenarioGenerator,
        )

        return prepare_official_triplet(
            feature, ContrastiveScenarioGenerator(), seed=seed, modes=modes, radius=120
        )
    tensor = feature.to_feature_tensor()
    return convert_normalized_batch(
        tensor.collate([tensor]).data, modes=modes, radius=120
    )


def sample_seed(source_sha256, timestamp, seed=0):
    """Derive a stable 32-bit view seed independent of process order."""
    digest = hashlib.sha256(f"{seed}:{source_sha256}:{timestamp}".encode()).digest()
    return int.from_bytes(digest[:4], "big")
