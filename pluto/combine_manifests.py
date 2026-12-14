"""Combine disjoint official-base pools without duplicating their data files."""

import argparse
import hashlib
import json
import os
import secrets
from pathlib import Path

from .official_store import TripletDataset
from .provenance import source_identities


def combine_official_base(manifests, output, *, verify=False):
    """Publish a new manifest under a common ancestor of all input files.

    This checks format, source disjointness and selected feature parameters;
    it does not prove feature parity across preprocessing environments. Pass
    verify=True to read and check every source checksum before publication.
    """
    paths = [Path(path).resolve(strict=True) for path in manifests]
    destination = Path(output).absolute()
    parent = destination.parent.resolve(strict=True)
    destination = parent / destination.name
    if len(paths) < 2 or len(set(paths)) != len(paths):
        raise ValueError("provide at least two distinct input manifests")
    if destination.exists():
        raise FileExistsError("refusing to replace an existing manifest")
    if any(not path.is_relative_to(parent) for path in paths):
        raise ValueError("input manifest is outside output directory")
    datasets = [
        TripletDataset(path, expected_format="pluto-official-base-v1") for path in paths
    ]
    expected_keys = (
        "official_commit",
        "modes",
        "future_samples",
        "anchor_hz",
        "anchor_selection",
        "fixed_augmentation_views",
    )
    baseline = datasets[0].provenance
    if any(
        key not in baseline or (baseline[key] is None and key != "anchor_hz")
        for key in expected_keys
    ):
        raise ValueError("required feature identity missing")
    if baseline["fixed_augmentation_views"] is not False:
        raise ValueError("expected changing augmentation views")
    sources = set()
    entries = []
    provenance_inputs = []
    exclusions = []
    for path, dataset in zip(paths, datasets):
        p = dataset.provenance
        if (
            p.get("split") != "train"
            or p.get("kind") != "compact-nuplan-official-feature-v1"
        ):
            raise ValueError("expected official-feature training inputs")
        for key in expected_keys:
            if key not in p or p[key] != baseline[key]:
                raise ValueError(f"incompatible {key}")
        ids = source_identities(p)
        if sources & ids:
            raise ValueError("input source overlap")
        sources.update(ids)
        if verify:
            dataset.verify()
        for file, digest in dataset.entries:
            file = file.resolve(strict=True)
            if not file.is_relative_to(parent):
                raise ValueError("data file is outside output directory")
            entries.append({"path": str(file.relative_to(parent)), "sha256": digest})
        input_sha = hashlib.sha256(path.read_bytes()).hexdigest()
        provenance_inputs.append(
            {
                "path": str(path.relative_to(parent)),
                "sha256": input_sha,
                "selection_limits": p.get("selection_limits"),
                "unused_source_sha256s": p.get("unused_source_sha256s"),
            }
        )
        excluded = p.get("excluded_sources", [])
        if not isinstance(excluded, list) or any(
            not isinstance(item, dict) for item in excluded
        ):
            raise ValueError("invalid excluded source provenance")
        exclusions.extend(
            {**item, "input_manifest_sha256": input_sha} for item in excluded
        )
    provenance = {key: baseline[key] for key in expected_keys}
    provenance.update(
        {
            "split": "train",
            "kind": "compact-nuplan-official-feature-v1",
            "source_sha256s": sorted(sources),
            "input_manifests": provenance_inputs,
            "excluded_sources": exclusions,
            **{
                key: all(d.provenance.get(key) is True for d in datasets)
                for key in (
                    "split_verified",
                    "map_verified",
                    "causal_labels_validated",
                    "reference_builder_validated",
                )
            },
            "selection_limits": {"explicit_source_selection": True},
            "limitations": "Input preprocessing parity is not established by combining manifests.",
        }
    )
    record = {
        "format": "pluto-official-base-v1",
        "entries": entries,
        "provenance": provenance,
    }
    temp_name = parent / (".combined-" + secrets.token_hex(16))
    created = False
    try:
        fd = os.open(temp_name, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o666)
        created = True
        with os.fdopen(fd, "w") as tmp:
            json.dump(record, tmp, indent=2)
            tmp.write("\n")
        os.link(temp_name, destination)
    finally:
        if created:
            temp_name.unlink(missing_ok=True)
    return destination


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--input",
        action="append",
        required=True,
        help="source manifest; specify at least twice",
    )
    parser.add_argument(
        "--output", required=True, help="new manifest in a common ancestor directory"
    )
    parser.add_argument(
        "--verify", action="store_true", help="read and checksum every input data file"
    )
    args = parser.parse_args()
    path = combine_official_base(args.input, args.output, verify=args.verify)
    print(path)


if __name__ == "__main__":
    main()
