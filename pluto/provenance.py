"""Source identities for enforcing held-out evaluation."""


def source_identities(provenance):
    """Return a nonempty set of source IDs from single-log or pool provenance."""
    single = provenance.get("source_sha256")
    multiple = provenance.get("source_sha256s")
    if single is not None and multiple is not None:
        raise ValueError("ambiguous source provenance")
    if single is not None:
        values = [single]
    elif isinstance(multiple, list):
        values = multiple
    else:
        raise ValueError("missing source provenance")
    if not values or any(not isinstance(x, str) or not x for x in values):
        raise ValueError("invalid source provenance")
    if len(set(values)) != len(values):
        raise ValueError("duplicate source identities")
    return frozenset(values)
