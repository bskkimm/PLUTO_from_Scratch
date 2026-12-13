import pytest
from pluto.official_window import classify_official_builder_error


def _raise_with_filename(filename):
    exec(compile("def search():\n    return None.id\nsearch()", filename, "exec"), {})


def test_known_missing_route_graph_edge_is_marked_invalid_scene():
    with pytest.raises(AttributeError) as caught:
        _raise_with_filename("/official/src/scenario_manager/utils/bfs_roadblock.py")
    assert classify_official_builder_error(caught.value)


def test_unrelated_attribute_errors_are_not_hidden():
    with pytest.raises(AttributeError) as caught:
        _raise_with_filename("/other/module.py")
    assert not classify_official_builder_error(caught.value)


def test_only_known_invalid_official_window_is_skippable():
    from pluto.compact_pool import skippable_window_error
    from pluto.official_window import InvalidOfficialWindow

    assert skippable_window_error(
        InvalidOfficialWindow("unmapped route"), "official-base"
    )
    assert not skippable_window_error(
        ValueError("unexpected malformed tensor"), "official-base"
    )
    assert skippable_window_error(ValueError("invalid input"), "heuristic")
