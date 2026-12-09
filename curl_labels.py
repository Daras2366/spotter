"""Conservative curl label mapping and participant split guards."""

from collections.abc import Iterable


CANONICAL_ERRORS = frozenset({"upper_arm_swing", "torso_sway", "incomplete_extension",
                              "incomplete_lifting"})
MAPPING_VERSION = "curl-label-map-v1"
# No currently inspected public source label has verified per-rep equivalence.
SOURCE_TO_CANONICAL: dict[tuple[str, str], str] = {}


def map_source_label(source: str, label: str) -> str | None:
    return SOURCE_TO_CANONICAL.get((source, label))


def reviewed_binary(status: str | None, view_assessable: str | None) -> int | None:
    if view_assessable != "yes":
        return None
    return {"observed": 1, "absent": 0}.get(status)


def assert_disjoint_groups(train: Iterable[str], validation: Iterable[str],
                           test: Iterable[str] = ()) -> None:
    a, b, c = set(train), set(validation), set(test)
    if not a or not b or a & b or a & c or b & c:
        raise ValueError("split requires nonempty train/validation and disjoint people or recording groups")
