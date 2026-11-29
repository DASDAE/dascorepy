"""Conversion helpers for the DASPy patch namespace."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np

if TYPE_CHECKING:
    from dascore.constants import PatchType


REQUIRED_DIMS = frozenset({"distance", "time"})


def validate_patch_dims(patch: PatchType) -> None:
    """Ensure a patch can be represented as a DASPy Section."""
    missing = REQUIRED_DIMS.difference(patch.dims)
    if missing:
        missing_str = ", ".join(sorted(missing))
        msg = (
            "DASPy conversion requires time and distance dimensions; "
            f"missing {missing_str}."
        )
        raise ValueError(msg)


def _convert(obj: Any, to: str) -> Any:
    """Convert DAS objects with UniDAS using a lazy import."""
    from unidas import convert

    return convert(obj, to)


def to_daspy_section(patch: PatchType) -> Any:
    """Convert a DASCore Patch to a DASPy Section."""
    validate_patch_dims(patch)
    return _convert(patch, "daspy.Section")


def to_dascore_patch(section: Any, original_patch: PatchType) -> PatchType:
    """Convert a DASPy Section to a DASCore Patch with original dim order."""
    patch = _convert(section, "dascore.Patch")
    # UniDAS returns a plain dascore.Patch; rebuild it as the input's subclass.
    if not isinstance(patch, type(original_patch)):
        patch = original_patch.update(
            data=patch.data, coords=patch.coords, attrs=patch.attrs
        )
    if patch.dims != original_patch.dims:
        patch = patch.transpose(*original_patch.dims)
    attrs = _merge_attrs(original_patch.attrs.model_dump(), patch.attrs.model_dump())
    patch = patch.update(attrs=attrs)
    return patch


def add_turning_point_coord(
    patch: PatchType, turning_channels: Any, coord_name: str = "turning_point"
) -> PatchType:
    """Return a patch with a boolean coordinate marking turning points."""
    axis = patch.get_axis("distance")
    distance_len = patch.shape[axis]
    channels = np.asarray(turning_channels, dtype=np.int64).ravel()
    if np.any((channels < 0) | (channels >= distance_len)):
        msg = "Turning point channel index is outside the distance dimension."
        raise ValueError(msg)
    mask = np.zeros(distance_len, dtype=np.bool_)
    mask[channels] = True
    return patch.update_coords(**{coord_name: ("distance", mask)})


def _merge_attrs(original_attrs: dict[str, Any], converted_attrs: dict[str, Any]):
    """Preserve original attrs while keeping meaningful converted attrs."""
    attrs = {
        key: value
        for key, value in original_attrs.items()
        if key not in {"coords", "history"}
    }
    for key, value in converted_attrs.items():
        if key in {"coords", "history"} or _is_empty_attr(value):
            continue
        attrs[key] = value
    return attrs


def _is_empty_attr(value: Any) -> bool:
    """Return True if a converted attr should not replace an original attr."""
    if value is None or value == "":
        return True
    if isinstance(value, tuple | list | dict | set):
        return not value
    return False
