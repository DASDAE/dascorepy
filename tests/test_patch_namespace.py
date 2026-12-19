"""Tests for the DASPy patch namespace conversion foundation."""

from typing import cast

import dascore as dc
import numpy as np
import pytest
from dascore.exceptions import PatchCoordinateError
from daspy import Section
from numpy.typing import NDArray

from dascorepy._conversion import (
    _merge_attrs,
    add_turning_point_coord,
    to_dascore_patch,
)


def _common_mode_patch() -> dc.Patch:
    """Create a small patch with a shared time-series component."""
    time = dc.to_datetime64("2020-01-01") + dc.to_timedelta64(np.arange(5))
    distance = np.arange(3)
    common = np.array([1.0, -2.0, 3.0, -4.0, 5.0])
    scale = np.array([[1.0], [2.0], [-1.0]])
    residual = np.array(
        [
            [0.0, 1.0, 0.0, -1.0, 0.0],
            [1.0, 0.0, -1.0, 0.0, 1.0],
            [-1.0, 0.5, 1.0, -0.5, -1.0],
        ]
    )
    data = scale * common + residual
    return dc.Patch(
        data=data,
        coords={"distance": distance, "time": time},
        dims=("distance", "time"),
        attrs={"tag": "common-mode-test"},
    )


def _patch_with_bad_channel() -> dc.Patch:
    """Create a patch with one intentionally low-energy channel."""
    time = dc.to_datetime64("2020-01-01") + dc.to_timedelta64(np.arange(100))
    distance = np.arange(12)
    samples = np.linspace(0, 2 * np.pi, len(time))
    waveform = np.sin(samples) + 0.3 * np.cos(3 * samples)
    scale = (1 + 0.2 * np.sin(distance))[:, None]
    scale[7] = 1e-4
    data = scale * waveform
    return dc.Patch(
        data=data,
        coords={"distance": distance, "time": time},
        dims=("distance", "time"),
        attrs={"tag": "channel-checking-test"},
    )


def _patch_with_waveform_turn() -> dc.Patch:
    """Create a patch with a waveform coherence break between channels."""
    time = dc.to_datetime64("2020-01-01") + dc.to_timedelta64(np.arange(100))
    distance = np.arange(12)
    waveform = np.sin(np.linspace(0, 4 * np.pi, len(time)))
    data = np.tile(waveform, (len(distance), 1))
    data[len(distance) // 2 :] *= -1
    return dc.Patch(
        data=data,
        coords={"distance": distance, "time": time},
        dims=("distance", "time"),
        attrs={"tag": "turning-points-test"},
    )


def _curvelet_noise_patch(seed: int = 0) -> dc.Patch:
    """Create a small noisy patch for curvelet denoising tests."""
    rng = np.random.default_rng(seed)
    time = dc.to_datetime64("2020-01-01") + dc.to_timedelta64(np.arange(32))
    distance = np.arange(16) * 2
    data = rng.normal(size=(len(distance), len(time)))
    return dc.Patch(
        data=data,
        coords={"distance": distance, "time": time},
        dims=("distance", "time"),
        attrs={"tag": f"curvelet-denoising-test-{seed}"},
    )


def _strain_patch(seed: int = 0, data_type: str = "strain") -> dc.Patch:
    """Create a small strain-like patch for conversion tests."""
    rng = np.random.default_rng(seed)
    time = dc.to_datetime64("2020-01-01") + dc.to_timedelta64(np.arange(32))
    distance = np.arange(16) * 2
    waveform = np.sin(np.linspace(0, 4 * np.pi, len(time)))
    data = (1 + 0.1 * np.sin(distance))[:, None] * waveform
    data = data + 0.05 * rng.normal(size=data.shape)
    return dc.Patch(
        data=data,
        coords={"distance": distance, "time": time},
        dims=("distance", "time"),
        attrs={"tag": "fk-rescaling-test", "data_type": data_type},
    )


def _curvelet_strain_patch(seed: int = 0, data_type: str = "strain") -> dc.Patch:
    """Create a larger strain-like patch for curvelet conversion tests."""
    rng = np.random.default_rng(seed)
    time = dc.to_datetime64("2020-01-01") + dc.to_timedelta64(np.arange(64))
    distance = np.arange(32) * 2
    waveform = np.sin(np.linspace(0, 6 * np.pi, len(time)))
    data = (1 + 0.1 * np.sin(distance))[:, None] * waveform
    data = data + 0.05 * rng.normal(size=data.shape)
    return dc.Patch(
        data=data,
        coords={"distance": distance, "time": time},
        dims=("distance", "time"),
        attrs={"tag": "curvelet-conversion-test", "data_type": data_type},
    )


def _slant_strain_patch(seed: int = 0, data_type: str = "strain") -> dc.Patch:
    """Create a strain-like patch for slant-stacking tests."""
    rng = np.random.default_rng(seed)
    time = dc.to_datetime64("2020-01-01") + np.arange(64) * np.timedelta64(
        50, "ms"
    )
    distance = np.arange(16) * 2
    waveform = np.sin(np.linspace(0, 6 * np.pi, len(time)))
    data = (1 + 0.1 * np.sin(distance))[:, None] * waveform
    data = data + 0.05 * rng.normal(size=data.shape)
    return dc.Patch(
        data=data,
        coords={"distance": distance, "time": time},
        dims=("distance", "time"),
        attrs={"tag": "slant-stacking-test", "data_type": data_type},
    )


def _turning_geometry() -> NDArray[np.float64]:
    """Return DASPy-style coordinates with a right-angle turn."""
    return np.array(
        [
            [0, 0],
            [1, 0],
            [2, 0],
            [3, 0],
            [3, 1],
            [3, 2],
            [3, 3],
            [4, 3],
            [5, 3],
        ],
        dtype=np.float64,
    )


def test_patch_namespace_is_available() -> None:
    patch = dc.get_example_patch()

    assert hasattr(patch, "daspy")


def test_to_section_returns_daspy_section() -> None:
    patch = dc.get_example_patch()

    section = patch.daspy.to_section()

    assert isinstance(section, Section)
    assert section.data.shape == patch.data.shape
    assert section.dx == patch.coords.get_coord("distance").step


def test_to_section_does_not_mutate_patch() -> None:
    patch = dc.get_example_patch()
    data = patch.data.copy()
    attrs = patch.attrs.model_dump()

    patch.daspy.to_section()

    assert np.array_equal(patch.data, data)
    assert patch.attrs.model_dump() == attrs


def test_to_section_requires_time_and_distance_dims() -> None:
    patch = dc.get_example_patch().rename_coords(distance="channel")

    with pytest.raises(ValueError, match="time and distance"):
        patch.daspy.to_section()


def test_to_dascore_patch_restores_original_dim_order() -> None:
    patch = dc.get_example_patch().transpose("time", "distance")
    section = patch.daspy.to_section()

    out = to_dascore_patch(section, patch)

    assert out.dims == patch.dims
    assert out.shape == patch.shape


class _SubPatch(dc.Patch):
    """A subclass, as a package building on DASCore would make one."""


def _sub_patch() -> _SubPatch:
    """Create the common-mode patch as a dascore.Patch subclass."""
    patch = _common_mode_patch()
    return _SubPatch(
        data=patch.data, coords=patch.coords, dims=patch.dims, attrs=patch.attrs
    )


def test_to_dascore_patch_keeps_original_class() -> None:
    plain = _common_mode_patch()
    section = plain.daspy.to_section()
    section.common_mode_noise_removal()

    out = to_dascore_patch(section, _sub_patch())

    assert type(out) is _SubPatch
    assert to_dascore_patch(section, plain).equals(out, only_required_attrs=False)


def test_round_trip_keeps_original_class() -> None:
    patch = _sub_patch()
    try:
        patch.daspy.to_section()
    except ValueError as error:
        if "No conversion path" not in str(error):
            raise
        pytest.skip("The installed unidas does not convert Patch subclasses.")

    out = patch.daspy.common_mode_noise_removal()

    assert type(out) is _SubPatch


def test_merge_attrs_ignores_empty_collections() -> None:
    attrs = _merge_attrs({"tag": "original"}, {"tag": [], "network": "daspy"})

    assert attrs["tag"] == "original"
    assert attrs["network"] == "daspy"


def test_common_mode_noise_removal_returns_new_patch() -> None:
    patch = _common_mode_patch()

    out = patch.daspy.common_mode_noise_removal()

    assert isinstance(out, dc.Patch)
    assert out is not patch
    assert out.dims == patch.dims
    assert out.shape == patch.shape


def test_common_mode_noise_removal_does_not_mutate_patch() -> None:
    patch = _common_mode_patch()
    patch_data = cast(NDArray[np.float64], patch.data)
    data = patch_data.copy()
    attrs = patch.attrs.model_dump()

    patch.daspy.common_mode_noise_removal()

    assert np.array_equal(patch_data, data)
    assert patch.attrs.model_dump() == attrs


def test_common_mode_noise_removal_preserves_attrs() -> None:
    patch = _common_mode_patch()

    out = patch.daspy.common_mode_noise_removal()

    assert out.attrs.tag == patch.attrs.tag


def test_common_mode_noise_removal_reduces_common_projection() -> None:
    patch = _common_mode_patch()
    patch_data = cast(NDArray[np.float64], patch.data)
    common = np.median(patch_data, axis=0)
    before = np.linalg.norm(patch_data @ common)

    out = patch.daspy.common_mode_noise_removal()
    out_data = cast(NDArray[np.float64], out.data)
    after = np.linalg.norm(out_data @ common)

    assert after < before


def test_channel_checking_returns_good_and_bad_channels() -> None:
    patch = _patch_with_bad_channel()

    good, bad = patch.daspy.channel_checking(
        use=False, deg=1, thresh=1, continuity=False
    )

    assert 7 in bad
    assert 7 not in good


def test_channel_checking_does_not_mutate_patch() -> None:
    patch = _patch_with_bad_channel()
    patch_data = cast(NDArray[np.float64], patch.data)
    data = patch_data.copy()
    attrs = patch.attrs.model_dump()

    patch.daspy.channel_checking(use=False, deg=1, thresh=1, continuity=False)

    assert np.array_equal(patch_data, data)
    assert patch.attrs.model_dump() == attrs


def test_channel_checking_use_returns_new_patch_with_good_channels() -> None:
    patch = _patch_with_bad_channel()
    good, _ = patch.daspy.channel_checking(
        use=False, deg=1, thresh=1, continuity=False
    )

    out = patch.daspy.channel_checking(use=True, deg=1, thresh=1, continuity=False)

    assert isinstance(out, dc.Patch)
    assert out is not patch
    assert out.dims == patch.dims
    assert out.shape[patch.get_axis("distance")] == len(good)
    assert out.attrs.tag == patch.attrs.tag


def test_channel_checking_use_preserves_original_dim_order() -> None:
    patch = _patch_with_bad_channel().transpose("time", "distance")

    out = patch.daspy.channel_checking(use=True, deg=1, thresh=1, continuity=False)

    assert isinstance(out, dc.Patch)
    assert out.dims == patch.dims


def test_turning_points_waveform_returns_patch_with_boolean_coord() -> None:
    patch = _patch_with_waveform_turn()

    out = patch.daspy.turning_points(data_type="waveform", thresh=1)

    mask = out.get_array("turning_point")
    assert isinstance(out, dc.Patch)
    assert out is not patch
    assert out.dims == patch.dims
    assert out.shape == patch.shape
    assert mask.dtype == np.bool_
    assert mask.shape == patch.coord_shapes["distance"]
    assert mask[5]


def test_turning_points_coordinate_returns_patch_with_boolean_coord() -> None:
    patch = _patch_with_waveform_turn().select(distance=(0, 9), samples=True)

    out = patch.daspy.turning_points(
        data_type="coordinate", data=_turning_geometry(), channel_gap=1, thresh=5
    )

    mask = out.get_array("turning_point")
    assert mask.dtype == np.bool_
    assert mask.shape == patch.coord_shapes["distance"]
    assert mask[3]


def test_turning_points_does_not_mutate_patch() -> None:
    patch = _patch_with_waveform_turn()
    patch_data = cast(NDArray[np.float64], patch.data)
    data = patch_data.copy()
    attrs = patch.attrs.model_dump()

    patch.daspy.turning_points(data_type="waveform", thresh=1)

    assert "turning_point" not in patch.coords
    assert np.array_equal(patch_data, data)
    assert patch.attrs.model_dump() == attrs


def test_turning_points_preserves_original_dim_order() -> None:
    patch = _patch_with_waveform_turn().transpose("time", "distance")

    out = patch.daspy.turning_points(data_type="waveform", thresh=1)

    assert isinstance(out, dc.Patch)
    assert out.dims == patch.dims


def test_turning_points_requires_time_and_distance_dims() -> None:
    patch = _patch_with_waveform_turn().rename_coords(distance="channel")

    with pytest.raises(ValueError, match="time and distance"):
        patch.daspy.turning_points(data_type="waveform", thresh=1)


def test_turning_point_coord_rejects_out_of_range_channels() -> None:
    patch = _patch_with_waveform_turn()

    with pytest.raises(ValueError, match="outside the distance"):
        add_turning_point_coord(patch, [patch.coord_shapes["distance"]])


def test_curvelet_denoising_returns_new_patch() -> None:
    patch = _curvelet_noise_patch()

    out = patch.daspy.curvelet_denoising(
        padding=None, scale_count=3, angle_count=8
    )

    assert isinstance(out, dc.Patch)
    assert out is not patch
    assert out.dims == patch.dims
    assert out.shape == patch.shape
    assert out.attrs.tag == patch.attrs.tag


def test_curvelet_denoising_does_not_mutate_patch() -> None:
    patch = _curvelet_noise_patch()
    patch_data = cast(NDArray[np.float64], patch.data)
    data = patch_data.copy()
    attrs = patch.attrs.model_dump()

    patch.daspy.curvelet_denoising(padding=None, scale_count=3, angle_count=8)

    assert np.array_equal(patch_data, data)
    assert patch.attrs.model_dump() == attrs


def test_curvelet_denoising_does_not_mutate_noise_patch() -> None:
    patch = _curvelet_noise_patch()
    noise = _curvelet_noise_patch(seed=1)
    noise_data = cast(NDArray[np.float64], noise.data)
    data = noise_data.copy()
    attrs = noise.attrs.model_dump()

    patch.daspy.curvelet_denoising(
        noise=noise, padding=None, scale_count=3, angle_count=8
    )

    assert np.array_equal(noise_data, data)
    assert noise.attrs.model_dump() == attrs


def test_curvelet_denoising_preserves_original_dim_order() -> None:
    patch = _curvelet_noise_patch().transpose("time", "distance")

    out = patch.daspy.curvelet_denoising(
        padding=None, scale_count=3, angle_count=8
    )

    assert isinstance(out, dc.Patch)
    assert out.dims == patch.dims


def test_curvelet_denoising_requires_time_and_distance_dims() -> None:
    patch = _curvelet_noise_patch().rename_coords(distance="channel")

    with pytest.raises(PatchCoordinateError, match="missing required"):
        patch.daspy.curvelet_denoising(padding=None, scale_count=3, angle_count=8)


def test_curvelet_denoising_reduces_noise() -> None:
    patch = _curvelet_noise_patch()
    patch_data = cast(NDArray[np.float64], patch.data)

    out = patch.daspy.curvelet_denoising(
        padding=None, scale_count=3, angle_count=8
    )
    out_data = cast(NDArray[np.float64], out.data)

    assert np.std(out_data) < np.std(patch_data)


def test_curvelet_denoising_accepts_hard_threshold() -> None:
    patch = _curvelet_noise_patch()

    out = patch.daspy.curvelet_denoising(
        threshold="hard", padding=None, scale_count=3, angle_count=8
    )

    assert isinstance(out, dc.Patch)
    assert out.shape == patch.shape


def test_curvelet_denoising_rejects_invalid_threshold() -> None:
    patch = _curvelet_noise_patch()

    with pytest.raises(ValueError):
        patch.daspy.curvelet_denoising(
            threshold="median", padding=None, scale_count=3, angle_count=8
        )


def test_curvelet_denoising_rejects_invalid_finest() -> None:
    patch = _curvelet_noise_patch()

    with pytest.raises(ValueError):
        patch.daspy.curvelet_denoising(
            finest="pixel", padding=None, scale_count=3, angle_count=8
        )


def test_curvelet_windowing_retain_returns_new_patch() -> None:
    patch = _curvelet_noise_patch()

    out = patch.daspy.curvelet_windowing(
        velocity_range=(0.2, 10), padding=None, scale_count=3, angle_count=8
    )

    assert isinstance(out, dc.Patch)
    assert out is not patch
    assert out.dims == patch.dims
    assert out.shape == patch.shape
    assert out.attrs.tag == patch.attrs.tag


def test_curvelet_windowing_remove_returns_new_patch() -> None:
    patch = _curvelet_noise_patch()

    out = patch.daspy.curvelet_windowing(
        velocity_range=(0.2, 10),
        mode="remove",
        padding=None,
        scale_count=3,
        angle_count=8,
    )

    assert isinstance(out, dc.Patch)
    assert out.dims == patch.dims
    assert out.shape == patch.shape


def test_curvelet_windowing_does_not_mutate_patch() -> None:
    patch = _curvelet_noise_patch()
    patch_data = cast(NDArray[np.float64], patch.data)
    data = patch_data.copy()
    attrs = patch.attrs.model_dump()

    patch.daspy.curvelet_windowing(
        velocity_range=(0.2, 10), padding=None, scale_count=3, angle_count=8
    )

    assert np.array_equal(patch_data, data)
    assert patch.attrs.model_dump() == attrs


def test_curvelet_windowing_preserves_original_dim_order() -> None:
    patch = _curvelet_noise_patch().transpose("time", "distance")

    out = patch.daspy.curvelet_windowing(
        velocity_range=(0.2, 10), padding=None, scale_count=3, angle_count=8
    )

    assert isinstance(out, dc.Patch)
    assert out.dims == patch.dims


def test_curvelet_windowing_requires_time_and_distance_dims() -> None:
    patch = _curvelet_noise_patch().rename_coords(distance="channel")

    with pytest.raises(PatchCoordinateError, match="missing required"):
        patch.daspy.curvelet_windowing(
            velocity_range=(0.2, 10), padding=None, scale_count=3, angle_count=8
        )


def test_curvelet_windowing_rejects_invalid_velocity_range() -> None:
    patch = _curvelet_noise_patch()

    with pytest.raises(ValueError, match="velocity_range"):
        patch.daspy.curvelet_windowing(
            velocity_range=(10, 0.2), padding=None, scale_count=3, angle_count=8
        )


def test_curvelet_windowing_rejects_invalid_direction() -> None:
    patch = _curvelet_noise_patch()

    with pytest.raises(ValueError):
        patch.daspy.curvelet_windowing(
            direction="up", padding=None, scale_count=3, angle_count=8
        )


def test_curvelet_windowing_rejects_invalid_mode() -> None:
    patch = _curvelet_noise_patch()

    with pytest.raises(ValueError):
        patch.daspy.curvelet_windowing(
            mode="split", padding=None, scale_count=3, angle_count=8
        )


def test_curvelet_windowing_rejects_invalid_finest() -> None:
    patch = _curvelet_noise_patch()

    with pytest.raises(ValueError):
        patch.daspy.curvelet_windowing(
            finest="pixel", padding=None, scale_count=3, angle_count=8
        )


def test_curvelet_windowing_decompose_returns_component_dimension() -> None:
    patch = _curvelet_noise_patch()

    out = patch.daspy.curvelet_windowing(
        velocity_range=(0.2, 10),
        mode="decompose",
        padding=None,
        scale_count=3,
        angle_count=8,
    )

    component = out.get_array("curvelet_component")
    assert isinstance(out, dc.Patch)
    assert out.dims == (*patch.dims, "curvelet_component")
    assert out.shape == (*patch.shape, 2)
    assert np.array_equal(component, np.array([0, 1]))


def test_curvelet_windowing_decompose_components_are_finite_and_distinct() -> None:
    patch = _curvelet_noise_patch()

    out = patch.daspy.curvelet_windowing(
        velocity_range=(0.2, 10),
        mode="decompose",
        padding=None,
        scale_count=3,
        angle_count=8,
    )
    data = cast(NDArray[np.float64], out.data)

    assert np.isfinite(data).all()
    assert not np.allclose(data[..., 0], data[..., 1])


def test_fk_rescaling_returns_new_patch() -> None:
    patch = _strain_patch()

    out = patch.daspy.fk_rescaling(
        padding=None, taper_fraction=0, min_wavenumber=0, max_velocity=(10, 20)
    )

    assert isinstance(out, dc.Patch)
    assert out is not patch
    assert out.dims == patch.dims
    assert out.shape == patch.shape
    assert out.attrs.tag == patch.attrs.tag


def test_fk_rescaling_does_not_mutate_patch() -> None:
    patch = _strain_patch()
    patch_data = cast(NDArray[np.float64], patch.data)
    data = patch_data.copy()
    attrs = patch.attrs.model_dump()

    patch.daspy.fk_rescaling(
        padding=None, taper_fraction=0, min_wavenumber=0, max_velocity=(10, 20)
    )

    assert np.array_equal(patch_data, data)
    assert patch.attrs.model_dump() == attrs


def test_fk_rescaling_preserves_original_dim_order() -> None:
    patch = _strain_patch().transpose("time", "distance")

    out = patch.daspy.fk_rescaling(
        padding=None, taper_fraction=0, min_wavenumber=0, max_velocity=(10, 20)
    )

    assert isinstance(out, dc.Patch)
    assert out.dims == patch.dims


def test_fk_rescaling_requires_time_and_distance_dims() -> None:
    patch = _strain_patch().rename_coords(distance="channel")

    with pytest.raises(PatchCoordinateError, match="missing required"):
        patch.daspy.fk_rescaling(
            padding=None, taper_fraction=0, min_wavenumber=0, max_velocity=(10, 20)
        )


def test_fk_rescaling_returns_finite_converted_data() -> None:
    patch = _strain_patch()
    patch_data = cast(NDArray[np.float64], patch.data)

    out = patch.daspy.fk_rescaling(
        padding=None, taper_fraction=0, min_wavenumber=0, max_velocity=(10, 20)
    )
    out_data = cast(NDArray[np.float64], out.data)

    assert np.isfinite(out_data).all()
    assert not np.allclose(out_data, patch_data)


def test_fk_rescaling_updates_strain_data_type_to_velocity() -> None:
    patch = _strain_patch(data_type="strain")

    out = patch.daspy.fk_rescaling(
        padding=None, taper_fraction=0, min_wavenumber=0, max_velocity=(10, 20)
    )

    assert out.attrs.data_type == "velocity"


def test_fk_rescaling_updates_strain_rate_data_type_to_acceleration() -> None:
    patch = _strain_patch(data_type="strain rate")

    out = patch.daspy.fk_rescaling(
        padding=None, taper_fraction=0, min_wavenumber=0, max_velocity=(10, 20)
    )

    assert out.attrs.data_type == "acceleration"


def test_fk_rescaling_uses_turning_point_coord() -> None:
    patch = add_turning_point_coord(_strain_patch(), [8])

    auto = patch.daspy.fk_rescaling(
        padding=None, taper_fraction=0, min_wavenumber=0, max_velocity=(10, 20)
    )
    explicit = patch.daspy.fk_rescaling(
        turning_points=[8],
        padding=None,
        taper_fraction=0,
        min_wavenumber=0,
        max_velocity=(10, 20),
    )
    disabled = patch.daspy.fk_rescaling(
        use_turning_point_coord=False,
        padding=None,
        taper_fraction=0,
        min_wavenumber=0,
        max_velocity=(10, 20),
    )

    assert np.allclose(auto.data, explicit.data)
    assert not np.allclose(auto.data, disabled.data)


def test_fk_rescaling_explicit_turning_points_override_coord() -> None:
    patch = add_turning_point_coord(_strain_patch(), [4])

    out = patch.daspy.fk_rescaling(
        turning_points=[8],
        padding=None,
        taper_fraction=0,
        min_wavenumber=0,
        max_velocity=(10, 20),
    )
    expected = _strain_patch().daspy.fk_rescaling(
        turning_points=[8],
        padding=None,
        taper_fraction=0,
        min_wavenumber=0,
        max_velocity=(10, 20),
    )

    assert np.allclose(out.data, expected.data)


def test_curvelet_conversion_returns_new_patch() -> None:
    patch = _curvelet_strain_patch()

    out = patch.daspy.curvelet_conversion(
        padding=None, scale_count=3, angle_count=8
    )

    assert isinstance(out, dc.Patch)
    assert out is not patch
    assert out.dims == patch.dims
    assert out.shape == patch.shape
    assert out.attrs.tag == patch.attrs.tag


def test_curvelet_conversion_does_not_mutate_patch() -> None:
    patch = _curvelet_strain_patch()
    patch_data = cast(NDArray[np.float64], patch.data)
    data = patch_data.copy()
    attrs = patch.attrs.model_dump()

    patch.daspy.curvelet_conversion(padding=None, scale_count=3, angle_count=8)

    assert np.array_equal(patch_data, data)
    assert patch.attrs.model_dump() == attrs


def test_curvelet_conversion_preserves_original_dim_order() -> None:
    patch = _curvelet_strain_patch().transpose("time", "distance")

    out = patch.daspy.curvelet_conversion(
        padding=None, scale_count=3, angle_count=8
    )

    assert isinstance(out, dc.Patch)
    assert out.dims == patch.dims


def test_curvelet_conversion_requires_time_and_distance_dims() -> None:
    patch = _curvelet_strain_patch().rename_coords(distance="channel")

    with pytest.raises(PatchCoordinateError, match="missing required"):
        patch.daspy.curvelet_conversion(
            padding=None, scale_count=3, angle_count=8
        )


def test_curvelet_conversion_returns_finite_converted_data() -> None:
    patch = _curvelet_strain_patch()
    patch_data = cast(NDArray[np.float64], patch.data)

    out = patch.daspy.curvelet_conversion(
        padding=None, scale_count=3, angle_count=8
    )
    out_data = cast(NDArray[np.float64], out.data)

    assert np.isfinite(out_data).all()
    assert not np.allclose(out_data, patch_data)


def test_curvelet_conversion_updates_strain_data_type_to_velocity() -> None:
    patch = _curvelet_strain_patch(data_type="strain")

    out = patch.daspy.curvelet_conversion(
        padding=None, scale_count=3, angle_count=8
    )

    assert out.attrs.data_type == "velocity"


def test_curvelet_conversion_updates_strain_rate_data_type_to_acceleration() -> None:
    patch = _curvelet_strain_patch(data_type="strain rate")

    out = patch.daspy.curvelet_conversion(
        padding=None, scale_count=3, angle_count=8
    )

    assert out.attrs.data_type == "acceleration"


def test_curvelet_conversion_uses_turning_point_coord() -> None:
    patch = add_turning_point_coord(_curvelet_strain_patch(), [16])

    auto = patch.daspy.curvelet_conversion(
        padding=None, scale_count=3, angle_count=8
    )
    explicit = patch.daspy.curvelet_conversion(
        turning_points=[16],
        padding=None,
        scale_count=3,
        angle_count=8,
    )
    disabled = patch.daspy.curvelet_conversion(
        use_turning_point_coord=False,
        padding=None,
        scale_count=3,
        angle_count=8,
    )

    assert np.allclose(auto.data, explicit.data)
    assert not np.allclose(auto.data, disabled.data)


def test_curvelet_conversion_explicit_turning_points_override_coord() -> None:
    patch = add_turning_point_coord(_curvelet_strain_patch(), [8])

    out = patch.daspy.curvelet_conversion(
        turning_points=[16],
        padding=None,
        scale_count=3,
        angle_count=8,
    )
    expected = _curvelet_strain_patch().daspy.curvelet_conversion(
        turning_points=[16],
        padding=None,
        scale_count=3,
        angle_count=8,
    )

    assert np.allclose(out.data, expected.data)


def test_slant_stacking_returns_new_patch() -> None:
    patch = _slant_strain_patch()

    out = patch.daspy.slant_stacking(
        window_channels=2,
        slowness_step=0.001,
        frequency_range=(0.5, 5),
    )

    assert isinstance(out, dc.Patch)
    assert out is not patch
    assert out.dims == patch.dims
    assert out.shape == patch.shape
    assert out.attrs.tag == patch.attrs.tag


def test_slant_stacking_does_not_mutate_patch() -> None:
    patch = _slant_strain_patch()
    patch_data = cast(NDArray[np.float64], patch.data)
    data = patch_data.copy()
    attrs = patch.attrs.model_dump()

    patch.daspy.slant_stacking(
        window_channels=2,
        slowness_step=0.001,
        frequency_range=(0.5, 5),
    )

    assert np.array_equal(patch_data, data)
    assert patch.attrs.model_dump() == attrs


def test_slant_stacking_preserves_original_dim_order() -> None:
    patch = _slant_strain_patch().transpose("time", "distance")

    out = patch.daspy.slant_stacking(
        window_channels=2,
        slowness_step=0.001,
        frequency_range=(0.5, 5),
    )

    assert isinstance(out, dc.Patch)
    assert out.dims == patch.dims


def test_slant_stacking_requires_time_and_distance_dims() -> None:
    patch = _slant_strain_patch().rename_coords(distance="channel")

    with pytest.raises(PatchCoordinateError, match="missing required"):
        patch.daspy.slant_stacking(
            window_channels=2,
            slowness_step=0.001,
            frequency_range=(0.5, 5),
        )


def test_slant_stacking_returns_finite_converted_data() -> None:
    patch = _slant_strain_patch()
    patch_data = cast(NDArray[np.float64], patch.data)

    out = patch.daspy.slant_stacking(
        window_channels=2,
        slowness_step=0.001,
        frequency_range=(0.5, 5),
    )
    out_data = cast(NDArray[np.float64], out.data)

    assert np.isfinite(out_data).all()
    assert not np.allclose(out_data, patch_data)


def test_slant_stacking_updates_strain_data_type_to_velocity() -> None:
    patch = _slant_strain_patch(data_type="strain")

    out = patch.daspy.slant_stacking(
        window_channels=2,
        slowness_step=0.001,
        frequency_range=(0.5, 5),
    )

    assert out.attrs.data_type == "velocity"


def test_slant_stacking_updates_strain_rate_data_type_to_acceleration() -> None:
    patch = _slant_strain_patch(data_type="strain rate")

    out = patch.daspy.slant_stacking(
        window_channels=2,
        slowness_step=0.001,
        frequency_range=(0.5, 5),
    )

    assert out.attrs.data_type == "acceleration"


def test_slant_stacking_distance_range_reduces_distance_dimension() -> None:
    patch = _slant_strain_patch()

    out = patch.daspy.slant_stacking(
        distance_range=(8, 12),
        window_channels=2,
        slowness_step=0.001,
        frequency_range=(0.5, 5),
    )

    assert out.dims == patch.dims
    assert out.shape == (3, patch.shape[patch.get_axis("time")])
    assert np.array_equal(out.get_array("distance"), np.array([8, 10, 12]))


def test_slant_stacking_uses_turning_point_coord() -> None:
    patch = add_turning_point_coord(_slant_strain_patch(), [8])

    auto = patch.daspy.slant_stacking(
        window_channels=2,
        slowness_step=0.001,
        frequency_range=(0.5, 5),
    )
    explicit = patch.daspy.slant_stacking(
        turning_points=[8],
        window_channels=2,
        slowness_step=0.001,
        frequency_range=(0.5, 5),
    )
    disabled = patch.daspy.slant_stacking(
        use_turning_point_coord=False,
        window_channels=2,
        slowness_step=0.001,
        frequency_range=(0.5, 5),
    )

    assert np.allclose(auto.data, explicit.data)
    assert not np.allclose(auto.data, disabled.data)


def test_slant_stacking_explicit_turning_points_override_coord() -> None:
    patch = add_turning_point_coord(_slant_strain_patch(), [4])

    out = patch.daspy.slant_stacking(
        turning_points=[8],
        window_channels=2,
        slowness_step=0.001,
        frequency_range=(0.5, 5),
    )
    expected = _slant_strain_patch().daspy.slant_stacking(
        turning_points=[8],
        window_channels=2,
        slowness_step=0.001,
        frequency_range=(0.5, 5),
    )

    assert np.allclose(out.data, expected.data)


def test_slant_stacking_rejects_invalid_frequency_range() -> None:
    patch = _slant_strain_patch()

    with pytest.raises(ValueError, match="frequency_range"):
        patch.daspy.slant_stacking(frequency_range=(5, 0.5))
