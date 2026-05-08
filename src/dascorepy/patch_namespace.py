"""Patch namespace extension module for the generated DASCore package."""

from collections.abc import Sequence
from typing import Any, Literal

import dascore as dc
import numpy as np
from dascore.constants import PatchType
from dascore.utils.namespace import PatchNameSpace

from ._conversion import add_turning_point_coord, to_dascore_patch, to_daspy_section


class DaspyPatchNamespace(PatchNameSpace):
    """Patch namespace methods for dascorepy."""

    name = "daspy"

    @dc.patch_function()
    def to_section(patch: PatchType):
        """
        Convert a DASCore patch to a DASPy Section.

        Returns
        -------
        daspy.Section
            A DASPy section containing the patch data and coordinates.

        Raises
        ------
        ValueError
            If the patch does not have both ``time`` and ``distance``
            dimensions.

        See Also
        --------
        daspy.Section.common_mode_noise_removal :
            DASPy method wrapped by this namespace method.
            https://daspy-tutorial.readthedocs.io/en/latest/Denoising.html

        Examples
        --------
        >>> import dascore as dc
        >>> patch = dc.get_example_patch().select(
        ...     distance=(0, 31),
        ...     time=(0, 64),
        ...     samples=True,
        ... )
        >>> section = patch.daspy.to_section()
        >>> section.data.shape == patch.data.shape
        True
        """
        return to_daspy_section(patch)

    @dc.patch_function()
    def common_mode_noise_removal(patch: PatchType) -> PatchType:
        """
        Remove common-mode noise with DASPy.

        Common-mode noise is estimated and removed with DASPy's
        ``Section.common_mode_noise_removal`` method. The input patch is not
        mutated.

        Returns
        -------
        dascore.Patch
            A new patch with common-mode noise removed.

        Raises
        ------
        ValueError
            If the patch does not have both ``time`` and ``distance``
            dimensions.

        Examples
        --------
        >>> import dascore as dc
        >>> patch = dc.get_example_patch().select(
        ...     distance=(0, 31),
        ...     time=(0, 64),
        ...     samples=True,
        ... )
        >>> denoised = patch.daspy.common_mode_noise_removal()
        >>> denoised.dims == patch.dims
        True
        >>> denoised is patch
        False

        Plot the event before and after common-mode noise removal.

        ```{python}
        #| label: fig-common-mode-noise-removal
        #| fig-cap: "Common-mode noise removal on a local example patch."
        #| warning: false

        import dascore as dc
        import matplotlib.pyplot as plt
        import numpy as np

        patch = dc.get_example_patch().select(
            distance=(0, 61),
            time=(0, 256),
            samples=True,
        )
        denoised = patch.daspy.common_mode_noise_removal()

        fig, axes = plt.subplots(1, 2, figsize=(9, 3), sharex=True, sharey=True)
        for ax, data, title in zip(
            axes,
            [patch.data, denoised.data],
            ["Original", "DASPy common-mode removed"],
            strict=True,
        ):
            image = ax.imshow(
                np.asarray(data),
                aspect="auto",
                origin="lower",
                cmap="seismic",
            )
            ax.set_title(title)
            ax.set_xlabel("time sample")
        axes[0].set_ylabel("distance sample")
        fig.colorbar(image, ax=axes, shrink=0.8, label="amplitude")
        ```
        """
        section = to_daspy_section(patch)
        section.common_mode_noise_removal()
        return to_dascore_patch(section, patch)

    @dc.patch_function()
    def channel_checking(
        patch: PatchType, use: bool = False, **kwargs: Any
    ) -> PatchType | tuple[Any, Any]:
        """
        Detect bad channels with DASPy.

        DASPy estimates channel quality from per-channel energy. By default,
        this method returns the good and bad channel numbers reported by DASPy.
        If ``use=True``, only good channels are retained and a new DASCore patch
        is returned. The input patch is not mutated.

        Parameters
        ----------
        use
            If ``False``, return ``(good_channels, bad_channels)``. If
            ``True``, return a new patch containing only good channels.
        **kwargs
            Keyword arguments forwarded to DASPy. Supported DASPy options
            include ``deg``, ``thresh``, ``continuity``, ``adjacent``,
            ``toleration``, ``mode``, and ``verbose``.

        Returns
        -------
        dascore.Patch or tuple
            A new patch if ``use=True``; otherwise ``(good_channels,
            bad_channels)``.

        Raises
        ------
        dascore.exceptions.PatchCoordinateError
            If the patch does not have both ``time`` and ``distance``
            dimensions.

        See Also
        --------
        daspy.Section.channel_checking :
            DASPy method wrapped by this namespace method.
            https://daspy-tutorial.readthedocs.io/en/latest/Channel%20Analysis.html

        Examples
        --------
        >>> import dascore as dc
        >>> patch = dc.get_example_patch().select(
        ...     distance=(0, 31),
        ...     time=(0, 64),
        ...     samples=True,
        ... )
        >>> good, bad = patch.daspy.channel_checking(use=False)
        >>> kept = patch.daspy.channel_checking(use=True)
        >>> kept.dims == patch.dims
        True

        Plot per-channel energy and mark bad channels.

        ```{python}
        #| label: fig-channel-checking
        #| fig-cap: "Channel energy used by DASPy channel checking."
        #| warning: false

        import dascore as dc
        import matplotlib.pyplot as plt
        import numpy as np

        patch = dc.get_example_patch().select(
            distance=(0, 31),
            time=(0, 256),
            samples=True,
        )
        good, bad = patch.daspy.channel_checking(use=False)
        distance = patch.get_array("distance")
        energy = np.sum(np.asarray(patch.data) ** 2, axis=patch.get_axis("time"))

        fig, ax = plt.subplots(figsize=(7, 3))
        ax.plot(distance, energy, color="0.25", label="channel energy")
        if len(bad):
            bad_mask = np.isin(distance, bad)
            ax.scatter(distance[bad_mask], energy[bad_mask], color="tab:red", label="bad")
        ax.set_xlabel("distance")
        ax.set_ylabel("energy")
        ax.legend()
        ```
        """
        section = to_daspy_section(patch)
        out = section.channel_checking(use=use, **kwargs)
        if use:
            return to_dascore_patch(out, patch)
        return out

    @dc.patch_function()
    def turning_points(
        patch: PatchType, data_type: str = "default", **kwargs: Any
    ) -> PatchType:
        """
        Mark DASPy turning points as a boolean coordinate.

        DASPy detects turning points from cable geometry or waveform coherence.
        This method returns a new DASCore patch with a boolean
        ``turning_point`` coordinate associated with ``distance``. The input
        patch is not mutated.

        Parameters
        ----------
        data_type
            DASPy turning-point input type. ``"default"`` uses DASPy's default
            behavior; ``"waveform"`` uses waveform coherence; ``"coordinate"``
            uses explicit geometry passed with ``data``.
        **kwargs
            Keyword arguments forwarded to DASPy. Supported DASPy options
            include ``data``, ``thresh``, ``depth_info``, and ``channel_gap``.

        Returns
        -------
        dascore.Patch
            A new patch with a boolean ``turning_point`` coordinate along
            ``distance``.

        Raises
        ------
        ValueError
            If the patch does not have both ``time`` and ``distance``
            dimensions, or if DASPy returns a channel outside the distance
            dimension.

        See Also
        --------
        daspy.Section.turning_points :
            DASPy method wrapped by this namespace method.
            https://daspy-tutorial.readthedocs.io/en/latest/Channel%20Analysis.html

        Examples
        --------
        >>> import dascore as dc
        >>> import numpy as np
        >>> patch = dc.get_example_patch().select(
        ...     distance=(0, 31),
        ...     time=(0, 64),
        ...     samples=True,
        ... )
        >>> geometry = np.array(
        ...     [
        ...         [0, 0],
        ...         [1, 0],
        ...         [2, 0],
        ...         [3, 0],
        ...         [3, 1],
        ...         [3, 2],
        ...         [3, 3],
        ...         [4, 3],
        ...         [5, 3],
        ...     ],
        ...     dtype=float,
        ... )
        >>> out = patch.daspy.turning_points(
        ...     data_type="coordinate",
        ...     data=geometry,
        ...     channel_gap=1,
        ...     thresh=5,
        ... )
        >>> "turning_point" in out.coords
        True
        """
        section = to_daspy_section(patch)
        turning_channels = section.turning_points(data_type=data_type, **kwargs)
        return add_turning_point_coord(patch, turning_channels)

    @dc.patch_function(required_dims=("distance", "time"), validate_call=True)
    def curvelet_denoising(
        patch: PatchType,
        noise: PatchType | Any | None = None,
        *,
        threshold: Literal["soft", "hard"] = "soft",
        noise_percentile: float = 95,
        knee_factor: float = 0.2,
        padding: float | Sequence[float] | None = 0.3,
        scale_count: int | None = None,
        angle_count: int = 16,
        finest: Literal["wavelet", "curvelet"] = "wavelet",
    ) -> PatchType:
        """
        Remove stochastic noise with DASPy curvelet denoising.

        This method wraps DASPy's curvelet denoising in a DASCore-oriented API.
        It uses DASPy's stochastic denoising mode and returns a new patch. The
        input patch is not mutated.

        Parameters
        ----------
        noise
            Optional reference noise record. DASCore patches are converted to
            DASPy sections before being forwarded. NumPy arrays and DASPy
            sections are passed through unchanged.
        threshold
            Thresholding method for curvelet coefficients. ``"soft"`` applies
            soft thresholding and ``"hard"`` applies hard thresholding.
        noise_percentile
            Percentile of reference-noise curvelet coefficients used as the
            threshold when ``noise`` is provided.
        knee_factor
            Multiplication factor used to estimate thresholds when ``noise`` is
            not provided. Smaller values are more conservative.
        padding
            Padding percentage before the transform. A scalar applies to all
            dimensions, a sequence applies per dimension, and ``None`` disables
            padding.
        scale_count
            Number of curvelet scales including the coarsest wavelet level. If
            ``None``, DASPy chooses the value.
        angle_count
            Number of angles at the second-coarsest level. DASPy requires a
            minimum of 8 and a multiple of 4.
        finest
            Representation at the finest scale. ``"wavelet"`` is faster;
            ``"curvelet"`` is more precise.

        Returns
        -------
        dascore.Patch
            A new patch with stochastic noise reduced.

        Raises
        ------
        dascore.exceptions.PatchCoordinateError
            If the patch does not have both ``time`` and ``distance``
            dimensions.
        pydantic.ValidationError
            If an option with a constrained value, such as ``threshold`` or
            ``finest``, is invalid.

        See Also
        --------
        daspy.Section.curvelet_denoising :
            DASPy method wrapped by this namespace method.
            https://daspy-tutorial.readthedocs.io/en/latest/Denoising.html

        Examples
        --------
        >>> import dascore as dc
        >>> patch = dc.get_example_patch().select(
        ...     distance=(0, 31),
        ...     time=(0, 64),
        ...     samples=True,
        ... )
        >>> out = patch.daspy.curvelet_denoising(
        ...     padding=None,
        ...     scale_count=3,
        ...     angle_count=8,
        ... )
        >>> out.dims == patch.dims
        True
        >>> out is patch
        False

        DASPy's tutorial demonstrates curvelet denoising with an event window
        and a separate reference-noise window. This example follows that
        pattern with a reproducible noise record added to a local example
        patch.

        ```{python}
        #| label: fig-curvelet-denoising
        #| fig-cap: "Reference-noise curvelet denoising on a local example patch."
        #| warning: false

        import dascore as dc
        import matplotlib.pyplot as plt
        import numpy as np

        patch = dc.get_example_patch().select(
            distance=(0, 31),
            time=(0, 64),
            samples=True,
        )
        rng = np.random.default_rng(0)
        noise_scale = 0.25 * np.percentile(np.abs(patch.data), 95)
        noise = rng.normal(0, noise_scale, size=patch.shape)
        noisy = patch.new(data=np.asarray(patch.data) + noise)
        noise_record = patch.new(data=noise)
        denoised = noisy.daspy.curvelet_denoising(
            noise=noise_record,
            padding=None,
            scale_count=3,
            angle_count=8,
        )
        removed = noisy.new(data=np.asarray(noisy.data) - np.asarray(denoised.data))

        fig, axes = plt.subplots(1, 3, figsize=(10, 3), sharex=True, sharey=True)
        for ax, data, title in zip(
            axes,
            [noisy.data, denoised.data, removed.data],
            ["Noisy event", "Curvelet denoised", "Removed residual"],
            strict=True,
        ):
            image = ax.imshow(
                np.asarray(data),
                aspect="auto",
                origin="lower",
                cmap="seismic",
            )
            ax.set_title(title)
            ax.set_xlabel("time sample")
        axes[0].set_ylabel("distance sample")
        fig.colorbar(image, ax=axes, shrink=0.8, label="amplitude")
        ```
        """
        section = to_daspy_section(patch)
        noise_section = (
            to_daspy_section(noise) if isinstance(noise, dc.Patch) else noise
        )
        section.curvelet_denoising(
            choice=0,
            noise=noise_section,
            noise_perc=noise_percentile,
            knee_fac=knee_factor,
            soft_thresh=threshold == "soft",
            pad=padding,
            nbscales=scale_count,
            nbangles=angle_count,
            finest=_FINEST_MAP[finest],
        )
        return to_dascore_patch(section, patch)

    @dc.patch_function(required_dims=("distance", "time"), validate_call=True)
    def curvelet_windowing(
        patch: PatchType,
        *,
        velocity_range: tuple[float, float] = (0.0, float("inf")),
        direction: Literal["both", "positive", "negative"] = "both",
        mode: Literal["retain", "remove", "decompose"] = "retain",
        padding: float | Sequence[float] | None = 0.3,
        scale_start: int = 3,
        scale_count: int | None = None,
        angle_count: int = 16,
        finest: Literal["curvelet", "wavelet"] = "curvelet",
    ) -> PatchType:
        """
        Window coherent signal by apparent velocity with DASPy curvelets.

        This method uses DASPy's curvelet windowing to separate energy by
        apparent velocity. ``mode="retain"`` keeps energy inside
        ``velocity_range``; ``mode="remove"`` removes energy inside
        ``velocity_range``; and ``mode="decompose"`` returns both components in
        one patch by adding a ``curvelet_component`` dimension. The input patch
        is not mutated.

        Parameters
        ----------
        velocity_range
            Minimum and maximum apparent velocity magnitude in m/s.
        direction
            Apparent velocity direction to include. ``"both"`` includes
            positive and negative apparent velocities, ``"positive"`` includes
            only positive apparent velocities, and ``"negative"`` includes only
            negative apparent velocities.
        mode
            Windowing behavior. ``"retain"`` returns the component inside the
            velocity window, ``"remove"`` returns the complement, and
            ``"decompose"`` returns both components in one patch.
        padding
            Padding percentage before the transform. A scalar applies to all
            dimensions, a sequence applies per dimension, and ``None`` disables
            padding.
        scale_start
            First curvelet scale where velocity windowing is applied.
        scale_count
            Number of curvelet scales including the coarsest wavelet level. If
            ``None``, DASPy chooses the value.
        angle_count
            Number of angles at the second-coarsest level. DASPy requires a
            minimum of 8 and a multiple of 4.
        finest
            Representation at the finest scale. ``"curvelet"`` is more
            precise; ``"wavelet"`` is faster.

        Returns
        -------
        dascore.Patch
            A new patch with curvelet-windowed data. For ``mode="retain"`` and
            ``mode="remove"``, the output has the same dimensions as the input.
            For ``mode="decompose"``, the output has an added
            ``curvelet_component`` dimension where component ``0`` is the
            retained component inside the velocity window and component ``1`` is
            the removed complement.

        Raises
        ------
        dascore.exceptions.PatchCoordinateError
            If the patch does not have both ``time`` and ``distance``
            dimensions.
        ValueError
            If ``velocity_range`` is invalid.
        pydantic.ValidationError
            If a constrained option, such as ``direction``, ``mode``, or
            ``finest``, is invalid.

        See Also
        --------
        daspy.Section.curvelet_windowing :
            DASPy method wrapped by this namespace method.
            https://daspy-tutorial.readthedocs.io/en/latest/Wavefield%20Decomposition.html

        Examples
        --------
        >>> import dascore as dc
        >>> patch = dc.get_example_patch().select(
        ...     distance=(0, 31),
        ...     time=(0, 64),
        ...     samples=True,
        ... )
        >>> retained = patch.daspy.curvelet_windowing(
        ...     velocity_range=(500, 3000),
        ...     direction="both",
        ... )
        >>> retained.dims == patch.dims
        True
        >>> decomposed = patch.daspy.curvelet_windowing(
        ...     velocity_range=(500, 3000),
        ...     mode="decompose",
        ... )
        >>> decomposed.dims[-1]
        'curvelet_component'
        >>> decomposed.get_array("curvelet_component").tolist()
        [0, 1]
        """
        velocity_min, velocity_max = _validate_velocity_range(velocity_range)
        section = to_daspy_section(patch)
        out = section.curvelet_windowing(
            mode=mode,
            vmin=velocity_min,
            vmax=velocity_max,
            flag=_DIRECTION_MAP[direction],
            pad=padding,
            scale_begin=scale_start,
            nbscales=scale_count,
            nbangles=angle_count,
            finest=_FINEST_MAP[finest],
        )
        if mode == "decompose":
            return _stack_curvelet_components(out, patch)
        return to_dascore_patch(out, patch)

    @dc.patch_function(required_dims=("distance", "time"), validate_call=True)
    def fk_rescaling(
        patch: PatchType,
        *,
        taper_fraction: float | Sequence[float] | None = (0.02, 0.05),
        padding: Literal["default"] | float | Sequence[float] | None = "default",
        max_frequency: float | tuple[float, float] | None = None,
        min_wavenumber: float | tuple[float, float] | None = (1 / 2000, 1 / 3000),
        max_velocity: float | tuple[float, float] | None = (15000, 30000),
        edge_width: float = 0.2,
        turning_points: Sequence[int] | None = None,
        use_turning_point_coord: bool = True,
    ) -> PatchType:
        """
        Convert strain to velocity with DASPy FK rescaling.

        This method wraps DASPy's FK-domain strain-to-velocity conversion in a
        DASCore-oriented API. If ``turning_points`` is not provided and
        ``use_turning_point_coord=True``, a boolean ``turning_point`` coordinate
        along ``distance`` is used to segment the conversion. The input patch is
        not mutated.

        Parameters
        ----------
        taper_fraction
            Tukey taper fraction before the FK transform. A scalar applies to
            all dimensions, a sequence applies per dimension, and ``None``
            disables tapering.
        padding
            Padding before the FK transform. ``"default"`` pads both dimensions
            to the next power of two, a scalar or sequence pads by fractional
            shape, and ``None`` disables padding.
        max_frequency
            Maximum frequency for the FK fan mask in Hz. A two-value tuple
            applies a tapered transition.
        min_wavenumber
            Minimum wavenumber for the FK fan mask. A two-value tuple applies a
            tapered transition.
        max_velocity
            Maximum velocity for the FK fan mask in m/s. A two-value tuple
            applies a tapered transition.
        edge_width
            Width of the fan-mask taper edge.
        turning_points
            Optional zero-based distance-axis indices where the cable turns.
            These override any ``turning_point`` coordinate.
        use_turning_point_coord
            If ``True``, use a boolean ``turning_point`` coordinate when
            ``turning_points`` is not provided.

        Returns
        -------
        dascore.Patch
            A new patch converted from strain or strain rate to velocity or
            acceleration.

        Raises
        ------
        dascore.exceptions.PatchCoordinateError
            If the patch does not have both ``time`` and ``distance``
            dimensions.

        See Also
        --------
        daspy.Section.fk_rescaling :
            DASPy method corresponding to this namespace method.
            https://daspy-tutorial.readthedocs.io/en/latest/Strain-velocity%20Conversion.html

        Examples
        --------
        >>> import dascore as dc
        >>> patch = dc.get_example_patch().select(
        ...     distance=(0, 31),
        ...     time=(0, 64),
        ...     samples=True,
        ... ).update_attrs(data_type="strain")
        >>> out = patch.daspy.fk_rescaling(
        ...     padding=None,
        ...     taper_fraction=0,
        ... )
        >>> out.dims == patch.dims
        True
        >>> out is patch
        False
        """
        from daspy.advanced_tools.strain2vel import fk_rescaling

        section = to_daspy_section(patch)
        turning = _resolve_turning_points(
            patch,
            turning_points=turning_points,
            use_turning_point_coord=use_turning_point_coord,
        )
        section.data = fk_rescaling(
            section.data,
            section.dx,
            section.fs,
            taper=taper_fraction,
            pad=padding,
            fmax=max_frequency,
            kmin=min_wavenumber,
            vmax=max_velocity,
            edge=edge_width,
            turning=turning,
            verbose=False,
        )
        section._strain2vel_attr()
        return to_dascore_patch(section, patch)

    @dc.patch_function(required_dims=("distance", "time"), validate_call=True)
    def curvelet_conversion(
        patch: PatchType,
        *,
        padding: float | Sequence[float] | None = 0.3,
        scale_start: int = 2,
        scale_count: int | None = None,
        angle_count: int = 16,
        turning_points: Sequence[int] | None = None,
        use_turning_point_coord: bool = True,
    ) -> PatchType:
        """
        Convert strain to velocity with DASPy curvelets.

        This method wraps DASPy's curvelet-domain strain-to-velocity conversion
        in a DASCore-oriented API. If ``turning_points`` is not provided and
        ``use_turning_point_coord=True``, a boolean ``turning_point`` coordinate
        along ``distance`` is used to segment the conversion. The input patch is
        not mutated.

        Parameters
        ----------
        padding
            Padding percentage before the transform. A scalar applies to all
            dimensions, a sequence applies per dimension, and ``None`` disables
            padding.
        scale_start
            First curvelet scale where conversion is applied.
        scale_count
            Number of curvelet scales including the coarsest wavelet level. If
            ``None``, DASPy chooses the value.
        angle_count
            Number of angles at the second-coarsest level. DASPy requires a
            minimum of 8 and a multiple of 4.
        turning_points
            Optional zero-based distance-axis indices where the cable turns.
            These override any ``turning_point`` coordinate.
        use_turning_point_coord
            If ``True``, use a boolean ``turning_point`` coordinate when
            ``turning_points`` is not provided.

        Returns
        -------
        dascore.Patch
            A new patch converted from strain or strain rate to velocity or
            acceleration.

        Raises
        ------
        dascore.exceptions.PatchCoordinateError
            If the patch does not have both ``time`` and ``distance``
            dimensions.

        See Also
        --------
        daspy.Section.curvelet_conversion :
            DASPy method corresponding to this namespace method.
            https://daspy-tutorial.readthedocs.io/en/latest/Strain-velocity%20Conversion.html

        Examples
        --------
        >>> import dascore as dc
        >>> patch = dc.get_example_patch().select(
        ...     distance=(0, 31),
        ...     time=(0, 64),
        ...     samples=True,
        ... ).update_attrs(data_type="strain")
        >>> out = patch.daspy.curvelet_conversion(
        ...     padding=None,
        ...     scale_count=3,
        ...     angle_count=8,
        ... )
        >>> out.dims == patch.dims
        True
        >>> out is patch
        False
        """
        from daspy.advanced_tools.strain2vel import curvelet_conversion

        section = to_daspy_section(patch)
        turning = _resolve_turning_points(
            patch,
            turning_points=turning_points,
            use_turning_point_coord=use_turning_point_coord,
        )
        section.data = curvelet_conversion(
            section.data,
            section.dx,
            section.fs,
            pad=padding,
            scale_begin=scale_start,
            nbscales=scale_count,
            nbangles=angle_count,
            turning=turning,
        )
        section._strain2vel_attr()
        return to_dascore_patch(section, patch)

    @dc.patch_function(required_dims=("distance", "time"), validate_call=True)
    def slant_stacking(
        patch: PatchType,
        *,
        distance_range: tuple[float, float] | None = None,
        window_channels: int | None = None,
        max_slowness: float = 0.01,
        slowness_step: float = 0.000125,
        frequency_range: tuple[float, float] = (0.1, 15),
        turning_points: Sequence[int] | None = None,
        use_turning_point_coord: bool = True,
    ) -> PatchType:
        """
        Convert strain to velocity with DASPy slant stacking.

        This method wraps DASPy's local slant-stack strain-to-velocity
        conversion in a DASCore-oriented API. If ``distance_range`` is provided,
        the patch is first selected along ``distance`` and the output keeps the
        selected distance coordinates. The input patch is not mutated.

        Parameters
        ----------
        distance_range
            Optional distance coordinate range to convert. If ``None``, all
            distance samples are converted.
        window_channels
            Number of adjacent channels used to estimate slowness. If ``None``,
            DASPy chooses the value from the distance sampling.
        max_slowness
            Maximum slowness searched during slant stacking.
        slowness_step
            Slowness search step.
        frequency_range
            Low and high pass-band corners in Hz.
        turning_points
            Optional zero-based distance-axis indices where the cable turns,
            interpreted after optional ``distance_range`` selection. These
            override any ``turning_point`` coordinate.
        use_turning_point_coord
            If ``True``, use a boolean ``turning_point`` coordinate when
            ``turning_points`` is not provided.

        Returns
        -------
        dascore.Patch
            A new patch converted from strain or strain rate to velocity or
            acceleration.

        Raises
        ------
        dascore.exceptions.PatchCoordinateError
            If the patch does not have both ``time`` and ``distance``
            dimensions.
        ValueError
            If ``frequency_range`` is invalid.

        See Also
        --------
        daspy.Section.slant_stacking :
            DASPy method corresponding to this namespace method.
            https://daspy-tutorial.readthedocs.io/en/latest/Strain-velocity%20Conversion.html

        Examples
        --------
        >>> import dascore as dc
        >>> patch = dc.get_example_patch().select(
        ...     distance=(0, 31),
        ...     time=(0, 64),
        ...     samples=True,
        ... ).update_attrs(data_type="strain")
        >>> out = patch.daspy.slant_stacking(
        ...     window_channels=2,
        ...     frequency_range=(0.5, 5),
        ... )
        >>> out.dims == patch.dims
        True
        >>> selected = patch.daspy.slant_stacking(distance_range=(5, 20))
        >>> selected.shape[patch.get_axis("distance")] <= patch.shape[0]
        True
        """
        from daspy.advanced_tools.strain2vel import slant_stacking

        frequency_min, frequency_max = _validate_frequency_range(frequency_range)
        selected = patch.select(distance=distance_range) if distance_range else patch
        section = to_daspy_section(selected)
        turning = _resolve_turning_points(
            selected,
            turning_points=turning_points,
            use_turning_point_coord=use_turning_point_coord,
        )
        section.data = slant_stacking(
            section.data,
            section.dx,
            section.fs,
            L=window_channels,
            slm=max_slowness,
            sls=slowness_step,
            frqlow=frequency_min,
            frqhigh=frequency_max,
            turning=turning,
            channel="all",
        )
        section._strain2vel_attr()
        return to_dascore_patch(section, selected)


_FINEST_MAP = {"wavelet": 2, "curvelet": 1}
_DIRECTION_MAP = {"both": 0, "positive": 1, "negative": -1}
_CURVELET_COMPONENT_COORD = "curvelet_component"
_TURNING_POINT_COORD = "turning_point"


def _validate_velocity_range(velocity_range: tuple[float, float]) -> tuple[float, float]:
    """Validate and normalize an apparent velocity range."""
    velocity_min, velocity_max = velocity_range
    if not (
        np.isfinite(velocity_min)
        and not np.isnan(velocity_max)
        and 0 <= velocity_min < velocity_max
    ):
        msg = "velocity_range must be a pair with 0 <= minimum < maximum."
        raise ValueError(msg)
    return velocity_min, velocity_max


def _validate_frequency_range(
    frequency_range: tuple[float, float],
) -> tuple[float, float]:
    """Validate and normalize a frequency range."""
    frequency_min, frequency_max = frequency_range
    if not (
        np.isfinite(frequency_min)
        and np.isfinite(frequency_max)
        and 0 < frequency_min < frequency_max
    ):
        msg = "frequency_range must be a pair with 0 < minimum < maximum."
        raise ValueError(msg)
    return frequency_min, frequency_max


def _stack_curvelet_components(sections: Any, original_patch: PatchType) -> PatchType:
    """Stack DASPy decompose sections into one patch with a component dimension."""
    retained, removed = (to_dascore_patch(section, original_patch) for section in sections)
    data = np.stack(
        [np.asarray(retained.data), np.asarray(removed.data)],
        axis=len(retained.dims),
    )
    coords: dict[Any, Any] = dict(retained.coords.coord_map)
    coords[_CURVELET_COMPONENT_COORD] = np.array([0, 1])
    return retained.new(
        data=data,
        coords=coords,
        dims=(*retained.dims, _CURVELET_COMPONENT_COORD),
    )


def _resolve_turning_points(
    patch: PatchType,
    *,
    turning_points: Sequence[int] | None,
    use_turning_point_coord: bool,
) -> list[int] | None:
    """Resolve explicit or coordinate-based turning-point indices."""
    if turning_points is not None:
        return [int(x) for x in turning_points]
    if use_turning_point_coord and _TURNING_POINT_COORD in patch.coords:
        turning = np.asarray(patch.get_array(_TURNING_POINT_COORD), dtype=np.bool_)
        return [int(x) for x in np.flatnonzero(turning)]
    return None
