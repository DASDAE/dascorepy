# dascorepy

A DASCore patch bridge to DASPy.

`dascorepy` exposes selected DASPy functionality on DASCore patches through
the `patch.daspy` namespace. It focuses on DASPy operations that DASCore does
not already provide, while preserving DASCore semantics: methods return new
patches and do not mutate their inputs.

## Installation

```bash
uv pip install dascorepy
```

## Usage

```python
import dascore as dc

patch = dc.get_example_patch("example_event_1")

denoised = patch.daspy.common_mode_noise_removal()
velocity = patch.daspy.fk_rescaling()
```

## Namespace Methods

| Method | What it adds |
| --- | --- |
| [`to_section`](`~DaspyPatchNamespace.to_section`) | Convert a DASCore patch to a DASPy `Section`. |
| [`common_mode_noise_removal`](`~DaspyPatchNamespace.common_mode_noise_removal`) | Remove common-mode noise with DASPy. |
| [`curvelet_denoising`](`~DaspyPatchNamespace.curvelet_denoising`) | Reduce stochastic noise with curvelet denoising. |
| [`channel_checking`](`~DaspyPatchNamespace.channel_checking`) | Detect bad channels from per-channel energy, or keep only good channels. |
| [`turning_points`](`~DaspyPatchNamespace.turning_points`) | Add a boolean `turning_point` coordinate along distance. |
| [`curvelet_windowing`](`~DaspyPatchNamespace.curvelet_windowing`) | Retain, remove, or decompose energy by apparent velocity. |
| [`fk_rescaling`](`~DaspyPatchNamespace.fk_rescaling`) | Convert strain or strain rate with FK-domain rescaling. |
| [`curvelet_conversion`](`~DaspyPatchNamespace.curvelet_conversion`) | Convert strain or strain rate with DASPy curvelets. |
| [`slant_stacking`](`~DaspyPatchNamespace.slant_stacking`) | Convert strain or strain rate with local slant stacking. |

## DASPy Reference

This package wraps algorithms from DASPy. If you use this package in research,
please cite DASPy:

```
Hu, M., & Li, Z. (2024). DASPy: A Python Toolbox for DAS Seismology.
Seismological Research Letters, 95(5), 3055-3066.
doi: 10.1785/0220240124
```

Publication page:
https://hmz-03.github.io/publications/2024-07-26-DASPy

See the DASPy tutorial documentation for algorithm background and examples:
https://daspy-tutorial.readthedocs.io/en/latest/
