"""
Simulator: Group
================

This script simulates `Imaging` of a group-scale strong lens where:

 - The main lens galaxy, the shear and the source are those of `simulator/simple.py`.
 - Five satellite galaxies, whose light and mass are both simulated, surround the main lens.
 - The grid (100 x 100 pixels of 0.3") and the PSF are also those of `simulator/simple.py`.

`imaging/jax_likelihood/mge_group.py` fits the dataset. It takes the centre and Einstein radius of every
satellite from the `tracer.json` which this script writes, so they are only defined here.

__Env__

Test-harness configuration (PyAutoHands docs/env_profile_redesign.md §10).
JAX likelihood functions test JIT compilation; need JAX enabled and full-
size datasets.

ENV: jax full_datasets
"""

# %matplotlib inline
# from pyprojroot import here
# workspace_path = str(here())
# %cd $workspace_path
# print(f"Working Directory has been set to `{workspace_path}`")

from os import path
import autolens as al

"""
The folder the dataset is output to.
"""
dataset_path = path.join("dataset", "imaging", "jax_test_group")

grid = al.Grid2D.uniform(shape_native=(100, 100), pixel_scales=0.3)

"""
__Main Lens, Shear And Source__
"""
lens_galaxy = al.Galaxy(
    redshift=0.5,
    bulge=al.lp.Sersic(
        centre=(0.0, 0.0),
        ell_comps=al.convert.ell_comps_from(axis_ratio=0.9, angle=45.0),
        intensity=1.0,
        effective_radius=0.6,
        sersic_index=3.0,
    ),
    disk=al.lp.Exponential(
        centre=(0.0, 0.0),
        ell_comps=al.convert.ell_comps_from(axis_ratio=0.7, angle=30.0),
        intensity=0.5,
        effective_radius=1.6,
    ),
    mass=al.mp.Isothermal(
        centre=(0.0, 0.0),
        einstein_radius=1.6,
        ell_comps=al.convert.ell_comps_from(axis_ratio=0.8, angle=45.0),
    ),
)

field = al.MassField(
    redshift=0.5, shear=al.mp.ExternalShear(gamma_1=0.001, gamma_2=0.001)
)

source_galaxy = al.Galaxy(
    redshift=1.0,
    bulge=al.lp.Sersic(
        centre=(0.1, 0.1),
        ell_comps=al.convert.ell_comps_from(axis_ratio=0.8, angle=60.0),
        intensity=0.3,
        effective_radius=1.0,
        sersic_index=1.0,
    ),
)

"""
__Satellites__

Each satellite has a centre, an Einstein radius and the intensity of its light. All of them are inside the
4.0" mask of the fit, and outside the main lens's Einstein radius of 1.6".
"""
satellites = [
    ((2.4, 1.2), 0.25, 0.8),
    ((-1.5, 2.7), 0.20, 0.6),
    ((-2.7, -1.2), 0.15, 0.5),
    ((0.9, -3.0), 0.12, 0.4),
    ((3.3, -0.9), 0.10, 0.3),
]

satellite_galaxies = [
    al.Galaxy(
        redshift=0.5,
        bulge=al.lp.ExponentialSph(
            centre=centre, intensity=intensity, effective_radius=0.4
        ),
        mass=al.mp.IsothermalSph(centre=centre, einstein_radius=einstein_radius),
    )
    for centre, einstein_radius, intensity in satellites
]

"""
__Simulation__

The satellites come first in the tracer, which `mge_group.py` relies on to read them from `tracer.json`.
"""
psf = al.Convolver.from_gaussian(
    shape_native=(11, 11), sigma=0.35, pixel_scales=grid.pixel_scales, normalize=True
)

simulator = al.SimulatorImaging(
    exposure_time=2000.0,
    psf=psf,
    background_sky_level=1.0,
    add_poisson_noise_to_data=True,
    noise_seed=1,
)

tracer = al.Tracer(
    galaxies=satellite_galaxies + [lens_galaxy, source_galaxy], fields=[field]
)

dataset = simulator.via_tracer_from(tracer=tracer, grid=grid)

"""
__Output__
"""
for name, values in (
    ("data", dataset.data.native),
    ("psf", dataset.psf.kernel.native),
    ("noise_map", dataset.noise_map.native),
):
    al.output_to_fits(
        values=values,
        file_path=path.join(dataset_path, f"{name}.fits"),
        overwrite=True,
    )

al.output_to_json(
    obj=tracer,
    file_path=path.join(dataset_path, "tracer.json"),
)

print("Dataset written to", dataset_path)
