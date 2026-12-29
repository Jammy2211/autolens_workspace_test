"""
Func Grad: Halo Set By Its Mass M200
====================================

This script tests that a halo set by its mass M200 and a mass-concentration relation (`NFWM200Sph` with a
`Ludlow16` concentration) gives the log likelihood of an `Imaging` dataset of the older class which combines
the two (`NFWMCRLudlowSph`), and the same with JAX.

The lens is a stellar `Sersic` mass inside a dark matter halo and the source is a parametric `Sersic`. The
centre and the mass of the halo are free. Two cases are fitted:

- **relation:** `NFWM200Sph` with `c200=Ludlow16()`, against `NFWMCRLudlowSph`.
- **scatter:** `NFWM200Sph` with `c200=af.Model(Ludlow16)`, whose `scatter_sigma` is a free parameter,
  against `NFWMCRScatterLudlowSph`.

For each case, at every parameter vector, it checks that:

- The NumPy log likelihoods of the two classes agree to 1e-8, and with pinned values.
- `fitness._vmap` of each class agrees with NumPy, and the two agree with each other to 1e-8.
- The gradients of the two agree, and no free parameter has a gradient of zero.

The older classes are kept for existing scripts and results, so this script and the others which use them stay.
The dataset is simulated in the script with a fixed noise seed.

__Env__

JAX likelihood functions test JIT compilation; need JAX enabled and full-
size datasets.

ENV: jax full_datasets
"""

import numpy as np
import jax
import jax.numpy as jnp
import autofit as af
import autolens as al
from autofit.non_linear.fitness import Fitness

REDSHIFTS = dict(redshift_object=0.5, redshift_source=1.0)


def lens_from(dark):
    """The lens galaxy: the mass of its stars, inside the dark matter halo `dark`."""
    return dict(
        redshift=0.5,
        stars=al.mp.Sersic(
            centre=(0.0, 0.0),
            ell_comps=(0.05, 0.1),
            intensity=1.0,
            effective_radius=0.6,
            sersic_index=3.0,
            mass_to_light_ratio=0.35,
        ),
        dark=dark,
    )


def source_galaxy():
    return al.Galaxy(
        redshift=1.0,
        bulge=al.lp.Sersic(
            centre=(0.09, 0.06),
            ell_comps=(0.04, -0.02),
            intensity=0.5,
            effective_radius=0.22,
            sersic_index=1.0,
        ),
    )


def dataset_from():
    grid = al.Grid2D.uniform(
        shape_native=(48, 48), pixel_scales=0.1, over_sample_size=2
    )
    psf = al.Convolver.from_gaussian(
        shape_native=(7, 7), sigma=0.08, pixel_scales=0.1, normalize=True
    )
    dark = al.mp.NFWM200Sph(
        mass_at_200=1.0e13, c200=al.mp.Ludlow16(scatter_sigma=0.3), **REDSHIFTS
    )
    simulator = al.SimulatorImaging(
        exposure_time=10000.0,
        psf=psf,
        background_sky_level=0.1,
        noise_seed=17,
        add_poisson_noise_to_data=True,
        use_jax=False,
    )
    dataset = simulator.via_tracer_from(
        tracer=al.Tracer(galaxies=[al.Galaxy(**lens_from(dark)), source_galaxy()]),
        grid=grid,
        xp=np,
    )
    mask = al.Mask2D.circular(
        shape_native=dataset.shape_native, pixel_scales=0.1, radius=2.0
    )
    return dataset.apply_mask(mask).apply_over_sampling(over_sample_size_lp=2)


def model_from(dark):
    """The model whose halo is the `af.Model` `dark`, with the same priors for every class of halo."""
    dark.centre_0 = af.UniformPrior(lower_limit=-0.1, upper_limit=0.1)
    dark.centre_1 = af.UniformPrior(lower_limit=-0.1, upper_limit=0.1)
    dark.mass_at_200 = af.LogUniformPrior(lower_limit=1.0e12, upper_limit=1.0e14)

    lens = af.Model(al.Galaxy, **lens_from(dark))
    return af.Collection(galaxies=af.Collection(lens=lens, source=source_galaxy()))


"""
__Cases__

The split API takes the relation as the `c200` of the halo. A free scatter makes the relation itself a model.

The parameter vectors are three points near the truth of the simulation, in the order of `names`. The first vector
of `scatter` is the truth itself. `relation` has no scatter, so none of its vectors is. The pinned values are
the log likelihoods at them.
"""


def relation_models():
    new = af.Model(al.mp.NFWM200Sph, c200=al.mp.Ludlow16(), **REDSHIFTS)
    old = af.Model(al.mp.NFWMCRLudlowSph, **REDSHIFTS)
    return model_from(new), model_from(old)


def scatter_models():
    new = af.Model(al.mp.NFWM200Sph, c200=af.Model(al.mp.Ludlow16), **REDSHIFTS)
    old = af.Model(al.mp.NFWMCRScatterLudlowSph, **REDSHIFTS)
    models = model_from(new), model_from(old)
    new.c200.scatter_sigma = af.UniformPrior(lower_limit=-3.0, upper_limit=3.0)
    old.scatter_sigma = af.UniformPrior(lower_limit=-3.0, upper_limit=3.0)
    return models


CASES = {
    "relation": dict(
        models_from=relation_models,
        names=["centre_0", "centre_1", "mass_at_200"],
        vectors=[
            (0.0, 0.0, 1.2e13),
            (0.001, -0.002, 1.17e13),
            (-0.003, 0.001, 1.22e13),
        ],
        pinned=[2289.335250967043, 605.9222754796192, 3152.89803127673],
    ),
    "scatter": dict(
        models_from=scatter_models,
        names=["centre_0", "centre_1", "mass_at_200", "scatter_sigma"],
        vectors=[
            (0.0, 0.0, 1.0e13, 0.3),
            (0.001, -0.002, 1.01e13, 0.28),
            (-0.003, 0.001, 0.98e13, 0.33),
        ],
        pinned=[5052.975907309092, 5011.306720864066, 5031.67260539212],
    ),
}


"""
__Fits__
"""


def fits_from(model, vectors, dataset):
    """The log likelihoods of `model` at `vectors` with NumPy and with JAX, and the JAX gradient at the last."""
    analysis = al.AnalysisImaging(dataset=dataset, use_jax=False)
    via_numpy = np.array(
        [
            analysis.log_likelihood_function(model.instance_from_vector(vector=vector))
            for vector in vectors
        ]
    )

    analysis = al.AnalysisImaging(dataset=dataset, use_jax=True)
    assert analysis._use_jax, "JAX was disabled by the environment."
    fitness = Fitness(
        model=model,
        analysis=analysis,
        fom_is_log_likelihood=True,
        resample_figure_of_merit=-1e99,
    )
    via_jax = fitness._vmap(jnp.asarray(vectors))
    assert isinstance(via_jax, jax.Array)

    gradient = jax.jit(jax.grad(fitness.call))(jnp.asarray(vectors[-1]))

    return via_numpy, np.asarray(via_jax), np.asarray(gradient)


def main(label, dataset):
    case = CASES[label]
    vectors = np.array(case["vectors"])

    new, old = case["models_from"]()
    assert new.parameter_names == case["names"], new.parameter_names
    assert old.parameter_names == case["names"], old.parameter_names

    numpy_new, jax_new, gradient_new = fits_from(new, vectors, dataset)
    numpy_old, jax_old, gradient_old = fits_from(old, vectors, dataset)

    print(f"{label}: NumPy, split API:", numpy_new.tolist())
    print(f"{label}: NumPy, old class:", numpy_old.tolist())
    print(f"{label}: JAX, split API:  ", jax_new.tolist())
    print(f"{label}: JAX, old class:  ", jax_old.tolist())

    np.testing.assert_allclose(numpy_new, numpy_old, atol=1e-8, rtol=0)
    np.testing.assert_allclose(jax_new, jax_old, atol=1e-8, rtol=0)
    np.testing.assert_allclose(jax_new, numpy_new, atol=1e-5, rtol=1e-9)
    np.testing.assert_allclose(numpy_new, case["pinned"], rtol=1e-4)

    # The gradient with respect to the mass is per solar mass, so it is put on the scale of the mass.
    scale = np.where(np.array(case["names"]) == "mass_at_200", vectors[-1], 1.0)
    print(f"{label}: JAX gradient, split API:", (gradient_new * scale).tolist())
    assert np.all(np.abs(gradient_new * scale) > 1.0)
    np.testing.assert_allclose(gradient_new, gradient_old, rtol=1e-8)

    print(f"PASS: {label}: the split API gives the log likelihoods of the old class")


if __name__ == "__main__":
    assert jax.config.x64_enabled, "Set JAX_ENABLE_X64=True."
    dataset = dataset_from()
    for label in CASES:
        main(label=label, dataset=dataset)
