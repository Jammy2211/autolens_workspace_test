"""
Jax Assertions: Elliptical Multipole
====================================

Checks `al.mp.PowerLawMultipoleElliptical` and its ordinary Fourier solver under JAX, for
m = 1, 3 and 4:

- `jax.jit` and `jax.vmap` over the axis ratio, slope, Einstein radius and components agree with
  NumPy;
- `jax.jacfwd` with respect to every parameter agrees with central finite differences of the NumPy
  path, including at zero amplitude and at slope 2, where the n = 1 harmonic of m = 1 and m = 3 is
  resonant;
- the deflections and their gradients are continuous where the position angle of the ellipse jumps
  from 135 to -45 degrees, and for a near-circular profile do not depend on its position angle;
- at exactly the profile centre the deflections and potential are 0 and every gradient is finite, for
  both solvers (PyAutoGalaxy#769).

The weighted solver is checked in `elliptical_multipole_weighted.py`, and the imaging likelihood in
`imaging/jax_likelihood/elliptical_multipole.py`.

__Env__

JAX must be enabled, with 64-bit precision.

ENV: jax
"""

from concurrent.futures import ThreadPoolExecutor
from functools import partial

import numpy as np
import jax
import jax.numpy as jnp
import autolens as al
from autogalaxy.profiles.mass.total.elliptical_multipole_util import (
    OrdinaryFourierMultipole,
)


def check_centre():
    """
    Values and gradients at exactly the centre, with a second coordinate away from it.
    """
    centre = (0.03, -0.02)
    grid = al.Grid2DIrregular([centre, (0.8, 0.3)])
    batch = np.array(
        [[*centre, 0.12, 0.08, 1.2, slope, 0.003, -0.02] for slope in (1.5, 2.0, 2.5)]
    )

    def fields(p, xp, m, method):
        """The (deflection y, deflection x, potential, convergence) of each coordinate."""
        profile = al.mp.PowerLawMultipoleElliptical(
            centre=(p[0], p[1]),
            ell_comps=(p[2], p[3]),
            einstein_radius=p[4],
            slope=p[5],
            multipole_comps=(p[6], p[7]),
            m=m,
            method=method,
        )
        deflections = profile.deflections_yx_2d_from(grid=grid, xp=xp).array
        potential = profile.potential_2d_from(grid=grid, xp=xp).array
        convergence = profile.convergence_2d_from(grid=grid, xp=xp).array
        return xp.concatenate(
            (deflections, potential[:, None], convergence[:, None]), axis=1
        )

    def fields_and_jacobian(p, m, method):
        fields_jax = partial(fields, xp=jnp, m=m, method=method)
        return fields_jax(p), jax.jacrev(fields_jax)(p)

    cases = [(m, method) for method in ("ordinary", "weighted") for m in (1, 3, 4)]

    # One compilation gives the values and the reverse-mode gradients of every parameter. The programs
    # are traced one after the other and compiled at the same time, which is most of the run time.
    with ThreadPoolExecutor() as pool:
        programs = [
            pool.submit(
                jax.jit(jax.vmap(partial(fields_and_jacobian, m=m, method=method)))
                .lower(jnp.asarray(batch))
                .compile
            )
            for m, method in cases
        ]

    for (m, method), program in zip(cases, programs):
        actual, jacobian = program.result()(jnp.asarray(batch))
        actual, jacobian = np.asarray(actual), np.asarray(jacobian)
        expected = np.array([fields(p, np, m=m, method=method) for p in batch])

        np.testing.assert_array_equal(expected[:, 0, :3], 0.0)
        np.testing.assert_array_equal(actual[:, 0, :3], 0.0)
        np.testing.assert_allclose(actual, expected, rtol=1e-9, atol=1e-12)

        assert np.all(np.isfinite(jacobian))
        np.testing.assert_array_equal(jacobian[:, 0, :3], 0.0)
        assert np.all(np.abs(jacobian[:, 1]).sum(axis=1) > 0.0)


def check_position_angle():
    """
    The major axis of an ellipse is ambiguous by 180 degrees and undefined for a circle. Neither changes
    the deflections or their gradient with respect to `ell_comps` and `multipole_comps`.

    The slope is 2 because the Einstein radius convention of `PowerLaw`, which the multipole shares, has a
    term in the magnitude of `ell_comps` at other slopes. Its gradient is discontinuous at a circle.
    """
    grid = al.Grid2DIrregular([(0.8, 0.3), (-0.4, 0.9), (0.6, -0.7)])

    for m in (1, 3, 4):

        def deflections_from(p, xp=jnp):
            profile = al.mp.PowerLawMultipoleElliptical(
                ell_comps=(p[0], p[1]),
                einstein_radius=1.2,
                slope=2.0,
                multipole_comps=(p[2], p[3]),
                m=m,
            )
            return profile.deflections_yx_2d_from(grid=grid, xp=xp).array

        @jax.jit
        @jax.vmap
        def values_and_jacobian_from(p):
            return deflections_from(p), jax.jacfwd(deflections_from)(p)

        # Either side of the jump, at a low and a high ellipticity.
        pairs = [[-e, sign * 1e-10, 0.012, 0.02] for e in (0.02, 0.4) for sign in (1, -1)]
        # A near-circular ellipse at different position angles, including exactly circular.
        angles = np.linspace(0.0, 2.0 * np.pi, 8, endpoint=False)
        circles = [[1e-5 * np.sin(a), 1e-5 * np.cos(a), 0.012, 0.02] for a in angles]
        circles.append([0.0, 0.0, 0.012, 0.02])

        # One call with every ellipse, so that there is one program per m and not one per batch size.
        parameters = np.array(pairs + circles)
        all_values, all_jacobians = values_and_jacobian_from(jnp.asarray(parameters))

        for part, atol in (
            (slice(0, 2), 1e-8),
            (slice(2, len(pairs)), 1e-8),
            (slice(len(pairs), None), 1e-5),
        ):
            batch = parameters[part]
            values, jacobians = all_values[part], all_jacobians[part]
            for value, jacobian in zip(values, jacobians):
                np.testing.assert_allclose(value, values[0], atol=atol, rtol=0)
                np.testing.assert_allclose(
                    jacobian, jacobians[0], atol=100 * atol, rtol=0
                )

            for p, jacobian in zip(batch, jacobians):
                for i in range(len(p)):
                    step = np.eye(len(p))[i] * 1e-5
                    finite = (
                        deflections_from(p + step, np) - deflections_from(p - step, np)
                    ) / 2e-5
                    np.testing.assert_allclose(jacobian[..., i], finite, atol=1e-6)


def main():
    assert jax.config.x64_enabled, "Set JAX_ENABLE_X64=True."
    backend = OrdinaryFourierMultipole(96, 2048)
    x = np.array([0.3, 0.9, -0.7])
    y = np.array([0.8, -0.4, 0.6])
    grid = al.Grid2DIrregular(np.column_stack((y, x)))
    for m in (1, 3, 4):

        def field(p, xp):
            return xp.stack(
                backend.deflection(
                    x,
                    y,
                    m=m,
                    q=p[0],
                    gamma=p[1],
                    theta_E=p[2],
                    a_sin=p[3],
                    a_cos=p[4],
                    xp=xp,
                ),
                axis=-1,
            )

        batch = np.array(
            [
                [0.6, 1.8, 1.2, 0.003, -0.02],
                [0.7, 2.0, 1.1, 0.0, 0.0],
                [0.8, 2.0 + 1e-8, 1.3, -0.01, 0.02],
                [0.7, 2.0 - 1e-8, 1.3, 0.02, -0.01],
                [1.0, 2.2, 1.0, 0.02, 0.01],
            ]
        )

        def field_and_jacobian(p):
            return field(p, jnp), jax.jacfwd(lambda p: field(p, jnp))(p)

        actual, jacobians = jax.jit(jax.vmap(field_and_jacobian))(jnp.asarray(batch))
        assert isinstance(actual, jax.Array)
        expected = np.array([field(p, np) for p in batch])
        np.testing.assert_allclose(actual, expected, atol=1e-12, rtol=1e-10)
        for p, jac in zip(batch[:4], jacobians[:4]):
            finite = np.empty(jac.shape)
            for i in range(len(p)):
                step = np.zeros_like(p)
                step[i] = 1e-5
                finite[..., i] = (field(p + step, np) - field(p - step, np)) / (2e-5)
            assert np.all(np.isfinite(jac))
            np.testing.assert_allclose(jac, finite, atol=2e-8, rtol=2e-5)

        def deflections_from(p, xp):
            profile = al.mp.PowerLawMultipoleElliptical(
                m=m,
                ell_comps=(p[0], p[1]),
                slope=p[2],
                einstein_radius=p[3],
                multipole_comps=(p[4], p[5]),
                centre=(0.03, -0.02),
            )
            return profile.deflections_yx_2d_from(grid=grid, xp=xp).array

        pars = np.array([0.12, 0.08, 2.0, 1.2, 0.003, -0.02])

        def deflections_and_jacobian(p):
            return deflections_from(p, jnp), jax.jacfwd(
                lambda p: deflections_from(p, jnp)
            )(p)

        actual, jac = jax.jit(deflections_and_jacobian)(jnp.asarray(pars))
        np.testing.assert_allclose(actual, deflections_from(pars, np), atol=1e-12)
        for i in range(len(pars)):
            step = np.zeros_like(pars)
            step[i] = 1e-5
            finite = (
                deflections_from(pars + step, np) - deflections_from(pars - step, np)
            ) / (2e-5)
            np.testing.assert_allclose(jac[..., i], finite, atol=2e-8, rtol=2e-5)
    print(
        "PASS: m=1,3,4, traced solver and profile, vmap, zero amplitude and slope 2 gradients"
    )
    check_position_angle()
    print("PASS: continuous at the jump in position angle and for a circular profile")
    check_centre()
    print("PASS: exact centre values and gradients, ordinary and weighted")


if __name__ == "__main__":
    main()
