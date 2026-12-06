# `3.17.0-morl`: MuJoCo 3.17.0 with the MuJoCo-C plane-capsule contact frame in MJX

Temporary, minimal fork for the `mo_gymnax` validation (issue hiazmani/mo_gymnax#58).
Apache-2.0 license, notices and attribution are unchanged (`LICENSE`); the files touched
keep their Google DeepMind headers. Not published to PyPI; consumed by exact git SHA.

Base: upstream tag `3.17.0` (`800a109a4bdd02cb60404d565db4ae16fb04a53b`). Native C and the
`mujoco` wheel are untouched (`mujoco==3.17.0` from PyPI).

## Problem

For a plane-capsule contact, MuJoCo C uses the capsule axis projected onto the plane as the
first contact tangent. Stock MJX-JAX and the bundled MuJoCo Warp (3.17.0) use a fixed y/z
tangent whenever the projected axis has norm below 0.5. With the default pyramidal cone this
rotates the friction pyramid. Upstream: google-deepmind/mujoco#2774, #3678; mujoco_warp#1949
(fixed by #1950 `33bc87c03efb550067a76c06b713c118ebdcf537` and #1989
`48972444bfdefff640624d187553836262ad0d93`).

## Patches (on top of 3.17.0)

1. `43965e0d` cherry-pick (`-x`) of upstream PR #3678 head `df1d3e44`: `mjx/mujoco/mjx/_src/collision_primitive.py`
   (`plane_capsule`: projected tangent, `orthogonals(n)` fallback when the projection norm is below
   `sqrt(eps)` of the dtype) and its test `collision_driver_test.py::test_plane_capsule_frame`. Applied cleanly.
2. `2862f6db`+ MuJoCo Warp: `mjx/mujoco/mjx/third_party/mujoco_warp/_src/collision_primitive_core.py::plane_capsule`
   is the plane-capsule function of the Warp bundled in tag `4.1.0` (`86d5b4407bb22242dfed458c1be8d7e0997ed492`),
   adapted to 3.17.0 (`mat23f`; contact points, distances and count unchanged; the dead
   `dot(b, b) < 0.25` hint of 4.1.0 is omitted because the axis is a unit vector). Orthonormal fallback below
   `_PLANE_PAREPS = 1e-12` (sin^2, about 1e-6 rad). Only this function and the constant changed.
3. `mjx/mujoco/mjx/_src/collision_plane_capsule_frame_test.py`: JAX and Warp frames against C for tilts 0.01-1.5 rad on
   a flat and a tilted plane, and orthonormality for (nearly) aligned axes. Fails on stock 3.17.0 (16 of 36), passes here.
4. `mjx/pyproject.toml`: version `3.17.0+morl.1` (PEP 440 local version; still satisfies `mujoco-mjx==3.17.0`).

Not included: cylinder, sphere-capsule and capsule-capsule changes (#3862/#3863, Warp refactors in 4.1.0), the 4.1.0
native-dependency change (`mujoco-core>=4.1.0.dev0`, `warp-lang==1.19.0`), and any native C change.

## Behavior notes

- Near-parallel axis: C leaves the tangent equal to the (unprojected) axis, i.e. rounding noise. The fork uses an
  orthonormal fallback: JAX below `sqrt(eps)` of the projection norm (about 1.5e-8 in x64, 3.4e-4 in fp32), Warp
  below sin^2 = 1e-12. Between those thresholds and exact alignment the frame is orthonormal and differs from C's
  noise; contact points and distances are identical.
- Warp computes in float32; frames agree with C to 5e-5 in the tests.

## Removal plan

Drop the fork when a `mujoco-mjx` release contains both the JAX fix (#3678 or #3863) and the Warp fix. Warp is fixed in
4.1.0; JAX was still faulty there (checked on the tag).
