import numpy as np
import pytest

import so3

RNG_SEEDS = [0, 1, 2]
TOL = 1e-10


@pytest.fixture(params=RNG_SEEDS)
def rng(request):
    return np.random.default_rng(request.param)


def random_axis(rng, n=None):
    shape = (3,) if n is None else (n, 3)
    a = rng.standard_normal(shape)
    return a / np.linalg.norm(a, axis=-1, keepdims=True)


# Tests
def test_hat_is_skew_and_cross_product(rng):
    w, v = rng.standard_normal(3), rng.standard_normal(3)
    W = so3.hat(w)
    assert np.allclose(W, -W.T)
    assert np.allclose(W @ v, np.cross(w, v))


def test_vee_inverts_hat(rng):
    w = rng.standard_normal((50, 3))
    assert np.allclose(so3.vee(so3.hat(w)), w)


def test_hat_rejects_wrong_shape():
    with pytest.raises(ValueError):
        so3.hat(np.zeros(4))


def test_exp_zero_is_identity():
    assert np.allclose(so3.exp(np.zeros(3)), np.eye(3), atol=0)


def test_exp_gives_rotations(rng):
    w = 4.0 * rng.standard_normal((200, 3))   # auch Winkel > pi
    assert np.all(so3.is_rotation(so3.exp(w)))


def test_exp_matches_matrix_exponential(rng):
    from scipy.linalg import expm
    for w in 2.0 * rng.standard_normal((20, 3)):
        assert np.allclose(so3.exp(w), expm(so3.hat(w)), atol=1e-12)


def test_exp_log_roundtrip(rng):
    R = so3.random_rotation(500, rng)
    assert np.allclose(so3.exp(so3.log(R)), R, atol=TOL)


def test_log_exp_roundtrip_principal_branch(rng):
    theta = rng.uniform(0.0, np.pi - 1e-6, size=500)
    w = theta[:, None] * random_axis(rng, 500)
    assert np.allclose(so3.log(so3.exp(w)), w, atol=1e-8)


def test_log_norm_is_angle(rng):
    R = so3.random_rotation(500, rng)
    assert np.allclose(np.linalg.norm(so3.log(R), axis=-1), so3.angle(R), atol=TOL)
    assert np.all(so3.angle(R) <= np.pi)


def test_distance_of_known_angle(rng):
    theta = rng.uniform(0, np.pi, 100)
    R = so3.random_rotation(100, rng)
    S = R @ so3.exp(theta[:, None] * random_axis(rng, 100))
    assert np.allclose(so3.geodesic_distance(R, S), theta, atol=1e-9)


def test_distance_symmetric_and_zero(rng):
    R, S = so3.random_rotation(100, rng), so3.random_rotation(100, rng)
    assert np.allclose(so3.geodesic_distance(R, S), so3.geodesic_distance(S, R))
    assert np.allclose(so3.geodesic_distance(R, R), 0.0, atol=1e-7)


def test_distance_bi_invariant(rng):
    R, S, Q = (so3.random_rotation(100, rng) for _ in range(3))
    d = so3.geodesic_distance(R, S)
    assert np.allclose(so3.geodesic_distance(Q @ R, Q @ S), d, atol=1e-10)
    assert np.allclose(so3.geodesic_distance(R @ Q, S @ Q), d, atol=1e-10)


def test_triangle_inequality(rng):
    R, S, T = (so3.random_rotation(1000, rng) for _ in range(3))
    lhs = so3.geodesic_distance(R, T)
    rhs = so3.geodesic_distance(R, S) + so3.geodesic_distance(S, T)
    assert np.all(lhs <= rhs + 1e-12)


def test_chordal_vs_geodesic(rng):
    R, S = so3.random_rotation(500, rng), so3.random_rotation(500, rng)
    theta = so3.geodesic_distance(R, S)
    assert np.allclose(so3.chordal_distance(R, S), 2 * np.sqrt(2) * np.sin(theta / 2), atol=1e-12)


def test_project_to_so3(rng):
    R = so3.random_rotation(100, rng)
    M = R + 1e-3 * rng.standard_normal(R.shape)
    P = so3.project_to_so3(M)
    assert np.all(so3.is_rotation(P))
    assert np.all(so3.geodesic_distance(P, R) < 1e-2)
    # eine Rotation bleibt unverändert
    assert np.allclose(so3.project_to_so3(R), R, atol=1e-12)


def test_project_never_returns_reflection():
    P = so3.project_to_so3(np.diag([1.0, 1.0, -1.0]))
    assert so3.is_rotation(P)


def test_random_rotation_shapes_and_validity(rng):
    assert so3.random_rotation(rng=rng).shape == (3, 3)
    R = so3.random_rotation((2, 3), rng)
    assert R.shape == (2, 3, 3, 3)
    assert np.all(so3.is_rotation(R))


def test_random_rotation_is_haar():
    R = so3.random_rotation(40_000, np.random.default_rng(42))
    assert np.abs(R.mean(axis=0)).max() < 0.02
    assert abs(np.trace(R, axis1=-2, axis2=-1).mean()) < 0.03
    assert abs(so3.angle(R).mean() - (np.pi / 2 + 2 / np.pi)) < 0.02


def test_perturb_mean_squared_angle():
    rng = np.random.default_rng(7)
    sigma = np.deg2rad(2.0)
    R = so3.random_rotation(20_000, rng)
    d = so3.geodesic_distance(R, so3.perturb(R, sigma, rng))
    assert abs(np.mean(d ** 2) / (3 * sigma ** 2) - 1.0) < 0.03


def test_agrees_with_scipy(rng):
    from scipy.spatial.transform import Rotation
    R = so3.random_rotation(200, rng)
    rv = Rotation.from_matrix(R).as_rotvec()
    assert np.allclose(so3.log(R), rv, atol=1e-9)
