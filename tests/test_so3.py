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
