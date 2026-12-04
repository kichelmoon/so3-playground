import numpy as np

_SYM_BRANCH_ANGLE = np.pi / 2

def hat(w: np.ndarray) -> np.ndarray:
    w = np.asarray(w, dtype=float)
    if w.shape[-1] != 3:
        raise ValueError(f"hat erwartet Vektoren der Länge 3, nicht {w.shape}")
    W = np.zeros(w.shape[:-1] + (3, 3))
    x, y, z = w[..., 0], w[..., 1], w[..., 2]
    W[..., 0, 1], W[..., 0, 2] = -z, y
    W[..., 1, 0], W[..., 1, 2] = z, -x
    W[..., 2, 0], W[..., 2, 1] = -y, x
    return W


def vee(W: np.ndarray) -> np.ndarray:
    W = np.asarray(W, dtype=float)
    if W.shape[-2:] != (3, 3):
        raise ValueError(f"vee erwartet 3x3-Matrizen, nicht {W.shape}")
    return 0.5 * np.stack(
        [W[..., 2, 1] - W[..., 1, 2],
         W[..., 0, 2] - W[..., 2, 0],
         W[..., 1, 0] - W[..., 0, 1]],
        axis=-1,
    )


def exp(w: np.ndarray) -> np.ndarray:
    w = np.asarray(w, dtype=float)
    theta = np.linalg.norm(w, axis=-1)[..., None, None]
    A = np.sinc(theta / np.pi) # nach Rodrigues-Formel
    B = 0.5 * np.sinc(theta / (2 * np.pi)) ** 2
    W = hat(w)
    return np.eye(3) + A * W + B * (W @ W)


def log(R: np.ndarray) -> np.ndarray:
    R = np.asarray(R, dtype=float)
    if R.shape[-2:] != (3, 3):
        raise ValueError(f"log erwartet 3x3-Matrizen, nicht {R.shape}")

    batch_shape = R.shape[:-2]
    Rf = R.reshape(-1, 3, 3)

    v = vee(Rf)
    sin_t = np.linalg.norm(v, axis=-1)
    cos_t = np.clip((np.trace(Rf, axis1=-2, axis2=-1) - 1.0) / 2.0, -1.0, 1.0)
    theta = np.arctan2(sin_t, cos_t)

    out = np.empty((Rf.shape[0], 3))

    small = theta <= _SYM_BRANCH_ANGLE
    if np.any(small):
        factor = 1.0 / np.sinc(theta[small] / np.pi)
        out[small] = factor[:, None] * v[small]

    large = ~small
    if np.any(large):
        Rl, vl = Rf[large], v[large]
        ct, th = cos_t[large], theta[large]
        S = 0.5 * (Rl + np.swapaxes(Rl, -1, -2))
        aaT = (S - ct[:, None, None] * np.eye(3)) / (1.0 - ct)[:, None, None]
        j = np.argmax(np.diagonal(aaT, axis1=-2, axis2=-1), axis=-1)
        idx = np.arange(len(j))
        a = aaT[idx, :, j] / np.sqrt(aaT[idx, j, j])[:, None]
        a /= np.linalg.norm(a, axis=-1, keepdims=True)
        sign = np.where(np.einsum("ij,ij->i", a, vl) < 0.0, -1.0, 1.0)
        out[large] = (sign * th)[:, None] * a

    return out.reshape(batch_shape + (3,))


def angle(R: np.ndarray) -> np.ndarray:
    R = np.asarray(R, dtype=float)
    sin_t = np.linalg.norm(vee(R), axis=-1)
    cos_t = np.clip((np.trace(R, axis1=-2, axis2=-1) - 1.0) / 2.0, -1.0, 1.0)
    return np.arctan2(sin_t, cos_t)


def geodesic_distance(R: np.ndarray, S: np.ndarray) -> np.ndarray:
    return angle(np.swapaxes(R, -1, -2) @ S)


def chordal_distance(R: np.ndarray, S: np.ndarray) -> np.ndarray:
    return np.linalg.norm(np.asarray(R) - np.asarray(S), axis=(-2, -1))


def is_rotation(R: np.ndarray, tol: float = 1e-9) -> np.ndarray:
    R = np.asarray(R, dtype=float)
    orth = np.linalg.norm(np.swapaxes(R, -1, -2) @ R - np.eye(3), axis=(-2, -1))
    det = np.linalg.det(R)
    return (orth < tol) & (np.abs(det - 1.0) < tol)


def project_to_so3(M: np.ndarray) -> np.ndarray:
    U, _, Vt = np.linalg.svd(np.asarray(M, dtype=float)) # Use Frobenius Norm
    d = np.sign(np.linalg.det(U @ Vt))
    d = np.where(d == 0, 1.0, d)
    D = np.zeros(U.shape)
    D[..., 0, 0] = 1.0
    D[..., 1, 1] = 1.0
    D[..., 2, 2] = d
    return U @ D @ Vt


def quat_to_matrix(q: np.ndarray) -> np.ndarray:
    q = np.asarray(q, dtype=float)
    q = q / np.linalg.norm(q, axis=-1, keepdims=True)
    w, x, y, z = q[..., 0], q[..., 1], q[..., 2], q[..., 3]
    R = np.empty(q.shape[:-1] + (3, 3))
    R[..., 0, 0] = 1 - 2 * (y * y + z * z)
    R[..., 0, 1] = 2 * (x * y - w * z)
    R[..., 0, 2] = 2 * (x * z + w * y)
    R[..., 1, 0] = 2 * (x * y + w * z)
    R[..., 1, 1] = 1 - 2 * (x * x + z * z)
    R[..., 1, 2] = 2 * (y * z - w * x)
    R[..., 2, 0] = 2 * (x * z - w * y)
    R[..., 2, 1] = 2 * (y * z + w * x)
    R[..., 2, 2] = 1 - 2 * (x * x + y * y)
    return R


def random_rotation(size: int | tuple[int, ...] | None = None, rng: np.random.Generator | None = None) -> np.ndarray:
    rng = np.random.default_rng() if rng is None else rng
    shape = () if size is None else (size,) if np.isscalar(size) else tuple(size)
    q = rng.standard_normal(shape + (4,))
    return quat_to_matrix(q)


def perturb(R: np.ndarray, sigma: float, rng: np.random.Generator | None = None) -> np.ndarray:
    rng = np.random.default_rng() if rng is None else rng
    R = np.asarray(R, dtype=float)
    eps = sigma * rng.standard_normal(R.shape[:-2] + (3,))
    return R @ exp(eps)
