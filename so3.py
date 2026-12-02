import numpy as np

# Lie-Algebra Abbildungen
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