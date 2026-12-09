"""Spiral sea-shell surface (numpy only, used by scene.py in bpy and by make_textures.py in env anim).

Log-spiral tube: at angle th (th <= 0, th = 0 is the open end), scale g = exp(B th). Tube centre
C = g (R cos th, R sin th, -HC), tube radius g A, cross-section circle in the plane of the radial direction and the axis.
The mesh is then turned so the opening faces the camera side, rests on z = 0, and is scaled so its largest extent is 1.
UV: u = (g - g0) / (1 - g0) (arc length along the spiral, so the big last whorl gets half the texture),
v = phi / 2 pi around the tube.
"""
import numpy as np

TURNS = 4.3
K = 1.95                     # growth per turn
B = np.log(K) / (2 * np.pi)
R, A, HC = 1.0, 0.80, 1.85
TH0 = -TURNS * 2 * np.pi
G0 = np.exp(B * TH0)
NTH, NPH = 300, 72
FLARE = 0.10                 # lip flare at the opening
# where the opening faces and where the spire points (world, before normalisation)
FACE = np.array([0.30, -1.0, -0.12])
UP = np.array([-0.55, 0.55, 0.85])


def _frame():
    """rotation matrix taking shell coords to world coords."""
    t0 = np.array([B * R, R, -B * HC])                     # tangent at th = 0
    t0 /= np.linalg.norm(t0)
    z = np.array([0.0, 0.0, 1.0])
    zl = z - t0 * (z @ t0)
    zl /= np.linalg.norm(zl)
    xl = np.cross(zl, t0)
    f = FACE / np.linalg.norm(FACE)
    u = UP - f * (UP @ f)
    u /= np.linalg.norm(u)
    x = np.cross(u, f)
    L = np.stack([t0, zl, xl], 1)
    W = np.stack([f, u, x], 1)
    return W @ L.T


ROT = _frame()


def raw(th, ph):
    """points (..., 3) in shell coords."""
    g = np.exp(B * th)
    flare = 1 + FLARE * np.exp(th / 0.35)
    er = np.stack([np.cos(th), np.sin(th), np.zeros_like(th)], -1)
    ez = np.array([0.0, 0.0, 1.0])
    C = g[..., None] * (R * er + np.array([0, 0, -HC]))
    rr = (g * A * flare)[..., None]
    return C + rr * (np.cos(ph)[..., None] * er + np.sin(ph)[..., None] * ez)


def _norm():
    th = np.linspace(TH0, 0, NTH)
    ph = np.linspace(0, 2 * np.pi, NPH, endpoint=False)
    TT, PP = np.meshgrid(th, ph, indexing="ij")
    P = raw(TT, PP) @ ROT.T
    lo, hi = P.min((0, 1)), P.max((0, 1))
    s = 1.0 / (hi - lo).max()
    off = np.array([-(lo[0] + hi[0]) / 2, -(lo[1] + hi[1]) / 2, -lo[2] + 0.02 / s])  # sinks a bit into the sand
    return s, off, (hi - lo) * s


SCALE, OFF, EXTENT = _norm()


def world(th, ph):
    return (raw(th, ph) @ ROT.T + OFF) * SCALE


def grid():
    """vertices (NTH, NPH, 3), uv (NTH, NPH, 2) of the unit shell."""
    th = np.linspace(TH0, 0, NTH)
    ph = np.linspace(0, 2 * np.pi, NPH, endpoint=False)
    TT, PP = np.meshgrid(th, ph, indexing="ij")
    V = world(TT, PP)
    g = np.exp(B * TT)
    U = np.stack([(g - G0) / (1 - G0), PP / (2 * np.pi)], -1)
    return V, U


def opening():
    """centre, outward normal and radius of the opening (unit shell, world coords)."""
    ph = np.linspace(0, 2 * np.pi, 64, endpoint=False)
    P = world(np.zeros_like(ph), ph)
    c = P.mean(0)
    t0 = np.array([B * R, R, -B * HC]) @ ROT.T
    t0 /= np.linalg.norm(t0)
    return c, t0, float(np.linalg.norm(P - c, axis=1).mean())


def u_of_th(th):
    return (np.exp(B * th) - G0) / (1 - G0)


def paint_spot(view=np.array([-0.25, -1.0, 0.18]), th=-1.9):
    """(u, v) on the last whorl at angle th whose normal faces the view direction best, plus the metric
    (scene units per unit u and per unit v) there, for a painting without stretch."""
    ph = np.linspace(0, 2 * np.pi, 720, endpoint=False)
    T = np.full_like(ph, th)
    P = world(T, ph)
    e = 1e-3
    du = (world(T + e, ph) - world(T - e, ph)) / (2 * e)
    dv = (world(T, ph + e) - world(T, ph - e)) / (2 * e)
    n = np.cross(du, dv)
    n /= np.linalg.norm(n, axis=1, keepdims=True)
    vd = view / np.linalg.norm(view)
    k = int(np.argmax(n @ vd))
    g = np.exp(B * th)
    dudth = B * g / (1 - G0)
    m_u = np.linalg.norm(du[k]) / dudth                    # scene units per unit u
    m_v = np.linalg.norm(dv[k]) * 2 * np.pi                # scene units per unit v
    return float(u_of_th(th)), float(ph[k] / (2 * np.pi)), float(m_u), float(m_v), P[k], n[k]


if __name__ == "__main__":
    print("extent", EXTENT, "opening", opening(), "paint", paint_spot())
