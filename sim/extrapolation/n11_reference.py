"""Independent reduced-residual derivatives for the synthetic N-11 check."""

import sys as _public_sys
from pathlib import Path as _PublicPath
_public_sim = next(p for p in _PublicPath(__file__).resolve().parents if p.name == "sim")
_public_sys.path[:0] = [str(_PublicPath(__file__).resolve().parent), str(_public_sim)] + [str(p) for p in sorted(_public_sim.iterdir()) if p.is_dir()]
import numpy as np
from scipy.optimize import least_squares, root


def synthetic():
    """Build a stationary two-pole fit with a nonzero tangent-orthogonal residual."""
    t = np.linspace(0, 1, 120)
    poles = np.array([-.6+5j, -1.4-7j])
    c = np.array([[1.+.2j, .4-.1j], [.3+.1j, -.8+.2j]])
    b = np.exp(t[:, None]*poles)
    predicted = b@c
    d = (t[:, None, None]*b[:, :, None]*c[None, :, :]).transpose(0, 2, 1).reshape(-1, 2)
    residues = np.kron(b, np.eye(2))
    joint = np.concatenate((residues, 1j*residues, d, 1j*d), axis=1)
    tangent = np.concatenate((joint.real, joint.imag), axis=0)
    random = np.random.default_rng(11).normal(size=predicted.size*2)
    orthogonal = random-tangent@np.linalg.lstsq(tangent, random, rcond=None)[0]
    y = predicted+.03*(orthogonal[:predicted.size]+1j*orthogonal[predicted.size:]).reshape(predicted.shape)
    dp = np.array([.2+.4j, -.3+.1j])
    dc = np.array([[.1+.1j, -.2j], [.03, -.04+.02j]])
    return t, y, b@dc+(t[:, None]*b*dp)@c, poles


def real_vector(z):
    """Stack all real entries before all imaginary entries."""
    return np.r_[z.real.ravel(), z.imag.ravel()]


def reduced(t, data, x):
    """Return residual and both real-coordinate Golub-Pereyra Jacobian terms."""
    k = len(x)//2
    b = np.exp(t[:, None]*(x[:k]+1j*x[k:]))
    inverse = np.linalg.pinv(b)
    c = inverse@data
    r = data-b@c
    first, second = [], []
    for coordinate in range(2*k):
        db = np.zeros_like(b)
        j = coordinate % k
        db[:, j] = t*b[:, j]*(1 if coordinate < k else 1j)
        v = db@c
        first.append(real_vector(-v+b@(inverse@v)))
        second.append(real_vector(-inverse.conj().T@(db.conj().T@r)))
    return real_vector(r), np.column_stack(first), np.column_stack(second)


def gradient(t, data, x):
    """Evaluate the analytic real gradient of half the squared reduced residual."""
    r, first, second = reduced(t, data, x)
    return (first+second).T@r


def implicit(t, y, dy, poles, step=1e-4):
    """Differentiate the real stationarity equation using a central-difference Hessian."""
    x = real_vector(poles)
    axes = np.eye(len(x))*step
    hessian = np.column_stack([(gradient(t, y, x+e)-gradient(t, y, x-e))/(2*step) for e in axes])
    r, first, second = reduced(t, y, x)
    jac = first+second
    tangent = real_vector(dy)
    full = np.linalg.solve(hessian, -jac.T@tangent)
    gp = np.linalg.lstsq(jac, -tangent, rcond=None)[0]
    kaufman = np.linalg.lstsq(first, -tangent, rcond=None)[0]
    first_rhs = np.linalg.solve(hessian, -first.T@tangent)
    second_rhs = np.linalg.solve(hessian, -second.T@tangent)
    return dict(full=full[:2]+1j*full[2:], gp=gp[:2]+1j*gp[2:],
                kaufman=kaufman[:2]+1j*kaufman[2:],
                first_rhs=first_rhs[:2]+1j*first_rhs[2:],
                second_rhs=second_rhs[:2]+1j*second_rhs[2:],
                hessian=hessian, residual_hessian=hessian-jac.T@jac,
                gradient_norm=np.linalg.norm(jac.T@r))


def refit(t, data, poles, analytic=False):
    """Refit with either the original numerical Jacobian or an independent analytic one."""
    x = real_vector(poles)
    def fun(v):
        """Evaluate the original test's directly eliminated residual."""
        b = np.exp(t[:, None]*(v[:2]+1j*v[2:]))
        return real_vector(data-b@np.linalg.lstsq(b, data, rcond=None)[0])
    jac = (lambda v: sum(reduced(t, data, v)[1:])) if analytic else '3-point'
    fit = least_squares(fun, x, jac=jac, ftol=1e-13, xtol=1e-13,
                        gtol=1e-13, max_nfev=200)
    if analytic == 'polished':
        solution = root(lambda v: gradient(t, data, v), fit.x, tol=1e-11)
        fit.x = solution.x
        fit.root_success = solution.success
        fit.root_nfev = solution.nfev
        fit.stationarity_norm = np.linalg.norm(gradient(t, data, fit.x), ord=np.inf)
        fit.cost = .5*np.linalg.norm(fun(fit.x))**2
    return fit
