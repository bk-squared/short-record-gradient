"""Coupled-resonator filter in the time domain: S-parameters, sensitivities and what a finite simulation leaves out."""
import numpy as np
from scipy.linalg import expm


def prototype(order, return_loss_db=None):
    """Lowpass element values g0 ... g(n+1): Butterworth, or Chebyshev with the given return loss."""
    k = np.arange(1, order + 1)
    sines = np.sin((2 * k - 1) * np.pi / (2 * order))
    if return_loss_db is None:
        return np.r_[1.0, 2 * sines, 1.0]
    ripple = 1 / np.sqrt(10 ** (return_loss_db / 10) - 1)
    width = np.sinh(np.arcsinh(1 / ripple) / order)
    c = width ** 2 + np.sin(k * np.pi / order) ** 2
    g = [1.0, 2 * sines[0] / width]
    for i in range(1, order):
        g.append(4 * sines[i - 1] * sines[i] / (c[i - 1] * g[-1]))
    g.append(1.0 if order % 2 else 1 / np.tanh(np.arcsinh(1 / ripple) / 2) ** 2)
    return np.array(g)


class Filter:
    """da/dt = A a + b, A = -(jM + diag(R1, 0, ..., Rn)); frequency and rates in half passbands."""

    def __init__(self, g):
        self.order = n = len(g) - 2
        self.coupling = np.zeros((n, n))
        for i in range(n - 1):
            self.coupling[i, i + 1] = self.coupling[i + 1, i] = 1 / np.sqrt(g[i + 1] * g[i + 2])
        self.r1, self.rn = 1 / (g[0] * g[1]), 1 / (g[n] * g[n + 1])

    def matrix(self):
        loading = np.zeros((self.order, self.order))
        loading[0, 0] += self.r1
        loading[-1, -1] += self.rn
        return -(1j * self.coupling + loading)

    def slowest_decay(self):
        return min(-np.linalg.eigvals(self.matrix()).real)

    def parameters(self):
        """Name, kind and derivative of A for each resonator frequency, coupling and the loading of port 1."""
        for i in range(self.order):
            for j in (i, i + 1):
                if j == self.order:
                    continue
                d = np.zeros((self.order, self.order), complex)
                d[i, j] = d[j, i] = -1j
                yield (f'f{i + 1}', 'frequency', d) if i == j else (f'M{i + 1},{j + 1}', 'coupling', d)
        d = np.zeros((self.order, self.order), complex)
        d[0, 0] = -1
        yield 'R1', 'external', d

    def responses(self, derivative, frequencies, times):
        """For S11 and S21: value, sensitivity, and the parts of both that arrive after each time.

        The block matrix [[A, dA], [0, A]] carries a response and its sensitivity together, so the
        part after time T is its resolvent times exp(-jwT) times its matrix exponential, without
        time stepping. R1 also enters the port gains, which gives the second term of the sensitivity.
        """
        n = self.order
        block = np.block([[self.matrix(), derivative], [np.zeros((n, n)), self.matrix()]])
        resolvent = np.linalg.inv(1j * frequencies[:, None, None] * np.eye(2 * n) - block)
        exponentials = [expm(block * t) for t in times]
        phases = [np.exp(-1j * frequencies * t) for t in times]
        loading = derivative[0, 0].real != 0
        through = 2 * np.sqrt(self.r1 * self.rn)
        result = {}
        for name, row, gain, gain_derivative, offset in (
                ('S11', 0, -2 * self.r1, -2.0 * loading, 1),
                ('S21', n - 1, through, through / (2 * self.r1) * loading, 0)):
            x = resolvent[:, row, :]
            late = np.array([[x @ e[:, 0] * p, x @ e[:, n] * p] for e, p in zip(exponentials, phases)])
            result[name] = (gain * x[:, 0] + offset, gain * x[:, n] + gain_derivative * x[:, 0],
                            gain * late[:, 0], gain * late[:, 1] + gain_derivative * late[:, 0])
        return result
