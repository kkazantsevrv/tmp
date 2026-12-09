import glob
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import mpmath as mp

mp.mp.dps = 64          # для qd-файлов поставьте 64

def nstrt(x, n):
    """Выводит n значащих цифр без округления."""
    x = mp.mpf(x)
    n = int(n)

    if n < 1:
        raise ValueError("n must be >= 1")

    if x == 0:
        return "0"

    sign = "-" if x < 0 else ""
    x = abs(x)

    with mp.workdps(mp.mp.dps + 10):
        e = int(mp.floor(mp.log10(x)))
        scale = mp.power(10, n - 1 - e)
        k = int(mp.floor(x * scale))

    digits = str(k).zfill(n)

    if len(digits) > n:
        e += len(digits) - n
        digits = digits[:n]

    # Расположение десятичной точки
    p = e + 1

    if p <= 0:
        result = "0." + "0" * (-p) + digits
    elif p >= n:
        result = digits + "0" * (p - n)
    else:
        result = digits[:p] + "." + digits[p:]

    # Убираем незначащие нули в конце
    if "." in result:
        result = result.rstrip("0").rstrip(".")

    return sign + result

class Solution:
    """Решение при одном A, прочитанное из .coef (stokes_elip_my.cpp). Все вычисления — в mpmath."""

    def __init__(self, filename=None):
        self.A = []
        self.N = []
        self.c2 = []
        self.steep = []
        self.T = []
        self.V = []
        if filename is not None:
            self.open_with_A(filename)

    # ------------------------------------------------------------------ чтение
    def open_with_A(self, filename):
        with open(filename, "r") as f:
            for line in f:
                values = line.split()
                if not values or values[0].startswith('#'):
                    continue
                self.A.append(mp.mpf(values[0]))
                self.N.append(mp.mpf(values[1]))
                self.c2.append(mp.mpf(values[6]))
                self.steep.append(mp.mpf(values[7]))
                self.T.append(mp.mpf(values[8]))
                self.V.append(mp.mpf(values[9]))

    @staticmethod
    def _asym_params():
        mu = mp.findroot(lambda m: mp.sqrt(3) * m * mp.tanh(m * mp.pi / 2) - 1, 0.7)
        return mu

    def _lsq(self, F: str, A_min, A_max):
        mu = self._asym_params()

        A_min = mp.mpf(str(A_min))
        A_max = mp.mpf(str(A_max))

        if A_min > A_max:
            raise ValueError("A_min must be <= A_max")
        indices = [
            i for i, A in enumerate(self.A)
            if A_min <= A <= A_max
        ]

        A_data = [self.A[i] for i in indices]
        if F == "c2": F_data = [self.c2[i] for i in indices]
        elif F == "H": F_data = [self.steep[i] / (1 - mp.exp(-2 * self.A[i])) for i in indices ]
        elif F == "T": F_data = [self.T[i] for i in indices]
        elif F == "V": F_data = [self.V[i] for i in indices]
        else:
            raise ValueError("F must be 'c2', 'H', 'T' or 'V'")

        theta = [3 * mu * A for A in A_data]
        col0 = [mp.mpf(1) for _ in A_data]
        col1 = [mp.exp(-3 * A) * mp.cos(t) for A, t in zip(A_data, theta)]
        col2 = [mp.exp(-3 * A) * mp.sin(t) for A, t in zip(A_data, theta)]

        s0 = mp.sqrt(sum(x*x for x in col0))
        s1 = mp.sqrt(sum(x*x for x in col1))
        s2 = mp.sqrt(sum(x*x for x in col2))

        M = mp.matrix([
            [col0[i] / s0, col1[i] / s1, col2[i] / s2]
            for i in range(len(A_data))
        ])

        Y = mp.matrix(F_data)

        coeffs, residual = mp.qr_solve(M, Y)

        F_lim = coeffs[0] / s0
        p = coeffs[1] / s1
        q = coeffs[2] / s2

        aM = mp.sqrt(p**2 + q**2) / abs(F_lim)
        bM = mp.atan2(q, p)

        print(f"--- {F} ---")
        print("F_lim =", nstrt(F_lim, 64))
        print("p     =", nstrt(p, 40))
        print("q     =", nstrt(q, 40))
        print("aM    =", nstrt(aM, 33))
        print("bM    =", nstrt(bM, 33))
        print("residual =", nstrt(residual, 33))

        return F_lim, aM, bM
    
    def plot_asymp(self, fits, save=None):
        """Все четыре величины (c2, H, T, V) на одном полотне 2x2.
        fits = {"c2": (F*, aM, bM), "H": (...), "T": (...), "V": (...)}.
        Ω(A) = (F/F* - 1) e^{3A} / a_M  против  cos(3μA - b_M)."""
        import numpy as np

        mu = self._asym_params()
        mu_f = float(mu)
        A_float = np.array([float(Ai) for Ai in self.A])
        A_fine = np.linspace(A_float.min(), A_float.max(), 2000)

        data = {
            "c2": self.c2,
            "H":  [st / (1 - mp.exp(-2 * Ai)) for st, Ai in zip(self.steep, self.A)],
            "T":  self.T,
            "V":  self.V,
        }
        # (буква панели, обозначение F, обозначение F*, цвет)
        style = {
            "c2": ("a", r"c^{2}",            r"(c_*^2)^*", "tab:orange"),
            "H":  ("b", r"H/(1-e^{-2A})",    r"H^*",       "tab:green"),
            "T":  ("c", r"T",                r"T^*",       "tab:red"),
            "V":  ("d", r"V",                r"V^*",       "tab:purple"),
        }
        # все точки — кружки, чтобы одинаково читались в статье
        marker = "o"

        plt.rcParams.update({"mathtext.fontset": "cm", "font.family": "serif"})
        fig, axes = plt.subplots(2, 2, figsize=(12, 7), sharex=True, sharey=True)

        for ax, key in zip(axes.flat, ["c2", "H", "T", "V"]):
            F_lim, aM, bM = fits[key]
            letter, Fs, Flim_s, color = style[key]

            omega = [float((Fi / F_lim - 1) * mp.exp(3 * Ai) / aM)
                     for Fi, Ai in zip(data[key], self.A)]
            cs = np.cos(3 * mu_f * A_fine - float(bM))

            ax.plot(A_fine, cs, '-', color='0.25', lw=1.2, zorder=1)
            ax.plot(A_float, omega, marker, color=color, mec='k', mew=0.4, ms=4.8,
                    alpha=0.9, zorder=2)

            ax.axhline(0, color='gray', lw=0.6, zorder=0)
            ax.set_ylim(-1.6, 1.6)
            ax.set_xlim(A_float.min(), A_float.max())
            ax.grid(True, linestyle=':', alpha=0.6)
            ax.tick_params(direction='in', top=True, right=True)

            ax.set_title(rf'$({letter})\ \ F = {Fs}$:  ${Flim_s}$ = {nstrt(F_lim, 10)}...,  '
                         rf'$a_M$ = {nstrt(aM, 6)}...,  $b_M$ = {nstrt(bM, 6)}...',
                         fontsize=10, loc='left')

        for ax in axes[1]:
            ax.set_xlabel('$A$', fontsize=12)
        for ax in axes[:, 0]:
            ax.set_ylabel(r'$\Omega(A)$', fontsize=12)

        # единая крупная легенда под панелями — надписи хорошо видны в статье
        handles = [
            Line2D([], [], color='0.25', lw=1.2),
            Line2D([], [], ls='none', marker=marker, color='0.35',
                   mec='k', mew=0.5, ms=7),
        ]
        labels = [r'$\cos(3\mu A - b_M)$',
                  r'$\Omega = (F/F^* - 1)\,e^{3A}/a_M$']

        #fig.suptitle(rf'$\mu$ = {nstrt(mu, 8)}...', fontsize=11, x=0.99, ha='right')
        fig.tight_layout(rect=(0, 0.06, 1, 1))
        fig.legend(handles, labels, loc='lower center', ncol=2, fontsize=17,
                   frameon=False, bbox_to_anchor=(0.5, 0.0),
                   handlelength=1.9, columnspacing=2.5, handletextpad=0.8)

        if save:
            fig.savefig(save, dpi=300, bbox_inches='tight')
        return fig, axes

    # def tau(self):
        

if __name__ == "__main__":
    sol = Solution(filename="results/N1/stokes.tab")
    i = len(sol.A) - 1

    A_max = sol.A[i]
    c2_lim = sol.c2[i]                          
    H_lim  = sol.steep[i] / (1 - mp.exp(-2 * A_max))

    l, r = 25, 40
    fits = {F: sol._lsq(F, l, r) for F in ("c2", "H", "T", "V")}

    sol.plot_asymp(fits, save="asymp.pdf")
    plt.show()
