"""
Homework 3 -- Programming exercise: norms and numerical derivatives
Lecture 3 (Vector Calculus and Optimization), Sections 1-5.

Run:  python3 homework3.py
Produces:  norms.png, finite_differences.png  and the printed output below.
"""

import numpy as np
import matplotlib.pyplot as plt

rng = np.random.default_rng(0)


# ----------------------------------------------------------------------
# (a)  Unit circles of the l1, l2 and l-infinity norms, and the
#      best constants of Theorem 1.27 (equivalence of norms)
# ----------------------------------------------------------------------

def part_a():
    print("=" * 70)
    print("(a)  Unit circles and equivalence of norms (Theorem 1.27)")
    print("=" * 70)

    # --- the three unit circles -------------------------------------------
    t = np.linspace(0, 2 * np.pi, 1001)

    # l2: the Euclidean circle
    c2 = np.vstack([np.cos(t), np.sin(t)])

    # l1: the square with corners (+-1, 0), (0, +-1); normalise the circle
    v = np.vstack([np.cos(t), np.sin(t)])
    c1 = v / np.abs(v).sum(axis=0)                 # ||x||_1 = 1
    cinf = v / np.abs(v).max(axis=0)               # ||x||_inf = 1

    plt.figure(figsize=(5.2, 5.2))
    plt.plot(c1[0], c1[1], label=r"$\|x\|_1=1$")
    plt.plot(c2[0], c2[1], label=r"$\|x\|_2=1$")
    plt.plot(cinf[0], cinf[1], label=r"$\|x\|_\infty=1$")
    plt.gca().set_aspect("equal")
    plt.grid(alpha=0.3)
    plt.legend(loc="upper right", fontsize=9)
    plt.title("Unit circles of the three norms on $\\mathbb{R}^2$")
    plt.xlabel("$x_1$")
    plt.ylabel("$x_2$")
    plt.tight_layout()
    plt.savefig("norms.png", dpi=150)
    plt.close()
    print("saved norms.png")

    # --- 10 000 unit vectors ----------------------------------------------
    theta = np.linspace(0, 2 * np.pi, 10_000, endpoint=False)
    U = np.vstack([np.cos(theta), np.sin(theta)])   # 2 x 10000, ||u||_2 = 1

    n1 = np.abs(U).sum(axis=0)
    ninf = np.abs(U).max(axis=0)

    print(f"min ||u||_1    = {n1.min():.6f}   (best constant 1       = {1.0:.6f})")
    print(f"max ||u||_1    = {n1.max():.6f}   (best constant sqrt2   = {np.sqrt(2):.6f})")
    print(f"min ||u||_inf  = {ninf.min():.6f}   (best constant 1/sqrt2 = {1/np.sqrt(2):.6f})")
    print(f"max ||u||_inf  = {ninf.max():.6f}   (best constant 1       = {1.0:.6f})")
    print("argmin ||u||_1  at theta =", np.round(theta[np.argmin(n1)], 6),
          " argmax at theta =", np.round(theta[np.argmax(n1)], 6), "(a diagonal direction)")
    print()


# ----------------------------------------------------------------------
# (b)  numerical_jacobian and gradient checking
# ----------------------------------------------------------------------

def numerical_jacobian(F, x, h=1e-6):
    """Approximate the Jacobian of F: R^n -> R^m at x, column by column,
    with central differences (Proposition 2.9)."""
    x = np.asarray(x, dtype=float)
    n = x.size
    F0 = np.atleast_1d(np.asarray(F(x), dtype=float))
    m = F0.size
    J = np.empty((m, n))
    for j in range(n):
        e = np.zeros(n)
        e[j] = h
        Fp = np.atleast_1d(np.asarray(F(x + e), dtype=float))
        Fm = np.atleast_1d(np.asarray(F(x - e), dtype=float))
        J[:, j] = (Fp - Fm) / (2 * h)
    return J


def sigmoid(t):
    return 1.0 / (1.0 + np.exp(-t))


def dsigmoid(t):
    s = sigmoid(t)
    return s * (1 - s)


# Problem 7(a):  F(x,y) = (x + y^2, xy)^T
def F7a(v):
    x, y = v
    return np.array([x + y**2, x * y])


def DF7a(v):
    x, y = v
    return np.array([[1.0, 2 * y],
                     [y, x]])


# Problem 7(c):  f(x) = sigma(Wx + b)
W = np.array([[1.0, 2.0],
              [-1.0, 1.0]])
b = np.array([-3.0, 0.0])


def F7c(x):
    return sigmoid(W @ x + b)


def DF7c(x):
    return np.diag(dsigmoid(W @ x + b)) @ W


# Problem 8(c):  L(w) = (sigma(w^T x) - y)^2,  grad L = 2(p-y) p(1-p) x
def L8c(w, x, y):
    p = sigmoid(w @ x)
    return (p - y) ** 2


def grad8c(w, x, y):
    p = sigmoid(w @ x)
    return 2 * (p - y) * p * (1 - p) * x


def part_b():
    print("=" * 70)
    print("(b)  numerical_jacobian: gradient checking at 5 random points")
    print("=" * 70)

    # Problem 7(a)
    err = 0.0
    for _ in range(5):
        v = rng.normal(size=2)
        err = max(err, np.abs(numerical_jacobian(F7a, v) - DF7a(v)).max())
    print(f"Problem 7(a)  DF(x,y)        : largest absolute error = {err:.3e}")

    # Problem 7(c)
    err = 0.0
    for _ in range(5):
        x = rng.normal(size=2)
        err = max(err, np.abs(numerical_jacobian(F7c, x) - DF7c(x)).max())
    print(f"Problem 7(c)  Df(x)=diag(s')W: largest absolute error = {err:.3e}")

    # Problem 8(c):  the gradient is the transpose of the 1 x n Jacobian
    err = 0.0
    for _ in range(5):
        w = rng.normal(size=2)
        x = rng.normal(size=2)
        y = 1.0
        J = numerical_jacobian(lambda ww: L8c(ww, x, y), w)
        err = max(err, np.abs(J.ravel() - grad8c(w, x, y)).max())
    print(f"Problem 8(c)  grad L(w)      : largest absolute error = {err:.3e}")

    # the worked example of Problem 7(a) and 7(c)
    print()
    print("check of the hand computations:")
    print("  DF(1,2) =\n", DF7a(np.array([1.0, 2.0])))
    print("  Df(1,1) =\n", DF7c(np.array([1.0, 1.0])),
          "  det =", round(float(np.linalg.det(DF7c(np.array([1.0, 1.0])))), 6))
    print("  grad L((1,-0.5)) =",
          grad8c(np.array([1.0, -0.5]), np.array([1.0, 2.0]), 1.0))
    print()


# ----------------------------------------------------------------------
# (c)  Forward and central differences for u(x) = x^3 at x = 1
# ----------------------------------------------------------------------

def part_c():
    print("=" * 70)
    print("(c)  Finite differences for u(x) = x^3 at x = 1 (u'(1) = 3)")
    print("=" * 70)

    u = lambda x: x ** 3
    exact = 3.0

    hs = np.array([10.0 ** (-k) for k in range(1, 13)])
    fwd = np.abs((u(1 + hs) - u(1)) / hs - exact)
    cen = np.abs((u(1 + hs) - u(1 - hs)) / (2 * hs) - exact)

    print(f"{'h':>10} {'forward error':>16} {'central error':>16}")
    for h, ef, ec in zip(hs, fwd, cen):
        print(f"{h:10.0e} {ef:16.3e} {ec:16.3e}")

    # slopes on the left branch, where the truncation error dominates
    sel = slice(0, 4)      # h = 1e-1 ... 1e-4
    sf = np.polyfit(np.log10(hs[sel]), np.log10(fwd[sel]), 1)[0]
    sc_sel = slice(0, 3)   # h = 1e-1 ... 1e-3
    sc = np.polyfit(np.log10(hs[sc_sel]), np.log10(cen[sc_sel]), 1)[0]
    print(f"\nfitted slope, forward difference : {sf:.3f}  (Proposition 2.9: 1)")
    print(f"fitted slope, central difference : {sc:.3f}  (Proposition 2.9: 2)")
    print(f"best h, forward : {hs[np.argmin(fwd)]:.0e}  with error {fwd.min():.2e}")
    print(f"best h, central : {hs[np.argmin(cen)]:.0e}  with error {cen.min():.2e}")

    plt.figure(figsize=(6.4, 4.6))
    plt.loglog(hs, fwd, "o-", label="forward difference")
    plt.loglog(hs, cen, "s-", label="central difference")
    href = hs[:8]
    plt.loglog(href, 3 * href, "--", color="gray", lw=1,
               label=r"$\frac{M_2}{2}h$  (slope 1)")
    plt.loglog(href, href ** 2, ":", color="gray", lw=1.4,
               label=r"$\frac{M_3}{6}h^2$  (slope 2)")
    plt.loglog(hs[5:], 1e-16 / hs[5:], "-.", color="black", lw=1,
               label=r"rounding, $\sim \varepsilon/h$")
    plt.ylim(1e-12, 1e1)
    plt.xlabel("$h$")
    plt.ylabel("absolute error")
    plt.title("Finite-difference errors for $u(x)=x^3$ at $x=1$")
    plt.grid(alpha=0.3, which="both")
    plt.legend(fontsize=8)
    plt.tight_layout()
    plt.savefig("finite_differences.png", dpi=150)
    plt.close()
    print("\nsaved finite_differences.png")


if __name__ == "__main__":
    part_a()
    part_b()
    part_c()
