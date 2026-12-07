"""
check_rank_and_eigenvalues.py
-----------------------------
1. Checks unconstrained elemental stiffness rank, rigid-body zero-energy modes,
   and spectral condition numbers on distorted geometries (3N, 4N, DKT, DKMQ).
2. Compares global free-vibration natural frequencies against exact analytical
   Reissner-Mindlin plate eigenvalues across thin (a/t = 1000) and thick (a/t = 10)
   regimes, isolating the gain of the proposed 3rd-order adaptive mass matrix
   over standard DKT (linear mass) and DKMQ (bilinear mass).
"""

import os
import sys
import numpy as np
import scipy.linalg as la
import scipy.sparse as sp
from scipy.sparse.linalg import eigsh
import matplotlib.pyplot as plt

# Search current, parent, and grandparent folders for your element modules
_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
for candidate in [_THIS_DIR, os.path.dirname(_THIS_DIR), os.path.dirname(os.path.dirname(_THIS_DIR))]:
    if candidate not in sys.path:
        sys.path.insert(0, candidate)

import BCN3 as rmp3
import BCN4 as rmp4


# =============================================================================
# Lightweight Node Wrapper (matches node.Id, node.X(), node.Y() interface)
# =============================================================================
class SimpleNode:
    def __init__(self, node_id, x, y):
        self.Id = int(node_id)
        self._x = float(x)
        self._y = float(y)

    def X(self):
        return self._x

    def Y(self):
        return self._y


# =============================================================================
# Reference Elements: Standalone DKT (Batoz 1980) & DKMQ (Katili 1993)
# Sign convention matches your codebase:
#   DOFs per node: [w, theta_x, theta_y]
#   gamma_xz = dw/dx + theta_y,   gamma_yz = dw/dy - theta_x
#   kappa_x  = -d(theta_y)/dx,    kappa_y  = +d(theta_x)/dy,
#   kappa_xy =  d(theta_x)/dx - d(theta_y)/dy
# =============================================================================
class DKTElement3N:
    """Classical 3-node Discrete Kirchhoff Triangle (Batoz, Bathe & Ho, 1980)."""

    def __init__(self, Id, E, nu, k, t, nodes):
        self.Id = Id
        self.E, self.nu, self.k, self.t = E, nu, k, t
        self.D = E * t**3 / (12.0 * (1.0 - nu**2))
        self.nodes = nodes
        self.X = np.array([n.X() for n in nodes], dtype=float)
        self.Y = np.array([n.Y() for n in nodes], dtype=float)
        self.DoFs = np.array(
            [[3 * (n.Id - 1), 3 * (n.Id - 1) + 1, 3 * (n.Id - 1) + 2] for n in nodes],
            dtype=int,
        ).ravel()

    def InitializeShapeFunctions(self):
        edges = [(0, 1), (1, 2), (2, 0)]
        self.c_e = np.zeros(3)
        self.s_e = np.zeros(3)
        self.T_bubble = np.zeros((3, 9))  # maps 9 DOFs -> hierarchical Delta_theta_bk

        for k_idx, (i, j) in enumerate(edges):
            dx, dy = self.X[j] - self.X[i], self.Y[j] - self.Y[i]
            Lk = np.hypot(dx, dy)
            ck, sk = dx / Lk, dy / Lk
            self.c_e[k_idx], self.s_e[k_idx] = ck, sk

            # Kirchhoff limit (Phi_k = 0):
            # Delta_theta_bk = (3/2) * ((w_j - w_i)/Lk - 0.5*(theta_bi + theta_bj))
            row = np.zeros(9)
            row[3 * i + 0] = -1.5 / Lk
            row[3 * j + 0] = +1.5 / Lk
            row[3 * i + 1] = -0.75 * sk
            row[3 * i + 2] = +0.75 * ck
            row[3 * j + 1] = -0.75 * sk
            row[3 * j + 2] = +0.75 * ck
            self.T_bubble[k_idx] = row

    def JacobianInverse(self):
        J = np.array([
            [self.X[1] - self.X[0], self.Y[1] - self.Y[0]],
            [self.X[2] - self.X[0], self.Y[2] - self.Y[0]],
        ])
        detJ = J[0, 0] * J[1, 1] - J[0, 1] * J[1, 0]
        invJ = np.array([[J[1, 1], -J[0, 1]], [-J[1, 0], J[0, 0]]]) / detJ
        return invJ, detJ

    def CalculateK(self):
        # 3-point mid-edge quadrature (exact for quadratic rotation derivatives)
        pts = [(0.5, 0.0, 1.0 / 6.0), (0.5, 0.5, 1.0 / 6.0), (0.0, 0.5, 1.0 / 6.0)]
        invJ, detJ = self.JacobianInverse()
        K = np.zeros((9, 9))

        for xi, eta, w_gp in pts:
            L = [1.0 - xi - eta, xi, eta]
            dL_dxi = [-1.0, 1.0, 0.0]
            dL_deta = [-1.0, 0.0, 1.0]

            dNx_dxi = np.zeros(9); dNx_deta = np.zeros(9)
            dNy_dxi = np.zeros(9); dNy_deta = np.zeros(9)

            for m in range(3):
                dNx_dxi[3 * m + 1] = dL_dxi[m]
                dNx_deta[3 * m + 1] = dL_deta[m]
                dNy_dxi[3 * m + 2] = dL_dxi[m]
                dNy_deta[3 * m + 2] = dL_deta[m]

            edges = [(0, 1), (1, 2), (2, 0)]
            for k_idx, (i, j) in enumerate(edges):
                dB_dxi = 4.0 * (dL_dxi[i] * L[j] + L[i] * dL_dxi[j])
                dB_deta = 4.0 * (dL_deta[i] * L[j] + L[i] * dL_deta[j])
                ck, sk = self.c_e[k_idx], self.s_e[k_idx]
                tb = self.T_bubble[k_idx]

                dNx_dxi += dB_dxi * sk * tb
                dNx_deta += dB_deta * sk * tb
                dNy_dxi -= dB_dxi * ck * tb
                dNy_deta -= dB_deta * ck * tb

            dNxdx = invJ[0, 0] * dNx_dxi + invJ[0, 1] * dNx_deta
            dNxdy = invJ[1, 0] * dNx_dxi + invJ[1, 1] * dNx_deta
            dNydx = invJ[0, 0] * dNy_dxi + invJ[0, 1] * dNy_deta
            dNydy = invJ[1, 0] * dNy_dxi + invJ[1, 1] * dNy_deta

            w_detJ = abs(detJ) * w_gp
            K += w_detJ * self.D * np.outer(dNxdy, dNxdy - self.nu * dNydx)
            K += w_detJ * self.D * np.outer(dNydx, dNydx - self.nu * dNxdy)
            aux = dNxdx - dNydy
            K += w_detJ * self.D * 0.5 * (1.0 - self.nu) * np.outer(aux, aux)

        return K


class DKMQElement4N:
    """Classical 4-node Discrete Kirchhoff-Mindlin Quadrilateral (Katili, 1993)."""

    def __init__(self, Id, E, nu, k, t, nodes):
        self.Id = Id
        self.E, self.nu, self.k, self.t = E, nu, k, t
        self.G = E / (2.0 * (1.0 + nu))
        self.D = E * t**3 / (12.0 * (1.0 - nu**2))
        self.nodes = nodes
        self.X = np.array([n.X() for n in nodes], dtype=float)
        self.Y = np.array([n.Y() for n in nodes], dtype=float)
        self.DoFs = np.array(
            [[3 * (n.Id - 1), 3 * (n.Id - 1) + 1, 3 * (n.Id - 1) + 2] for n in nodes],
            dtype=int,
        ).ravel()

    def InitializeShapeFunctions(self):
        edges = [(0, 1), (1, 2), (2, 3), (3, 0)]
        self.L_e = np.zeros(4)
        self.c_e = np.zeros(4)
        self.s_e = np.zeros(4)
        self.T_bubble = np.zeros((4, 12))
        self.Gamma_edge = np.zeros((4, 12))
        ks = self.k * self.G * self.t

        for k_idx, (i, j) in enumerate(edges):
            dx, dy = self.X[j] - self.X[i], self.Y[j] - self.Y[i]
            Lk = np.hypot(dx, dy)
            ck, sk = dx / Lk, dy / Lk
            Phi_k = 12.0 * self.D / (ks * Lk**2)
            self.L_e[k_idx], self.c_e[k_idx], self.s_e[k_idx] = Lk, ck, sk

            # Base kinematic mismatch: (w_j - w_i)/Lk - 0.5*(theta_bi + theta_bj)
            mismatch = np.zeros(12)
            mismatch[3 * i + 0] = -1.0 / Lk
            mismatch[3 * j + 0] = +1.0 / Lk
            mismatch[3 * i + 1] = -0.5 * sk
            mismatch[3 * i + 2] = +0.5 * ck
            mismatch[3 * j + 1] = -0.5 * sk
            mismatch[3 * j + 2] = +0.5 * ck

            self.T_bubble[k_idx] = (1.5 / (1.0 + Phi_k)) * mismatch
            self.Gamma_edge[k_idx] = (Phi_k / (1.0 + Phi_k)) * mismatch

    def JacobianInverse(self, xi, eta):
        dN = np.array([
            [-0.25 * (1 - eta),  0.25 * (1 - eta), 0.25 * (1 + eta), -0.25 * (1 + eta)],
            [-0.25 * (1 - xi),  -0.25 * (1 + xi),  0.25 * (1 + xi),   0.25 * (1 - xi)],
        ])
        J = dN @ np.column_stack([self.X, self.Y])
        detJ = J[0, 0] * J[1, 1] - J[0, 1] * J[1, 0]
        invJ = np.array([[J[1, 1], -J[0, 1]], [-J[1, 0], J[0, 0]]]) / detJ
        return invJ, detJ, dN

    def CalculateK(self):
        gp = [-np.sqrt(3.0 / 5.0), 0.0, np.sqrt(3.0 / 5.0)]
        gw = [5.0 / 9.0, 8.0 / 9.0, 5.0 / 9.0]
        ks = self.k * self.G * self.t
        K = np.zeros((12, 12))

        for i_gp in range(3):
            for j_gp in range(3):
                xi, eta = gp[i_gp], gp[j_gp]
                invJ, detJ, dN = self.JacobianInverse(xi, eta)
                w_detJ = abs(detJ) * gw[i_gp] * gw[j_gp]

                # Derivatives of Katili's quadratic edge bubbles P_0..P_3
                dP_dxi = [
                    -xi * (1.0 - eta),
                     0.5 * (1.0 - eta**2),
                    -xi * (1.0 + eta),
                    -0.5 * (1.0 - eta**2),
                ]
                dP_deta = [
                    -0.5 * (1.0 - xi**2),
                    -eta * (1.0 + xi),
                     0.5 * (1.0 - xi**2),
                    -eta * (1.0 - xi),
                ]

                dNx_dxi = np.zeros(12); dNx_deta = np.zeros(12)
                dNy_dxi = np.zeros(12); dNy_deta = np.zeros(12)
                for m in range(4):
                    dNx_dxi[3 * m + 1] = dN[0, m]
                    dNx_deta[3 * m + 1] = dN[1, m]
                    dNy_dxi[3 * m + 2] = dN[0, m]
                    dNy_deta[3 * m + 2] = dN[1, m]

                for k_idx in range(4):
                    ck, sk = self.c_e[k_idx], self.s_e[k_idx]
                    tb = self.T_bubble[k_idx]
                    dNx_dxi += dP_dxi[k_idx] * sk * tb
                    dNx_deta += dP_deta[k_idx] * sk * tb
                    dNy_dxi -= dP_dxi[k_idx] * ck * tb
                    dNy_deta -= dP_deta[k_idx] * ck * tb

                dNxdx = invJ[0, 0] * dNx_dxi + invJ[0, 1] * dNx_deta
                dNxdy = invJ[1, 0] * dNx_dxi + invJ[1, 1] * dNx_deta
                dNydx = invJ[0, 0] * dNy_dxi + invJ[0, 1] * dNy_deta
                dNydy = invJ[1, 0] * dNy_dxi + invJ[1, 1] * dNy_deta

                K += w_detJ * self.D * np.outer(dNxdy, dNxdy - self.nu * dNydx)
                K += w_detJ * self.D * np.outer(dNydx, dNydx - self.nu * dNxdy)
                aux = dNxdx - dNydy
                K += w_detJ * self.D * 0.5 * (1.0 - self.nu) * np.outer(aux, aux)

                g_xi = (
                    0.5 * (1 - eta) * (0.5 * self.L_e[0]) * self.Gamma_edge[0]
                    + 0.5 * (1 + eta) * (-0.5 * self.L_e[2]) * self.Gamma_edge[2]
                )
                g_eta = (
                    0.5 * (1 - xi) * (-0.5 * self.L_e[3]) * self.Gamma_edge[3]
                    + 0.5 * (1 + xi) * (0.5 * self.L_e[1]) * self.Gamma_edge[1]
                )
                g_xz = invJ[0, 0] * g_xi + invJ[0, 1] * g_eta
                g_yz = invJ[1, 0] * g_xi + invJ[1, 1] * g_eta
                K += w_detJ * ks * (np.outer(g_xz, g_xz) + np.outer(g_yz, g_yz))

        return K


# =============================================================================
# Exact Consistent Mass Integrators (Degree-6 Quadrature for Cubic Nw^T @ Nw)
# =============================================================================
_GP4 = np.array([-0.8611363115940526, -0.3399810435848563,
                  0.3399810435848563,  0.8611363115940526])
_GW4 = np.array([ 0.3478548451374538,  0.6521451548625461,
                  0.6521451548625461,  0.3478548451374538])


def compute_mass_3N(elem, rho, adaptive_mass=True):
    """
    9x9 consistent mass matrix on triangles using Duffy-collapsed 4x4 Gauss rule
    (exact up to polynomial degree 7 on triangles; reference area = 0.5).
    - adaptive_mass=True : uses proposed cubic Nw(Phi_k) & quadratic Nx, Ny(Phi_k)
    - adaptive_mass=False: uses standard linear P1 shape functions (DKT / DKMT baseline)
    """
    m_t = rho * elem.t
    m_r = rho * (elem.t**3) / 12.0
    # 1D Gauss on [0, 1]
    r_pts = 0.5 * (_GP4 + 1.0)
    r_wts = 0.5 * _GW4

    dx1, dy1 = elem.X[1] - elem.X[0], elem.Y[1] - elem.Y[0]
    dx2, dy2 = elem.X[2] - elem.X[0], elem.Y[2] - elem.Y[0]
    detJ = abs(dx1 * dy2 - dx2 * dy1)

    M = np.zeros((9, 9))
    for i in range(4):
        r = r_pts[i]
        for j in range(4):
            s = r_pts[j]
            xi = r
            eta = (1.0 - r) * s
            weight = r_wts[i] * r_wts[j] * (1.0 - r)  # sums to 0.5
            w_detJ = detJ * weight

            if adaptive_mass:
                Nw = elem.Evaluate_N_w(xi, eta)
                Nx = elem.Evaluate_N_x(xi, eta)
                Ny = elem.Evaluate_N_y(xi, eta)
            else:
                L = [1.0 - xi - eta, xi, eta]
                Nw = np.zeros(9); Nx = np.zeros(9); Ny = np.zeros(9)
                for m in range(3):
                    Nw[3 * m] = L[m]
                    Nx[3 * m + 1] = L[m]
                    Ny[3 * m + 2] = L[m]

            M += w_detJ * (m_t * np.outer(Nw, Nw) + m_r * (np.outer(Nx, Nx) + np.outer(Ny, Ny)))
    return M


def compute_mass_4N(elem, rho, adaptive_mass=True):
    """
    12x12 consistent mass matrix on quads using 4x4 Gauss quadrature (exact up to deg 7).
    - adaptive_mass=True : uses proposed Coons cubic Nw(Phi_k) & quadratic Nx, Ny(Phi_k)
    - adaptive_mass=False: uses standard bilinear Q1 shape functions (DKMQ baseline)
    """
    m_t = rho * elem.t
    m_r = rho * (elem.t**3) / 12.0
    M = np.zeros((12, 12))

    for i in range(4):
        for j in range(4):
            xi, eta = _GP4[i], _GP4[j]
            weight = _GW4[i] * _GW4[j]

            if adaptive_mass:
                Nw = elem.Evaluate_N_w(xi, eta)
                Nx = elem.Evaluate_N_x(xi, eta)
                Ny = elem.Evaluate_N_y(xi, eta)
                _, detJ = elem.JacobianInverse(xi, eta)
            else:
                N_b = [
                    0.25 * (1 - xi) * (1 - eta),
                    0.25 * (1 + xi) * (1 - eta),
                    0.25 * (1 + xi) * (1 + eta),
                    0.25 * (1 - xi) * (1 + eta),
                ]
                Nw = np.zeros(12); Nx = np.zeros(12); Ny = np.zeros(12)
                for m in range(4):
                    Nw[3 * m] = N_b[m]
                    Nx[3 * m + 1] = N_b[m]
                    Ny[3 * m + 2] = N_b[m]
                res = elem.JacobianInverse(xi, eta)
                detJ = res[1]

            w_detJ = abs(detJ) * weight
            M += w_detJ * (m_t * np.outer(Nw, Nw) + m_r * (np.outer(Nx, Nx) + np.outer(Ny, Ny)))
    return M


# =============================================================================
# PART 1: Single-Element Stiffness Rank & Zero-Energy Modes Check
# =============================================================================
def run_single_element_rank_check():
    print("=" * 92)
    print("PART 1: SINGLE-ELEMENT STIFFNESS RANK & EIGENVALUE SPECTRUM (DISTORTED GEOMETRIES)")
    print("=" * 92)

    E, nu, k = 210.0e9, 0.3, 5.0 / 6.0

    # Distorted non-parallelogram quad & skewed triangle (characteristic size L ~ 1.0 m)
    quad_nodes = [
        SimpleNode(1,  0.00, 0.00),
        SimpleNode(2,  1.00, 0.12),
        SimpleNode(3,  1.15, 1.05),
        SimpleNode(4, -0.08, 0.92),
    ]
    tri_nodes = [
        SimpleNode(1, 0.00, 0.00),
        SimpleNode(2, 1.00, 0.15),
        SimpleNode(3, 0.32, 0.95),
    ]

    header = (
        f"{'Regime (L/t)':<14} {'Element':<14} {'DOFs':>4} {'Zero Eigs':>9} "
        f"{'Rank':>6} {'lambda_4 (min>0)':>18} {'lambda_max':>14} {'Cond (lmax/l4)':>15}"
    )
    print(header)
    print("-" * 92)

    for label, t_val in [("Thick (10)", 0.1), ("Thin (1000)", 0.001)]:
        el_dkt  = DKTElement3N(1, E, nu, k, t_val, tri_nodes)
        el_3n   = rmp3.PlateElement3N(1, E, nu, k, t_val, tri_nodes)
        el_dkmq = DKMQElement4N(1, E, nu, k, t_val, quad_nodes)
        el_4n   = rmp4.PlateElement4N(1, E, nu, k, t_val, quad_nodes)

        for el in (el_dkt, el_3n, el_dkmq, el_4n):
            el.InitializeShapeFunctions()

        cases = [
            ("DKT",          el_dkt.CalculateK()),
            ("3N (Proposed)", el_3n.CalculateK()),
            ("DKMQ",         el_dkmq.CalculateK()),
            ("4N (Proposed)", el_4n.CalculateK()),
        ]

        for name, K in cases:
            # Symmetrize numerical round-off (~1e-16) and compute full spectrum
            K_sym = 0.5 * (K + K.T)
            eigs = np.sort(la.eigvalsh(K_sym))
            tol = 1e-9 * eigs[-1]
            n_zero = int(np.sum(np.abs(eigs) < tol))
            rank = len(eigs) - n_zero
            lam_min_pos = eigs[3]
            lam_max = eigs[-1]
            cond = lam_max / lam_min_pos
            print(
                f"{label:<14} {name:<14} {len(eigs):>4d} {n_zero:>9d} "
                f"{rank:>6d} {lam_min_pos:>18.6e} {lam_max:>14.6e} {cond:>15.4e}"
            )

        diff_4n_dkmq = la.norm(cases[3][1] - cases[2][1]) / la.norm(cases[2][1])
        diff_3n_dkt  = la.norm(cases[1][1] - cases[0][1]) / la.norm(cases[0][1])
        print(f"   -> Rel. Frobenius ||K_4N - K_DKMQ|| / ||K_DKMQ|| = {diff_4n_dkmq:.3e}")
        print(f"   -> Rel. Frobenius ||K_3N - K_DKT || / ||K_DKT || = {diff_3n_dkt:.3e}\n")


# =============================================================================
# PART 2: Exact Analytical Mindlin Frequencies & Global FEM Eigenvalue Solve
# =============================================================================
def exact_mindlin_frequencies(a, t, E, nu, rho, k, n_modes=6):
    """
    Returns the lowest `n_modes` exact analytical flexural frequencies of a hard
    simply supported square Reissner-Mindlin plate (including rotary inertia).
    Dimensionless frequency: Omega = omega * (a^2 / pi^2) * sqrt(rho * t / D).
    """
    D = E * t**3 / (12.0 * (1.0 - nu**2))
    G = E / (2.0 * (1.0 + nu))
    ks = k * G * t
    I0 = rho * t
    I2 = rho * (t**3) / 12.0
    scale = (a**2 / np.pi**2) * np.sqrt(I0 / D)

    candidates = []
    for m in range(1, 8):
        for n in range(1, 8):
            Lam = (np.pi / a) ** 2 * (m**2 + n**2)
            # Quadratic in w2 = omega^2: A*w2^2 - B*w2 + C = 0
            A = I0 * I2
            B = I0 * (D * Lam + ks) + I2 * ks * Lam
            C = D * ks * Lam**2
            disc = max(B**2 - 4.0 * A * C, 0.0)
            omega_sq = (B - np.sqrt(disc)) / (2.0 * A)  # flexural branch
            omega = np.sqrt(omega_sq)
            candidates.append((omega * scale, f"({m},{n})", omega))

    candidates.sort(key=lambda item: item[0])
    return candidates[:n_modes]


def build_square_mesh(N, a=1.0):
    """Generates (N+1)x(N+1) structured nodes, quads, and split triangles on [0, a]^2."""
    xs = np.linspace(0.0, a, N + 1)
    ys = np.linspace(0.0, a, N + 1)
    nodes = []
    nid = 1
    grid = np.zeros((N + 1, N + 1), dtype=int)
    for j in range(N + 1):
        for i in range(N + 1):
            nodes.append(SimpleNode(nid, xs[i], ys[j]))
            grid[j, i] = nid
            nid += 1

    quad_conn, tri_conn = [], []
    for j in range(N):
        for i in range(N):
            n00, n10 = grid[j, i], grid[j, i + 1]
            n11, n01 = grid[j + 1, i + 1], grid[j + 1, i]
            quad_conn.append([n00, n10, n11, n01])
            tri_conn.append([n00, n10, n11])
            tri_conn.append([n00, n11, n01])

    # Hard simply supported BCs (SS2):
    #   - w = 0 on all 4 edges
    #   - theta_x = 0 on x = 0 and x = a (since dw/dy = 0 along vertical edges)
    #   - theta_y = 0 on y = 0 and y = a (since dw/dx = 0 along horizontal edges)
    fixed_dofs = set()
    tol = 1e-12
    for nd in nodes:
        base = 3 * (nd.Id - 1)
        on_x = (abs(nd.X()) < tol) or (abs(nd.X() - a) < tol)
        on_y = (abs(nd.Y()) < tol) or (abs(nd.Y() - a) < tol)
        if on_x or on_y:
            fixed_dofs.add(base + 0)  # w = 0
        if on_x:
            fixed_dofs.add(base + 1)  # theta_x = 0
        if on_y:
            fixed_dofs.add(base + 2)  # theta_y = 0

    return nodes, quad_conn, tri_conn, np.array(sorted(fixed_dofs), dtype=int)


def solve_modal_plate(N, a, t, E, nu, rho, k, model_type, n_modes=6):
    """
    Assembles global K and M and returns dimensionless natural frequencies Omega_1..n.
    model_type in {'DKT', '3N_linM', '3N_adaptM', 'DKMQ', '4N_adaptM'}
    """
    nodes, quad_conn, tri_conn, fixed_dofs = build_square_mesh(N, a)
    node_map = {nd.Id: nd for nd in nodes}
    n_dofs = 3 * len(nodes)

    is_tri = model_type in ("DKT", "3N_linM", "3N_adaptM")
    conn_list = tri_conn if is_tri else quad_conn

    rows, cols, k_vals, m_vals = [], [], [], []
    for eid, conn in enumerate(conn_list, start=1):
        el_nodes = [node_map[nid] for nid in conn]
        if model_type == "DKT":
            el = DKTElement3N(eid, E, nu, k, t, el_nodes)
            el.InitializeShapeFunctions()
            K_e = el.CalculateK()
            M_e = compute_mass_3N(el, rho, adaptive_mass=False)
        elif model_type in ("3N_linM", "3N_adaptM"):
            el = rmp3.PlateElement3N(eid, E, nu, k, t, el_nodes)
            el.InitializeShapeFunctions()
            K_e = el.CalculateK()
            M_e = compute_mass_3N(el, rho, adaptive_mass=(model_type == "3N_adaptM"))
        elif model_type == "DKMQ":
            el = DKMQElement4N(eid, E, nu, k, t, el_nodes)
            el.InitializeShapeFunctions()
            K_e = el.CalculateK()
            M_e = compute_mass_4N(el, rho, adaptive_mass=False)
        elif model_type == "4N_adaptM":
            el = rmp4.PlateElement4N(eid, E, nu, k, t, el_nodes)
            el.InitializeShapeFunctions()
            K_e = el.CalculateK()
            M_e = compute_mass_4N(el, rho, adaptive_mass=True)
        else:
            raise ValueError(f"Unknown model_type: {model_type}")

        dofs = el.DoFs
        rows.append(np.repeat(dofs, len(dofs)))
        cols.append(np.tile(dofs, len(dofs)))
        k_vals.append(K_e.ravel())
        m_vals.append(M_e.ravel())

    K_g = sp.coo_matrix((np.concatenate(k_vals), (np.concatenate(rows), np.concatenate(cols))),
                        shape=(n_dofs, n_dofs)).tocsr()
    M_g = sp.coo_matrix((np.concatenate(m_vals), (np.concatenate(rows), np.concatenate(cols))),
                        shape=(n_dofs, n_dofs)).tocsr()

    free_dofs = np.setdiff1d(np.arange(n_dofs), fixed_dofs)
    K_ff = K_g[free_dofs][:, free_dofs].tocsc()
    M_ff = M_g[free_dofs][:, free_dofs].tocsc()

    if len(free_dofs) <= 150:
        eigvals = la.eigh(K_ff.toarray(), M_ff.toarray(), eigvals_only=True)
        omega_sq = np.sort(eigvals)[:n_modes]
    else:
        eigvals, _ = eigsh(K_ff, k=n_modes, M=M_ff, sigma=0.0, which="LM")
        omega_sq = np.sort(eigvals)

    D = E * t**3 / (12.0 * (1.0 - nu**2))
    scale = (a**2 / np.pi**2) * np.sqrt(rho * t / D)
    return np.sqrt(np.maximum(omega_sq, 0.0)) * scale


def run_modal_accuracy_comparison():
    print("=" * 92)
    print("PART 2: MODAL EIGENVALUE ACCURACY (SIMPLY SUPPORTED SQUARE PLATE, MODES 1..6)")
    print("        Dimensionless frequency: Omega_mn = omega_mn * (a^2 / pi^2) * sqrt(rho*t / D)")
    print("=" * 92)

    a = 1.0
    E, nu, rho, k = 210.0e9, 0.3, 7850.0, 5.0 / 6.0
    models = [
        ("DKT (P1 mass)",        "DKT"),
        ("3N (Proposed, cub M)", "3N_adaptM"),
        ("DKMQ (Q1 mass)",       "DKMQ"),
        ("4N (Proposed, cub M)", "4N_adaptM"),
    ]
    meshes = [4, 8, 16]
    n_modes = 6

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8), sharey=False)

    for ax_idx, (regime_title, t_val) in enumerate([("Thin plate (a/t = 1000)", 0.001),
                                                     ("Thick plate (a/t = 10)",  0.1)]):
        exact = exact_mindlin_frequencies(a, t_val, E, nu, rho, k, n_modes=n_modes)
        exact_vals = np.array([item[0] for item in exact])
        mode_labels = [f"{i+1}{item[1]}" for i, item in enumerate(exact)]

        print(f"\n>>> {regime_title} <<<")
        print("Exact Mindlin: " + "  ".join([f"M{lbl}={val:.4f}" for lbl, val in zip(mode_labels, exact_vals)]))

        for N in meshes:
            print(f"\n  Mesh {N}x{N}:")
            print(f"  {'Formulation':<22} " + " ".join([f"{'M'+lbl:>9}" for lbl in mode_labels]) + "   Mean |Err| [%]")
            print("  " + "-" * 90)
            for label, m_key in models:
                om = solve_modal_plate(N, a, t_val, E, nu, rho, k, m_key, n_modes=n_modes)
                rel_err = 100.0 * (om - exact_vals) / exact_vals
                mean_abs_err = np.mean(np.abs(rel_err))
                vals_str = " ".join([f"{v:>9.4f}" for v in om])
                print(f"  {label:<22} {vals_str}      {mean_abs_err:>6.3f}%")

                # Plot coarse-mesh (8x8) mode-by-mode relative error in figure
                if N == 8:
                    styles = {
                        "DKT":       ("--^", "tab:blue"),
                        "3N_adaptM": ("-^",  "black"),
                        "DKMQ":      ("--s", "goldenrod"),
                        "4N_adaptM": ("-s",  "crimson"),
                    }
                    fmt, color = styles[m_key]
                    axes[ax_idx].plot(
                        np.arange(1, n_modes + 1),
                        np.abs(rel_err),
                        fmt,
                        color=color,
                        linewidth=1.8,
                        markersize=6,
                        label=label,
                    )

        axes[ax_idx].set_title(f"{regime_title} — 8x8 Mesh", fontsize=11)
        axes[ax_idx].set_xticks(np.arange(1, n_modes + 1))
        axes[ax_idx].set_xticklabels([item[1] for item in exact])
        axes[ax_idx].set_xlabel("Vibration Mode (m, n)")
        axes[ax_idx].set_ylabel("Relative Frequency Error |Δω / ω_exact| [%]")
        axes[ax_idx].grid(True, linestyle=":", alpha=0.7)
        axes[ax_idx].legend(frameon=True, fontsize=9)

    plt.tight_layout()
    out_pdf = os.path.join(_THIS_DIR, "eigenvalue_accuracy_comparison.pdf")
    plt.savefig(out_pdf, bbox_inches="tight")
    print(f"\nSaved comparison plot to: {out_pdf}")
    plt.show()


if __name__ == "__main__":
    run_single_element_rank_check()
    run_modal_accuracy_comparison()