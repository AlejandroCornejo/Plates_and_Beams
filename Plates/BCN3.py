import numpy as np
import matplotlib.pyplot as plt
import read_utils as read_utils

# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Alejandro Cornejo, Riccardo Rossi, Ramon Codina
#
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in all
# copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
# SOFTWARE.

"""
BCN3: 3-Node Beam-Interpolated Reissner-Mindlin Plate Finite Element.

Repository / Archive: https://doi.org/10.5281/zenodo.XXXXXXX
Affiliation:          CIMNE / Universitat Politècnica de Catalunya (UPC), Barcelona
Authors:              Alejandro Cornejo, Riccardo Rossi, Ramon Codina
License:              MIT
"""

class PlateElement3N:
    """
        BCN3 (Beam-Interpolated  3-Node) triangular Reissner-Mindlin plate finite element.

        Constructed directly by lifting the 1D equilibrium-informed Timoshenko beam shape
        functions (from Kratos Multiphysics ``LinearTimoshenkoBeamElement2D2N``) along all
        three element edges into the triangular interior via barycentric interpolation,
        with covariant mapping of the constant edge-beam transverse shear strains.

        Formulation Summary
        -------------------
        - DOFs (9 total): ``[w, theta_x, theta_y]`` per corner node.
        - Kinematic fields: Explicit slenderness-adaptive cubic deflection ``N_w(xi, eta; Phi_k)``
        and quadratically enriched rotations ``N_theta(xi, eta; Phi_k)``, ensuring strict C0
        conformity across both BCN3-BCN3 and hybrid BCN3-BCN4 interfaces.
        - Generalized strain-displacement operator ``B`` (5x9): Ordered as
        ``[kappa_x, kappa_y, kappa_xy, gamma_xz, gamma_yz]^T``.
        - Generalized constitutive matrix ``genD`` (5x5): Maps generalized strains to
        work-conjugate generalized stresses ``[Mx, My, Mxy, Qxz, Qyz]^T``.
        - Stiffness assembly: ``K = sum_ip (B^T @ genD @ B) * |detJ| * w_ip`` using uniform
        symmetric Dunavant quadrature without reduced or selective integration.
        - Properties: Locking-free across all thickness ratios (reduces to DKMT/DKT in the
        thin limit), node-numbering invariant, passes distorted patch tests to machine
        precision, and supports variationally consistent load and mass matrices.
    """

    def __init__(self, Id, young_modulus, poisson_ratio, shear_factor, thickness, nodes, **kwargs):
        self.Id = Id
        self.E = young_modulus
        self.nu = poisson_ratio
        self.k = shear_factor
        self.t = thickness
        self.G = self.E / (2.0 * (1.0 + self.nu))
        self.D = self.E * self.t**3 / (12.0 * (1.0 - self.nu**2))

        if len(nodes) != 3:
            raise ValueError("Exactly 3 nodes must be provided.")

        self.nodes = nodes
        self.X = [node.X() for node in self.nodes]
        self.Y = [node.Y() for node in self.nodes]

        self.DoFs = []
        for node in self.nodes:
            nid = node.Id
            self.DoFs.append([3 * (nid - 1), 3 * (nid - 1) + 1, 3 * (nid - 1) + 2])
        self.DoFs = np.array(self.DoFs, dtype=int).flatten()

        # 6-point symmetric Dunavant quadrature (exact up to degree 4; weights sum to 0.5
        # on reference triangle so abs(detJ) * weight = Area, matching PlateElement4N)
        self.gauss_quadrature_8x8 = self._build_dunavant_6pt()
        # 12-point symmetric Dunavant quadrature (exact up to degree 6 for Nw^T @ Nw in M)
        self._gauss_quadrature_mass = self._build_dunavant_12pt()

    @staticmethod
    def _build_dunavant_6pt():
        a1, w1 = 0.445948490915965, 0.5 * 0.223381589678011
        a2, w2 = 0.091576213509771, 0.5 * 0.109951743655322
        return np.array([
            [a1, a1, w1], [1.0 - 2.0 * a1, a1, w1], [a1, 1.0 - 2.0 * a1, w1],
            [a2, a2, w2], [1.0 - 2.0 * a2, a2, w2], [a2, 1.0 - 2.0 * a2, w2],
        ])

    @staticmethod
    def _build_dunavant_12pt():
        a1, w1 = 0.06308901449150223, 0.5 * 0.05084490637020682
        a2, w2 = 0.24928674517091042, 0.5 * 0.11678627572637936
        b1, b2 = 0.05314504984481695, 0.31035245103378441
        b3 = 1.0 - b1 - b2
        w3 = 0.5 * 0.08285107561837358
        pts = [
            [a1, a1, w1], [1.0 - 2.0 * a1, a1, w1], [a1, 1.0 - 2.0 * a1, w1],
            [a2, a2, w2], [1.0 - 2.0 * a2, a2, w2], [a2, 1.0 - 2.0 * a2, w2],
            [b1, b2, w3], [b2, b1, w3], [b1, b3, w3],
            [b3, b1, w3], [b2, b3, w3], [b3, b2, w3],
        ]
        return np.array(pts)

    # =========================================================================
    # 1D Kratos LinearTimoshenkoBeamElement2D2N Shape Functions (Verbatim Port)
    # =========================================================================

    @staticmethod
    def GetShapeFunctionsValues(Length, Phi, xi):
        one_plus_phi = 1.0 + Phi
        xi_sq = xi * xi
        return np.array([
            (xi - 1.0) * (xi + xi_sq - 2.0 * one_plus_phi) / (4.0 * one_plus_phi),
            (1.0 - xi_sq) * (1.0 - xi + Phi) * Length / (8.0 * one_plus_phi),
            (1.0 + xi) * (xi - xi_sq + 2.0 * one_plus_phi) / (4.0 * one_plus_phi),
            (xi_sq - 1.0) * (1.0 + xi + Phi) * Length / (8.0 * one_plus_phi),
        ])

    @staticmethod
    def GetFirstDerivativesShapeFunctionsValues(Length, Phi, xi):
        """Returns dN_w / ds (physical arc-length derivative, as in Kratos)."""
        one_plus_phi = 1.0 + Phi
        xi_sq = xi * xi
        return np.array([
            (-6.0 + 6.0 * xi_sq - 4.0 * Phi) / (4.0 * one_plus_phi * Length),
            (-1.0 + 3.0 * xi_sq - 2.0 * xi * one_plus_phi) / (4.0 * one_plus_phi),
            ( 6.0 - 6.0 * xi_sq + 4.0 * Phi) / (4.0 * one_plus_phi * Length),
            (-1.0 + 3.0 * xi_sq + 2.0 * xi * one_plus_phi) / (4.0 * one_plus_phi),
        ])

    @staticmethod
    def GetNThetaShapeFunctionsValues(Length, Phi, xi):
        one_plus_phi = 1.0 + Phi
        xi_sq = xi * xi
        return np.array([
            (3.0 * xi_sq - 3.0) / (2.0 * one_plus_phi * Length),
            (xi - 1.0) * (1.0 + 3.0 * xi - 2.0 * Phi) / (4.0 * one_plus_phi),
            (3.0 - 3.0 * xi_sq) / (2.0 * one_plus_phi * Length),
            (1.0 + xi) * (3.0 * xi - 1.0 + 2.0 * Phi) / (4.0 * one_plus_phi),
        ])

    # =========================================================================
    # 2D Triangle Geometry & Hierarchical Edge-Beam Precomputation
    # =========================================================================

    def CoodinatesShapeFunctions(self, xi, eta):
        """Area (barycentric) coordinates [L_0, L_1, L_2] on reference triangle."""
        return np.array([1.0 - xi - eta, xi, eta])

    def CoodinatesShapeFunctionsDerivatives(self, xi, eta):
        """Constant natural derivatives [[dL/dxi], [dL/deta]]."""
        return np.array([
            [-1.0, 1.0, 0.0],
            [-1.0, 0.0, 1.0],
        ])

    def JacobianInverse(self, xi=0.0, eta=0.0):
        dx_dxi  = self.X[1] - self.X[0]
        dx_deta = self.X[2] - self.X[0]
        dy_dxi  = self.Y[1] - self.Y[0]
        dy_deta = self.Y[2] - self.Y[0]

        detJ = dx_dxi * dy_deta - dx_deta * dy_dxi  # detJ = 2 * Area
        if abs(detJ) < 1e-12:
            raise ValueError(f"Triangle Jacobian determinant too small on element {self.Id}: {detJ}")

        J_inv = np.array([
            [ dy_deta / detJ, -dy_dxi / detJ],
            [-dx_deta / detJ,  dx_dxi / detJ],
        ])
        return J_inv, detJ

    def InitializeShapeFunctions(self):
        """
        Precomputes edge lengths, Timoshenko Phi_k factors, hierarchical cubic/quadratic
        bubble vectors Cw_even, Cw_odd, Cx_bub, Cy_bub (each 3x9), and constant edge
        shear operators Ns_edge (3x9) directly from the 1D Kratos beam shape functions.
        """
        self.edges = [(0, 1), (1, 2), (2, 0)]
        self.L_edge = np.zeros(3)
        self.cos_e  = np.zeros(3)
        self.sin_e  = np.zeros(3)
        self.Phi_e  = np.zeros(3)

        self.Cw_even = np.zeros((3, 9))  # multiplies B2 = 4 * L_i * L_j
        self.Cw_odd  = np.zeros((3, 9))  # multiplies B3 = 4 * L_i * L_j * (L_j - L_i)
        self.Cx_bub  = np.zeros((3, 9))  # multiplies B2 = 4 * L_i * L_j for theta_x
        self.Cy_bub  = np.zeros((3, 9))  # multiplies B2 = 4 * L_i * L_j for theta_y
        self.Ns_edge = np.zeros((3, 9))  # constant 1D Kratos beam shear on edge k

        shear_rigidity = self.k * self.G * self.t

        for k_idx, (i, j) in enumerate(self.edges):
            dx = self.X[j] - self.X[i]
            dy = self.Y[j] - self.Y[i]
            Lk = np.hypot(dx, dy)
            ck, sk = dx / Lk, dy / Lk
            Phi_k = 12.0 * self.D / (shear_rigidity * Lk**2)

            self.L_edge[k_idx] = Lk
            self.cos_e[k_idx]  = ck
            self.sin_e[k_idx]  = sk
            self.Phi_e[k_idx]  = Phi_k

            # Projection matrix Tb (4x9): [w_i, theta_bi, w_j, theta_bj]
            # where theta_b = s_k * theta_x - c_k * theta_y
            Tb = np.zeros((4, 9))
            Tb[0, 3 * i + 0] = 1.0
            Tb[1, 3 * i + 1] =  sk
            Tb[1, 3 * i + 2] = -ck
            Tb[2, 3 * j + 0] = 1.0
            Tb[3, 3 * j + 1] =  sk
            Tb[3, 3 * j + 2] = -ck

            # Decompose 1D Kratos cubic Nw(zeta) - Nw_lin(zeta) = (1 - zeta^2)*(cw_even + zeta*cw_odd)
            Nw_0    = self.GetShapeFunctionsValues(Lk, Phi_k, 0.0)
            dNw_ds0 = self.GetFirstDerivativesShapeFunctionsValues(Lk, Phi_k, 0.0)
            Nth_0   = self.GetNThetaShapeFunctionsValues(Lk, Phi_k, 0.0)

            cw_even_1d = Nw_0 - np.array([0.5, 0.0, 0.5, 0.0])
            cw_odd_1d  = (0.5 * Lk * dNw_ds0) - np.array([-0.5, 0.0, 0.5, 0.0])
            cth_1d     = Nth_0 - np.array([0.0, 0.5, 0.0, 0.5])

            self.Cw_even[k_idx] = cw_even_1d @ Tb
            self.Cw_odd[k_idx]  = cw_odd_1d  @ Tb

            # Rotate bending bubble Cth_b back to global (theta_x, theta_y) (torsion bubble = 0)
            Cth_b = cth_1d @ Tb
            self.Cx_bub[k_idx] =  sk * Cth_b
            self.Cy_bub[k_idx] = -ck * Cth_b

            # Exact Kratos beam shear operator: N_s = dNw/ds - N_theta
            self.Ns_edge[k_idx] = (dNw_ds0 - Nth_0) @ Tb

    # =========================================================================
    # 2D Shape Functions, Natural Derivatives & Covariant Edge Shear
    # =========================================================================

    def _evaluate_all_fields_and_nat_derivs(self, xi, eta):
        L  = self.CoodinatesShapeFunctions(xi, eta)
        dL = self.CoodinatesShapeFunctionsDerivatives(xi, eta)  # (2, 3)

        Nw = np.zeros(9); Nx = np.zeros(9); Ny = np.zeros(9)
        dNw_dxi  = np.zeros(9); dNx_dxi  = np.zeros(9); dNy_dxi  = np.zeros(9)
        dNw_deta = np.zeros(9); dNx_deta = np.zeros(9); dNy_deta = np.zeros(9)

        # Base linear nodal interpolation
        for m in range(3):
            Nw[3 * m]     = L[m]
            Nx[3 * m + 1] = L[m]
            Ny[3 * m + 2] = L[m]

            dNw_dxi[3 * m]      = dL[0, m]
            dNx_dxi[3 * m + 1]  = dL[0, m]
            dNy_dxi[3 * m + 2]  = dL[0, m]

            dNw_deta[3 * m]     = dL[1, m]
            dNx_deta[3 * m + 1] = dL[1, m]
            dNy_deta[3 * m + 2] = dL[1, m]

        # Add hierarchical Kratos Timoshenko beam edge bubbles
        for k_idx, (i, j) in enumerate(self.edges):
            Li, Lj = L[i], L[j]
            dLi_xi,  dLj_xi  = dL[0, i], dL[0, j]
            dLi_eta, dLj_eta = dL[1, i], dL[1, j]

            # Quadratic bubble B2 = 4 * L_i * L_j  (= 1 - zeta_k^2 on edge k)
            B2      = 4.0 * Li * Lj
            dB2_xi  = 4.0 * (dLi_xi  * Lj + Li * dLj_xi)
            dB2_eta = 4.0 * (dLi_eta * Lj + Li * dLj_eta)

            # Cubic bubble B3 = B2 * (L_j - L_i)   (= zeta_k * (1 - zeta_k^2) on edge k)
            zeta_k   = Lj - Li
            dz_xi    = dLj_xi  - dLi_xi
            dz_eta   = dLj_eta - dLi_eta
            B3       = B2 * zeta_k
            dB3_xi   = dB2_xi  * zeta_k + B2 * dz_xi
            dB3_eta  = dB2_eta * zeta_k + B2 * dz_eta

            Nw += B2 * self.Cw_even[k_idx] + B3 * self.Cw_odd[k_idx]
            Nx += B2 * self.Cx_bub[k_idx]
            Ny += B2 * self.Cy_bub[k_idx]

            dNw_dxi  += dB2_xi  * self.Cw_even[k_idx] + dB3_xi  * self.Cw_odd[k_idx]
            dNw_deta += dB2_eta * self.Cw_even[k_idx] + dB3_eta * self.Cw_odd[k_idx]

            dNx_dxi  += dB2_xi  * self.Cx_bub[k_idx]
            dNx_deta += dB2_eta * self.Cx_bub[k_idx]

            dNy_dxi  += dB2_xi  * self.Cy_bub[k_idx]
            dNy_deta += dB2_eta * self.Cy_bub[k_idx]

        return Nw, Nx, Ny, dNw_dxi, dNw_deta, dNx_dxi, dNx_deta, dNy_dxi, dNy_deta

    def Evaluate_N_w(self, xi_ip, eta_ip):
        return self._evaluate_all_fields_and_nat_derivs(xi_ip, eta_ip)[0]

    def Evaluate_N_x(self, xi_ip, eta_ip):
        return self._evaluate_all_fields_and_nat_derivs(xi_ip, eta_ip)[1]

    def Evaluate_N_y(self, xi_ip, eta_ip):
        return self._evaluate_all_fields_and_nat_derivs(xi_ip, eta_ip)[2]

    def Evaluate_dN_w_dxi(self, xi_ip, eta_ip):
        return self._evaluate_all_fields_and_nat_derivs(xi_ip, eta_ip)[3]

    def Evaluate_dN_w_deta(self, xi_ip, eta_ip):
        return self._evaluate_all_fields_and_nat_derivs(xi_ip, eta_ip)[4]

    def Evaluate_dNx_dxi(self, xi_ip, eta_ip):
        return self._evaluate_all_fields_and_nat_derivs(xi_ip, eta_ip)[5]

    def Evaluate_dNx_deta(self, xi_ip, eta_ip):
        return self._evaluate_all_fields_and_nat_derivs(xi_ip, eta_ip)[6]

    def Evaluate_dNy_dxi(self, xi_ip, eta_ip):
        return self._evaluate_all_fields_and_nat_derivs(xi_ip, eta_ip)[7]

    def Evaluate_dNy_deta(self, xi_ip, eta_ip):
        return self._evaluate_all_fields_and_nat_derivs(xi_ip, eta_ip)[8]

    def Evaluate_BeamCovariantShear(self, xi_ip, eta_ip, inv_J):
        """
        Node-numbering-invariant covariant interpolation of the 3 Kratos beam edge
        shears: equivalent to sum_{k=(i->j)} L_edge[k] * Ns_edge[k] * (L_i grad L_j - L_j grad L_i).
        """
        s0 = self.L_edge[0] * self.Ns_edge[0]
        s1 = self.L_edge[1] * self.Ns_edge[1]
        s2 = self.L_edge[2] * self.Ns_edge[2]

        gamma_xi_z  = (1.0 - eta_ip) * s0 - eta_ip * s1 - eta_ip * s2
        gamma_eta_z = xi_ip * s0 + xi_ip * s1 - (1.0 - xi_ip) * s2

        gamma_xz = inv_J[0, 0] * gamma_xi_z + inv_J[0, 1] * gamma_eta_z
        gamma_yz = inv_J[1, 0] * gamma_xi_z + inv_J[1, 1] * gamma_eta_z
        return gamma_xz, gamma_yz

    # =========================================================================
    # Generalized Constitutive Matrix (genD), B-Matrix & Stiffness (B^T genD B)
    # =========================================================================

    def CalculateGenD(self):
        """
        Returns the 5x5 generalized constitutive matrix genD mapping
        generalized strains [kappa_x, kappa_y, kappa_xy, gamma_xz, gamma_yz]^T
        to generalized stresses [Mx, My, Mxy, Qxz, Qyz]^T.
        """
        nu = self.nu
        D = self.D
        ks = self.k * self.G * self.t

        genD = np.zeros((5, 5), dtype=float)
        genD[0:3, 0:3] = D * np.array([
            [1.0,  nu,   0.0],
            [nu,   1.0,  0.0],
            [0.0,  0.0,  0.5 * (1.0 - nu)],
        ])
        genD[3:5, 3:5] = ks * np.eye(2)
        return genD

    def CalculateB(self, xi_ip, eta_ip, inv_J=None):
        """
        Builds the 5x9 generalized strain-displacement matrix B such that
        eps_gen = [kappa_x, kappa_y, kappa_xy, gamma_xz, gamma_yz]^T = B @ d_e.
        """
        if inv_J is None:
            inv_J, _ = self.JacobianInverse(xi_ip, eta_ip)

        _, _, _, _, _, dNxdxi, dNxdeta, dNydxi, dNydeta = (
            self._evaluate_all_fields_and_nat_derivs(xi_ip, eta_ip)
        )

        dNxdx = inv_J[0, 0] * dNxdxi + inv_J[0, 1] * dNxdeta
        dNxdy = inv_J[1, 0] * dNxdxi + inv_J[1, 1] * dNxdeta
        dNydx = inv_J[0, 0] * dNydxi + inv_J[0, 1] * dNydeta
        dNydy = inv_J[1, 0] * dNydxi + inv_J[1, 1] * dNydeta

        gamma_xz, gamma_yz = self.Evaluate_BeamCovariantShear(xi_ip, eta_ip, inv_J)

        B = np.zeros((5, 9), dtype=float)
        B[0, :] = -dNydx               # kappa_x  = -d(theta_y)/dx
        B[1, :] =  dNxdy               # kappa_y  = +d(theta_x)/dy
        B[2, :] =  dNxdx - dNydy       # kappa_xy =  d(theta_x)/dx - d(theta_y)/dy
        B[3, :] =  gamma_xz            # gamma_xz (covariant edge-beam mapped)
        B[4, :] =  gamma_yz            # gamma_yz (covariant edge-beam mapped)
        return B

    def CalculateK(self):
        """Assembles the 9x9 stiffness matrix via K = sum_ip (B^T @ genD @ B) * detJ * w."""
        genD = self.CalculateGenD()
        inv_J, detJ = self.JacobianInverse()
        w_detJ = abs(detJ)
        K = np.zeros((9, 9), dtype=float)

        for IP in range(self.gauss_quadrature_8x8.shape[0]):
            xi_ip  = self.gauss_quadrature_8x8[IP, 0]
            eta_ip = self.gauss_quadrature_8x8[IP, 1]
            weight = self.gauss_quadrature_8x8[IP, 2]

            B = self.CalculateB(xi_ip, eta_ip, inv_J=inv_J)
            K += (B.T @ genD @ B) * (w_detJ * weight)

        return K

    def CalculateM(self, rho, adaptive_mass=True):
        """
        Computes the 9x9 elemental consistent mass matrix.
        - adaptive_mass=True:  Uses cubic Nw(Phi_k) & quadratic Nx, Ny(Phi_k) (exact 12-pt rule).
        - adaptive_mass=False: Uses standard linear P1 shape functions (DKMT / MITC3 baseline).
        """
        _, detJ = self.JacobianInverse()
        m_trans = rho * self.t
        m_rot   = rho * (self.t**3) / 12.0

        M = np.zeros((9, 9))
        for xi_ip, eta_ip, weight in self._gauss_quadrature_mass:
            w_detJ = abs(detJ) * weight

            if adaptive_mass:
                Nw, Nx, Ny = self._evaluate_all_fields_and_nat_derivs(xi_ip, eta_ip)[:3]
            else:
                L = self.CoodinatesShapeFunctions(xi_ip, eta_ip)
                Nw = np.zeros(9); Nx = np.zeros(9); Ny = np.zeros(9)
                for m in range(3):
                    Nw[3 * m]     = L[m]
                    Nx[3 * m + 1] = L[m]
                    Ny[3 * m + 2] = L[m]

            M += w_detJ * (
                m_trans * np.outer(Nw, Nw) +
                m_rot   * (np.outer(Nx, Nx) + np.outer(Ny, Ny))
            )

        return M

    def CalculateMxMy(self, d_e, xi_ip=1.0 / 3.0, eta_ip=1.0 / 3.0):
        """Computes bending moments (Mx, My, Mxy) from genD[0:3, :] @ (B @ d_e)."""
        B = self.CalculateB(xi_ip, eta_ip)
        genD = self.CalculateGenD()
        stress_gen = genD @ (B @ np.asarray(d_e, dtype=float))
        return float(stress_gen[0]), float(stress_gen[1]), float(stress_gen[2])

    def CalculateBodyForces(self):
        _, detJ = self.JacobianInverse()
        f_b = np.zeros(9)

        for IP in range(self.gauss_quadrature_8x8.shape[0]):
            xi_ip  = self.gauss_quadrature_8x8[IP, 0]
            eta_ip = self.gauss_quadrature_8x8[IP, 1]
            weight = self.gauss_quadrature_8x8[IP, 2]

            L = self.CoodinatesShapeFunctions(xi_ip, eta_ip)
            x_ip = np.dot(L, self.X)
            y_ip = np.dot(L, self.Y)

            q_ip = read_utils.Calculate_q_load(x_ip, y_ip, self.E, self.nu)
            Nw = self.Evaluate_N_w(xi_ip, eta_ip)
            f_b += abs(detJ) * weight * Nw * q_ip

        return f_b

    def plot_N_component(self, i, dof=0, n_points=50):
        """Plots shape function component `i` (0..8) over the reference triangle."""
        u = np.linspace(0.0, 1.0, n_points)
        v = np.linspace(0.0, 1.0, n_points)
        U, V = np.meshgrid(u, v)
        XI  = U
        ETA = V * (1.0 - U)  # maps [0,1]^2 smoothly onto reference triangle
        Z   = np.zeros_like(XI)

        labels = {0: 'Nw', 1: r'$N_{\theta_x}$', 2: r'$N_{\theta_y}$'}
        label = labels[dof]

        for ix in range(n_points):
            for iy in range(n_points):
                Z[iy, ix] = self._evaluate_all_fields_and_nat_derivs(XI[iy, ix], ETA[iy, ix])[dof][i]

        fig = plt.figure(figsize=(7, 5))
        ax = fig.add_subplot(111, projection='3d')
        ax.plot_surface(XI, ETA, Z, cmap='plasma')
        ax.set_xlabel(r'$\xi$')
        ax.set_ylabel(r'$\eta$')
        ax.set_zlabel(f'{label}[{i}]')
        ax.set_title(f'{label}[{i}], t = {self.t} m (Triangle 3N)')
        plt.tight_layout()
        plt.show()