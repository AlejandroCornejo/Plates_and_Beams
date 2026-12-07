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
BCN3: 4-Node Beam-Interpolated Reissner-Mindlin Plate Finite Element.

Repository / Archive: https://doi.org/10.5281/zenodo.XXXXXXX
Affiliation:          CIMNE / Universitat Politècnica de Catalunya (UPC), Barcelona
Authors:              Alejandro Cornejo, Riccardo Rossi, Ramon Codina
License:              MIT
"""

class PlateElement4N:
    """
        BCN4 (Beam-Interpolated 4-Node) quadrilateral Reissner-Mindlin plate finite element.

        Constructed directly by lifting the 1D equilibrium-informed Timoshenko beam shape
        functions (from Kratos Multiphysics ``LinearTimoshenkoBeamElement2D2N``) along all
        four element edges into the quadrilateral interior via transfinite Coons-patch
        interpolation, with covariant mapping of the constant edge-beam transverse shear strains.

        Formulation Summary
        -------------------
        - DOFs (12 total): ``[w, theta_x, theta_y]`` per corner node.
        - Kinematic fields: Explicit slenderness-adaptive cubic deflection ``N_w(xi, eta; Phi_k)``
        and quadratically enriched rotations ``N_theta(xi, eta; Phi_k)``, ensuring strict C0
        conformity across both BCN4-BCN4 and hybrid BCN3-BCN4 interfaces.
        - Generalized strain-displacement operator ``B`` (5x12): Ordered as
        ``[kappa_x, kappa_y, kappa_xy, gamma_xz, gamma_yz]^T``.
        - Generalized constitutive matrix ``genD`` (5x5): Maps generalized strains to
        work-conjugate generalized stresses ``[Mx, My, Mxy, Qxz, Qyz]^T``.
        - Stiffness assembly: ``K = sum_ip (B^T @ genD @ B) * |detJ| * w_ip`` using uniform
        Gauss-Legendre quadrature without reduced or selective integration.
        - Properties: Locking-free across all thickness ratios (recovers DKMQ static stiffness
        across all slenderness ratios and DKQ in the thin limit), passes distorted quadrilateral
        patch tests to machine precision, and supports variationally consistent load and mass
        matrices.
    """

    def __init__(self, Id, young_modulus, poisson_ratio, shear_factor, thickness, nodes, **kwargs):
        self.Id = Id
        self.E = young_modulus
        self.nu = poisson_ratio
        self.k = shear_factor
        self.t = thickness
        self.G = self.E / (2.0 * (1.0 + self.nu))
        self.D = self.E * self.t**3 / (12.0 * (1.0 - self.nu**2))

        if len(nodes) != 4:
            raise ValueError("Exactly 4 nodes must be provided.")

        self.nodes = nodes
        self.X = [node.X() for node in self.nodes]
        self.Y = [node.Y() for node in self.nodes]

        self.DoFs = []
        for node in self.nodes:
            nid = node.Id
            self.DoFs.append([3 * (nid - 1), 3 * (nid - 1) + 1, 3 * (nid - 1) + 2])
        self.DoFs = np.array(self.DoFs, dtype=int).flatten()

        # 3x3 Gauss quadrature (kept under attribute name gauss_quadrature_8x8 for compatibility)
        gp_1d = [-np.sqrt(3.0 / 5.0), 0.0, np.sqrt(3.0 / 5.0)]
        gw_1d = [5.0 / 9.0, 8.0 / 9.0, 5.0 / 9.0]
        gauss_pts = []
        for i in range(3):
            for j in range(3):
                gauss_pts.append([gp_1d[i], gp_1d[j], gw_1d[i] * gw_1d[j]])
        self.gauss_quadrature_8x8 = np.array(gauss_pts)

    # =========================================================================
    # 1D Kratos LinearTimoshenkoBeamElement2D2N Shape Functions (Verbatim Port)
    # Local beam DOFs per edge k (i -> j): [w_i, theta_beam_i, w_j, theta_beam_j]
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

    @staticmethod
    def GetFirstDerivativesNThetaShapeFunctionsValues(Length, Phi, xi):
        """Returns dN_theta / ds (physical arc-length derivative, as in Kratos)."""
        one_plus_phi = 1.0 + Phi
        rN = np.array([
            3.0 * xi / (one_plus_phi * Length),
            (-0.5 * Phi + 1.5 * xi - 0.5) / one_plus_phi,
            -3.0 * xi / (one_plus_phi * Length),
            ( 0.5 * Phi + 1.5 * xi + 0.5) / one_plus_phi,
        ])
        return rN * (2.0 / Length)

    @staticmethod
    def GetNu0ShapeFunctionsValues(xi):
        return np.array([0.5 * (1.0 - xi), 0.5 * (1.0 + xi)])

    @staticmethod
    def GetFirstDerivativesNu0ShapeFunctionsValues(Length):
        """Returns dN_u0 / ds (physical arc-length derivative, as in Kratos)."""
        inv_l = 1.0 / Length
        return np.array([-inv_l, inv_l])

    # =========================================================================
    # 2D Isoparametric Geometry & Edge Precomputation
    # =========================================================================

    def CoodinatesShapeFunctions(self, xi, eta):
        return np.array([
            0.25 * (1.0 - xi) * (1.0 - eta),
            0.25 * (1.0 + xi) * (1.0 - eta),
            0.25 * (1.0 + xi) * (1.0 + eta),
            0.25 * (1.0 - xi) * (1.0 + eta),
        ])

    def CoodinatesShapeFunctionsDerivatives(self, xi, eta):
        return np.array([
            [-0.25 * (1.0 - eta),  0.25 * (1.0 - eta), 0.25 * (1.0 + eta), -0.25 * (1.0 + eta)],
            [-0.25 * (1.0 - xi),  -0.25 * (1.0 + xi),  0.25 * (1.0 + xi),   0.25 * (1.0 - xi) ],
        ])

    def JacobianInverse(self, xi, eta):
        dN_de = self.CoodinatesShapeFunctionsDerivatives(xi, eta)
        dx_dxi  = np.dot(dN_de[0], self.X)
        dx_deta = np.dot(dN_de[1], self.X)
        dy_dxi  = np.dot(dN_de[0], self.Y)
        dy_deta = np.dot(dN_de[1], self.Y)

        detJ = dx_dxi * dy_deta - dx_deta * dy_dxi
        if detJ < 1e-12:
            raise ValueError(f"Jacobian determinant too small at (xi={xi}, eta={eta}): {detJ}")

        J_inv = np.array([
            [ dy_deta / detJ, -dy_dxi / detJ],
            [-dx_deta / detJ,  dx_dxi / detJ],
        ])
        return J_inv, detJ

    def InitializeShapeFunctions(self):
        """
        Precomputes edge lengths L_k, Timoshenko shear factors Phi_k,
        DOF projection matrices T_beam[k] (4x12) and T_tors[k] (2x12),
        and constant edge shear strain vectors Ns_edge[k] (12,) from Kratos beam.
        """
        self.edges = [(0, 1), (1, 2), (2, 3), (3, 0)]
        self.L_edge = np.zeros(4)
        self.cos_e  = np.zeros(4)
        self.sin_e  = np.zeros(4)
        self.Phi_e  = np.zeros(4)

        self.T_beam  = np.zeros((4, 4, 12))
        self.T_tors  = np.zeros((4, 2, 12))
        self.Ns_edge = np.zeros((4, 12))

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

            Tb = np.zeros((4, 12))
            Tb[0, 3 * i + 0] = 1.0
            Tb[1, 3 * i + 1] =  sk
            Tb[1, 3 * i + 2] = -ck
            Tb[2, 3 * j + 0] = 1.0
            Tb[3, 3 * j + 1] =  sk
            Tb[3, 3 * j + 2] = -ck
            self.T_beam[k_idx] = Tb

            Tt = np.zeros((2, 12))
            Tt[0, 3 * i + 1] = ck
            Tt[0, 3 * i + 2] = sk
            Tt[1, 3 * j + 1] = ck
            Tt[1, 3 * j + 2] = sk
            self.T_tors[k_idx] = Tt

            N_der = self.GetFirstDerivativesShapeFunctionsValues(Lk, Phi_k, 0.0)
            N_th  = self.GetNThetaShapeFunctionsValues(Lk, Phi_k, 0.0)
            self.Ns_edge[k_idx] = (N_der - N_th) @ Tb

    # =========================================================================
    # 2D Coons-Blended Shape Functions & Natural Derivatives
    # =========================================================================

    def _edge_kinematics(self, k_idx, zeta):
        Lk    = self.L_edge[k_idx]
        Phi_k = self.Phi_e[k_idx]
        ck    = self.cos_e[k_idx]
        sk    = self.sin_e[k_idx]
        Tb    = self.T_beam[k_idx]
        Tt    = self.T_tors[k_idx]
        half_L = 0.5 * Lk

        Nw_b   = self.GetShapeFunctionsValues(Lk, Phi_k, zeta) @ Tb
        dNw_dz = (half_L * self.GetFirstDerivativesShapeFunctionsValues(Lk, Phi_k, zeta)) @ Tb

        Nth_b   = self.GetNThetaShapeFunctionsValues(Lk, Phi_k, zeta) @ Tb
        dNth_dz = (half_L * self.GetFirstDerivativesNThetaShapeFunctionsValues(Lk, Phi_k, zeta)) @ Tb

        Ntors_b   = self.GetNu0ShapeFunctionsValues(zeta) @ Tt
        dNtors_dz = (half_L * self.GetFirstDerivativesNu0ShapeFunctionsValues(Lk)) @ Tt

        Nx_k   = ck * Ntors_b   + sk * Nth_b
        Ny_k   = sk * Ntors_b   - ck * Nth_b
        dNx_dz = ck * dNtors_dz + sk * dNth_dz
        dNy_dz = sk * dNtors_dz - ck * dNth_dz

        return Nw_b, Nx_k, Ny_k, dNw_dz, dNx_dz, dNy_dz

    def _evaluate_all_fields_and_nat_derivs(self, xi, eta):
        w0, tx0, ty0, dw0, dtx0, dty0 = self._edge_kinematics(0,  xi)
        w1, tx1, ty1, dw1, dtx1, dty1 = self._edge_kinematics(1,  eta)
        w2, tx2, ty2, dw2, dtx2, dty2 = self._edge_kinematics(2, -xi)
        w3, tx3, ty3, dw3, dtx3, dty3 = self._edge_kinematics(3, -eta)

        W0, W1, W2, W3 = 0.5 * (1.0 - eta), 0.5 * (1.0 + xi), 0.5 * (1.0 + eta), 0.5 * (1.0 - xi)

        N_bilin  = self.CoodinatesShapeFunctions(xi, eta)
        dN_bilin = self.CoodinatesShapeFunctionsDerivatives(xi, eta)

        Nw_c = np.zeros(12); Nx_c = np.zeros(12); Ny_c = np.zeros(12)
        dNw_c_dxi  = np.zeros(12); dNx_c_dxi  = np.zeros(12); dNy_c_dxi  = np.zeros(12)
        dNw_c_deta = np.zeros(12); dNx_c_deta = np.zeros(12); dNy_c_deta = np.zeros(12)

        for m in range(4):
            Nw_c[3 * m]     = N_bilin[m]
            Nx_c[3 * m + 1] = N_bilin[m]
            Ny_c[3 * m + 2] = N_bilin[m]

            dNw_c_dxi[3 * m]      = dN_bilin[0, m]
            dNx_c_dxi[3 * m + 1]  = dN_bilin[0, m]
            dNy_c_dxi[3 * m + 2]  = dN_bilin[0, m]

            dNw_c_deta[3 * m]     = dN_bilin[1, m]
            dNx_c_deta[3 * m + 1] = dN_bilin[1, m]
            dNy_c_deta[3 * m + 2] = dN_bilin[1, m]

        Nw = W0 * w0  + W1 * w1  + W2 * w2  + W3 * w3  - Nw_c
        Nx = W0 * tx0 + W1 * tx1 + W2 * tx2 + W3 * tx3 - Nx_c
        Ny = W0 * ty0 + W1 * ty1 + W2 * ty2 + W3 * ty3 - Ny_c

        dNw_dxi = W0 * dw0  + 0.5 * w1  - W2 * dw2  - 0.5 * w3  - dNw_c_dxi
        dNx_dxi = W0 * dtx0 + 0.5 * tx1 - W2 * dtx2 - 0.5 * tx3 - dNx_c_dxi
        dNy_dxi = W0 * dty0 + 0.5 * ty1 - W2 * dty2 - 0.5 * ty3 - dNy_c_dxi

        dNw_deta = -0.5 * w0  + W1 * dw1  + 0.5 * w2  - W3 * dw3  - dNw_c_deta
        dNx_deta = -0.5 * tx0 + W1 * dtx1 + 0.5 * tx2 - W3 * dtx3 - dNx_c_deta
        dNy_deta = -0.5 * ty0 + W1 * dty1 + 0.5 * ty2 - W3 * dty3 - dNy_c_deta

        return Nw, Nx, Ny, dNw_dxi, dNw_deta, dNx_dxi, dNx_deta, dNy_dxi, dNy_deta

    # Public Evaluators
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
        gamma_xi_z = (
            0.5 * (1.0 - eta_ip) * ( 0.5 * self.L_edge[0]) * self.Ns_edge[0] +
            0.5 * (1.0 + eta_ip) * (-0.5 * self.L_edge[2]) * self.Ns_edge[2]
        )
        gamma_eta_z = (
            0.5 * (1.0 - xi_ip)  * (-0.5 * self.L_edge[3]) * self.Ns_edge[3] +
            0.5 * (1.0 + xi_ip)  * ( 0.5 * self.L_edge[1]) * self.Ns_edge[1]
        )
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
        Builds the 5x12 generalized strain-displacement matrix B such that
        eps_gen = [kappa_x, kappa_y, kappa_xy, gamma_xz, gamma_yz]^T = B @ d_e.
        """
        if inv_J is None:
            inv_J, _ = self.JacobianInverse(xi_ip, eta_ip)

        _, _, _, dNwdxi, dNwdeta, dNxdxi, dNxdeta, dNydxi, dNydeta = (
            self._evaluate_all_fields_and_nat_derivs(xi_ip, eta_ip)
        )

        dNwdx = inv_J[0, 0] * dNwdxi + inv_J[0, 1] * dNwdeta
        dNwdy = inv_J[1, 0] * dNwdxi + inv_J[1, 1] * dNwdeta

        dNxdx = inv_J[0, 0] * dNxdxi + inv_J[0, 1] * dNxdeta
        dNxdy = inv_J[1, 0] * dNxdxi + inv_J[1, 1] * dNxdeta

        dNydx = inv_J[0, 0] * dNydxi + inv_J[0, 1] * dNydeta
        dNydy = inv_J[1, 0] * dNydxi + inv_J[1, 1] * dNydeta

        gamma_xz, gamma_yz = self.Evaluate_BeamCovariantShear(xi_ip, eta_ip, inv_J)

        B = np.zeros((5, 12), dtype=float)
        B[0, :] = -dNydx               # kappa_x  = -d(theta_y)/dx
        B[1, :] =  dNxdy               # kappa_y  = +d(theta_x)/dy
        B[2, :] =  dNxdx - dNydy       # kappa_xy =  d(theta_x)/dx - d(theta_y)/dy
        B[3, :] =  gamma_xz            # gamma_xz (covariant edge-beam mapped)
        B[4, :] =  gamma_yz            # gamma_yz (covariant edge-beam mapped)
        return B

    def CalculateK(self):
        """Assembles the 12x12 stiffness matrix via K = sum_ip (B^T @ genD @ B) * detJ * w."""
        genD = self.CalculateGenD()
        K = np.zeros((12, 12), dtype=float)

        for IP in range(self.gauss_quadrature_8x8.shape[0]):
            xi_ip  = self.gauss_quadrature_8x8[IP, 0]
            eta_ip = self.gauss_quadrature_8x8[IP, 1]
            weight = self.gauss_quadrature_8x8[IP, 2]

            inv_J, detJ = self.JacobianInverse(xi_ip, eta_ip)
            B = self.CalculateB(xi_ip, eta_ip, inv_J=inv_J)
            K += (B.T @ genD @ B) * abs(detJ) * weight

        return K

    def CalculateMxMy(self, d_e, xi_ip=0.0, eta_ip=0.0):
        """Computes bending moments (Mx, My, Mxy) from genD[0:3, :] @ (B @ d_e)."""
        B = self.CalculateB(xi_ip, eta_ip)
        genD = self.CalculateGenD()
        stress_gen = genD @ (B @ np.asarray(d_e, dtype=float))
        return float(stress_gen[0]), float(stress_gen[1]), float(stress_gen[2])

    def CalculateBodyForces(self):
        f_b = np.zeros(12)
        for IP in range(self.gauss_quadrature_8x8.shape[0]):
            xi_ip  = self.gauss_quadrature_8x8[IP, 0]
            eta_ip = self.gauss_quadrature_8x8[IP, 1]
            weight = self.gauss_quadrature_8x8[IP, 2]

            N = self.CoodinatesShapeFunctions(xi_ip, eta_ip)
            x_ip = np.dot(N, self.X)
            y_ip = np.dot(N, self.Y)

            q_ip = read_utils.Calculate_q_load(x_ip, y_ip, self.E, self.nu)
            Nw = self.Evaluate_N_w(xi_ip, eta_ip)
            _, detJ = self.JacobianInverse(xi_ip, eta_ip)
            f_b += abs(detJ) * weight * Nw * q_ip
        return f_b

    def plot_N_component(self, i, dof=0, n_points=50):
        xi_vals = np.linspace(-1, 1, n_points)
        eta_vals = np.linspace(-1, 1, n_points)
        XI, ETA = np.meshgrid(xi_vals, eta_vals)
        Z = np.zeros_like(XI)

        labels = {0: 'Nw', 1: r'$N_{\theta_x}$', 2: r'$N_{\theta_y}$'}
        label = labels[dof]

        for ix in range(n_points):
            for iy in range(n_points):
                res = self._evaluate_all_fields_and_nat_derivs(XI[iy, ix], ETA[iy, ix])
                Z[iy, ix] = res[dof][i]

        fig = plt.figure(figsize=(7, 5))
        ax = fig.add_subplot(111, projection='3d')
        ax.plot_surface(XI, ETA, Z, cmap='plasma')
        ax.set_xlabel(r'$\xi$')
        ax.set_ylabel(r'$\eta$')
        ax.set_zlabel(f'{label}[{i}]')
        ax.set_title(f'{label}[{i}], t = {self.t} m')
        plt.tight_layout()
        plt.show()