# BCN Elements — Locking-Free Timoshenko Beams & Reissner–Mindlin Plates

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24922261.svg)]([https://doi.org/10.5281/zenodo.24922261](https://doi.org/10.5281/zenodo.24922261))
[![Python 3.9+](https://img.shields.io/badge/python-3.9+-blue.svg)](https://www.python.org/)

Open-source reference implementation of **equilibrium-informed, locking-free Timoshenko beam elements** and the **BCN (*Beam-Conforming Nodal*) Reissner–Mindlin plate element family (`BCN3`, `BCN4`)**, developed at **CIMNE / Universitat Politècnica de Catalunya (UPC), Barcelona**.

By lifting 1D equilibrium-informed Timoshenko beam kinematics directly along element edges into 2D domains, `BCN3` and `BCN4` deliver locking-free static accuracy across arbitrary thickness ratios alongside explicit, slenderness-adaptive interior displacement fields—without reduced integration, hourglass control, or stabilization parameters.

> **Coming Soon:** 6-DOF flat shell counterparts (**`BCNS3`** & **`BCNS4`**) extending the same edge-beam lifting to in-plane membrane and drilling kinematics ($\Phi_{\text{mem}} \to \infty$ with Hughes–Brezzi compatibility), plus Fortran Abaqus `UEL` interfaces.

---

## Key Attractions

* **Uniformly Locking-Free (Thick to Ultra-Thin):** Smoothly spans thick shear-deformable plates ($L/t \lesssim 10$) to ultra-thin Kirchhoff limits ($L/t \ge 10^4$), recovering `DKMT`/`DKMQ` static stiffness across all slenderness ratios without invoking mixed Hu–Washizu functionals.
* **No Integration Trickery:** Uses a single, uniform full Gauss–Legendre / Dunavant quadrature rule for stiffness, mass, and load vectors. No selective/reduced integration, no hourglass stabilization, and no problem-dependent tuning parameters.
* **Standard $\mathbf{B}^\top \mathbf{D}_{\text{gen}} \mathbf{B}$ Architecture:** Assembles element stiffness via an explicit generalized strain–displacement matrix $\mathbf{B}$ (curvatures $\boldsymbol{\kappa}$ and covariant transverse shears $\boldsymbol{\gamma}$) and generalized constitutive matrix $\mathbf{D}_{\text{gen}}$, making it straightforward to plug into existing FE codes and nonlinear constitutive laws.
* **Explicit Interior Deflection Field $\mathbf{N}_w(\boldsymbol{\xi}; \Phi_k)$:** Unlike classical `DKT`/`DKMT`/`DKMQ` formulations—which eliminate edge deflections and fall back to linear $\mathcal{P}_1/\mathcal{Q}_1$ interpolations—`BCN3` and `BCN4` retain a closed-form cubic deflection field in the interior, enabling:
  * **Work-conjugate consistent distributed load vectors**
  * **Variationally consistent mass matrices** with significantly higher coarse-mesh modal accuracy in free-vibration analyses
* **Exact $C^0$ Hybrid Tri–Quad Conformity:** Because both `BCN3` and `BCN4` reduce to the exact same 1D cubic-deflection / quadratic-rotation Timoshenko beam along every boundary edge, triangular and quadrilateral elements couple with strict $C^0$ continuity across arbitrary skewed interfaces.
* **Genuinely Triangular & Permutation-Invariant `BCN3`:** Constructed directly on barycentric coordinates rather than by degenerating a quadrilateral, eliminating node-numbering sensitivity and avoiding constant-strain bending degradation.
* **Verified Patch-Test & Skew-Mesh Robustness:** Passes distorted triangular, quadrilateral, and hybrid patch tests to machine precision ($\sim 10^{-15}$), maintains exact spectral rank (only physical rigid-body zero modes), and avoids skew-induced over-stiffening on Morley's $30^\circ$ skew plate.

<img width="2000" height="787" alt="image" src="https://github.com/user-attachments/assets/7b42a1c4-3538-463e-a64b-34458ce21618" />


---

## Implemented Elements

| Element | Topology | DOFs / Node | Kinematics | Status |
| :--- | :--- | :---: | :--- | :---: |
| **Timoshenko Beam 2N** | 1D 2-node line | 3 (2D) / 6 (3D) | Cubic deflection, quadratic rotation ($\Phi$-adaptive) | Available |
| **Timoshenko Beam 3N** | 1D 3-node line | 3 (2D) / 6 (3D) | Quintic deflection, quartic rotation ($\Phi$-adaptive) | Available |
| **`BCN3`** | 3-node triangle | 3 (`w, θx, θy`) | Barycentric edge-beam lifting + covariant edge shear | Available |
| **`BCN4`** | 4-node quad | 3 (`w, θx, θy`) | Coons-patch edge-beam lifting + covariant edge shear | Available |
| **`BCNS3` / `BCNS4`** | 3D 3-/4-node flat shell | 6 (`u, v, w, θx, θy, θz`) | `BCN` plate + $\Phi_{\text{mem}} \to \infty$ edge-beam membrane | Coming soon |

---

## Formulation at a Glance

1. **1D Edge Kinematics:** Each element edge $k = (i \to j)$ of length $L_k$ is treated as a unit-width Timoshenko beam strip with shear-slenderness parameter
   $$\Phi_k = \frac{12 D}{k_s G t L_k^2}, \qquad D = \frac{E t^3}{12(1 - \nu^2)}.$$
2. **2D Interior Lifting:** Edge deflections and rotations are lifted into the element interior via barycentric hierarchical bubbles (`BCN3`) or transfinite Coons blending (`BCN4`), producing closed-form $\mathbf{N}_w$, $\mathbf{N}_{\theta_x}$, and $\mathbf{N}_{\theta_y}$.
3. **Covariant Shear Mapping:** Constant 1D edge-beam shear strains $\mathbf{N}_s^{(k)} = \mathrm{d}\mathbf{N}_w^{\text{1D}}/\mathrm{d}s - \mathbf{N}_\theta^{\text{1D}}$ are mapped to physical Cartesian shears $[\gamma_{xz}, \gamma_{yz}]^\top$ via $\mathbf{J}^{-1}$.
4. **Unified Assembly:** Stiffness, consistent mass, and body loads are integrated over a single standard quadrature rule:
   $$\mathbf{K}^{(e)} = \int_{\Omega_e} \mathbf{B}^\top \mathbf{D}_{\text{gen}} \mathbf{B} \,\mathrm{d}\Omega, \qquad \boldsymbol{\varepsilon}_{\text{gen}} = \big[\kappa_x,\; \kappa_y,\; \kappa_{xy},\; \gamma_{xz},\; \gamma_{yz}\big]^\top.$$

---

## Quick Start

### Requirements

```bash
pip install numpy scipy matplotlib
# Optional (accelerates large sparse plate solves via AMG):
pip install pyamg
