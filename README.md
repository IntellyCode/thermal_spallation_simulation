# Thermal Spallation Simulation

M1 focuses on transient heat transfer from a continuous-wave Gaussian laser beam onto a
rock half-space (Bäuerle 2011). M2 focuses on thermal spallation — the quasi-static
plane-strain thermoelastic response of a uniformly heated rock with an edge crack, as
modelled by Kant et al. (2017).

## Setup

```bash
mamba env create -f environment.yml
mamba activate thermal_spallation_simulation
jupyter notebook notebooks/m1_prototype.ipynb
```

## M1 — Axisymmetric Laser Heating

Transient heat conduction on a rock half-space in axisymmetric $(r, z)$ coordinates.
A Gaussian Neumann flux is applied on the irradiated surface:

$$-k\frac{\partial T}{\partial z}\bigg|_{z=0} = I_0\, e^{-2r^2/R^2}, \qquad
I_0 = \frac{2P_t}{\pi R^2}$$

The heat equation $\rho C_v \partial T/\partial t = \nabla \cdot (k\nabla T)$ is
discretised with backward Euler in time and Lagrange-1 finite elements (r-weighted
weak form to account for the cylindrical Jacobian). The FEM solution is validated at
the beam centre against the analytical centreline temperature

$$T(0,0,t) = T_i + \frac{I_0 w_0}{k\sqrt{\pi}}\,
\arctan\!\left(\frac{\sqrt{4\alpha t}}{w_0}\right), \qquad w_0 = R/\sqrt{2}$$

(Bäuerle 2011, Eq 7.5.2, surface-absorption limit). Validation is not restricted to
the centreline: the temperature field is sampled across the entire domain on a
30 × 30 probe grid and compared pointwise against the full analytical solution
(Bäuerle 2011, Eq 6.2.2). At $t = 60$ s the L2 error over all probes is
$0.04$ °C and the maximum pointwise error is $0.81$ °C — the FEM solution reproduces
the analytical prediction across the whole domain.

Prototype: `notebooks/m1_prototype.ipynb`.

![M1 Validation](images/m1_validation.png)

**M1 Validation.** Left: centre temperature (analytical vs FEM). Middle: absolute error
convergence. Right: L2 and max error across full 30×30 probe grid. Bottom: 2D temperature
field at t=60s (FEM, analytical, pointwise difference). Max error 0.8°C over entire domain.

## M2 — Plane-Strain Thermoelasticity

Quasi-static plane strain under a uniform temperature jump $\Theta = T - T_i$.
The displacement field $u_i(x,z)$ satisfies $\partial_j \sigma_{ij} = 0$ with the
Duhamel–Neumann constitutive law

$$\sigma_{ij} = \lambda\varepsilon_{kk}\delta_{ij} + 2\mu\varepsilon_{ij}- \frac{E\alpha}{1-2\nu}\,\Theta\,\delta_{ij}
$$

(Landau & Lifshitz, *Theory of Elasticity*, §6). The computational domain is a Cartesian
half-strip with kinematic constraints: $u_x = 0$ on the lateral boundaries,
$u_z = 0$ at the base, and a traction-free top surface.

The FEM solution is validated three ways against Kant et al. (2017):
1. $\sigma_{xx}$ is uniform to machine precision under uniform $\Theta$,
2. $\sigma_{xx} = -E\alpha\Theta/(1-\nu)$ (Kant Eq 5) matched to $4.44\times10^{-12}$,
3. the onset $\Theta$ for $K_I \geq K_{IC}$ (Kant Eq 15) matched to $2\times10^{-9}$ °C.

Prototype: `notebooks/m2_prototype.ipynb`.

## Rock Properties (Granite Baseline)

| Property | Value | Source |
|---|---|---|
| Density | 2250 kg/m³ | Han et al. (2017) Table 1 |
| Young's modulus | 35 GPa | Han et al. (2017) Table 1 |
| Poisson's ratio | 0.26 | Han et al. (2017) Table 1 |
| Tensile strength | 2.1 MPa | Han et al. (2017) Table 1 |
| Cohesion | 26 MPa | Han et al. (2017) Table 1 |
| Friction angle | 26.4° | Han et al. (2017) Table 1 |
| Thermal conductivity | 2.5 W/(m·K) | Han et al. (2017) Table 1 |
| Specific heat | 920 J/(kg·K) | Han et al. (2017) Table 1 |
| Thermal expansion | 8.0 × 10⁻⁶ /K | Han et al. (2017) Table 1 |
| Fracture toughness KIC | 1.5 MPa·m¹/² | Kant et al. (2017) Table 2 |
| Crack length | 20 µm | Kant et al. (2017) Table 2 |

## References

- **Bäuerle, D.** (2011). *Laser Processing and Chemistry*, 4th ed. Springer.
  §§6–7: heat conduction under CW Gaussian illumination; Eqs (6.2.2) and (7.5.2).

- **Han, Y., Fang, Y., San-Roman-Alerigi, D. P., & Batarseh, S. I.** (2017).
  Numerical modeling of thermal-mechanical interaction process in high power
  electromagnetic heating of rocks. *SPE-183836-MS*. Table 1 (granite properties),
  Eqs 1–2 (Gaussian beam), Eqs 5–6 (Mohr-Coulomb and tensile failure criteria).

- **Kant, M. A., Rossi, E., Madonna, C., Höser, D., & von Rohr, P. R.** (2017).
  A theory on thermal spalling of rocks with a focus on thermal spallation drilling.
  *J. Geophys. Res.: Solid Earth*, 122(7), 5345–5362.
  §2.2 (thermoelasticity), Eq 5 (uniform σ_xx), Eq 6 (stress intensity factor),
  Eq 8 (spallability), Eq 15 (onset temperature).

- **Landau, L. D., & Lifshitz, E. M.** (1986). *Theory of Elasticity* (Course of
  Theoretical Physics, Vol. 7), 3rd ed. Butterworth-Heinemann. §6: thermoelastic
  stress-strain relations; plane-strain formulation.

- **Tikhonov, A. N., & Samarskii, A. A.** (1963). *Equations of Mathematical Physics*.
  Dover. Heat equation in Cartesian and cylindrical coordinates; Green's function
  for the half-space.

MIT — see [LICENSE](LICENSE).
