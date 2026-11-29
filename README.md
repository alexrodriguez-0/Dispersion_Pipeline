# Galaxy Cluster Velocity Dispersion Pipeline

Tools for measuring the line-of-sight velocity dispersions of galaxy clusters from spectroscopic redshift catalogs, inside an aperture set by each cluster's own velocities.

The aperture is the radius at which the cluster's own dispersion predicts $r_{200}$. The pipeline starts from an aperture, removes interlopers, measures the biweight dispersion of the members, converts it to $r_{200}$ with the dark-matter relation of Evrard et al. (2008), and repeats until the aperture stops changing. Uncertainties come from bootstrap resampling of the members, with each resampling perturbing the velocities by their measurement errors. This is the dispersion measurement of **Rodriguez et al. 2026a (in prep.)**. Given the same inputs, it returns the paper's dispersions (see [Validation](#validation)).

> **Please cite:** Rodriguez et al. 2026a, in prep., if this pipeline is used in scientific work.

---

## Repository layout

```text
Dispersion_Pipeline/
├── Dispersion_funcs.py
├── run_dispersion_example.ipynb
└── README.md
```

- `Dispersion_funcs.py` contains the measurement functions.
- `run_dispersion_example.ipynb` measures the dispersion of A7 with the HeCS and HeCS-SZ redshifts.

The main function is:

```python
from Dispersion_funcs import calculate_converged_sigma_data
```

---

## Required dependency: Escape Velocity Library

This repository uses two functions from the [Escape Velocity Library — 2026 Edition](https://github.com/alexrodriguez-0/Escape_Velocity_Library-2026-Edition):

```python
from escape_analysis_functions import get_velocity_dispersion_data
from escape_theory_functions import rho_crit_z
```

- `get_velocity_dispersion_data` builds the projected phase space around the cluster, applies the radial and velocity selections, and removes interlopers with the shifting gapper, for a given aperture.
- `rho_crit_z` converts an optional initial $M_{200}$ into an initial aperture. It is not needed otherwise.

Clone both repositories side by side:

```bash
git clone https://github.com/alexrodriguez-0/Escape_Velocity_Library-2026-Edition.git
git clone https://github.com/alexrodriguez-0/Dispersion_Pipeline.git
```

The example notebook finds the escape library at `../Escape_Velocity_Library-2026-Edition/Function_Libraries`. Elsewhere, add that directory to `sys.path`:

```python
import sys
sys.path.insert(0, "/path/to/Escape_Velocity_Library-2026-Edition/Function_Libraries")
```

---

## Installation

```bash
python -m venv .venv
source .venv/bin/activate
pip install numpy scipy astropy matplotlib emcee jupyter
```

---

## Method

For a cluster at redshift $z$:

1. Start from an aperture $R$ (2 Mpc by default).
2. Select the galaxies inside $R$ and below an absolute line-of-sight velocity cut, and remove interlopers with the shifting gapper (`get_velocity_dispersion_data`).
3. Measure the biweight dispersion $\sigma_v$ of the members.
4. Convert it to $r_{200}$ with the dark-matter relation of Evrard et al. (2008),

$$
h(z)\,M_{200} = 10^{15}\,M_\odot \left(\frac{\sigma_v}{1082.9\ {\rm km\,s^{-1}}}\right)^{1/0.3361},
\qquad
r_{200} = \left[\frac{3 M_{200}}{4\pi\, 200\, \rho_c(z)}\right]^{1/3}.
$$

5. Set $R_{\rm new} = f_{\rm ap}\, r_{200}(\sigma_v)$, with `aperture_factor` $f_{\rm ap} = 1$ by default, and repeat from step 2 until $|R_{\rm new} - R|/R <$ `tol` (1%).
6. Bootstrap the final members, perturbing each velocity by its error, and optionally add the change of $\sigma_v$ under small changes of the aperture in quadrature.

**What the relation does.** The starting radius does not set the result. For starting radii of 0.5–3 Mpc, 30 of the 43 clusters of the paper return the same aperture to within 1%, and the mean dispersion changes by 0.5%. The relation defines the target, $r_{200}$. Its constants are the published dark-matter values, not a fit to the data. Because the dispersion profile is nearly flat near $r_{200}$, changing the relation's normalization by 5% moves the apertures by 5% but the mean dispersion by less than 1%. The isothermal relation $r_{200} = \sqrt{3}\,\sigma_v / [10 H(z)]$ (Carlberg et al. 1996), the default of earlier versions of this repository, gives apertures about 13% larger and dispersions about 1.5% lower. It is still available as `make_sigma_to_r200_carlberg`.

**Two self-consistent apertures.** In a few clusters the iteration has two fixed points, and the start selects between them. In the paper, A2033 converges to 1.91 Mpc ($\sigma_v = 923$ km s$^{-1}$) from 2 Mpc but to 1.49–1.54 Mpc (718–744 km s$^{-1}$) from other starts, and A2631 converges to 2.19 Mpc or 1.89 Mpc. The paper uses the common 2 Mpc start for every cluster.

**Limit cycles.** Members enter or leave the sample as the aperture changes, so $\sigma_v(<R)$ is a step function of $R$. The iteration can then step over its fixed point and alternate between a few apertures. Because the iteration is deterministic, a cycle repeats an earlier aperture exactly. The pipeline stops there, bootstraps every aperture of the cycle with the same total number of resamplings, and pools the draws. The dispersion is the mean of the cycle's biweight values, and the spread between them enters the interval. In the paper, 37 of 43 clusters converge and 6 end in a cycle.

No escape-velocity or other mass is needed to measure the dispersion.

---

## Required input format

### Cluster position

```python
cluster_positional_data = (cluster_ra_deg, cluster_dec_deg, cluster_redshift)
```

### Galaxy catalog

An array of shape `(N_galaxies, 3)` with columns RA [deg], Dec [deg], redshift:

```python
import numpy as np
galaxy_positional_data = np.genfromtxt("/path/to/galaxy_spectroscopic_catalog.txt")
```

The catalog should cover enough of the sky around the cluster that the aperture is not limited by its edge.

---

## Quick start: A7

```python
import numpy as np
from astropy.cosmology import FlatLambdaCDM
from Dispersion_funcs import calculate_converged_sigma_data, make_sigma_to_r200_evrard

cosmo = FlatLambdaCDM(H0=70.0, Om0=0.3, name="FlatLambdaCDM")
cosmo_params = [cosmo.Om0, cosmo.h]          # convention of the Escape Velocity Library

galaxy_positional_data = np.genfromtxt("/path/to/Rines_galaxy_data.txt")
cluster_positional_data = (2.9385416666666666, 32.415694444444444, 0.106)

result = calculate_converged_sigma_data(
    cluster_positional_data=cluster_positional_data,
    galaxy_positional_data=galaxy_positional_data,
    cosmo_params=cosmo_params,
    cosmo_name="FlatLambdaCDM",
    sigma_to_r200=make_sigma_to_r200_evrard(cosmo),
    coremin_cut=0.44,
    velocity_cut=4500.0,
    velocity_errors=30.0,
    n_resamples=20000,
    include_aperture_error=True,
)
print(f"sigma_v = {result['sigma_hat']:.1f} +{result['err_high']:.1f} -{result['err_low']:.1f} km/s")
print(f"aperture = {result['R_aperture']:.3f} Mpc, converged: {result['converged']}")
```

These are the settings of the paper. If `sigma_to_r200` is omitted and `cosmo` is given, the Evrard relation is used.

---

## Initial aperture

The initial aperture is only the starting point of the iteration. There are three options:

- **Default:** with `initial_aperture_mpc=None` and `initial_mass_msun=None`, the iteration starts at 2 Mpc (the paper's choice).
- **Aperture:** `initial_aperture_mpc=1.5`, in physical Mpc.
- **Mass:** `initial_mass_msun=1.0e15`, a linear mass in $M_\odot$, converted to $r_{200}$ for the start only.

Do not supply both. Repeating the calculation from several starts is a useful check, and it shows clusters with two self-consistent apertures.

---

## Important parameters

| Parameter | Default | Meaning |
|---|---|---|
| `coremin_cut` | 0.44 | radius (in units of the aperture) inside which the shifting gapper does not reject galaxies |
| `velocity_cut` | 4500 | maximum $\lvert v_{\rm los}\rvert$ [km s$^{-1}$] of the phase space |
| `aperture_factor` | 1.0 | final aperture in units of the sigma-derived $r_{200}$ |
| `tol` | 0.01 | fractional aperture change that ends the iteration |
| `velocity_errors` | 30.0 | one-sigma velocity error [km s$^{-1}$], scalar or per galaxy; `None` or 0 for none |
| `n_resamples` | 20000 | bootstrap realizations |
| `include_aperture_error` | True | add the change of $\sigma_v$ under small aperture changes to the errors |

In the paper every cluster uses `coremin_cut = 0.44` and `velocity_cut = 4500`, except four catalog entries with `coremin_cut = 0` and two with a smaller cut (3000 or 2500 km s$^{-1}$), the same settings as their escape masses.

---

## Main outputs

`calculate_converged_sigma_data` returns a dictionary. The main entries are:

| Key | Meaning |
|---|---|
| `status`, `reason` | `'ok'`, or why the measurement failed |
| `sigma_hat` | biweight dispersion of the final members (for a cycle, the mean over its apertures) |
| `err_low`, `err_high`, `ci16`, `ci84` | 68% interval, including the optional aperture term |
| `bootstrap_err_low`, `bootstrap_err_high`, `bootstrap_ci16`, `bootstrap_ci84` | the bootstrap-only interval |
| `r200`, `r200_ci16`, `r200_ci84` | $r_{200}$ [Mpc] from the dispersion |
| `R_start`, `R_aperture` | starting and final aperture [Mpc] (for a cycle, the geometric mean of its apertures) |
| `converged`, `n_iterations` | whether the iteration reached `tol`, and how many steps it took |
| `cycle_apertures_mpc`, `cycle_sigmas_kms` | the apertures and dispersions of a limit cycle (`None` otherwise) |
| `N_members`, `N` | all final members, and those between $0.2 R_{\rm aperture}$ and $R_{\rm aperture}$ |
| `bootstrap_distribution` | the bootstrap draws |
| `aperture_history_mpc`, `sigma_history_kms` | the iteration |

---

## Convergence diagnostics

1. Check `result["status"] == "ok"` and `result["converged"]`, or whether `cycle_apertures_mpc` is set.
2. Compare `R_start`, `R_aperture` and `r200`.
3. Check that the final sample has a reasonable number of galaxies.
4. Repeat the measurement from other starting apertures.
5. Inspect the phase space when contamination or substructure is suspected.

---

## Public functions

```python
biweight_sigma_1d
bootstrap_sigma_with_v_errors
make_sigma_to_r200_evrard      # the paper's aperture relation
make_sigma_to_r200_carlberg    # the isothermal relation of earlier versions
converge_aperture_data
calculate_converged_sigma_data
```

---

## Validation

Run with the paper's settings, `calculate_converged_sigma_data` returns the paper's dispersions and their 68% intervals for all 43 clusters, identical to every digit, including the six that end in a limit cycle. For A7, $\sigma_v = 933.7^{+47.6}_{-48.8}$ km s$^{-1}$, from a limit cycle around 1.91 Mpc.

The scaling-relation fits and the velocity-bias comparison of the paper are not part of this repository.

---

## Data acknowledgement

The A7 example uses HeCS and HeCS-SZ redshifts (Rines et al. 2013, 2016). Please cite the original data papers when using those catalogs.

---

## Citation

```text
Rodriguez et al. 2026a, in preparation.
```

This pipeline also uses code from the [Escape Velocity Library — 2026 Edition](https://github.com/alexrodriguez-0/Escape_Velocity_Library-2026-Edition); please follow the citation guidance there.
