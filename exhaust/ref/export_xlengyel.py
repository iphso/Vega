"""Export CFS's extended-Lengyel pipeline (Eich & Body 2026, Zenodo 18869845) as fixtures for the
StoneLab TS/WGSL port: the radas atomic data the model reads, and every variable of the
pipeline's dataset for the nominal ARC point and the paper's scans (n_sep, P_sep, I_p, b_div).

Run (no network needed):
  docker run --rm --network none -v $PWD/exhaust:/work/exhaust -e HOME=/tmp \
    --entrypoint python3 vega-exhaust-exhaust -I /work/exhaust/ref/export_xlengyel.py
"""
import json, os, sys, warnings
from pathlib import Path
import numpy as np

warnings.filterwarnings("ignore")
CFS = Path("/work/exhaust/cfs")
OUT = Path("/work/exhaust/out")
OUT.mkdir(exist_ok=True)
sys.path.insert(0, str(CFS))
os.chdir(CFS)

import xarray as xr  # noqa: E402
from cfspopcon.unit_handling import ureg  # noqa: E402
from extended_lengyel import promote_to_coordinate  # noqa: E402
from arc_analysis.calc_detachment_access import run_extended_lengyel_model  # noqa: E402

# --- atomic data: the radas tables the Lengyel model reads ------------------------------
atomic = {}
for sp in ["hydrogen", "deuterium", "neon", "argon"]:
    ds = xr.open_dataset(CFS / "radas_dir" / "output" / f"{sp}.nc")
    assert ds.sizes["dim_ne_tau"] == 1
    atomic[sp] = dict(
        atomic_number=int(ds.attrs["atomic_number"]),
        radas_version=str(ds.attrs.get("radas_version")),
        ne_tau=float(ds["dim_ne_tau"].values[0]),
        Te=ds["dim_electron_temp"].values.tolist(),  # eV
        ne=ds["dim_electron_density"].values.tolist(),  # m^-3
        # [Te][ne], W m^3, at the single ne_tau
        equilibrium_Lz=ds["equilibrium_Lz"].isel(dim_ne_tau=0).transpose("dim_electron_temp", "dim_electron_density").values.tolist(),
        equilibrium_mean_charge=ds["equilibrium_mean_charge_state"].isel(dim_ne_tau=0).transpose("dim_electron_temp", "dim_electron_density").values.tolist(),
        coronal_Lz=ds["coronal_Lz"].transpose("dim_electron_temp", "dim_electron_density").values.tolist(),
    )
    units = {k: str(ds[k].attrs.get("units", "")) for k in ["equilibrium_Lz", "coronal_Lz", "dim_electron_temp", "dim_electron_density", "dim_ne_tau"]}
    atomic[sp]["units"] = units
(OUT / "atomic_radas.json").write_text(json.dumps(atomic))

# Hydrogen-isotope rates for the 1-D leg model: ionisation of D0, recombination of D+, resonant
# charge exchange D+ + D0, line radiation (per D0 . e) and recombination + bremsstrahlung (per D+ . e).
for sp in ["deuterium", "hydrogen"]:
    ds = xr.open_dataset(CFS / "radas_dir" / "output" / f"{sp}.nc")
    pick = lambda k, z: ds[k].isel(dim_charge_state=z).transpose("dim_electron_temp", "dim_electron_density").values.tolist()
    rates = dict(
        Te=ds["dim_electron_temp"].values.tolist(), ne=ds["dim_electron_density"].values.tolist(),
        ionisation=pick("effective_ionisation", 0), recombination=pick("effective_recombination", 1),
        charge_exchange=pick("charge_exchange_cross_coupling", 1),
        line_radiation=pick("line_emission_from_excitation", 0), recombination_radiation=pick("recombination_and_bremsstrahlung", 1),
        units=dict(rates="m^3/s", radiation="W m^3", Te="eV", ne="m^-3"),
    )
    (OUT / f"rates_{sp}.json").write_text(json.dumps(rates))

# --- pipeline fixtures --------------------------------------------------------------------
PREFERRED = {
    "[temperature]": None,
}
UNITS = {  # preferred output units by dimensionality
    "[mass] * [length] ** 2 / [time] ** 2": "eV",
    "1 / [length] ** 3": "m**-3",
    "[mass] / [time] ** 3": "W/m**2",
    "[length]": "m",
    "[mass] / [length] / [time] ** 2": "Pa",
    "[length] ** 2 * [mass] / [current] / [time] ** 2": "Wb",
    "[mass] / [current] / [time] ** 2": "T",
    "[current]": "A",
    "[mass]": "kg",
    "[mass] * [length] ** 2 / [time] ** 3": "W",
    "[length] / [time]": "m/s",
    "1 / [length] ** 2 / [time]": "m**-2/s",
}


def dump(ds: xr.Dataset, dim: str | None):
    template = ds["impurity_fraction"]
    out = {}
    for k, v in ds.data_vars.items():
        try:
            q = v.pint.quantify() if not hasattr(v.data, "units") else v
            data = q.data
            if hasattr(data, "units"):
                dimty = str(data.dimensionality)
                u = UNITS.get(dimty)
                if data.dimensionless:
                    data = data.to("")
                    u = ""
                elif u is not None:
                    data = data.to(u)
                else:
                    data = data.to_base_units()
                    u = str(data.units)
                mag = np.asarray(data.magnitude, dtype=float)
            else:
                mag = np.asarray(data, dtype=float)
                u = ""
        except Exception:
            continue
        arr = xr.DataArray(mag, dims=v.dims).broadcast_like(template) if v.dims else None
        out[k] = {"unit": u, "value": (arr.values.tolist() if arr is not None and dim else float(mag) if mag.ndim == 0 else mag.tolist())}
    return out


cases = {}
cases["nominal"] = dump(run_extended_lengyel_model(), None)
for ip, ns in [(11.0, 1.1), (10.0, 1.4)]:
    cases[f"Ip{ip:.0f}"] = dump(run_extended_lengyel_model(plasma_current=ip * ureg.MA, separatrix_electron_density=ns * ureg.n20), None)
cases["nsep_scan"] = dump(run_extended_lengyel_model(separatrix_electron_density=promote_to_coordinate(
    np.linspace(0.5, 1.5, 50), ureg.n20, dims="separatrix_electron_density")), "separatrix_electron_density")
cases["Psep_scan"] = dump(run_extended_lengyel_model(power_crossing_separatrix=promote_to_coordinate(
    np.linspace(50.0, 200.0, 50), ureg.MW, dims="power_crossing_separatrix")), "power_crossing_separatrix")
for ip, ns in [(12.0, 1.0), (11.0, 1.1), (10.0, 1.4)]:
    cases[f"b_scan_Ip{ip:.0f}"] = dump(run_extended_lengyel_model(
        divertor_broadening_factor=promote_to_coordinate(np.linspace(1.0, 10.0, 50), ureg.dimensionless, dims="divertor_broadening_factor"),
        plasma_current=ip * ureg.MA, separatrix_electron_density=ns * ureg.n20), "divertor_broadening_factor")
(OUT / "xlengyel_fixtures.json").write_text(json.dumps(cases))
n = cases["nominal"]
print({k: n[k]["value"] for k in ["impurity_fraction", "SOL_radiated_power_fraction", "lambda_q", "neutral_pressure_in_divertor", "separatrix_electron_temp", "alpha_t"]})
print("vars:", sorted(n.keys()))
