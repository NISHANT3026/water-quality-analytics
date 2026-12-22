"""
Realistic synthetic multi-location water-quality monitoring dataset.

Why synthetic?  The Kaggle `water_potability.csv` has no location or time columns,
so location heat-maps, trends and contamination tracking are impossible with it alone.
This generator produces a monitoring-network dataset that mirrors how real utilities /
pollution-control boards collect data (stations x months x parameters), with:

  * 24 monitoring stations across India and 6 source types
  * site-specific contamination signatures (geogenic fluoride/arsenic, agricultural nitrate,
    industrial lead/sulfate, sewage-impacted rivers, coastal salinity intrusion)
  * monsoon seasonality, long-term deterioration / improvement trends
  * injected contamination events (ground-truth flag `true_event`) to validate detectors
  * realistic missing-value patterns (not every lab tests every parameter)

The core 9 parameters use the same names and units as Kaggle, so the whole pipeline
runs unchanged on the real Kaggle file too (see data_loader.py).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

# fmt: off
STATIONS = [
    # id, name, city, state, lat, lon, source_type, profile, trend
    ("ST01", "Wazirabad Intake",        "Delhi",       "Delhi",          28.7105, 77.2310, "River",           "urban_river",     +0.15),
    ("ST02", "Okhla Barrage",           "Delhi",       "Delhi",          28.5440, 77.3080, "River",           "urban_river",     +0.25),
    ("ST03", "Chandrawal WTP Outlet",   "Delhi",       "Delhi",          28.6850, 77.2200, "Treated Supply",  "treated",          0.00),
    ("ST04", "Bithoor Ghat",            "Kanpur",      "Uttar Pradesh",  26.6100, 80.2700, "River",           "industrial",      +0.20),
    ("ST05", "Jajmau Tannery Cluster",  "Kanpur",      "Uttar Pradesh",  26.4300, 80.4200, "Groundwater",     "industrial",      +0.30),
    ("ST06", "Vapi GIDC Borewell",      "Vapi",        "Gujarat",        20.3700, 72.9100, "Groundwater",     "industrial",      -0.10),
    ("ST07", "Nalgonda Village Well",   "Nalgonda",    "Telangana",      17.0500, 79.2700, "Groundwater",     "fluoride",         0.00),
    ("ST08", "Nagaur Handpump",         "Nagaur",      "Rajasthan",      27.2000, 73.7300, "Groundwater",     "fluoride",        +0.05),
    ("ST09", "Barmer Tubewell",         "Barmer",      "Rajasthan",      25.7500, 71.3900, "Groundwater",     "fluoride_saline", +0.05),
    ("ST10", "Nadia Tubewell",          "Nadia",       "West Bengal",    23.4700, 88.5500, "Groundwater",     "arsenic",          0.00),
    ("ST11", "Bhojpur Handpump",        "Bhojpur",     "Bihar",          25.5600, 84.6600, "Groundwater",     "arsenic",         +0.10),
    ("ST12", "Bathinda Farm Well",      "Bathinda",    "Punjab",         30.2100, 74.9500, "Groundwater",     "agricultural",    +0.20),
    ("ST13", "Ludhiana Rural Borewell", "Ludhiana",    "Punjab",         30.9000, 75.8500, "Groundwater",     "agricultural",    +0.10),
    ("ST14", "Chennai Coastal Aquifer", "Chennai",     "Tamil Nadu",     13.0500, 80.2800, "Groundwater",     "coastal",         +0.20),
    ("ST15", "Mumbai Mahim Creek",      "Mumbai",      "Maharashtra",    19.0400, 72.8400, "Coastal/Estuary", "estuary",         +0.10),
    ("ST16", "Kochi Backwaters",        "Kochi",       "Kerala",          9.9700, 76.2700, "Coastal/Estuary", "estuary",          0.00),
    ("ST17", "Bhandup WTP Outlet",      "Mumbai",      "Maharashtra",    19.1500, 72.9400, "Treated Supply",  "treated",          0.00),
    ("ST18", "T.K. Halli WTP Outlet",   "Bengaluru",   "Karnataka",      12.3400, 77.3600, "Treated Supply",  "treated",         -0.05),
    ("ST19", "Bellandur Lake",          "Bengaluru",   "Karnataka",      12.9300, 77.6700, "Lake/Reservoir",  "polluted_lake",   -0.20),
    ("ST20", "Bhopal Upper Lake",       "Bhopal",      "Madhya Pradesh", 23.2500, 77.3400, "Lake/Reservoir",  "clean_lake",       0.00),
    ("ST21", "Shimla Gumma Spring",     "Shimla",      "Himachal Pradesh",31.1000, 77.1700, "Spring",         "pristine",         0.00),
    ("ST22", "Guwahati Brahmaputra",    "Guwahati",    "Assam",          26.1900, 91.7400, "River",           "clean_river",     +0.05),
    ("ST23", "Varanasi Assi Ghat",      "Varanasi",    "Uttar Pradesh",  25.2900, 83.0100, "River",           "urban_river",     -0.15),
    ("ST24", "Pune Khadakwasla",        "Pune",        "Maharashtra",    18.4400, 73.7700, "Lake/Reservoir",  "clean_lake",      +0.05),
]

# (mean, sd) per parameter for each profile; missing key -> parameter not tested at that site
BASE = {
    "ph": (7.4, 0.35), "Hardness": (180, 35), "Solids": (380, 90), "Chloramines": (0.4, 0.3),
    "Sulfate": (90, 25), "Conductivity": (520, 110), "Organic_carbon": (3.2, 0.8),
    "Trihalomethanes": (25, 8), "Turbidity": (2.5, 1.0), "Nitrate": (12, 5),
    "Fluoride": (0.5, 0.15), "Arsenic": (0.003, 0.002), "Lead": (0.004, 0.002),
    "E_coli": (0.3, 1.0), "Dissolved_oxygen": (6.8, 0.8),
}
PROFILES = {
    "treated":        dict(Chloramines=(2.6, 0.6), Trihalomethanes=(55, 14), Turbidity=(0.6, 0.25),
                           E_coli=(0.05, 0.3), Organic_carbon=(1.6, 0.4), Solids=(260, 60), Fluoride=(0.35, 0.1),
                           Conductivity=(390, 70), Dissolved_oxygen=None),
    "urban_river":    dict(Turbidity=(18, 7), Organic_carbon=(9, 2.5), E_coli=(900, 600),
                           Dissolved_oxygen=(3.4, 1.1), Conductivity=(980, 200), Solids=(640, 140),
                           Nitrate=(28, 9), ph=(7.6, 0.4), Lead=(0.008, 0.004)),
    "industrial":     dict(Lead=(0.022, 0.01), Sulfate=(380, 90), Conductivity=(1650, 350),
                           Solids=(1150, 260), Hardness=(390, 80), ph=(6.6, 0.55),
                           Organic_carbon=(6.5, 1.8), E_coli=(40, 40), Dissolved_oxygen=(4.0, 1.0)),
    "fluoride":       dict(Fluoride=(2.3, 0.6), Hardness=(330, 70), Solids=(950, 220),
                           Conductivity=(1420, 300), ph=(8.0, 0.3), Turbidity=(0.9, 0.4),
                           Dissolved_oxygen=None, E_coli=(0.3, 1)),
    "fluoride_saline":dict(Fluoride=(1.9, 0.5), Solids=(2300, 450), Conductivity=(3400, 650),
                           Hardness=(520, 110), Sulfate=(310, 70), ph=(8.1, 0.3),
                           Turbidity=(0.8, 0.3), Dissolved_oxygen=None, E_coli=(0.3, 1)),
    "arsenic":        dict(Arsenic=(0.045, 0.02), Hardness=(260, 50), Solids=(540, 110),
                           ph=(7.3, 0.25), Turbidity=(1.4, 0.6), Dissolved_oxygen=None, E_coli=(0.4, 1.5)),
    "agricultural":   dict(Nitrate=(62, 18), Solids=(780, 160), Conductivity=(1180, 230),
                           Hardness=(300, 60), Turbidity=(0.9, 0.4), Dissolved_oxygen=None,
                           E_coli=(0.4, 1.5)),
    "coastal":        dict(Solids=(1650, 400), Conductivity=(2550, 600), Sulfate=(280, 70),
                           Hardness=(420, 90), Turbidity=(1.1, 0.5), Dissolved_oxygen=None),
    "estuary":        dict(Solids=(1900, 500), Conductivity=(3000, 700), Sulfate=(330, 80),
                           Turbidity=(14, 6), Organic_carbon=(7.5, 2), E_coli=(350, 250),
                           Dissolved_oxygen=(4.3, 1.0), Lead=(0.012, 0.005)),
    "polluted_lake":  dict(Turbidity=(22, 8), Organic_carbon=(11, 3), E_coli=(650, 400),
                           Dissolved_oxygen=(2.8, 1.0), Nitrate=(34, 10), Conductivity=(1100, 220),
                           Solids=(720, 150), ph=(7.9, 0.4)),
    "clean_lake":     dict(Turbidity=(3.0, 1.2), Organic_carbon=(2.6, 0.6), E_coli=(12, 10),
                           Dissolved_oxygen=(7.4, 0.7), Conductivity=(310, 60), Solids=(210, 45)),
    "pristine":       dict(Turbidity=(0.5, 0.2), Organic_carbon=(1.0, 0.3), E_coli=(0.3, 0.8),
                           Dissolved_oxygen=(8.6, 0.5), Conductivity=(140, 30), Solids=(95, 20),
                           Hardness=(70, 15), Nitrate=(3, 1.5), Sulfate=(18, 6), ph=(7.1, 0.2),
                           Fluoride=(0.2, 0.06)),
    "clean_river":    dict(Turbidity=(9, 4), Organic_carbon=(2.8, 0.7), E_coli=(60, 40),
                           Dissolved_oxygen=(7.6, 0.6), Conductivity=(230, 50), Solids=(170, 40)),
}
# fmt: on

SURFACE_TYPES = {"River", "Lake/Reservoir", "Coastal/Estuary", "Spring"}
NON_NEGATIVE = {"Hardness", "Solids", "Chloramines", "Sulfate", "Conductivity", "Organic_carbon",
                "Trihalomethanes", "Turbidity", "Nitrate", "Fluoride", "Arsenic", "Lead",
                "E_coli", "Dissolved_oxygen"}


def _season_multiplier(param: str, month: int, surface: bool) -> float:
    monsoon = month in (6, 7, 8, 9)
    summer = month in (4, 5)
    if param == "Turbidity" and surface:
        return 2.3 if monsoon else 1.0
    if param == "E_coli":
        return 2.5 if monsoon else 1.0
    if param in ("Solids", "Conductivity") and surface:
        return 0.75 if monsoon else (1.15 if summer else 1.0)
    if param in ("Solids", "Conductivity", "Fluoride", "Nitrate") and not surface:
        return 0.92 if monsoon else (1.08 if summer else 1.0)
    if param == "Dissolved_oxygen":
        return 0.85 if summer else 1.0
    if param == "Trihalomethanes":
        return 1.25 if summer or monsoon else 1.0
    if param == "Organic_carbon" and surface:
        return 1.3 if monsoon else 1.0
    return 1.0


def generate_dataset(start: str = "2023-11-01", months: int = 36, seed: int = 42,
                     event_rate: float = 0.025, missing_rate: float = 0.04) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    month_starts = pd.date_range(start, periods=months, freq="MS")
    rows = []
    for (sid, name, city, state, lat, lon, stype, profile, trend) in STATIONS:
        spec = {**BASE, **PROFILES[profile]}
        surface = stype in SURFACE_TYPES
        for m_idx, mstart in enumerate(month_starts):
            n_samples = rng.choice([1, 2, 3], p=[0.35, 0.45, 0.20])
            days = np.sort(rng.choice(np.arange(1, 28), size=n_samples, replace=False))
            for d in days:
                date = mstart + pd.Timedelta(days=int(d) - 1)
                frac = m_idx / max(months - 1, 1)                  # 0 -> 1 over the period
                rec = dict(station_id=sid, station_name=name, city=city, state=state,
                           latitude=lat, longitude=lon, source_type=stype, sample_date=date)
                for p, ms in spec.items():
                    if ms is None:
                        rec[p] = np.nan
                        continue
                    mean, sd = ms
                    mult = _season_multiplier(p, date.month, surface)
                    if p not in ("ph", "Dissolved_oxygen"):
                        mult *= (1 + trend * frac)                 # long-term trend
                    elif p == "Dissolved_oxygen":
                        mult *= (1 - 0.5 * trend * frac)
                    if p == "E_coli":                               # log-normal counts
                        val = rng.lognormal(np.log(max(mean * mult, 0.01) + 1), 0.6) - 1
                        val = 0.0 if mean < 0.5 and rng.random() < 0.9 else val
                        val = round(max(val, 0))
                    else:
                        val = rng.normal(mean * mult, sd * max(mult, 0.6))
                    rec[p] = val
                rec["true_event"] = 0
                rows.append(rec)

    df = pd.DataFrame(rows)
    num = [c for c in BASE if c in df.columns]
    df[num] = df[num].astype(float)

    # ---- inject contamination events (ground truth for the anomaly detector) ----
    n_events = int(len(df) * event_rate)
    ev_idx = rng.choice(df.index, size=n_events, replace=False)
    for i in ev_idx:
        kind = rng.choice(["sewage", "industrial", "treatment_failure"])
        if kind == "sewage":
            df.loc[i, "E_coli"] = round((df.loc[i, "E_coli"] if pd.notna(df.loc[i, "E_coli"]) else 0) + rng.uniform(800, 4000))
            df.loc[i, "Turbidity"] *= rng.uniform(3, 6)
            df.loc[i, "Organic_carbon"] *= rng.uniform(2, 3)
            df.loc[i, "Nitrate"] *= rng.uniform(1.8, 2.6)
        elif kind == "industrial":
            df.loc[i, "Lead"] = rng.uniform(0.04, 0.12)
            df.loc[i, "Conductivity"] *= rng.uniform(1.8, 2.8)
            df.loc[i, "Sulfate"] *= rng.uniform(1.8, 2.5)
            df.loc[i, "ph"] = rng.uniform(4.6, 5.6)
        else:  # disinfection failure / overdose
            df.loc[i, "Chloramines"] = rng.uniform(5.5, 9.0)
            df.loc[i, "Trihalomethanes"] = rng.uniform(120, 190)
            df.loc[i, "Turbidity"] *= rng.uniform(3, 6)
        df.loc[i, "true_event"] = 1

    # ---- physical constraints ----
    for p in NON_NEGATIVE:
        df[p] = df[p].clip(lower=0)
    df["ph"] = df["ph"].clip(3.5, 11.5)

    # ---- realistic missingness (lab did not run every test) ----
    for p in ["ph", "Sulfate", "Trihalomethanes", "Organic_carbon", "Nitrate", "Lead", "Arsenic"]:
        mask = rng.random(len(df)) < missing_rate * (2 if p in ("Sulfate", "Arsenic") else 1)
        df.loc[mask, p] = np.nan

    # ---- rounding to lab precision ----
    prec = {"ph": 2, "Hardness": 1, "Solids": 0, "Chloramines": 2, "Sulfate": 1, "Conductivity": 0,
            "Organic_carbon": 2, "Trihalomethanes": 1, "Turbidity": 2, "Nitrate": 1, "Fluoride": 2,
            "Arsenic": 4, "Lead": 4, "Dissolved_oxygen": 2}
    for p, d in prec.items():
        df[p] = df[p].round(d)

    # ---- laboratory potability verdict (rule-based + 3% lab/reporting noise) ----
    from .compliance import assess_compliance
    verdict = assess_compliance(df)["is_safe"].astype(int).to_numpy()
    flip = rng.random(len(df)) < 0.03
    df["Potability"] = np.where(flip, 1 - verdict, verdict)

    df = df.sort_values(["sample_date", "station_id"]).reset_index(drop=True)
    df.insert(0, "sample_id", [f"S{i:05d}" for i in range(1, len(df) + 1)])
    return df


if __name__ == "__main__":
    out = generate_dataset()
    print(out.shape)
    print(out.head())
