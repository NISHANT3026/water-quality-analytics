"""
Drinking-water quality standards used across the project.

Primary reference : BIS IS 10500:2012 (Indian Standard for Drinking Water, amended 2015)
Secondary         : WHO Guidelines for Drinking-water Quality (4th ed., 2022 addendum)
                    US EPA National Primary Drinking Water Regulations (for THMs, chloramines, TOC)

Each parameter has:
  acceptable   -> desirable limit; values above it are a quality concern
  permissible  -> maximum allowed "in the absence of an alternate source";
                  values above it make the water UNSAFE
  lower        -> optional lower bound (pH, dissolved oxygen)
  health_critical -> exceedance is a direct health hazard (toxic / pathogenic)
  in_wqi       -> included in the Weighted Arithmetic Water Quality Index (trace toxics such
                  as arsenic/lead are excluded - their tiny limits would swamp the index -
                  and are enforced by the compliance gate instead)
  ideal        -> ideal value used by the WQI (0 for most, 7 for pH, 14.6 for DO)

Limits can be overridden with a JSON/YAML file (see `load_custom_standards`) so a
utility can plug in its own regulator's numbers without touching code.
"""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Dict, Optional


@dataclass(frozen=True)
class Standard:
    name: str
    label: str
    unit: str
    acceptable: Optional[float]
    permissible: Optional[float]
    lower: Optional[float] = None
    health_critical: bool = False
    in_wqi: bool = True
    affects_safety: bool = True      # False -> advisory / ecological only
    ideal: float = 0.0
    wqi_si: Optional[float] = None   # standard used by the WQI if different from `acceptable`
    source: str = "BIS IS 10500:2012"
    note: str = ""

    def to_dict(self) -> dict:
        return asdict(self)


# Canonical column names (Kaggle `water_potability.csv` compatible + optional extras)
STANDARDS: Dict[str, Standard] = {
    "ph": Standard("ph", "pH", "", 8.5, 8.5, lower=6.5, ideal=7.0,
                   note="Acceptable range 6.5 - 8.5"),
    "Hardness": Standard("Hardness", "Total Hardness (as CaCO3)", "mg/L", 200, 600),
    "Solids": Standard("Solids", "Total Dissolved Solids", "mg/L", 500, 2000),
    "Chloramines": Standard("Chloramines", "Chloramines", "mg/L", 4.0, 4.0, in_wqi=False,
                            source="BIS IS 10500 / US EPA MRDL",
                            note="Residual disinfectant is desirable; only the maximum is regulated"),
    "Sulfate": Standard("Sulfate", "Sulfate", "mg/L", 200, 400),
    "Conductivity": Standard("Conductivity", "Electrical Conductivity", "uS/cm", 400, 1500,
                             source="WHO (advisory)", affects_safety=False,
                             note="No health-based guideline; advisory limit"),
    "Organic_carbon": Standard("Organic_carbon", "Total Organic Carbon", "mg/L", 2.0, 4.0, wqi_si=4.0,
                               source="US EPA", affects_safety=False,
                               note="No health-based limit; DBP-precursor indicator. <2 treated, <4 source"),
    "Trihalomethanes": Standard("Trihalomethanes", "Total Trihalomethanes", "ug/L", 80, 80,
                                health_critical=True, source="US EPA MCL / WHO",
                                note="Disinfection by-product, carcinogenic"),
    "Turbidity": Standard("Turbidity", "Turbidity", "NTU", 1.0, 5.0, wqi_si=5.0,
                         source="BIS IS 10500 / WHO"),
    # ---- optional extended parameters (used when present) ----
    "Nitrate": Standard("Nitrate", "Nitrate (as NO3)", "mg/L", 45, 45, health_critical=True,
                        note="Blue-baby syndrome; agricultural run-off"),
    "Fluoride": Standard("Fluoride", "Fluoride", "mg/L", 1.0, 1.5, health_critical=True, wqi_si=1.5,
                         note="Dental/skeletal fluorosis; geogenic"),
    "Arsenic": Standard("Arsenic", "Arsenic", "mg/L", 0.01, 0.01, health_critical=True, in_wqi=False,
                        note="Carcinogen; geogenic groundwater"),
    "Lead": Standard("Lead", "Lead", "mg/L", 0.01, 0.01, health_critical=True, in_wqi=False,
                     note="Neurotoxin; old pipes / industrial"),
    "E_coli": Standard("E_coli", "E. coli", "MPN/100mL", 0, 0, health_critical=True,
                       in_wqi=False, note="Must not be detectable in any 100 mL sample"),
    "Dissolved_oxygen": Standard("Dissolved_oxygen", "Dissolved Oxygen", "mg/L", None, None,
                                 lower=5.0, ideal=14.6, in_wqi=True, affects_safety=False,
                                 source="CPCB Class B/C (aquatic life)",
                                 note="Ecological indicator for SDG 14; >=5 mg/L"),
}

CORE_PARAMETERS = ["ph", "Hardness", "Solids", "Chloramines", "Sulfate",
                   "Conductivity", "Organic_carbon", "Trihalomethanes", "Turbidity"]
EXTENDED_PARAMETERS = ["Nitrate", "Fluoride", "Arsenic", "Lead", "E_coli", "Dissolved_oxygen"]
ALL_PARAMETERS = CORE_PARAMETERS + EXTENDED_PARAMETERS

# Common alternative spellings found in public datasets -> canonical name
COLUMN_ALIASES = {
    "pH": "ph", "PH": "ph", "hardness": "Hardness", "TDS": "Solids", "tds": "Solids",
    "solids": "Solids", "chloramines": "Chloramines", "sulfate": "Sulfate",
    "Sulphate": "Sulfate", "conductivity": "Conductivity", "EC": "Conductivity",
    "organic_carbon": "Organic_carbon", "TOC": "Organic_carbon",
    "trihalomethanes": "Trihalomethanes", "THM": "Trihalomethanes",
    "turbidity": "Turbidity", "potability": "Potability", "nitrate": "Nitrate",
    "NO3": "Nitrate", "fluoride": "Fluoride", "F": "Fluoride", "arsenic": "Arsenic",
    "As": "Arsenic", "lead": "Lead", "Pb": "Lead", "ecoli": "E_coli", "E.coli": "E_coli",
    "E. coli": "E_coli", "DO": "Dissolved_oxygen", "dissolved_oxygen": "Dissolved_oxygen",
}


def load_custom_standards(path: str | Path) -> Dict[str, Standard]:
    """Override limits from a JSON file: {"Solids": {"acceptable": 600, "permissible": 1000}}"""
    overrides = json.loads(Path(path).read_text())
    merged = dict(STANDARDS)
    for key, vals in overrides.items():
        if key in merged:
            merged[key] = replace(merged[key], **vals)
        else:
            vals.setdefault("source", "Custom")
            merged[key] = Standard(name=key, label=vals.pop("label", key),
                                   unit=vals.pop("unit", ""), **vals)
    return merged


def standards_table(standards: Dict[str, Standard] = STANDARDS):
    import pandas as pd
    return pd.DataFrame([s.to_dict() for s in standards.values()])
