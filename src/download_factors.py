"""Download IIMA Indian Fama-French-Momentum monthly factors (survivorship-bias adjusted).

The CSV is not committed (redistribution); it is saved to data/raw/.
Source: https://faculty.iima.ac.in/iffm/Indian-Fama-French-Momentum/
"""
from pathlib import Path
import requests

URL = ("https://faculty.iima.ac.in/iffm/Indian-Fama-French-Momentum/DATA/"
       "2025-12_FourFactors_and_Market_Returns_Monthly_SurvivorshipBiasAdjusted.csv")
OUT = Path(__file__).resolve().parents[1] / "data" / "raw" / "iima_ff4_monthly.csv"


def main():
    OUT.parent.mkdir(parents=True, exist_ok=True)
    r = requests.get(URL, timeout=60, headers={"User-Agent": "research-script"})
    r.raise_for_status()
    OUT.write_bytes(r.content)
    print(f"saved {OUT} ({len(r.content)} bytes)")


if __name__ == "__main__":
    main()
