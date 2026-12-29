"""Generate Figure 6 left-panel Tier-2 CDZ-IBP Proposition 3(i) violation rates (%)
from logged 5-seed adaptive results in ``paper/results/rl/cdz_ibp_adaptive.csv``."""

from pathlib import Path
import pandas as pd


def main() -> None:
    root = Path(__file__).resolve().parent.parent
    src = root / "paper" / "results" / "rl" / "cdz_ibp_adaptive.csv"
    dst = root / "paper" / "results" / "rl" / "fig6_ibp_violations.csv"
    df = pd.read_csv(src)
    df["viol_pct"] = 100.0 * df["cert_violations_total"] / df["cert_switches_checked_total"]
    piv = df.pivot(index="ratio", columns="env", values="viol_pct").reset_index()
    piv.columns = ["ratio", "viol_ibp_hop", "viol_ibp_mm", "viol_ibp_pend", "viol_ibp_port"]
    piv.to_csv(dst, index=False, float_format="%.6f")
    print(f"Wrote {dst} ({len(piv)} rows)")


if __name__ == "__main__":
    main()
