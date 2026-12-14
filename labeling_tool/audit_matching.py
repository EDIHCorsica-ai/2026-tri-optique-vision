"""Audit de chataignes_matching.csv : complétude et qualité de l'alignement.

Usage :
    python labeling_tool/audit_matching.py

Vérifie, pour chaque (run_id, cam_num) :
- le nombre de châtaignes et le taux effectivement apparié Top/Bottom ;
- `missing_pair` : un côté n'a rien (saut d'extraction, ou début/fin de vidéo) ;
- `confidence` : probabilité estimée que la paire soit correcte (calibrée en
  comparant les écarts de taille réels à ceux d'un appariement aléatoire) ;
- `secondary_mismatch` : tags chunk/multiple différents entre les deux images.
  Ce dernier n'entre PAS dans le score d'alignement : il sert de validation
  indépendante. Son taux d'accord est comparé au niveau attendu par hasard —
  un « lift » positif signifie que l'alignement capte un vrai signal.
"""

import os

import numpy as np
import pandas as pd

MATCHING_CSV = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "chataignes_matching.csv")


def chance_secondary(g):
    """Taux d'accord chunk+multiple attendu si l'appariement était aléatoire."""
    t = g[g["cam_position"] == "T"]
    b = g[g["cam_position"] == "B"]
    if t.empty or b.empty:
        return np.nan
    ct, cb = t["chunk"].mean(), b["chunk"].mean()
    mt, mb = t["multiple"].mean(), b["multiple"].mean()
    return (ct * cb + (1 - ct) * (1 - cb)) * (mt * mb + (1 - mt) * (1 - mb))


def audit():
    if not os.path.exists(MATCHING_CSV):
        print("chataignes_matching.csv introuvable — rien à auditer.")
        return

    df = pd.read_csv(MATCHING_CSV)
    print(f"Total lignes : {len(df)} ({df['chataigne_id'].nunique()} châtaignes)")
    print()

    rows = []
    for (run_id, cam_num), g in df.groupby(["run_id", "cam_num"]):
        by_id = g.groupby("chataigne_id").first()
        n = len(by_id)
        missing = int(by_id["missing_pair"].sum())
        paired = by_id[~by_id["missing_pair"]]
        sec = int(paired["secondary_mismatch"].sum())
        conf = pd.to_numeric(paired["confidence"], errors="coerce")
        sec_agree = 1 - sec / len(paired) if len(paired) else np.nan
        chance = chance_secondary(g[~g["missing_pair"]])
        rows.append(
            {
                "run_id": run_id,
                "cam_num": cam_num,
                "chataignes": n,
                "appariées": n - missing,
                "missing_pair": missing,
                "taux": f"{(n - missing) / n:.0%}" if n else "-",
                "sûres": int((conf >= 0.90).sum()),
                "conf_moy": f"{conf.mean():.2f}" if len(paired) else "-",
                "sec_lift": f"{sec_agree - chance:+.0%}" if chance == chance else "-",
            }
        )

    summary = pd.DataFrame(rows)
    print("=== Résumé par run / canal ===")
    print(summary.to_string(index=False))
    print()

    total = summary["chataignes"].sum()
    paired = summary["appariées"].sum()
    print(f"Total châtaignes : {total}")
    print(f"Total appariées : {paired} ({paired / total:.1%})")
    print(f"Total missing_pair : {summary['missing_pair'].sum()}")
    print(f"Total sûres (confiance >= 0.90) : {summary['sûres'].sum()}")

    lifts = [float(x.strip("%")) for x in summary["sec_lift"] if x != "-"]
    if lifts:
        print()
        print(f"Lift moyen de validation (tags secondaires vs hasard) : {np.mean(lifts):+.1f} %")
        print("  (signal indépendant, jamais utilisé pour aligner — plus il est haut, mieux c'est)")

    worst = summary.sort_values("missing_pair", ascending=False).head(5)
    print()
    print("=== Canaux les plus incomplets ===")
    print(worst.to_string(index=False))


if __name__ == "__main__":
    audit()
