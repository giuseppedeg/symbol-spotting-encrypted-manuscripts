"""
pivot_metrics.py
----------------
Legge il CSV originale e genera un CSV pivotato:
  righe    = collection (document)
  colonne  = alphabet_group
  valori   = la metrica scelta tramite METRIC_COLUMN

Uso:
    python pivot_metrics.py                         # usa la metrica di default
    python pivot_metrics.py adaptation_precision@1  # metrica come argomento CLI
    METRIC=no_adaptation_mAP python pivot_metrics.py  # oppure via env var

Una volta generato il CSV, puoi itilizzarlo per visualizzare i risultati con lo script HTML heatmap_editor.html
"""

import sys
import os
import csv
from pathlib import Path

# ── Config ────────────────────────────────────────────────────────────

INPUT_FILE  = "output/results/from_frequent_syms/summary_results_t095.csv"   
OUTPUT_FILE = "output/results/from_frequent_syms/summary_results_pivot_RC@5_t095.csv"  

# default metric — change here or pass a CLI argument
DEFAULT_METRIC = "adaptation_precision@5"
DEFAULT_METRIC = "adaptation_raw_cover@5"

# All Metrics
AVAILABLE_METRICS = [
    "adaptation_precision@1",
    "adaptation_recall@1",
    "adaptation_cover@1",
    "adaptation_raw_cover@1",
    "adaptation_precision@5",
    "adaptation_recall@5",
    "adaptation_cover@5",
    "adaptation_raw_cover@5",
    "adaptation_mrr",
    "adaptation_mAP",
    "no_adaptation_precision@1",
    "no_adaptation_recall@1",
    "no_adaptation_cover@1",
    "no_adaptation_raw_cover@1",
    "no_adaptation_precision@5",
    "no_adaptation_recall@5",
    "no_adaptation_cover@5",
    "no_adaptation_raw_cover@5",
    "no_adaptation_mrr",
    "no_adaptation_mAP",
]

# ── Risoluzione della metrica ─────────────────────────────────────────────────

def resolve_metric() -> str:
    """Priorità: argomento CLI > variabile d'ambiente > DEFAULT_METRIC."""
    if len(sys.argv) > 1:
        return sys.argv[1]
    if "METRIC" in os.environ:
        return os.environ["METRIC"]
    return DEFAULT_METRIC

# ── Lettura e pivot ───────────────────────────────────────────────────────────

def pivot(input_path: str, metric: str, output_path: str) -> None:
    rows: dict[str, dict[str, str]] = {}   # {collection: {alphabet: value}}
    alphabets: list[str] = []              # ordine di apparizione degli alfabeti

    with open(input_path, newline="", encoding="utf-8") as fh:
        reader = csv.DictReader(fh)

        # Verifica che la metrica esista nel CSV
        if metric not in reader.fieldnames:
            available = ", ".join(reader.fieldnames)
            raise ValueError(
                f"Metrica '{metric}' non trovata.\n"
                f"Colonne disponibili: {available}"
            )

        for row in reader:
            collection     = row["collection"]
            alphabet_group = row["alphabet_group"]
            value          = row[metric]

            if alphabet_group not in alphabets:
                alphabets.append(alphabet_group)

            if collection not in rows:
                rows[collection] = {}
            rows[collection][alphabet_group] = value

    # Scrittura CSV pivotato
    with open(output_path, "w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh)
        writer.writerow(["document"] + alphabets)
        for collection, values in rows.items():
            writer.writerow(
                [collection] + [values.get(a, "") for a in alphabets]
            )

    print(f"✓  Metric   : {metric}")
    print(f"✓  Input    : {input_path}")
    print(f"✓  Output   : {output_path}")
    print(f"✓  Rows     : {len(rows)}  |  Columns: {len(alphabets)}")

# ── Entrypoint ────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    metric = resolve_metric()

    if metric not in AVAILABLE_METRICS:
        print(f"⚠  Attenzione: '{metric}' non è nella lista delle metriche note.")
        print(f"   Metriche disponibili:\n   " + "\n   ".join(AVAILABLE_METRICS))
        print()   # si tenta comunque; l'errore reale arriverà da pivot()

    pivot(INPUT_FILE, metric, OUTPUT_FILE)