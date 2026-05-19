import pandas as pd
import glob
import os

# --- Configuration ---
# Path where your CSV files are located
CSV_FOLDER = 'output/results/from_document_alphabet_font/performance/SimCLR+DANN' 

# Output file for the summary
OUT_CSV_FILE = 'output/results/from_document_alphabet_font/performance/SimCLR+DANN_threshold_analysis_all_summary.csv'


# Columns to aggregate
METRIC_COLS= [
    'adaptation_precision@5', 'adaptation_recall@5', 'adaptation_cover@5', 'adaptation_raw_cover@5', 'adaptation_mrr', 'adaptation_mAP',
    'no_adaptation_precision@5', 'no_adaptation_recall@5', 'no_adaptation_cover@5', 'no_adaptation_raw_cover@5', 'no_adaptation_mrr', 'no_adaptation_mAP'
]


#### Alphabet Fonts
# Mapping specific names to groups
# ALPHABET_MAP = {
#     'arabic': 'Arabic',
#     'cuneiform': 'Cuneiform',
#     'greek': 'Greek',
#     'latin': 'Latin',
#     'digit': 'Digits',
#     'runic': 'Runic',
#     'esoteric': 'Esoteric',
#     'zodiac': 'Zodiac',
#     'copiale': 'Copiale',
# }

# DOCUMENT_MAP = {
#     'ASV': 'ASV',
#     'copiale': 'Copiale',
#     'borg': 'Borg',
#     'maximilian': 'Maximilian',
#     'ramanacoil': 'Ramanacoil',
#     'Runicus': 'Runicus',
#     'Vaticans': 'Vaticans',
# }

### ALPHABET from DOCUMENTS
ALPHABET_MAP = {
    'ASV': 'ASV',
    'Borg': 'Borg',
    'Copiale': 'Copiale',
    'Maximilian': 'Maximilian',
    'Ramanacoil': 'Ramanacoil',
    'Runicus': 'Runicus',
    'Vaticans': 'Vaticans',
}

DOCUMENT_MAP = {
    'ASV': 'ASV',
    'copiale': 'Copiale',
    'borg': 'Borg',
    'maximilian': 'Maximilian',
    'ramanacoil': 'Ramanacoil',
    'Runicus': 'Runicus',
    'Vaticans': 'Vaticans',
}

def get_group(name, mapping):
    name = str(name).lower()
    for key, group in mapping.items():
        if key.lower() in name:
            return group
    return 'Other'

def analyze_thresholds():
    all_files = glob.glob(os.path.join(CSV_FOLDER, "*.csv"))
    summary_data = []

    for file in all_files:
        df = pd.read_csv(file)
        if df.empty: continue

        # 1. Filtro documenti "summary"
        df = df[~df['document'].str.contains('summary', case=False, na=False)]

         # 1. Filtro documenti "summary"
        df = df[~df['document'].str.contains('summary', case=False, na=False)]
        
        # 2. Assegno i gruppi (Alfabeto e Collezione)
        df['alphabet_group'] = df['alphabet'].apply(lambda x: get_group(x, ALPHABET_MAP))
        df['collection'] = df['document'].apply(lambda x: get_group(x, DOCUMENT_MAP))

        # 3. Escludo i gruppi 'Other'
        df = df[(df['alphabet_group'] != 'Other') & (df['collection'] != 'Other')]
        
        if not df.empty:
            summary_data.append(df)




        # # Add a column for the Alphabet Group
        # df['alphabet_group'] = df['alphabet'].apply(get_group)
        
        # if not df.empty:
        #     threshold = df['threshold'].iloc[0]
        #     document = df['document'].iloc[0]
        #     alphabet = df['alphabet_group'].iloc[0]
            
        #     # Aggregate metrics for this threshold
        #     # We compare Adaptation vs No Adaptation
        #     metrics = {
        #         'threshold': threshold,
        #         'document': document,
        #         'alphabet': alphabet,
        #         # Full System (Adaptation)
        #         'adapt_p5': df['adaptation_precision@5'].mean(),
        #         'adapt_c5': df['adaptation_cover@5'].mean(),
        #         'adapt_Rc5': df['adaptation_raw_cover@5'].mean(),
        #         'adapt_mrr': df['adaptation_mrr'].mean(),
        #         # Without Adaptation (No Adaptation)
        #         'no_adapt_p5': df['no_adaptation_precision@5'].mean(),
        #         'no_adapt_c5': df['no_adaptation_cover@5'].mean(),
        #         'no_adapt_Rc5': df['no_adaptation_raw_cover@5'].mean(),
        #         'no_adapt_mrr': df['no_adaptation_mrr'].mean()
        #     }
        #     summary_data.append(metrics)

    # Create summary DataFrame and sort by threshold
    # summary_df = pd.DataFrame(summary_data).sort_values('threshold')

    if not summary_data:
        print("Nessun dato trovato.")
        return
    
    df_grande = pd.concat(summary_data, ignore_index=True)

    # 4. Raggruppamento finale per Collezione e Gruppo Alfabeto
    # Calcoliamo la media di tutte le colonne metriche
    
    summary_df = (df_grande
                  .groupby(['threshold', 'collection', 'alphabet_group'], as_index=False)[METRIC_COLS]
                  .mean()
                  .sort_values(['threshold', 'collection', 'alphabet_group']))


    
    # Save for the paper
    summary_df.to_csv(OUT_CSV_FILE, index=False)
    print(f"Summary for Threshold Analysis created: {OUT_CSV_FILE}")
    return summary_df

if __name__ == "__main__":
    analyze_thresholds()