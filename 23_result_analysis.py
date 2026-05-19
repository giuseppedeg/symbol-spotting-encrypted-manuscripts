import pandas as pd
import glob
import os
from tabulate import tabulate

# --- Configuration ---
# Path where your CSV files are located

CSV_FOLDER = 'output/results/from_document_alphabet_font/performance/DINOv2_base'
# CSV_FOLDER = 'output/results/from_document_alphabet_font/performance/DINOv2_large'
# CSV_FOLDER = 'output/results/from_document_alphabet_font/performance/CLIP_base'
# CSV_FOLDER = 'output/results/from_document_alphabet_font/performance/CLIP_large'

#CSV_FOLDER = 'output/results/from_document_alphabet_font/performance/SimCLR'
#CSV_FOLDER = 'output/results/from_document_alphabet_font/performance/DANN'
CSV_FOLDER = 'output/results/from_document_alphabet_font/performance/SimCLR+DANN'
# CSV_FOLDER = 'output/results/from_document_alphabet_font/performance/SimCLR+DANN_03_200'
# CSV_FOLDER = 'output/results/from_document_alphabet_font/performance/SimCLR+DANN_03_250'
# CSV_FOLDER = 'output/results/from_document_alphabet_font/performance/SimCLR+DANN_04_200'
CSV_FOLDER = 'output/results/from_document_alphabet_font/performance/SimCLR+DANN_09_200'
CSV_FOLDER = 'output/results/from_document_alphabet_font/performance/SimCLR+DANN_09_150'

#Threshold for filtering results
TH = 0.7

# OUTPUT REPORT FILE PATH
# OUT_CSV_PATH = f"output/results/from_document_alphabet_font/summary_results/summary_th{TH}_SimCLR+DANN_01.csv"
# OUT_CSV_PATH = f"output/results/from_document_alphabet_font/summary_results/summary_th{TH}_SimCLR_02.csv"
# OUT_CSV_PATH = f"output/results/from_document_alphabet_font/summary_results/summary_th{TH}_ResNet18.csv"
#OUT_CSV_PATH = f"output/results/from_document_alphabet_font/summary_results/summary_th{TH}_ResNet18_base.csv"
#OUT_CSV_PATH = f"output/results/from_document_alphabet_font/summary_results/summary_th{TH}_ResNet18.csv"
OUT_CSV_PATH = f"output/results/from_document_alphabet_font/summary_results/tmp.csv"


# List of indices to analyze
INDICIES = [
    'adaptation_precision@1',
    'adaptation_recall@1',
    'adaptation_cover@1',
    'adaptation_raw_cover@1',
    'adaptation_precision@5',
    'adaptation_recall@5',
    'adaptation_cover@5',
    'adaptation_raw_cover@5',
    'adaptation_mrr',
    'adaptation_mAP',
    'no_adaptation_precision@1',
    'no_adaptation_recall@1',
    'no_adaptation_cover@1',
    'no_adaptation_raw_cover@1',
    'no_adaptation_precision@5',
    'no_adaptation_recall@5',
    'no_adaptation_cover@5',
    'no_adaptation_raw_cover@5',
    'no_adaptation_mrr',
    'no_adaptation_mAP',
]

# ADAMPTATION INDICES
INCICES_TO_SUMMARY_TABLE = [
    'adaptation_precision@1',
    'adaptation_precision@5',
    'adaptation_cover@1',
    'adaptation_cover@5',
    'adaptation_mrr',
    'adaptation_mAP'
]

# NOT ADAMPTATION INDICES
INCICES_TO_SUMMARY_TABLE = [
    'no_adaptation_precision@1',
    'no_adaptation_precision@5',
    'no_adaptation_cover@1',
    'no_adaptation_cover@5',
    'no_adaptation_mrr',
    'no_adaptation_mAP'
]


# Mapping specific names to groups
# ########## From Font Alphabets: ##########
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
# DOCUMENT_REF_ALPHABETS = {
#     'ASV': ['ASV'],
#     'Copiale': ['Copiale'],
#     'Borg': ['Borg'],
#     'Maximilian': ['Maximilian'],
#     'Ramanacoil': ['Ramanacoil'],
#     'Runicus': ['Runicus'],
#     'Vaticans': ['Vaticans'],
# }
# ##########################################
# ########## From Manuscript Alphabets: ####
ALPHABET_MAP = {
    'ASV': 'ASV',
    'Copiale': 'Copiale',
    'Borg': 'Borg',
    'Maximilian': 'Maximilian',
    'Ramanacoil': 'Ramanacoil',
    'Runicus': 'Runicus',
    'Vaticans': 'Vaticans',
}
# Mapping specific document names to collections to compute performance
DOCUMENT_REF_ALPHABETS = {
    'ASV': ['ASV'],
    'Copiale': ['Copiale'],
    'Borg': ['Borg'],
    'Maximilian': ['Maximilian'],
    'Ramanacoil': ['Ramanacoil'],
    'Runicus': ['Runicus'],
    'Vaticans': ['Vaticans'],
}
# ##########################################


#document mapping:
DOCUMENT_MAP = {
    'ASV': 'ASV',
    'copiale': 'Copiale',
    'borg': 'Borg',
    'maximilian': 'Maximilian',
    'ramanacoil': 'Ramanacoil',
    'runicus': 'Runicus',
    'vaticans': 'Vaticans',
}

# Get group
def get_group(alphabet_name):
    alphabet_name = alphabet_name.lower()
    for key, group in ALPHABET_MAP.items():
        if key.lower() in alphabet_name:
            return group
    return 'Other'

# get collection from document name
def get_collection(nome):
    nome_lower = str(nome).lower()
    for chiave, valore in DOCUMENT_MAP.items():
        if chiave.lower() in nome_lower:
            return valore
    return 'Other' 


def get_summary():
    all_files = glob.glob(os.path.join(CSV_FOLDER, "*.csv"))
    summary_data = []

    for file in all_files:
        df = pd.read_csv(file)

        threshold = df['threshold'].iloc[0]

        if threshold == TH:
            document = df['document'].iloc[0]

            for doc_type in DOCUMENT_MAP:
                if doc_type.lower() in document.lower():
                    document = DOCUMENT_MAP[doc_type]
        
            # Add a column for the Alphabet Group
            df['alphabet_group'] = df['alphabet'].apply(get_group)
            
            # Filter 
            df_filtered = df[
                (df['alphabet_group'] != 'Others') & 
                (~df['document'].str.contains('summary', case=False, na=False))
            ]

            # mean values
            df_means = df_filtered.groupby(['document', 'alphabet_group'], as_index=False)[INDICIES].mean()

            if not df_means.empty:
                summary_data.append(df_means)


    # Create summary DataFrame and sort by threshold
    df_all = pd.concat(summary_data, ignore_index=True)


    # group by Document Collection
    df_all['collection'] = df_all['document'].apply(get_collection)

    summary_df = (df_all
                    .groupby(['collection', 'alphabet_group'], as_index=False)[
                    INDICIES
                    ].mean())

    # Save for the paper
    if not os.path.exists(os.path.dirname(OUT_CSV_PATH)):
        os.makedirs(os.path.dirname(OUT_CSV_PATH))
    summary_df.to_csv(OUT_CSV_PATH, index=False)
    print(f"Summary Analysis created: {OUT_CSV_PATH}")
    return summary_df


def render_summary_table(df, indices="all"):
    """
    Renders a table filtered by admitted alphabets, with a final row for column means.
    """
    if df.empty:
        print("Table is empty. No data to display.")
        return

    # 1. Filter rows based on DOCUMENT_REF_ALPHABETS
    admitted_rows = []
    for _, row in df.iterrows():
        coll = row['collection']
        group = row['alphabet_group']
        if coll in DOCUMENT_REF_ALPHABETS and group in DOCUMENT_REF_ALPHABETS[coll]:
            admitted_rows.append(row)
    
    display_df = pd.DataFrame(admitted_rows)

    if display_df.empty:
        print("No rows match the admitted alphabet criteria.")
        return

    # 2. Select columns
    base_cols = ['collection', 'alphabet_group']
    if indices == "all":
        target_indices = [idx for idx in INDICIES if idx in display_df.columns]
    else:
        target_indices = [idx for idx in indices if idx in display_df.columns]

    final_cols = base_cols + target_indices
    display_df = display_df[final_cols].copy()

    # 3. Calculate Mean Row
    # We only average the numeric metric columns
    numeric_means = display_df[target_indices].mean()
    
    # Create a dictionary for the new row
    mean_row = {col: "" for col in final_cols}
    mean_row['collection'] = 'TOTAL MEAN'
    mean_row['alphabet_group'] = '-'
    for idx in target_indices:
        mean_row[idx] = numeric_means[idx]

    # Append the mean row to the dataframe
    display_df = pd.concat([display_df, pd.DataFrame([mean_row])], ignore_index=True)

    # 4. Formatting
    numeric_cols = display_df.select_dtypes(include=['number']).columns
    display_df[numeric_cols] = display_df[numeric_cols].round(4)

    # 5. Print
    print(tabulate(
        display_df, 
        headers='keys', 
        tablefmt='fancy_grid', 
        showindex=False
    ))


if __name__ == "__main__":
    df = get_summary()

    print("\n\nSummary Result ADAPTATION:")
    render_summary_table(df, INCICES_TO_SUMMARY_TABLE)