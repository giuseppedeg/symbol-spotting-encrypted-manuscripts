import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

## Params
COLLECTIONS_TO_PLOT = [
    'ASV', 
    'Copiale',
    'Borg',
    'Maximilian',
    'Ramanacoil',
    'Runicus',
    'Vaticans',
]

### FONT GENERATED ALPHABETS
# ALPHABET_PER_COLLECTION = {
#     'ASV': ['Digits'],
#     'Copiale': ['Copiale'],
#     'Borg': ['Esoteric'],
#     'Maximilian': ['Greek'],
#     'Ramanacoil': ['Greek'],
#     'Runicus': ['Runic'],
#     'Vaticans': ['Digits'],
# }
### FROM MANUSCRIPT ALPHABETS
ALPHABET_PER_COLLECTION = {
    'ASV': ['ASV'],
    'Copiale': ['Copiale'],
    'Borg': ['Borg'],
    'Maximilian': ['Maximilian'],
    'Ramanacoil': ['Ramanacoil'],
    'Runicus': ['Runicus'],
    'Vaticans': ['Vaticans'],
}


# 1. Load the data
df = pd.read_csv('output/results/from_document_alphabet_font/performance/SimCLR+DANN_threshold_analysis_all_summary.csv')


# Create a "Document Group" column for cleaner plotting
# df['Group'] = df['collection'].apply(lambda x: 'ASV' if 'ASV' in x else 'Copiale')
def assign_group(text):
    for group in COLLECTIONS_TO_PLOT:
        if group in text:
            return group
    return None

df['Group'] = df['collection'].apply(assign_group)


# Filtering by relative alphabets
def filter_alphabets(row):
    if row['Group'] is None:
        return False
    
    coll = row['collection']
    alpha = row['alphabet_group']
    return coll in ALPHABET_PER_COLLECTION and alpha in ALPHABET_PER_COLLECTION[coll]

df = df[df.apply(filter_alphabets, axis=1)].copy()



# 1. Prepare the data for Seaborn (Tidying)
# We want to compare 'adaptation_precision@5' vs 'no_adaptation_precision@5' on the same plot
df_melted_p = df.melt(id_vars=['threshold', 'Group'], 
                      value_vars=['adaptation_precision@5', 'no_adaptation_precision@5'], 
                      var_name='Method', value_name='Precision')

df_melted_r = df.melt(id_vars=['threshold', 'Group'], 
                      value_vars=['adaptation_recall@5', 'no_adaptation_recall@5'], 
                      var_name='Method', value_name='Recall')

df_melted_c = df.melt(id_vars=['threshold', 'Group'], 
                      value_vars=['adaptation_cover@5', 'no_adaptation_cover@5'], 
                      var_name='Method', value_name='Cover')
df_melted_Rc = df.melt(id_vars=['threshold', 'Group'], 
                      value_vars=['adaptation_raw_cover@5', 'no_adaptation_raw_cover@5'], 
                      var_name='Method', value_name='Raw Cover')

# Clean up names for the legend
df_melted_p['Method'] = df_melted_p['Method'].map({'adaptation_precision@5': 'Adapted', 'no_adaptation_precision@5': 'Not Adapted'})
df_melted_r['Method'] = df_melted_r['Method'].map({'adaptation_recall@5': 'Adapted', 'no_adaptation_recall@5': 'Not Adapted'})
df_melted_c['Method'] = df_melted_c['Method'].map({'adaptation_cover@5': 'Adapted', 'no_adaptation_cover@5': 'Not Adapted'})
df_melted_Rc['Method'] = df_melted_Rc['Method'].map({'adaptation_raw_cover@5': 'Adapted', 'no_adaptation_raw_cover@5': 'Not Adapted'})


# 2. Plotting
plt.style.use('seaborn-v0_8-whitegrid')
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))

# Plot 1: Precision (Solid for Adapted, Dashed for No Adaptation)
sns.lineplot(data=df_melted_p, x='threshold', y='Precision', 
             hue='Group', style='Method', markers=True, ax=ax1, palette='tab10')

ax1.set_title('Precision@5 vs. Threshold', fontsize=14, fontweight='bold')
ax1.set_ylim(0, 1.05)

# Plot 2: Cover (Solid for Adapted, Dashed for No Adaptation)
sns.lineplot(data=df_melted_c, x='threshold', y='Cover', 
             hue='Group', style='Method', markers=True, ax=ax2, palette='tab10')

ax2.set_title('Cover@5 vs. Threshold', fontsize=14, fontweight='bold')
ax2.set_ylim(0, 1.05)


# # Plot 3 Raw Cover
# sns.lineplot(data=df_melted_Rc, x='threshold', y='Raw Cover', 
#              hue='Group', style='Method', markers=True, ax=ax3, palette='tab10')
# ax3.set_title('Raw Cover@5 vs. Threshold', fontsize=14, fontweight='bold')
# ax3.set_ylim(0, 1.05)


plt.tight_layout()
plt.show()