


import pandas as pd
import numpy as np

# # Read data
file_path = "Supplementary_Data_Raw_and_Processed_Datasets.xlsx"
df = pd.read_excel(file_path, sheet_name='Sheet1')

print("="*80)
print("Reviewer Comment 2: Data Provenance and Representativeness Analysis")
print("="*80)

# ============================================================
# # 1. Single-salt vs. mixed-salt statistics
# ============================================================
print("\n[1. Single-salt/Mixed-salt Distribution]")
print("-"*60)
salt_type = df['Single salt (1)/Mixed salts (2)'].value_counts()

print(f"Single-salt experiments (1): {salt_type.get(1, 0)} records")
print(f"Mixed-salt experiments (2): {salt_type.get(2, 0)} records")
print(f"Total: {len(df)} records")

single_salt_df = df[df['Single salt (1)/Mixed salts (2)'] == 1]
mixed_salt_df = df[df['Single salt (1)/Mixed salts (2)'] == 2]

# ============================================================
# 2. Per-study contributions
# ============================================================

print("\n[2. Per-study Contributions]")
print("-"*60)
doi_count = df['Literature DOI'].value_counts()

print(f"Total independent literature sources: {len(doi_count)}")
print(f"\n Largest contributor: {doi_count.index[0]}")
print(f"  - Number of contributed experiments: {doi_count.iloc[0]} ({doi_count.iloc[0]/len(df)*100:.1f}%)")
print(f"Median contribution: {doi_count.median():.0f} experiments")
print(f"Mean contribution: {doi_count.mean():.1f} experiments")



print("\n Top 10 contributors:")
for i, (doi, count) in enumerate(doi_count.head(10).items(), 1):
    print(f"  {i:2d}. {doi:50s} {count:3d} ({count/len(df)*100:5.1f}%)")


# Separate contributions to single-salt and mixed-salt datasets
print("\n Study contributions to single-salt data:")
single_doi = single_salt_df['Literature DOI'].value_counts()
print(f"  Largest contribution: {single_doi.iloc[0]} ({single_doi.iloc[0]/len(single_salt_df)*100:.1f}%)")

print("\n Study contributions to mixed-salt data:")
mixed_doi = mixed_salt_df['Literature DOI'].value_counts()
print(f"  Largest contribution: {mixed_doi.iloc[0]} ({mixed_doi.iloc[0]/len(mixed_salt_df)*100:.1f}%)")




# ============================================================
# 3. Membrane type distribution
# ============================================================
print("\n[3. Membrane Type Distribution]")
print("-"*60)
membrane_count = df['Membrane'].value_counts()
print(f"Total distinct membrane types: {len(membrane_count)}")
print("\n Membrane distribution (Top 10):")
for mem, count in membrane_count.head(10).items():
    print(f"  {mem:20s} {count:3d} ({count/len(df)*100:5.1f}%)")

# Membrane family classification
print("\nMembrane family classification:")
def classify_membrane(mem_name):
    mem_lower = str(mem_name).lower()
    if any(x in mem_lower for x in ['nf90', 'nf270', 'nf', 'polyamide', 'tfc']):
        return 'Thin-film composite (TFC-PA)'
    elif any(x in mem_lower for x in ['dk', 'desal']):
        return 'Desal series'
    elif 'psf' in mem_lower or 'polysulfone' in mem_lower:
        return 'Polysulfone'
    elif 'ca' in mem_lower or 'cellulose' in mem_lower:
        return 'Cellulose acetate'
    else:
        return 'Other'

df['Membrane_Family'] = df['Membrane'].apply(classify_membrane)
family_count = df['Membrane_Family'].value_counts()
for family, count in family_count.items():
    print(f"  {family:35s} {count:3d} ({count/len(df)*100:5.1f}%)")

# ============================================================
# 4. Ion coverage
# ============================================================
print("\n[4. Ion Coverage]")
print("-"*60)

# Target ion statistics
print("\n Target ion distribution:")
target_ion = df['Targeted ion/cation'].value_counts()
for ion, count in target_ion.items():
    print(f"  {ion:10s} {count:3d} ({count/len(df)*100:5.1f}%)")

# Target ions in single-salt data
print("\n Target ions in single-salt data:")
single_target = single_salt_df['Targeted ion/cation'].value_counts()
for ion, count in single_target.items():
    print(f"  {ion:10s} {count:3d}")


# Target ions in mixed-salt data
print("\n Target ions in mixed-salt data:")
mixed_target = mixed_salt_df['Targeted ion/cation'].value_counts()
for ion, count in mixed_target.items():
    print(f"  {ion:10s} {count:3d}")

# Competing ion statistics (mixed-salt only)
print("\n Competing ions in mixed-salt data:")

competing_ion = mixed_salt_df['Competing ion/cation'].value_counts()
for ion, count in competing_ion.items():
    if pd.notna(ion):
        print(f"  {ion:10s} {count:3d}")

# ============================================================
# 5. Range of operating conditions
# ============================================================

print("\n[5. Operating Condition Ranges]")
print("-"*60)

conditions = {
    'Hydraulic pressure (bar)': 'Hydraulic pressure (bar)',
    'Single salt concentration (M)': 'Single salt concentration (M)',
    'Total concentration (M)': 'Total concentration (M)',
    'pH': 'pH',
    'Absolute temperature (K)': 'Absolute temperature (K)'
}

for label, col in conditions.items():
    if col in df.columns:
        data = df[col].dropna()
        print(f"\n{label}:")
        print(f"  Range: {data.min():.4f} - {data.max():.4f}")
        print(f"  Median: {data.median():.4f}")
        print(f"  Missing: {df[col].isna().sum()} ({df[col].isna().sum()/len(df)*100:.1f}%)")

# ============================================================
# 6. Li+ extrapolation issue
# ============================================================
print("\n [6. Li+ Extrapolation Analysis]")
print("-"*60)

# Number of occurrences of Li+ as the target ion
li_as_target = df[df['Targeted ion/cation'] == 'Li+']
print(f"   Number of experiments with Li+ as the target ion: {len(li_as_target)}")
print(f"  - Single-salt: {len(li_as_target[li_as_target['Single salt (1)/Mixed salts (2)']==1])}")
print(f"  - Mixed-salt: {len(li_as_target[li_as_target['Single salt (1)/Mixed salts (2)']==2])}")

# Data availability in the Li+ column
li_rejection = df['Li+'].dropna()
print(f"\n Li⁺rejection data availability: {len(li_rejection)}/{len(df)} ({len(li_rejection)/len(df)*100:.1f}%)")

print("\n" + "="*80)
print("Analysis completed!")
print("="*80)



'''
import pandas as pd

file_path = "Supplementary_Data_Raw_and_Processed_Datasets.xlsx"

print("="*80)
print("Check Sheet2_Single and Sheet3_Mixed")
print("="*80)

# Sheet2: Single-salt data
print("\n[Sheet2_Single]")
df_single = pd.read_excel(file_path, sheet_name='Sheet2_Single')
print(f"Number of rows: {len(df_single)}")
print(f"Number of columns: {len(df_single.columns)}")
print(f"\nFirst 5 column names: {df_single.columns[:5].tolist()}")
print(f"\nData preview:")
print(df_single.head(3))

# Sheet3: Mixed-salt data
print("\n" + "="*80)
print("【Sheet3_Mixed】")
df_mixed = pd.read_excel(file_path, sheet_name='Sheet3_Mixed')
print(f"Number of rows: {len(df_mixed)}")
print(f"Number of columns: {len(df_mixed.columns)}")
print(f"\n First 5 column names: {df_mixed.columns[:5].tolist()}")
print(f"\n Data preview:")




print(df_mixed.head(3))

# Verify the conversion from 211 to 278 and 144 records
print("\n" + "="*80)
print("[Conversion Verification]")
print(f"Sheet1 (Raw): 211 rows")
print(f"Sheet2 (Single-salt): {len(df_single)} rows → Expected 278 rows")
print(f"Sheet3 (Mixed-salt): {len(df_mixed)} rows → Expected 144 rows")
'''



'''
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np

# Read data
file_path = "Supplementary_Data_Raw_and_Processed_Datasets.xlsx"
df = pd.read_excel(file_path, sheet_name='Sheet1')

# Create figure
fig = plt.figure(figsize=(16, 12))
gs = fig.add_gridspec(3, 2, height_ratios=[2, 1, 1], hspace=0.4, wspace=0.3)

# ============================================================
# (a) Contributions of all 32 studies - complete version
# ============================================================
ax1 = fig.add_subplot(gs[0, :])

# Calculate the contribution of each study
doi_count = df['Literature DOI'].value_counts()
single_salt_df = df[df['Single salt (1)/Mixed salts (2)'] == 1]
mixed_salt_df = df[df['Single salt (1)/Mixed salts (2)'] == 2]

single_count = single_salt_df['Literature DOI'].value_counts()
mixed_count = mixed_salt_df['Literature DOI'].value_counts()

# Combine data
all_dois = doi_count.index
contribution_data = pd.DataFrame({
    'DOI': all_dois,
    'Single-salt': [single_count.get(doi, 0) for doi in all_dois],
    'Binary-salt': [mixed_count.get(doi, 0) for doi in all_dois],
    'Total': doi_count.values
}).sort_values('Total', ascending=True)  # Sort by total count in ascending order

# Create a stacked bar chart
y_pos = np.arange(len(contribution_data))
ax1.barh(y_pos, contribution_data['Single-salt'], color='#2E86AB',
         label='Single-salt', alpha=0.85, height=0.7)
ax1.barh(y_pos, contribution_data['Binary-salt'],
         left=contribution_data['Single-salt'], color='#A23B72',
         label='Binary-salt', alpha=0.85, height=0.7)

# Simplify DOI labels (display only the numerical portion)
doi_labels = []
for doi in contribution_data['DOI']:
    # Extract the key portion of the DOI, e.g., 10.1016/j.desal.2004.05.005 → desal.2004
    parts = doi.split('/')
    if len(parts) >= 2:
        journal_year = parts[-1].split('.')
        if len(journal_year) >= 2:
            label = f"{parts[-2].split('.')[-1]}.{journal_year[0]}"
        else:
            label = parts[-1][:15]
    else:
        label = doi[-15:]
    doi_labels.append(label)

ax1.set_yticks(y_pos)
ax1.set_yticklabels(doi_labels, fontsize=8)
ax1.set_xlabel('Number of Experimental Records', fontsize=12, fontweight='bold')
ax1.set_ylabel('Study (DOI suffix)', fontsize=12, fontweight='bold')
ax1.set_title('(a) Per-study contribution across all 32 sources',
              fontsize=13, fontweight='bold', pad=15)

# Add the median reference line
median_val = doi_count.median()
ax1.axvline(x=median_val, color='green', linestyle='--', linewidth=2,
            label=f'Median: {median_val:.0f} records', zorder=10)

# Highlight the largest contributor
max_idx = contribution_data['Total'].idxmax()
max_total = contribution_data.loc[max_idx, 'Total']
max_pct = max_total / len(df) * 100
ax1.text(max_total + 1, contribution_data.index.get_loc(max_idx),
         f'{max_total} ({max_pct:.1f}%)',
         va='center', fontsize=9, fontweight='bold', color='#A23B72')

ax1.legend(loc='lower right', fontsize=10, frameon=True, shadow=True)
ax1.grid(axis='x', alpha=0.3, linestyle='--')
ax1.set_xlim(0, max_total * 1.15)

# ============================================================
# (b) Membrane type distribution
# ============================================================
ax2 = fig.add_subplot(gs[1, 0])
membrane_count = df['Membrane'].value_counts()
colors_mem = sns.color_palette("Set2", len(membrane_count))

wedges, texts, autotexts = ax2.pie(membrane_count, labels=membrane_count.index,
                                     autopct='%1.1f%%', colors=colors_mem,
                                     startangle=90, textprops={'fontsize': 9})
ax2.set_title('(b) Membrane distribution', fontsize=13, fontweight='bold', pad=10)

for autotext in autotexts:
    autotext.set_color('white')
    autotext.set_fontsize(9)
    autotext.set_fontweight('bold')

# ============================================================
# (c) Ion coverage heatmap
# ============================================================
ax3 = fig.add_subplot(gs[1, 1])

# Count ion occurrences across different datasets
target_single = single_salt_df['Targeted ion/cation'].value_counts()
target_mixed = mixed_salt_df['Targeted ion/cation'].value_counts()
competitor_mixed = mixed_salt_df['Competing ion/cation'].value_counts()

ions = ['Na⁺', 'Li⁺', 'Ca²⁺', 'Mg²⁺']
ion_coverage = pd.DataFrame({
    'Single-salt': [target_single.get('Na+', 0), target_single.get('Li+', 0),
                    target_single.get('Ca2+', 0), target_single.get('Mg2+', 0)],
    'Binary (target)': [target_mixed.get('Na+', 0), target_mixed.get('Li+', 0),
                        target_mixed.get('Ca2+', 0), target_mixed.get('Mg2+', 0)],
    'Binary (competitor)': [competitor_mixed.get('Na+', 0), competitor_mixed.get('Li+', 0),
                            competitor_mixed.get('Ca2+', 0), competitor_mixed.get('Mg2+', 0)]
}, index=ions)

sns.heatmap(ion_coverage, annot=True, fmt='d', cmap='YlOrRd',
            cbar_kws={'label': 'Record Count'}, ax=ax3,
            linewidths=1, linecolor='white', annot_kws={'fontsize': 11, 'fontweight': 'bold'})
ax3.set_title('(c) Ion coverage across datasets', fontsize=13, fontweight='bold', pad=10)
ax3.set_xlabel('Dataset Type', fontsize=11, fontweight='bold')
ax3.set_ylabel('Ion', fontsize=11, fontweight='bold')
ax3.set_yticklabels(ions, rotation=0, fontsize=11)


# Highlight the absence of Li+ in single-salt data
for text in ax3.texts:
    if text.get_text() == '0' and text.get_position()[0] < 1 and text.get_position()[1] > 0.5 and text.get_position()[1] < 1.5:
        text.set_bbox(dict(boxstyle='round,pad=0.5', facecolor='red',
                          alpha=0.4, edgecolor='darkred', linewidth=2))

# ============================================================
# (d) Operating condition distributions
# ============================================================
ax4 = fig.add_subplot(gs[2, :])

# Prepare data
pressure_data = df['Hydraulic pressure (bar)'].dropna()
conc_data = df['Single salt concentration (M)'].dropna() * 1000  #  Convert to mM
ph_data = df['pH'].dropna()

conditions_data = [pressure_data, conc_data, ph_data]
labels = ['Pressure (bar)', 'Concentration (mM)', 'pH']
colors_violin = ['#3498db', '#e74c3c', '#2ecc71']

positions = [1, 2.5, 4]
parts = ax4.violinplot(conditions_data, positions=positions, widths=0.7,
                       showmeans=True, showmedians=True)

# Apply colors
for i, pc in enumerate(parts['bodies']):
    pc.set_facecolor(colors_violin[i])
    pc.set_alpha(0.7)
    pc.set_edgecolor('black')
    pc.set_linewidth(1.5)

parts['cmeans'].set_edgecolor('black')
parts['cmeans'].set_linewidth(2)
parts['cmedians'].set_edgecolor('darkred')
parts['cmedians'].set_linewidth(2)

ax4.set_xticks(positions)
ax4.set_xticklabels(labels, fontsize=11, fontweight='bold')
ax4.set_ylabel('Value', fontsize=12, fontweight='bold')
ax4.set_title('(d) Operating condition distributions', fontsize=13, fontweight='bold', pad=10)
ax4.grid(axis='y', alpha=0.3, linestyle='--')

# Add statistical information
for i, (data, pos, label) in enumerate(zip(conditions_data, positions, labels)):
    median_val = data.median()
    range_min = data.min()
    range_max = data.max()
    ax4.text(pos, ax4.get_ylim()[1] * 0.95,
             f'Median: {median_val:.1f}\nRange: {range_min:.1f}-{range_max:.1f}',
             ha='center', va='top', fontsize=8,
             bbox=dict(boxstyle='round,pad=0.5', facecolor='white', alpha=0.8))

plt.savefig('Figure_S8_data_distribution_complete.png', dpi=300, bbox_inches='tight')
plt.savefig('Figure_S8_data_distribution_complete.pdf', bbox_inches='tight')
print("✓ Complete Figure S8 generated (including all 32 studies)")
plt.show()
'''


'''
import pandas as pd
import numpy as np

# Read raw data
file_path = "Supplementary_Data_Raw_and_Processed_Datasets.xlsx"
df = pd.read_excel(file_path, sheet_name='Sheet1')

# Create an Excel writer
output_file = 'Figure_S8_Data_for_Origin.xlsx'
writer = pd.ExcelWriter(output_file, engine='openpyxl')

# ============================================================
# Sheet1: (a) Per-study contribution data
# ============================================================
print("Preparing Sheet1: Study contribution data...")

single_salt_df = df[df['Single salt (1)/Mixed salts (2)'] == 1]
mixed_salt_df = df[df['Single salt (1)/Mixed salts (2)'] == 2]

# Calculate the contribution of each DOI
doi_total = df['Literature DOI'].value_counts()
doi_single = single_salt_df['Literature DOI'].value_counts()
doi_mixed = mixed_salt_df['Literature DOI'].value_counts()

# Combine data
sheet1_data = pd.DataFrame({
    'Study_DOI': doi_total.index,
    'Single_salt_count': [doi_single.get(doi, 0) for doi in doi_total.index],
    'Binary_salt_count': [doi_mixed.get(doi, 0) for doi in doi_total.index],
    'Total_count': doi_total.values,
    'Percentage': (doi_total.values / len(df) * 100).round(2)
}).sort_values('Total_count', ascending=True)  # Sort by total count in ascending order for horizontal bar charts in Origin

# Add simplified DOI labels
sheet1_data['DOI_Label'] = sheet1_data['Study_DOI'].apply(lambda x:
    f"{x.split('/')[-2].split('.')[-1]}.{x.split('/')[-1].split('.')[0]}"
    if len(x.split('/')) >= 2 else x[-15:])

# Reorder columns
sheet1_data = sheet1_data[['Study_DOI', 'DOI_Label', 'Single_salt_count',
                            'Binary_salt_count', 'Total_count', 'Percentage']]

# Add median information
median_value = doi_total.median()
sheet1_data.loc[len(sheet1_data)] = ['MEDIAN_LINE', 'Median', median_value,
                                       median_value, median_value, '']

sheet1_data.to_excel(writer, sheet_name='(a)_Study_Contribution', index=False)


print(f"  ✓ Sheet1 completed: {len(sheet1_data)-1} studies + median reference line")
# ============================================================
# Sheet2: (b) Membrane type distribution data
# ============================================================

print("Preparing Sheet2: Membrane type distribution data...")

membrane_count = df['Membrane'].value_counts()

sheet2_data = pd.DataFrame({
    'Membrane_Type': membrane_count.index,
    'Count': membrane_count.values,
    'Percentage': (membrane_count.values / len(df) * 100).round(2)
})

sheet2_data.to_excel(writer, sheet_name='(b)_Membrane_Distribution', index=False)

print(f"  ✓ Sheet2 completed: {len(sheet2_data)} membrane types")

# ============================================================
# Sheet3: (c) Ion coverage heatmap data
# ============================================================
print("Preparing Sheet3: Ion coverage data...")

# Count ion occurrences across different datasets
target_single = single_salt_df['Targeted ion/cation'].value_counts()
target_mixed = mixed_salt_df['Targeted ion/cation'].value_counts()
competitor_mixed = mixed_salt_df['Competing ion/cation'].value_counts()

ions_order = ['Na+', 'Li+', 'Ca2+', 'Mg2+']
sheet3_data = pd.DataFrame({
    'Ion': ions_order,
    'Single_salt': [target_single.get(ion, 0) for ion in ions_order],
    'Binary_target': [target_mixed.get(ion, 0) for ion in ions_order],
    'Binary_competitor': [competitor_mixed.get(ion, 0) for ion in ions_order]
})

# Add an explanatory row
sheet3_data.loc[len(sheet3_data)] = ['NOTE', 'Li+ in single-salt = 0 (needs extrapolation)', '', '']

sheet3_data.to_excel(writer, sheet_name='(c)_Ion_Coverage', index=False)

print(f"  ✓ Sheet3 completed: {len(ions_order)} ion types")

# ============================================================
# Sheet4: (d) Operating condition distribution data
# ============================================================

print("Preparing Sheet4: Operating condition data...")

# Extract three operating conditions
pressure_data = df['Hydraulic pressure (bar)'].dropna()
conc_data = df['Single salt concentration (M)'].dropna() * 1000  # Convert to mM
ph_data = df['pH'].dropna()

# Calculate descriptive statistics
conditions_stats = pd.DataFrame({
    'Condition': ['Pressure (bar)', 'Concentration (mM)', 'pH'],
    'Min': [pressure_data.min(), conc_data.min(), ph_data.min()],
    'Max': [pressure_data.max(), conc_data.max(), ph_data.max()],
    'Median': [pressure_data.median(), conc_data.median(), ph_data.median()],
    'Mean': [pressure_data.mean(), conc_data.mean(), ph_data.mean()],
    'Std': [pressure_data.std(), conc_data.std(), ph_data.std()],
    'Q1': [pressure_data.quantile(0.25), conc_data.quantile(0.25), ph_data.quantile(0.25)],
    'Q3': [pressure_data.quantile(0.75), conc_data.quantile(0.75), ph_data.quantile(0.75)],
    'Count': [len(pressure_data), len(conc_data), len(ph_data)]
})

conditions_stats.to_excel(writer, sheet_name='(d)_Conditions_Stats', index=False)

# Also save raw data for violin plots in Origin
max_len = max(len(pressure_data), len(conc_data), len(ph_data))

raw_conditions = pd.DataFrame({
    'Pressure_bar': pd.Series(pressure_data.values).reindex(range(max_len)),
    'Concentration_mM': pd.Series(conc_data.values).reindex(range(max_len)),
    'pH': pd.Series(ph_data.values).reindex(range(max_len))
})

raw_conditions.to_excel(writer, sheet_name='(d)_Conditions_RawData', index=False)



print(f"  ✓ Sheet4 completed: Summary statistics + raw data ({max_len} rows)")

# ============================================================
# Save file
# ============================================================
writer.close()

print("\n" + "="*60)
print(f"✓ Excel file generated: {output_file}")
print("="*60)
print("\n The file contains 4 worksheets:")
print("  1. (a)_Study_Contribution    - Contributions of 32 studies")
print("  2. (b)_Membrane_Distribution - Distribution of 7 membrane types")
print("  3. (c)_Ion_Coverage          - Coverage of 4 ion types")
print("  4. (d)_Conditions_Stats      - Operating condition statistics")
print("     (d)_Conditions_RawData    - Raw operating condition data")
print("\nReady for direct import into Origin for plotting!")

# ============================================================
# Generate an additional summary instruction sheet
# ============================================================

print("\nGenerating plotting instructions...")

instructions = pd.DataFrame({
    'Sheet': ['(a)_Study_Contribution', '(b)_Membrane_Distribution',
              '(c)_Ion_Coverage', '(d)_Conditions_Stats'],
    'Plot_Type': ['Horizontal Stacked Bar Chart', 'Pie Chart',
                  'Heatmap', 'Violin Plot or Box Plot'],
    'X_Axis': ['Single_salt_count + Binary_salt_count', 'Membrane_Type',
               'Dataset Types', 'Condition Names'],
    'Y_Axis': ['DOI_Label (32 studies)', 'Count/Percentage',
               'Ion (Na+, Li+, Ca2+, Mg2+)', 'Value'],
    'Key_Feature': ['Add vertical line at Median=4',
                    'Highlight NF270 (48.8%)',
                    'Highlight Li+ = 0 in Single-salt (red box)',
                    'Show median and range on each violin'],
    'Color_Scheme': ['Blue (single) + Pink (binary)',
                     'Multi-color palette',
                     'Yellow-Orange-Red heatmap',
                     'Blue, Red, Green for 3 conditions']
})

# Reopen the file to add instructions
with pd.ExcelWriter(output_file, engine='openpyxl', mode='a') as writer:
    instructions.to_excel(writer, sheet_name='_Origin_Instructions', index=False)





print("  ✓ Origin plotting instructions added")
print("\n" + "="*60)
print("All data are ready! Follow the steps below in Origin:")
print("="*60)
print("\n[Figure (a) - Horizontal Stacked Bar Chart]")
print("  1. Import (a)_Study_Contribution")
print("  2. Plot > Bar > Stacked Horizontal Bar")
print("  3. X: Single_salt_count + Binary_salt_count")
print("  4. Y: DOI_Label")
print("  5. Add a vertical reference line at X = 4 (median)")

print("\n[Figure (b) - Pie Chart]")
print("  1. Import (b)_Membrane_Distribution")
print("  2. Plot > Pie Chart")
print("  3. Values: Count, Labels: Membrane_Type")

print("\n[Figure (c) - Heatmap]")
print("  1. Import (c)_Ion_Coverage")
print("  2. Transpose the data or use Plot > Contour > Heatmap")
print("  3. Color mapping: Yellow-Orange-Red")
print("  4. Add a red border to highlight the Li+/Single-salt cell")

print("\n[Figure (d) - Violin Plot]")
print("  1. Import (d)_Conditions_RawData")
print("  2. Plot > Statistical > Violin Plot")
print("  3. Display median lines and quartiles")
print("  4. Add a text box above each violin to display descriptive statistics")

print("\n File saved to: " + output_file)
'''


import pandas as pd

file_path  = "Supplementary_Data_Raw_and_Processed_Datasets.xlsx"
s1 = pd.read_excel(file_path, sheet_name="Sheet1")
s2 = pd.read_excel(file_path, sheet_name="Sheet2_Single")
s3 = pd.read_excel(file_path, sheet_name="Sheet3_Mixed")
s10 = pd.read_excel(file_path, sheet_name="Sheet10_Mix1")

print("1. Sheet1 DOI statistics (211 records):")
vc_doi = s1["Literature DOI"].value_counts()
print(
    f"   Total literature sources ={len(vc_doi)}, Largest contribution ={vc_doi.iloc[0]}/211 ({vc_doi.iloc[0]/len(s1)*100:.1f}%), Median ={vc_doi.median()}"
)

print("\n2. Sheet1 Membrane statistics (211 records):")
vc_mem = s1["Membrane"].value_counts()
for k, v in vc_mem.items():
    print(f"   {k}: {v}/211 ({v/len(s1)*100:.1f}%)")

print("\n3. Sheet1 operating condition column names and statistics:")
for c in s1.columns:
    if any(
        k in c.lower()
        for k in ["pressure", "concentration", "ph", "ion", "salt", "cation"]
    ):
        s_col = pd.to_numeric(s1[c], errors="coerce").dropna()
        if len(s_col) > 0:
            print(
                f"   [Numerical column] {c}: N={len(s_col)}, min={s_col.min():.2f}, median={s_col.median():.2f}, max={s_col.max():.2f}"
            )
        else:
            print(
                f"   [Text column] {c} (Sheet1): {s1[c].value_counts().to_dict()}"
            )

print("\n4. Sheet2_Single (139 records) & Sheet3_Mixed (72 records) & Sheet10_Mix1 (144 records) ion columns:")
for name, df in [
    ("Sheet2_Single(139)", s2),
    ("Sheet3_Mixed(72)", s3),
    ("Sheet10_Mix1(144)", s10),
]:
    ion_cols = [
        c
        for c in df.columns
        if any(
            k in c.lower()
            for k in ["ion", "salt", "cation", "target", "compet"]
        )
    ]
    print(f"   === {name} === Columns: {ion_cols}")
    for ic in ion_cols:
        print(f"      {ic}: {df[ic].value_counts().to_dict()}")
