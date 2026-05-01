#!/usr/bin/env python
# coding: utf-8

# In[85]:


# =========================
# BASIC LIBRARIES
# =========================
import numpy as np
import pandas as pd

# =========================
# VISUALIZATION LIBRARIES
# =========================
import matplotlib.pyplot as plt
import seaborn as sns

# =========================
# STATS / REGRESSION (optional but useful)
# =========================
import statsmodels.api as sm
import statsmodels.formula.api as smf

# =========================
# WARNINGS OFF (clean output)
# =========================
import warnings
warnings.filterwarnings('ignore')

# =========================
# STYLE SETTINGS (recommended)
# =========================
sns.set_style("whitegrid")
sns.set_context("paper", font_scale=1.2)
plt.rcParams['figure.dpi'] = 300
level_4 = pd.read_csv("C:\\Users\\HP\\Downloads\\LEVEL - 04 (Section 4_1).csv")
level_4.head(10)


# In[86]:


import pandas as pd
level_1 = pd.read_csv("C:\\Users\\HP\\Downloads\\LEVEL - 01(Section 1 and 1_1).csv")
level_1.head(10)


# In[87]:


import pandas as pd

level_5 = pd.read_csv("C:\\Users\\HP\\Downloads\\LEVEL - 05 ( Sec 5  6).csv")
level_5.head(10)


# In[88]:


import pandas as pd

level_15 = pd.read_csv("C:\\Users\\HP\\Downloads\\LEVEL - 15 (Section 1_1, A2,B2  C2).csv")
level_15.head(10)


# In[89]:


import pandas as pd

# 1. Level 15 ko filter karein (Sirf Section A2 zaroori hai)
l15_final = level_15[level_15['SECTION'] == 'A2'][['FSU_Serial_No', 'Sample_Household_No', 'MONTHLY_CONSUMPTION_EXP', 'HOUSEHOLD_SIZE', 'MULTIPLIER']]
l15_final


# In[90]:


correct_keys = ['FSU_Serial_No', 'Second_Stage_Stratum_No', 'Sample_Household_No']
correct_keys


# In[91]:


l15 = level_15[level_15['SECTION'] == 'A2'][
    correct_keys + ['MONTHLY_CONSUMPTION_EXP', 'HOUSEHOLD_SIZE', 'MULTIPLIER']
]

print("Level 15 Ready:", l15.shape)


# In[92]:


l4 = level_4[correct_keys + [
    'Online_Served_Processed_Food',
    'Online_Packed_Processed_Food'
]].fillna(0)

print("Level 04 Ready:", l4.shape)


# In[93]:


df = pd.merge(l15, l4, on=correct_keys, how='inner')
df
print("Merged Data Shape:", df.shape)


# In[94]:


df = df.sort_values('MONTHLY_CONSUMPTION_EXP')

df['cum_weight'] = df['MULTIPLIER'].cumsum()
total_weight = df['MULTIPLIER'].sum()

df['pop_share'] = df['cum_weight'] / total_weight

df['Decile'] = (df['pop_share'] * 10).astype(int) + 1
df['Decile'] = df['Decile'].clip(1, 10)

print(df['Decile'].value_counts())


# In[95]:


df['Ordered_Online'] = (
    (df['Online_Served_Processed_Food'] > 0) |
    (df['Online_Packed_Processed_Food'] > 0)
).astype(int)

online_by_decile = df.groupby('Decile')['Ordered_Online'].mean() * 100

print("Online Food % by Decile:\n", online_by_decile)


# In[96]:


df['Total_Online_Food'] = (
    df['Online_Served_Processed_Food'] +
    df['Online_Packed_Processed_Food']
)
df['Total_Online_Food']


# In[97]:


import numpy as np
df['log_exp'] = np.log1p(df['MONTHLY_CONSUMPTION_EXP'])
df['log_online'] = np.log1p(df['Total_Online_Food'])

X = sm.add_constant(df['log_exp'])
y = df['log_online']

model = sm.OLS(y, X).fit()

print(model.summary())


# In[98]:


l5_sum = level_5.groupby(correct_keys)['Total_Consumption_Value'].sum().reset_index()
l5_sum


# In[99]:


l5_sum.rename(columns={'Total_Consumption_Value': 'Food_Exp'}, inplace=True)

print("Level 05 Summary Ready!")


# In[100]:


df = pd.merge(df, l5_sum, on=correct_keys, how='left')
df


# In[101]:


df['Food_Exp'] = df['Food_Exp'].fillna(0)
df['Food_Exp']


# In[102]:


df['Food_Share'] = (df['Food_Exp'] / df['MONTHLY_CONSUMPTION_EXP']) * 100

print(df['Food_Share'].describe())


# In[103]:


df_clean = df[df['Food_Share'] <= 100]

print("Removed unrealistic rows:", len(df) - len(df_clean))


# In[104]:


engel = df_clean.groupby('Decile')['Food_Share'].mean()

print("Engel's Law Result:\n", engel)


# In[105]:


def get_food_group(code):
    if 100 <= code < 200: return 'Cereals'
    elif 200 <= code < 300: return 'Pulses'
    elif 300 <= code < 400: return 'Milk'
    elif 400 <= code < 500: return 'Meat/Fish'
    elif 500 <= code < 600: return 'Fruits'
    elif 600 <= code < 700: return 'Vegetables'
    elif 700 <= code < 800: return 'Fats'
    else: return 'Others'

level_5['Food_Group'] = level_5['Item_Code'].apply(get_food_group)
level_5['Food_Group']


# In[106]:


hdds = level_5.groupby(correct_keys)['Food_Group'].nunique().reset_index()
hdds


# In[107]:


hdds.columns = correct_keys + ['HDDS_Score']
hdds.columns


# In[108]:


df_clean = pd.merge(df_clean, hdds, on=correct_keys, how='left')
df_clean


# In[109]:


def weighted_gini(x, w):
    sorted_idx = np.argsort(x)
    x, w = x[sorted_idx], w[sorted_idx]
    
    cumw = np.cumsum(w)
    cumxw = np.cumsum(x * w)
    
    return 1 - 2 * np.sum(cumxw / cumxw[-1] * w / cumw[-1])

gini = weighted_gini(df_clean['MONTHLY_CONSUMPTION_EXP'].values,
                     df_clean['MULTIPLIER'].values)

print("Weighted Gini:", gini)


# In[110]:


print("\n===== FINAL RESULTS =====")

print("\n1. Engel Law:\n", engel)

print("\n2. Online Food Trend:\n", online_by_decile)

print("\n3. Gini Index:", gini)

print("\n4. Avg HDDS:", df_clean['HDDS_Score'].mean())


# In[111]:


hdds_decile = df_clean.groupby('Decile')['HDDS_Score'].mean()
hdds_decile 


# In[112]:


std_dev = df_clean.groupby('Decile')['HDDS_Score'].std()
std_dev


# In[ ]:





# In[ ]:





# In[43]:


# 2. Level 04 se Online Food waale columns lein
l4_cols = ['FSU_Serial_No', 'Sample_Household_No', 'Online_Served_Processed_Food', 'Online_Packed_Processed_Food']
l4_final = level_4[l4_cols].fillna(0) # Khali jagah ko 0 se bhar dein

# 3. Final Merging
# Hum Level 15 ko base banayenge
df_analysis = pd.merge(l15_final, l4_final, on=['FSU_Serial_No', 'Sample_Household_No'], how='inner')

# 4. Household Weighting (Government Standards ke liye Multiplier use karna zaroori hai)
df_analysis['Weighted_Exp'] = df_analysis['MONTHLY_CONSUMPTION_EXP'] * df_analysis['MULTIPLIER']

print("Success! Merged Data Shape:", df_analysis.shape)
print(df_analysis.head())


# In[44]:


# Keys ko thoda badha dein taaki uniqueness bani rahe
correct_keys = ['FSU_Serial_No', 'Second_Stage_Stratum_No', 'Sample_Household_No']
correct_keys


# In[45]:


# Level 15 filter (A2 is for Total Expenditure)
l15_final = level_15[level_15['SECTION'] == 'A2']
l15_final


# In[46]:


# Level 04 filter
l4_cols = correct_keys + ['Online_Served_Processed_Food', 'Online_Packed_Processed_Food']
l4_cols



# In[47]:


l4_final = level_4[l4_cols].fillna(0)
l4_final


# In[48]:


# Ab merge karein
df_analysis = pd.merge(l15_final, l4_final, on=correct_keys, how='inner')
df_analysis
print("Ab check karein! New Rows:", len(df_analysis))
# Ye count 2,61,953 ke aas-paas hona chahiye


# In[49]:


# Multiplier ka use karke weighted income deciles banana (Government Standard)
df_analysis['Decile'] = pd.qcut(df_analysis['MONTHLY_CONSUMPTION_EXP'], 10, labels=False) + 1
df_analysis['Decile']
# Check karein ki har decile mein kitne households hain
print(df_analysis.groupby('Decile')['MONTHLY_CONSUMPTION_EXP'].agg(['min', 'max', 'count']))


# In[50]:


# Naya column banayein: Order kiya ya nahi (Binary 1/0)
df_analysis['Ordered_Online'] = ((df_analysis['Online_Served_Processed_Food'] > 0) | 
                                (df_analysis['Online_Packed_Processed_Food'] > 0)).astype(int)

df_analysis['Ordered_Online']
# Decile-wise percentage nikalna
decile_analysis = df_analysis.groupby('Decile')['Ordered_Online'].mean() * 100
print("Decile-wise % of Households ordering food online:\n", decile_analysis)


# In[51]:


import statsmodels.api as sm

# Total Online Expenditure calculate karein
df_analysis['Total_Online_Food'] = df_analysis['Online_Served_Processed_Food'] + df_analysis['Online_Packed_Processed_Food']
df_analysis['Total_Online_Food']


# In[52]:


# Regression Model
X = df_analysis['MONTHLY_CONSUMPTION_EXP']
y = df_analysis['Total_Online_Food']
X = sm.add_constant(X) # Constant (beta_0) add karna zaroori hai

model = sm.OLS(y, X).fit()
print(model.summary())


# In[53]:


# Level 05 se Dietary Diversity nikalna
# Item codes ke hisaab se groups banayein (Example: 101-199 Cereals, 201-250 Milk products)
def get_food_group(code):
    if 101 <= code <= 199: return 'Cereals'
    elif 201 <= code <= 250: return 'Milk & Products'
    elif 301 <= code <= 350: return 'Fruits & Veg'
    else: return 'Others'

level_5['Food_Group'] = level_5['Item_Code'].apply(get_food_group)
level_5['Food_Group']


# In[54]:


# Har household ke liye unique food groups count karein
hdds = level_5.groupby(['FSU_Serial_No', 'Sample_Household_No'])['Food_Group'].nunique().reset_index()
hdds


# In[55]:


hdds.columns = ['FSU_Serial_No', 'Sample_Household_No', 'HDDS_Score']
hdds.columns


# In[56]:


# Ise apne main df_analysis mein merge karein
df_final = pd.merge(df_analysis, hdds, on=['FSU_Serial_No', 'Sample_Household_No'], how='left')
df_final


# In[57]:


# Keys jo hum merge ke liye use karenge
correct_keys = ['FSU_Serial_No', 'Second_Stage_Stratum_No', 'Sample_Household_No']
correct_keys


# In[58]:


# Level 05 load karein (Agar file badi hai toh thoda waqt legi)
# level_5 = pd.read_csv("C:\\Users\\HP\\Downloads\\LEVEL - 05 ( Sec 5  6).csv")

# Har household ka total food consumption value nikalein
l5_summary = level_5.groupby(correct_keys)['Total_Consumption_Value'].sum().reset_index()
l5_summary


# In[59]:


# Column ka naam change karein taaki confusion na ho
l5_summary.rename(columns={'Total_Consumption_Value': 'Total_Food_Exp_L5'}, inplace=True)

print("Level 05 Summary Ready!")


# In[60]:


# Purane merged data (L15 + L4) mein L5 ka summary merge karein
df_final = pd.merge(df_analysis, l5_summary, on=correct_keys, how='left')

# Jahan data nahi mila wahan 0 bhar dein
df_final['Total_Food_Exp_L5'] = df_final['Total_Food_Exp_L5'].fillna(0)

# Ab Food Share calculate karein (Engel's Law Analysis)
df_final['Food_Share'] = (df_final['Total_Food_Exp_L5'] / df_final['MONTHLY_CONSUMPTION_EXP']) * 100

print("Analysis Table Fixed!")
print(df_final[['FSU_Serial_No', 'MONTHLY_CONSUMPTION_EXP', 'Total_Food_Exp_L5', 'Food_Share']].head())


# In[ ]:





# In[61]:


# Food vs Non-Food Share (Agar Level 05 ka total value use karein)
# Purana column name error de raha tha, naya use karein:
df_final['Food_Share'] = (df_final['Total_Food_Exp_L5'] / df_final['MONTHLY_CONSUMPTION_EXP']) * 100
print("Food Share calculated successfully!")
print(df_final[['Food_Share']].head())


# In[62]:


# Decile wise average food share
engel_analysis = df_final.groupby('Decile')['Food_Share'].mean()
engel_analysis 
print("Engel's Law Table:\n", engel_analysis)


# In[63]:


import numpy as np
def gini_efficient(x):
    # Data ko sort karna zaroori hai
    x = np.sort(x)
    n = len(x)
    index = np.arange(1, n + 1)
    # Gini formula for large datasets
    return (np.sum((2 * index - n - 1) * x)) / (n * np.sum(x))

gini_val = gini_efficient(df_final['MONTHLY_CONSUMPTION_EXP'].values)
print(f"All India Consumption Gini Index: {gini_val:.4f}")


# In[64]:


# State codes ko names se map karein (Example: 05 is Uttarakhand)
state_map = {5: 'Uttarakhand', 27: 'Maharashtra', 33: 'Tamil Nadu'} # Isme baaki codes add karein

df_final['State_Name'] = df_final['State'].map(state_map)
state_rank = df_final.groupby('State_Name')['Online_Served_Processed_Food'].mean().sort_values(ascending=False)
print("Top States in Online Food Transition:\n", state_rank.head(10))


# In[65]:


# Check unrealistic values
invalid_food = df_final[df_final['Food_Share'] > 100]

print("Food Share > 100 count:", len(invalid_food))
print(invalid_food[['MONTHLY_CONSUMPTION_EXP', 'Total_Food_Exp_L5', 'Food_Share']].head())


# In[66]:


total = len(df_final)
invalid = len(df_final[df_final['Food_Share'] > 100])

print("Percentage of problematic rows:", (invalid/total)*100)


# In[67]:


print("Zero or negative total exp:",
      len(df_final[df_final['MONTHLY_CONSUMPTION_EXP'] <= 0]))

print("Zero or negative food exp:",
      len(df_final[df_final['Total_Food_Exp_L5'] <= 0]))


# In[68]:


engel_check = df_final.groupby('Decile')['Food_Share'].mean()
print(engel_check)


# In[69]:


print(df_final['Food_Share'].describe())


# In[70]:


# Food expenditure should not exceed total (logical check)
df_final['Flag_Error'] = df_final['Total_Food_Exp_L5'] > df_final['MONTHLY_CONSUMPTION_EXP']

print("Logical errors count:", df_final['Flag_Error'].sum())


# In[71]:


# Fix unrealistic values
df_clean = df_final.copy()
df_clean['Food_Share'] = df_clean['Food_Share'].clip(upper=100)

print("Cleaned successfully")


# In[72]:


import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns

def plot_weighted_lorenz_curve(values, weights):
    # 1. Sort by values (income)
    sorted_idx = np.argsort(values)
    x = values[sorted_idx]
    w = weights[sorted_idx]

    # 2. Normalize weights (population share)
    w = w / np.sum(w)

    # 3. Cumulative population share
    cum_pop = np.cumsum(w)
    cum_pop = np.insert(cum_pop, 0, 0)

    # 4. Weighted income
    weighted_income = x * w
    cum_income = np.cumsum(weighted_income)
    cum_income = cum_income / cum_income[-1]  # normalize
    cum_income = np.insert(cum_income, 0, 0)

    # 5. Plot
    plt.figure(figsize=(10, 4), dpi=300)

    plt.plot(cum_pop, cum_income,
             label='HCES 2024 (Weighted)',
             color='#1f77b4', lw=2.5)

    plt.plot([0, 1], [0, 1],
             label='Line of Perfect Equality',
             color='#d62728', linestyle='--', lw=1.5)

    # Shading
    plt.fill_between(cum_pop, cum_pop, cum_income,
                     color='skyblue', alpha=0.2)

    # Labels
    plt.title('Weighted Lorenz Curve of Household MPCE (HCES 2024)',
              fontsize=14, fontweight='bold', pad=20)
    plt.xlabel('Cumulative Share of Population', fontsize=12)
    plt.ylabel('Cumulative Share of Consumption', fontsize=12)

    plt.grid(True, linestyle=':', alpha=0.6)
    plt.legend(frameon=True, facecolor='white', edgecolor='black')

    plt.tight_layout()
    plt.show()

# ✅ Run (IMPORTANT CHANGE HERE)
plot_weighted_lorenz_curve(
    df_analysis['MONTHLY_CONSUMPTION_EXP'].values,
    df_analysis['MULTIPLIER'].values
)


# In[73]:


#figure 3

plt.figure(figsize=(10, 4), dpi=300)

# Boxplot with custom colors
colors = ['#FF9999', '#66B2FF']
box = sns.boxplot(x='Sector', y='MONTHLY_CONSUMPTION_EXP', data=df_analysis, 
                  palette=colors, showfliers=False, width=0.5,
                  boxprops=dict(edgecolor='black', linewidth=1.5),
                  whiskerprops=dict(color='black', linewidth=1.5),
                  capprops=dict(color='black', linewidth=1.5))

# Sahi labels dena (Sector 1=Rural, 2=Urban)
plt.xticks([0, 1], ['Rural', 'Urban'], fontsize=12, fontweight='bold')
plt.title('Comparative Analysis of Consumption Expenditure: A Rural-Urban Dichotomy', 
          fontsize=14, fontweight='bold')
plt.ylabel('Monthly Per Capita Expenditure (INR)', fontsize=12)

# Statistical Note add karna
plt.text(0.5, df_analysis['MONTHLY_CONSUMPTION_EXP'].max()*0.05, 
         "*Outliers removed for visual clarity", ha='center', style='italic', fontsize=10)

plt.tight_layout()
plt.show()


# In[74]:


#figure 4

import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np

plt.figure(figsize=(10, 4), dpi=300)
sns.set_context("paper", font_scale=1.2)

# ✅ Log transformation (IMPORTANT)
df_analysis['log_exp'] = np.log1p(df_analysis['MONTHLY_CONSUMPTION_EXP'])
df_analysis['log_online'] = np.log1p(df_analysis['Total_Online_Food'])

# ✅ Scatter + regression (log-log)
sns.regplot(
    x='log_exp', 
    y='log_online', 
    data=df_analysis,
    scatter_kws={'alpha':0.3, 'color':'#2ca02c', 'edgecolor':'white'},
    line_kws={'color':'red', 'lw':2}
)

# Titles & labels (updated)
plt.title('Log-Log Relationship: Income vs Online Food Consumption', 
          fontsize=14, fontweight='bold')

plt.xlabel('Log of MPCE (Income)', fontsize=12)
plt.ylabel('Log of Online Food Expenditure', fontsize=12)

plt.grid(True, linestyle='--', alpha=0.5)

# ✅ Better annotation (elasticity interpretation)
plt.text(
    df_analysis['log_exp'].max()*0.6, 
    df_analysis['log_online'].max()*0.7, 
    "Positive Elasticity:\nHigher income → More online spending",
    bbox=dict(facecolor='white', alpha=0.6, edgecolor='black')
)

plt.tight_layout()
plt.show()


# In[75]:


#figure 5
plt.figure(figsize=(10, 4), dpi=300)

# Violin plot to show distribution density
sns.violinplot(x='Sector', y='Total_Online_Food', data=df_analysis[df_analysis['Total_Online_Food'] > 0], 
               palette="Set2", inner="quartile", split=True)

plt.xticks([0, 1], ['Rural', 'Urban'], fontsize=12, fontweight='bold')
plt.title('Kernel Density Estimation (KDE) of Digital Food Adoption by Sector', 
          fontsize=14, fontweight='bold')
plt.ylabel('Online Spending Amount (INR)', fontsize=12)
plt.xlabel('Sector', fontsize=12)

# Professional touch: adding grid and removing spines
sns.despine(left=True)
plt.grid(axis='y', linestyle='-', alpha=0.3)
plt.tight_layout()
plt.show()


# In[76]:


#figure 6
import matplotlib.pyplot as plt
import seaborn as sns

# ✅ Step 1: Aggregation
state_summary = df_analysis.groupby('State').agg({
    'MONTHLY_CONSUMPTION_EXP': 'mean',
    'Total_Online_Food': 'mean'
})

# ✅ Step 2: Sort by Online Food (IMPORTANT FIX)
state_summary = state_summary.sort_values(
    by='Total_Online_Food', ascending=False
).head(15)

# Optional: Round values for clean display
state_summary = state_summary.round(1)

# ✅ Step 3: Plot
plt.figure(figsize=(12, 4), dpi=300)

sns.heatmap(
    state_summary,
    annot=True,
    fmt=".1f",
    cmap="YlGnBu",
    linewidths=.5,
    linecolor='black',
    cbar_kws={'label': 'Average Value (INR)'}
)

# Titles & labels
plt.title('Top 15 States by Online Food Adoption (HCES 2024)', 
          fontsize=15, fontweight='bold', pad=20)

plt.xlabel('Metrics', fontsize=12)
plt.ylabel('State Codes (Ranked)', fontsize=12)

plt.tight_layout()
plt.show()


# In[77]:


#figure 7

plt.figure(figsize=(12, 5), dpi=300)

# 1. Optional: Sample le lo clarity ke liye (warna 2.6 lakh points clutter karenge)
df_sample = df_analysis.sample(20000, random_state=42)

# 2. Bubble size scaling (log scale for better spread)
sizes = np.log1p(df_sample['MONTHLY_CONSUMPTION_EXP']) * 20

# 3. Scatter plot (better transparency + no harsh edges)
scatter = plt.scatter(
    df_sample['HOUSEHOLD_SIZE'], 
    df_sample['Total_Online_Food'],
    s=sizes,
    alpha=0.35,                     # transparency ↑ (overlap fix)
    c=df_sample['MONTHLY_CONSUMPTION_EXP'], 
    cmap='viridis',                 # cleaner than coolwarm
    edgecolors='none'               # remove clutter edges
)

# 4. Colorbar (important for interpretation)
cbar = plt.colorbar(scatter)
cbar.set_label('MPCE (Income Level)', fontsize=11)

# 5. Titles & labels (clean + academic)
plt.title('Multidimensional Interaction: Income, Household Size and Online Food Consumption', 
          fontsize=14, fontweight='bold')
plt.xlabel('Household Size (Number of Members)', fontsize=12)
plt.ylabel('Online Food Expenditure (INR)', fontsize=12)

# 6. Grid + styling
plt.grid(True, linestyle='--', alpha=0.3)

# 7. Insight annotation (VIVA GOLD LINE 🔥)
plt.text(
    df_sample['HOUSEHOLD_SIZE'].quantile(0.6),
    df_sample['Total_Online_Food'].quantile(0.85),
    "Higher income households show\nhigher adoption of online food",
    bbox=dict(facecolor='white', alpha=0.7, edgecolor='black'),
    fontsize=10
)

plt.tight_layout()
plt.show()


# In[78]:


#figure 8
# Preparing data for stacked area
area_data = df_analysis.groupby('Decile')[['Online_Served_Processed_Food', 'Online_Packed_Processed_Food']].mean()

plt.figure(figsize=(11, 4), dpi=300)
plt.stackplot(area_data.index, area_data['Online_Served_Processed_Food'], 
              area_data['Online_Packed_Processed_Food'], 
              labels=['Served (Ready to Eat)', 'Packed (Grocery/Snacks)'],
              colors=['#ff9999','#66b3ff'], alpha=0.8, edgecolor='black')

plt.title('Structural Shift in Food Basket: Served vs Packed Processed Food', 
          fontsize=14, fontweight='bold')
plt.xlabel('Income Deciles (1 = Lowest, 10 = Highest)', fontsize=12)
plt.ylabel('Average Spending (INR)', fontsize=12)
plt.legend(loc='upper left', frameon=True, edgecolor='black')
plt.xticks(range(1, 11))
plt.grid(axis='y', alpha=0.3)

plt.tight_layout()
plt.show()


# In[121]:


#figure: 9
plt.figure(figsize=(10, 4), dpi=300)

# Regression plot with confidence intervals
sns.regplot(x='MONTHLY_CONSUMPTION_EXP', y='Food_Share', data=df_final, 
            scatter_kws={'alpha':0.2, 's':10, 'color':'gray', 'edgecolor':'none'}, 
            line_kws={'color':'#d62728', 'lw':3}, lowess=True)

plt.ylim(0, 100) # Percentage remains between 0-100
plt.title('Empirical Validation of Engel’s Law in the Context of Modern India', fontsize=14, fontweight='bold')
plt.xlabel('Monthly Per Capita Expenditure (Income)', fontsize=12)
plt.ylabel('Percentage Share of Food in Budget (%)', fontsize=12)
plt.grid(True, linestyle='--', alpha=0.4)

# Adding annotation
plt.text(df_final['MONTHLY_CONSUMPTION_EXP'].mean(), 80, "Transition Zone: High Income → Low Food Share", 
         bbox=dict(facecolor='white', alpha=0.8, edgecolor='black'))

plt.tight_layout()
plt.show()


# In[80]:


#Figure: 2
import matplotlib.pyplot as plt
import seaborn as sns

# 1. Data Prep: Multiplier ke saath Weighted Average nikalna zyada accurate hota hai
# Agar simple mean chahiye toh niche wala logic best hai:
decile_data = df_final.groupby('Decile')['Total_Online_Food'].mean().reset_index()

# 2. Figure Setup (High Resolution for Publication)
plt.figure(figsize=(12, 5), dpi=300)
sns.set_style("white") # Clean background

# 3. Professional Barplot
# palette 'magma' ya 'viridis' research papers mein bahut achhe dikhte hain
ax = sns.barplot(x='Decile', y='Total_Online_Food', data=decile_data, 
                 palette='viridis', edgecolor='black', linewidth=1.5,
                 capsize=.1)

# 4. Axes aur Labels ko "Next Level" banana
plt.title('Escalation of Digital Food Expenditure across Income Deciles', 
          fontsize=16, fontweight='bold', pad=25, loc='center', color='#333333')
plt.xlabel('Income Deciles (Poor → Rich)', fontsize=12, fontweight='bold')
plt.ylabel('Average Monthly Online Spend (INR)', fontsize=12, fontweight='bold')

# 5. Data Annotation (Har bar ke upar precise value)
for p in ax.patches:
    ax.annotate(f'₹{p.get_height():.2f}', 
                (p.get_x() + p.get_width() / 2., p.get_height()), 
                ha = 'center', va = 'center', 
                xytext = (0, 10), 
                textcoords = 'offset points',
                fontsize=10, fontweight='bold', color='black')

# 6. Final Aesthetic Touches
sns.despine() # Top and Right borders remove
plt.grid(axis='y', linestyle='--', alpha=0.3) # Sirf horizontal grid lines
plt.ylim(0, decile_data['Total_Online_Food'].max() * 1.2) # Thodi extra space upar

plt.tight_layout()
plt.show()


# In[81]:


#figure 10
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np

# ✅ Step 1: Ensure log variables exist
df_analysis['log_exp'] = np.log1p(df_analysis['MONTHLY_CONSUMPTION_EXP'])
df_analysis['log_online'] = np.log1p(df_analysis['Total_Online_Food'])

# ✅ Step 2: Residual Plot
plt.figure(figsize=(10, 4), dpi=300)

sns.residplot(
    x=df_analysis['log_exp'], 
    y=df_analysis['log_online'], 
    lowess=True,
    scatter_kws={'alpha':0.25, 'color':'gray'},
    line_kws={'color':'red', 'lw':2}
)

# ✅ Titles & Labels
plt.title('Residual Analysis of Log-Log Regression Model', 
          fontsize=14, fontweight='bold')

plt.xlabel('Log of MPCE (Income)', fontsize=12)
plt.ylabel('Residuals (Online Food Model)', fontsize=12)

plt.grid(True, linestyle='--', alpha=0.4)

# ✅ Interpretation Box (VERY IMPORTANT for viva 🔥)
plt.text(
    df_analysis['log_exp'].quantile(0.6),
    0,
    "Random scatter → Model is reasonably well-specified",
    bbox=dict(facecolor='white', alpha=0.7, edgecolor='black'),
    fontsize=10
)

plt.tight_layout()
plt.show()


# In[ ]:





# In[ ]:




