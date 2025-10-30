import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import scipy as stats
import warnings
warnings.filterwarnings('ignore')

#Load the original dataset
df=pd.read_csv('WA_Fn-UseC_-Telco-Customer-Churn.csv')
df['TotalCharges']=pd.to_numeric(df['TotalCharges'],errors='coerce')
df['TotalCharges'].fillna(0,inplace=True)


#1. Churn Overview
fig, axes = plt.subplots(1, 2, figsize=(15, 5))

# Churn distribution
churn_counts = df['Churn'].value_counts()
axes[0].pie(churn_counts, labels=['No Churn', 'Churn'], autopct='%1.1f%%',
           colors=['#2ecc71', '#e74c3c'], startangle=90)
axes[0].set_title('Customer Churn Distribution', fontsize=14, fontweight='bold')

# Churn by gender
churn_gender = pd.crosstab(df['gender'], df['Churn'], normalize='index') * 100
churn_gender.plot(kind='bar', ax=axes[1], color=['#2ecc71', '#e74c3c'])
axes[1].set_title('Churn Rate by Gender', fontsize=14, fontweight='bold')
axes[1].set_xlabel('Gender')
axes[1].set_ylabel('Percentage (%)')
axes[1].legend(['No Churn', 'Churn'])
axes[1].set_xticklabels(axes[1].get_xticklabels(), rotation=0)

plt.tight_layout()
plt.savefig('churn_overview.png', dpi=300, bbox_inches='tight')
plt.show()

#2. Tenure Analysis
fig, axes = plt.subplots(1, 2, figsize=(15, 5))

# Tenure distribution by churn
df[df['Churn'] == 'No']['tenure'].hist(bins=30, alpha=0.7, label='No Churn', 
                                         ax=axes[0], color='#2ecc71')
df[df['Churn'] == 'Yes']['tenure'].hist(bins=30, alpha=0.7, label='Churn', 
                                          ax=axes[0], color='#e74c3c')
axes[0].set_title('Tenure Distribution by Churn Status', fontsize=14, fontweight='bold')
axes[0].set_xlabel('Tenure (months)')
axes[0].set_ylabel('Frequency')
axes[0].legend()

# Box plot for tenure
df.boxplot(column='tenure', by='Churn', ax=axes[1], 
          patch_artist=True, grid=False)
axes[1].set_title('Tenure Comparison', fontsize=14, fontweight='bold')
axes[1].set_xlabel('Churn Status')
axes[1].set_ylabel('Tenure (months)')
plt.suptitle('')

plt.tight_layout()
plt.savefig('tenure_analysis.png', dpi=300, bbox_inches='tight')
plt.show()


#3. Charges Analysis
fig, axes = plt.subplots(2, 2, figsize=(15, 12))

# Monthly charges distribution
df[df['Churn'] == 'No']['MonthlyCharges'].hist(bins=30, alpha=0.7, 
                                                 label='No Churn', ax=axes[0,0], 
                                                 color='#2ecc71')
df[df['Churn'] == 'Yes']['MonthlyCharges'].hist(bins=30, alpha=0.7, 
                                                  label='Churn', ax=axes[0,0], 
                                                  color='#e74c3c')
axes[0,0].set_title('Monthly Charges Distribution', fontsize=12, fontweight='bold')
axes[0,0].set_xlabel('Monthly Charges ($)')
axes[0,0].legend()

# Total charges distribution
df[df['Churn'] == 'No']['TotalCharges'].hist(bins=30, alpha=0.7, 
                                               label='No Churn', ax=axes[0,1], 
                                               color='#2ecc71')
df[df['Churn'] == 'Yes']['TotalCharges'].hist(bins=30, alpha=0.7, 
                                                label='Churn', ax=axes[0,1], 
                                                color='#e74c3c')
axes[0,1].set_title('Total Charges Distribution', fontsize=12, fontweight='bold')
axes[0,1].set_xlabel('Total Charges ($)')
axes[0,1].legend()

# Box plots
df.boxplot(column='MonthlyCharges', by='Churn', ax=axes[1,0], 
          patch_artist=True, grid=False)
axes[1,0].set_title('Monthly Charges by Churn', fontsize=12, fontweight='bold')
axes[1,0].set_xlabel('Churn Status')
axes[1,0].set_ylabel('Monthly Charges ($)')

df.boxplot(column='TotalCharges', by='Churn', ax=axes[1,1], 
          patch_artist=True, grid=False)
axes[1,1].set_title('Total Charges by Churn', fontsize=12, fontweight='bold')
axes[1,1].set_xlabel('Churn Status')
axes[1,1].set_ylabel('Total Charges ($)')

plt.suptitle('')
plt.tight_layout()
plt.savefig('charges_analysis.png', dpi=300, bbox_inches='tight')
plt.show()

#4. Contract Type Analysis
fig, axes = plt.subplots(1, 2, figsize=(15, 5))

# Churn rate by contract type
contract_churn = pd.crosstab(df['Contract'], df['Churn'], normalize='index') * 100
contract_churn.plot(kind='bar', ax=axes[0], color=['#2ecc71', '#e74c3c'])
axes[0].set_title('Churn Rate by Contract Type', fontsize=14, fontweight='bold')
axes[0].set_xlabel('Contract Type')
axes[0].set_ylabel('Percentage (%)')
axes[0].legend(['No Churn', 'Churn'])
axes[0].set_xticklabels(axes[0].get_xticklabels(), rotation=45)

# Contract distribution
df['Contract'].value_counts().plot(kind='bar', ax=axes[1], color='#3498db')
axes[1].set_title('Contract Type Distribution', fontsize=14, fontweight='bold')
axes[1].set_xlabel('Contract Type')
axes[1].set_ylabel('Number of Customers')
axes[1].set_xticklabels(axes[1].get_xticklabels(), rotation=45)

plt.tight_layout()
plt.savefig('contract_analysis.png', dpi=300, bbox_inches='tight')
plt.show()

#5. Internet Service Analysis
fig, axes = plt.subplots(1, 2, figsize=(15, 5))

# Churn by internet service
internet_churn = pd.crosstab(df['InternetService'], df['Churn'], normalize='index') * 100
internet_churn.plot(kind='bar', ax=axes[0], color=['#2ecc71', '#e74c3c'])
axes[0].set_title('Churn Rate by Internet Service Type', fontsize=14, fontweight='bold')
axes[0].set_xlabel('Internet Service')
axes[0].set_ylabel('Percentage (%)')
axes[0].legend(['No Churn', 'Churn'])
axes[0].set_xticklabels(axes[0].get_xticklabels(), rotation=45)

# Payment method
payment_churn = pd.crosstab(df['PaymentMethod'], df['Churn'], normalize='index') * 100
payment_churn.plot(kind='bar', ax=axes[1], color=['#2ecc71', '#e74c3c'])
axes[1].set_title('Churn Rate by Payment Method', fontsize=14, fontweight='bold')
axes[1].set_xlabel('Payment Method')
axes[1].set_ylabel('Percentage (%)')
axes[1].legend(['No Churn', 'Churn'])
axes[1].set_xticklabels(axes[1].get_xticklabels(), rotation=45, ha='right')

plt.tight_layout()
plt.savefig('service_payment_analysis.png', dpi=300, bbox_inches='tight')
plt.show()

#6. Demographic Analysis
fig, axes = plt.subplots(2, 2, figsize=(15, 12))

# Senior citizen
senior_churn = pd.crosstab(df['SeniorCitizen'], df['Churn'], normalize='index') * 100
senior_churn.plot(kind='bar', ax=axes[0,0], color=['#2ecc71', '#e74c3c'])
axes[0,0].set_title('Churn Rate by Senior Citizen Status', fontsize=12, fontweight='bold')
axes[0,0].set_xlabel('Senior Citizen (0=No, 1=Yes)')
axes[0,0].set_ylabel('Percentage (%)')
axes[0,0].legend(['No Churn', 'Churn'])

# Partner
partner_churn = pd.crosstab(df['Partner'], df['Churn'], normalize='index') * 100
partner_churn.plot(kind='bar', ax=axes[0,1], color=['#2ecc71', '#e74c3c'])
axes[0,1].set_title('Churn Rate by Partner Status', fontsize=12, fontweight='bold')
axes[0,1].set_xlabel('Has Partner')
axes[0,1].set_ylabel('Percentage (%)')
axes[0,1].legend(['No Churn', 'Churn'])

# Dependents
dependents_churn = pd.crosstab(df['Dependents'], df['Churn'], normalize='index') * 100
dependents_churn.plot(kind='bar', ax=axes[1,0], color=['#2ecc71', '#e74c3c'])
axes[1,0].set_title('Churn Rate by Dependents Status', fontsize=12, fontweight='bold')
axes[1,0].set_xlabel('Has Dependents')
axes[1,0].set_ylabel('Percentage (%)')
axes[1,0].legend(['No Churn', 'Churn'])

# Paperless billing
paperless_churn = pd.crosstab(df['PaperlessBilling'], df['Churn'], normalize='index') * 100
paperless_churn.plot(kind='bar', ax=axes[1,1], color=['#2ecc71', '#e74c3c'])
axes[1,1].set_title('Churn Rate by Paperless Billing', fontsize=12, fontweight='bold')
axes[1,1].set_xlabel('Paperless Billing')
axes[1,1].set_ylabel('Percentage (%)')
axes[1,1].legend(['No Churn', 'Churn'])

plt.tight_layout()
plt.savefig('demographic_analysis.png', dpi=300, bbox_inches='tight')
plt.show()

#7. Correlation Heatmap
# Prepare data for correlation
df_corr = df.copy()
binary_cols = ['gender', 'SeniorCitizen', 'Partner', 'Dependents', 
               'PhoneService', 'PaperlessBilling', 'Churn']
for col in binary_cols:
    if col == 'gender':
        df_corr[col] = df_corr[col].map({'Male': 1, 'Female': 0})
    elif col != 'SeniorCitizen':
        df_corr[col] = df_corr[col].map({'Yes': 1, 'No': 0})

numerical_cols = ['SeniorCitizen', 'tenure', 'MonthlyCharges', 'TotalCharges', 
                  'Partner', 'Dependents', 'PaperlessBilling', 'Churn']
corr_matrix = df_corr[numerical_cols].corr()

plt.figure(figsize=(10, 8))
sns.heatmap(corr_matrix, annot=True, fmt='.2f', cmap='coolwarm', 
            center=0, square=True, linewidths=1)
plt.title('Correlation Heatmap - Key Features', fontsize=16, fontweight='bold')
plt.tight_layout()
plt.savefig('correlation_heatmap.png', dpi=300, bbox_inches='tight')
plt.show()


#8. Key Insights Summary
print("KEY INSIGHTS FROM EDA")

churn_rate = (df['Churn'] == 'Yes').mean() * 100
print(f"\n1. Overall Churn Rate: {churn_rate:.2f}%")

avg_tenure_churn = df[df['Churn'] == 'Yes']['tenure'].mean()
avg_tenure_no_churn = df[df['Churn'] == 'No']['tenure'].mean()
print(f"\n2. Average Tenure:")
print(f"   - Churned customers: {avg_tenure_churn:.1f} months")
print(f"   - Retained customers: {avg_tenure_no_churn:.1f} months")

avg_monthly_churn = df[df['Churn'] == 'Yes']['MonthlyCharges'].mean()
avg_monthly_no_churn = df[df['Churn'] == 'No']['MonthlyCharges'].mean()
print(f"\n3. Average Monthly Charges:")
print(f"   - Churned customers: ${avg_monthly_churn:.2f}")
print(f"   - Retained customers: ${avg_monthly_no_churn:.2f}")

contract_churn_rates = df.groupby('Contract')['Churn'].apply(lambda x: (x=='Yes').mean()*100)
print(f"\n4. Churn Rate by Contract Type:")
for contract, rate in contract_churn_rates.items():
    print(f"   - {contract}: {rate:.2f}%")

internet_churn_rates = df.groupby('InternetService')['Churn'].apply(lambda x: (x=='Yes').mean()*100)
print(f"\n5. Churn Rate by Internet Service:")
for service, rate in internet_churn_rates.items():
    print(f"   - {service}: {rate:.2f}%")

senior_churn_rate = df[df['SeniorCitizen']==1]['Churn'].apply(lambda x: 1 if x=='Yes' else 0).mean()*100
print(f"\n6. Senior Citizen Churn Rate: {senior_churn_rate:.2f}%")

print("EDA COMPLETE - Visualizations saved!")
