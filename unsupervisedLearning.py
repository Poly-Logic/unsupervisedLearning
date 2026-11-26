import pandas as pd
import matplotlib.pyplot as plt

data = pd.read_csv("mental-heath-in-tech-2016_20161114.csv")

#print ("shape: ",data.shape)
#print(data.dtypes.value_counts())
#print("duplicates:" , data.duplicated().sum())
#print(data.head())
#print(list(data.columns[:5 ])) 

#changed column names to shorter and proper names
names = ["self_employed", "company_size", "tech_company", "tech_role",
"emp_benefits", "emp_options_known", "emp_discussed", "emp_resources",
"emp_anonymity", "emp_leave", "emp_consequence_mental", "emp_consequence_physical",
"emp_coworkers", "emp_supervisor", "emp_serious", "emp_consequence_observed",
"self_insurance", "self_resources", "self_clients", "self_clients_impact",
"self_coworkers", "self_coworkers_impact", "self_productivity", "self_share",
"has_prev_employer", "prev_benefits", "prev_options_known", "prev_discussed", "prev_resources",
"prev_anonymity", "prev_consequence_mental", "prev_consequence_physical", "prev_coworkers",
"prev_supervisor", "prev_serious", "prev_consequence_observed",
"interview_physical", "interview_physical_text", "interview_mental",
"interview_mental_text", "career_harm", "coworkers_negative", "family_open",
"bad_response", "response_deterrent", "family_history", "past_disorder",
"current_disorder", "diagnosis_yes", "diagnosis_maybe", "diagnosis_professional",
"diagnosis_professional_text", "treatment", "interferes_treated", "interferes_untreated",
"age", "gender", "country_live", "state_live", "country_work", "state_work",
"position", "remote"]
data.columns = names

missing = data.isnull().sum()
share =  missing / len(data) * 100
#print("\n")
#print(share.round(1).sort_values(ascending=False).head(25))
#print("Missing overall:", round(data.isnull().sum().sum() / data.size * 100, 1))
#print("Complete columns:", (missing == 0).sum())
#print("Over 50 % missing:", (share > 50).sum())

#This is for image generation
plt.figure(figsize=(10,3))
plt.bar(range(1, len(share) + 1), share, color='grey')

plt.axhline(50, color="black")
plt.xlabel("Nummer der Frage im Fragebogen")
plt.ylabel("Fehlende Werte in %")
plt.tight_layout() 
plt.savefig('test1.png')
plt.close()


#print("\n")
print(data['self_employed'].value_counts()) 
print(data[data['self_employed'] == 1][['emp_benefits', 'self_insurance']].isnull().sum())
print(data[data['self_employed'] == 0][['emp_benefits', 'self_insurance']].isnull().sum())
print('No previous employer:_', data[data['has_prev_employer'] == 0]['prev_benefits'].isnull().sum())
print('Previous employer:', data[data['has_prev_employer'] == 1]['prev_benefits'].isnull().sum())
print(data['age'].describe())
print('Lowest:', data['age'].sort_values().head(5).values)
print('Highest:', data['age'].sort_values().tail(5).values)
plt.hist(data['age'][(data['age'] > 10) & (data['age'] < 100)])
plt.xlabel('Alter')
plt.ylabel('Anzahl')
plt.savefig('age.png')
plt.close()

for column in ['gender', 'country_work', 'position', 'current_disorder', 'emp_benefits', 'remote', 'company_size']:
    print(column, data[column].nunique())
    print(data[column].value_counts().head(8))
