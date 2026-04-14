#!/usr/bin/env python
# coding: utf-8

# In[46]:


import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from collections import Counter

from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score,GridSearchCV
from sklearn.preprocessing import StandardScaler, MinMaxScaler, OneHotEncoder, LabelEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer

from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier, AdaBoostClassifier
from sklearn.svm import SVC
from sklearn.naive_bayes import GaussianNB
from sklearn.tree import DecisionTreeClassifier

from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, confusion_matrix, classification_report
import joblib
import warnings
warnings.filterwarnings("ignore")

sns.set_theme(style='whitegrid', palette='muted', font_scale=1.05)
pd.set_option('display.max_columns', 200)


# In[2]:


df=pd.read_csv("Bank Customer Churn Prediction.csv")


# In[3]:


df.shape


# In[4]:


df.head()


# In[5]:


df.info()


# In[6]:


df.describe(include='all')


# In[7]:


print("Missing Value Count:")
df.isnull().sum()


# In[8]:


print("Churn Value Count:")
print(df['churn'].value_counts(normalize=False)) #how many customers are there in each class (0:not churned,1:churned)
print("Churn Value Proportion:")
print(df['churn'].value_counts(normalize=True)) # counts to percentages


# In[11]:


plt.figure(figsize=(6, 4))
sns.countplot(x='churn', data=df)
plt.title("Churn Distribution")
plt.xlabel("Churn")
plt.ylabel("Count")
plt.show()


# In[9]:


df.columns


# In[ ]:


#eda


# In[12]:


numerical_cols = ['credit_score', 'age', 'tenure', 'balance','products_number', 'estimated_salary']
categorical_cols = ['country', 'gender']
binary_cols = ['credit_card', 'active_member']


# In[13]:


# Univariate analysis - numerical features
for col in numerical_cols:
    plt.figure(figsize=(6, 4))
    sns.histplot(df[col], kde=True, bins=30)
    plt.title(f"Distribution of {col}")
    plt.xlabel(col)
    plt.ylabel("Frequency")
    plt.show()


# In[14]:


# Boxplots for outlier checking

for col in numerical_cols:
    plt.figure(figsize=(6, 4))
    sns.boxplot(x=df[col])
    plt.title(f"Boxplot of {col}")
    plt.xlabel(col)
    plt.show()


# In[15]:


# Categorical feature distributions

for col in categorical_cols + binary_cols:
    plt.figure(figsize=(6, 4))
    sns.countplot(x=col, data=df)
    plt.title(f"Countplot of {col}")
    plt.xlabel(col)
    plt.ylabel("Count")
    plt.show()


# In[16]:


# Numerical features vs churn

for col in numerical_cols:
    plt.figure(figsize=(6, 4))
    sns.boxplot(x='churn', y=col, data=df)
    plt.title(f"{col} vs Churn")
    plt.xlabel("Churn")
    plt.ylabel(col)
    plt.show()


# In[17]:


# Categorical features vs churn

for col in categorical_cols + binary_cols + ['products_number']:
    plt.figure(figsize=(7, 4))
    sns.countplot(x=col, hue='churn', data=df)
    plt.title(f"{col} vs Churn")
    plt.xlabel(col)
    plt.ylabel("Count")
    plt.legend(title='Churn')
    plt.show()


# In[18]:


#  Churn rate by category

for col in categorical_cols + binary_cols + ['products_number']:
    print(f"\nChurn rate by {col}:")
    print(df.groupby(col)['churn'].mean().sort_values(ascending=False))


# In[20]:


# Country churn percentage

country_churn = df.groupby('country')['churn'].mean().sort_values(ascending=False)
print("\nCountry-wise churn percentage:")
print(country_churn)

plt.figure(figsize=(6, 4))
country_churn.plot(kind='bar')
plt.title("Average Churn by Country")
plt.xlabel("Country")
plt.ylabel("Average Churn Rate")
plt.show()


# In[21]:


# Gender churn percentage

gender_churn = df.groupby('gender')['churn'].mean().sort_values(ascending=False)
print("\nGender-wise churn percentage:")
print(gender_churn)

plt.figure(figsize=(6, 4))
gender_churn.plot(kind='bar')
plt.title("Average Churn by Gender")
plt.xlabel("Gender")
plt.ylabel("Average Churn Rate")
plt.show()


# In[22]:


# Active member vs churn percentage

active_churn = df.groupby('active_member')['churn'].mean()
print("\nActive Member vs Churn percentage:")
print(active_churn)

plt.figure(figsize=(6, 4))
active_churn.plot(kind='bar')
plt.title("Average Churn by Active Member")
plt.xlabel("Active Member")
plt.ylabel("Average Churn Rate")
plt.show()


# In[23]:


# 1Credit card vs churn percentage

creditcard_churn = df.groupby('credit_card')['churn'].mean()
print("\nCredit Card vs Churn percentage:")
print(creditcard_churn)

plt.figure(figsize=(6, 4))
creditcard_churn.plot(kind='bar')
plt.title("Average Churn by Credit Card")
plt.xlabel("Credit Card")
plt.ylabel("Average Churn Rate")
plt.show()


# In[24]:


# Products number vs churn percentage

product_churn = df.groupby('products_number')['churn'].mean().sort_index()
print("\nProducts Number vs Churn percentage:")
print(product_churn)

plt.figure(figsize=(6, 4))
product_churn.plot(kind='bar')
plt.title("Average Churn by Number of Products")
plt.xlabel("Products Number")
plt.ylabel("Average Churn Rate")
plt.show()


# In[25]:


# Age groups analysis

df_age = df.copy()
df_age['age_group'] = pd.cut(
    df_age['age'],
    bins=[18, 30, 40, 50, 60, 100],
    labels=['18-30', '31-40', '41-50', '51-60', '60+']
)

print("\nChurn rate by age group:")
print(df_age.groupby('age_group')['churn'].mean())

plt.figure(figsize=(7, 4))
sns.countplot(x='age_group', hue='churn', data=df_age)
plt.title("Age Group vs Churn")
plt.xlabel("Age Group")
plt.ylabel("Count")
plt.show()


# In[ ]:


# Encoding


# In[27]:


df_encode=df.copy()

# Gender Column: Label Encoding
df_encode['gender']=df_encode['gender'].map({'Female':0,'Male':1})

# Country Column : One-Hot Encoding
df_encode=pd.get_dummies(df_encode,columns=['country'],drop_first=True)

print(df_encode.columns)
print(df_encode.head())


# In[29]:


X = df_encode.drop('churn', axis=1)
y = df_encode['churn']


# In[30]:


X_train,X_test,y_train,y_test=train_test_split(X,y,test_size=0.2,random_state=42,stratify=y)


# In[33]:


#scaling
from sklearn.preprocessing import StandardScaler
scaler=StandardScaler()
X_train_scaled=scaler.fit_transform(X_train)
X_test_scaled=scaler.transform(X_test)


# In[ ]:


#logistic Rgression


# In[35]:


model= LogisticRegression()
model.fit(X_train_scaled,y_train)


# In[39]:


print("Coefficient",model.coef_)
print("Intercept",model.intercept_)


# In[41]:


y_pred=model.predict(X_test_scaled)


# In[42]:


print("Accuracy:", accuracy_score(y_test, y_pred))


# In[43]:


from sklearn.metrics import classification_report
print(classification_report(y_test, y_pred))


# In[44]:


cm = confusion_matrix(y_test, y_pred)
print(cm)


# In[45]:


from sklearn.metrics import roc_auc_score

y_prob = model.predict_proba(X_test_scaled)[:, 1]

print("ROC-AUC:", roc_auc_score(y_test, y_prob))


# In[ ]:


#Decision Tree


# In[47]:


dt_model = DecisionTreeClassifier(random_state=42)

dt_model.fit(X_train, y_train)

y_pred_dt = dt_model.predict(X_test)

y_prob_dt = dt_model.predict_proba(X_test)[:, 1]

# evaluation
print("Accuracy:", accuracy_score(y_test, y_pred_dt))
print("\nClassification Report:\n", classification_report(y_test, y_pred_dt))
print("\nConfusion Matrix:\n", confusion_matrix(y_test, y_pred_dt))
print("\nROC-AUC:", roc_auc_score(y_test, y_prob_dt))


# In[ ]:


#random forest


# In[48]:


rf_model = RandomForestClassifier(n_estimators=100,random_state=42)

rf_model.fit(X_train, y_train)

y_pred_rf = rf_model.predict(X_test)

y_prob_rf = rf_model.predict_proba(X_test)[:, 1]

# evaluation
print("Accuracy:", accuracy_score(y_test, y_pred_rf))
print("\nClassification Report:\n", classification_report(y_test, y_pred_rf))
print("\nConfusion Matrix:\n", confusion_matrix(y_test, y_pred_rf))
print("\nROC-AUC:", roc_auc_score(y_test, y_prob_rf))


# In[ ]:


# XGBoost


# In[49]:


from xgboost import XGBClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, roc_auc_score

xgb_model = XGBClassifier(
    n_estimators=100,
    max_depth=5,
    learning_rate=0.1,
    random_state=42,
    eval_metric='logloss'
)

xgb_model.fit(X_train, y_train)

y_pred_xgb = xgb_model.predict(X_test)

y_prob_xgb = xgb_model.predict_proba(X_test)[:, 1]

print("Accuracy:", accuracy_score(y_test, y_pred_xgb))
print("\nClassification Report:\n", classification_report(y_test, y_pred_xgb))
print("\nConfusion Matrix:\n", confusion_matrix(y_test, y_pred_xgb))
print("\nROC-AUC:", roc_auc_score(y_test, y_prob_xgb))


# In[ ]:





# In[ ]:





# In[ ]:





# In[ ]:





# In[ ]:





# In[ ]:





# In[ ]:





# In[ ]:





# In[ ]:





# In[ ]:





# In[ ]:





# In[ ]:





# In[ ]:





# In[ ]:





# In[ ]:





# In[ ]:





# In[ ]:





# In[ ]:





# In[ ]:





# In[ ]:





# In[ ]:





# In[ ]:





# In[ ]:





# In[ ]:





# In[ ]:





# In[ ]:





# In[ ]:




