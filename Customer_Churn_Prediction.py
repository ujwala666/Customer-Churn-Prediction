#!/usr/bin/env python
# coding: utf-8

# In[1]:


import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix, classification_report


# In[2]:


# Number of customers
n = 3000

# Set seed for reproducibility
np.random.seed(42)

# Generate customer data
customer_id = np.arange(1001, 1001 + n)
age = np.random.randint(18, 65, n)
gender = np.random.choice(['Male', 'Female'], n)
subscription = np.random.choice(['Basic', 'Premium', 'Enterprise'], n, p=[0.5, 0.3, 0.2])
monthly_charges = np.random.randint(200, 2000, n)
tenure = np.random.randint(1, 60, n)
support_tickets = np.random.randint(0, 10, n)
payment = np.random.choice(['Credit Card', 'UPI', 'Net Banking', 'Debit Card'], n)
satisfaction = np.random.randint(1, 11, n)
usage = np.random.randint(1, 41, n)

# Create realistic churn logic
churn = []

for i in range(n):
    if satisfaction[i] <= 4 or tenure[i] < 6 or support_tickets[i] >= 6 or usage[i] < 8:
        churn.append("Yes")
    else:
        churn.append("No")

# Create DataFrame
df = pd.DataFrame({
    'CustomerID': customer_id,
    'Age': age,
    'Gender': gender,
    'SubscriptionType': subscription,
    'MonthlyCharges': monthly_charges,
    'TenureMonths': tenure,
    'SupportTickets': support_tickets,
    'PaymentMethod': payment,
    'SatisfactionScore': satisfaction,
    'UsageHoursPerWeek': usage,
    'Churn': churn
})

# Display first 5 rows
df.head()


# In[3]:


# Save dataset as CSV
df.to_csv("customer_churn_dataset.csv", index=False)

print("Dataset saved successfully!")


# In[4]:


# Display first 5 rows
df.head()


# In[5]:


# Dataset Information
df.info()


# In[6]:


# Check missing values
df.isnull().sum()


# In[7]:


# Check duplicate rows
df.duplicated().sum()


# In[8]:


# Remove duplicate rows
df = df.drop_duplicates()

print("Duplicates removed successfully!")


# In[9]:


# Encode categorical columns

encoder = LabelEncoder()

df['Gender'] = encoder.fit_transform(df['Gender'])

df['SubscriptionType'] = encoder.fit_transform(df['SubscriptionType'])

df['PaymentMethod'] = encoder.fit_transform(df['PaymentMethod'])

df['Churn'] = encoder.fit_transform(df['Churn'])

print("Categorical columns encoded successfully!")


# In[10]:


df.head()


# In[11]:


# Churn Distribution Pie Chart

churn_counts = df['Churn'].value_counts()

plt.figure(figsize=(6,6))

plt.pie(churn_counts,
        labels=['No Churn','Churn'],
        autopct='%1.1f%%',
        startangle=90)

plt.title("Customer Churn Distribution")

plt.show()


# In[12]:


# Bar Chart of Churn by Subscription Type

plt.figure(figsize=(7,5))

sns.countplot(x='SubscriptionType', hue='Churn', data=df)

plt.title("Churn by Subscription Type")

plt.xlabel("Subscription Type")

plt.ylabel("Number of Customers")

plt.show()


# In[13]:


# Correlation Heatmap

plt.figure(figsize=(10,8))

sns.heatmap(df.corr(), annot=True, cmap="coolwarm", fmt=".2f")

plt.title("Correlation Heatmap")

plt.show()


# In[14]:


# Histogram of Monthly Charges

plt.figure(figsize=(8,5))

plt.hist(df['MonthlyCharges'], bins=20)

plt.title("Monthly Charges Distribution")

plt.xlabel("Monthly Charges")

plt.ylabel("Number of Customers")

plt.show()


# In[15]:


# Features (X) and Target (y)

X = df.drop(['CustomerID', 'Churn'], axis=1)
y = df['Churn']

print("Features and target selected successfully!")


# In[16]:


# Split data into training and testing sets

X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42
)

print("Training Data Shape:", X_train.shape)
print("Testing Data Shape:", X_test.shape)


# In[17]:


# Train the Random Forest model

model = RandomForestClassifier(random_state=42)

model.fit(X_train, y_train)

print("Model trained successfully!")


# In[18]:


# Predict on test data

y_pred = model.predict(X_test)

print("Prediction completed!")


# In[19]:


# Model Evaluation

print("Accuracy :", accuracy_score(y_test, y_pred))
print("Precision:", precision_score(y_test, y_pred))
print("Recall   :", recall_score(y_test, y_pred))
print("F1 Score :", f1_score(y_test, y_pred))

print("\nConfusion Matrix")
print(confusion_matrix(y_test, y_pred))

print("\nClassification Report")
print(classification_report(y_test, y_pred))


# In[20]:


print("Subscription Types:")
print(df[['SubscriptionType']].drop_duplicates().sort_values('SubscriptionType'))

print("\nPayment Methods:")
print(df[['PaymentMethod']].drop_duplicates().sort_values('PaymentMethod'))


# In[21]:


print("===== Customer Churn Prediction =====")

try:
    age = int(input("Enter Age: "))
    gender = int(input("Gender (0=Female, 1=Male): "))
    subscription = int(input("Subscription (0/1/2): "))
    monthly = float(input("Monthly Charges: "))
    tenure = int(input("Tenure (Months): "))
    tickets = int(input("Support Tickets: "))
    payment = int(input("Payment Method (0/1/2/3): "))
    satisfaction = int(input("Satisfaction Score (1-10): "))
    usage = int(input("Usage Hours Per Week: "))

    customer = [[
        age,
        gender,
        subscription,
        monthly,
        tenure,
        tickets,
        payment,
        satisfaction,
        usage
    ]]

    prediction = model.predict(customer)

    if prediction[0] == 1:
        print("\n⚠ Customer Likely to Churn")
    else:
        print("\n✅ Customer Likely to Stay")

except ValueError:
    print("Invalid input! Please enter numbers only.")


# In[ ]:




