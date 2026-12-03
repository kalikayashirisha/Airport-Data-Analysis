#!/usr/bin/env python
# coding: utf-8

# ## Airport Data Analysis

# In[ ]:


#Airport EDA
#Importing Libraries
import numpy as np
import pandas as pd


# ### Loading Dataset

# In[3]:


data = pd.read_csv("airports.csv", sep=",")
data


# In[4]:


print(data.info())
print(data.describe())


# In[5]:


data.head()


# In[6]:


data.tail()


# ## Data Cleaning

# In[10]:


s=data.drop(["capital_distance_km","is_near_capital"],axis='columns',inplace=True)
data


# In[12]:


data.head()


# In[13]:


data.isnull().sum()


# In[15]:


data.dropna(axis=0,inplace=True)#remove the null values
#inplace : if it is True ,then it replaces in place


# In[16]:


data.isnull().sum()


# In[17]:


data['country'].values


# In[18]:


data.dtypes


# In[19]:


data.duplicated().sum()


# In[20]:


data['airport_id'].duplicated().sum()


# In[21]:


data[(data['latitude'] < -90) | (data['latitude'] > 90)]


# In[22]:


data[(data['longitude'] < -180) | (data['longitude'] > 180)]


# In[23]:


data.describe()


# ### Exploratory Data Analysis (EDA)
# ### Statistical Summary of Outgoing Routes

# In[24]:


data['n_routes_out'].describe()


# In[25]:


data['altitude_ft'].describe()


# In[26]:


data['n_routes_in'].describe()


# In[29]:


country_routes = data.groupby('country')['n_routes_out'].sum()
country_routes.head(10)


# In[30]:


country_routes = data.groupby('country')['n_routes_in'].sum()
country_routes.head(10)


# In[31]:


country_airports = data['country'].value_counts().head(10)

print(country_airports)


# ## Data Visualization

# In[33]:


import matplotlib.pyplot as plt
from matplotlib import style
from matplotlib import figure
style.use('fivethirtyeight')


# In[51]:


plt.figure(figsize=(12,6))


plt.bar(country_airports.head(10).index,country_airports.head(10).values)

plt.title("Top 10 Countries by Number of Airports")
plt.xlabel("Country")
plt.ylabel("Number of Airports")
plt.gcf().set_size_inches(10,5)

plt.xticks(rotation=90)
plt.show()


# In[42]:


country_airports = data['country'].value_counts()

print(country_airports)


# In[54]:


in_routes = data.sort_values(by='n_routes_in', ascending=False).head(10)

print(in_routes[['name', 'country', 'n_routes_in']])


# In[55]:


out = data.sort_values(by='n_routes_out', ascending=False).head(10)

print(out[['name', 'country', 'n_routes_out']])


# In[59]:


top = data.sort_values(
    by='n_routes_out',
    ascending=False
).head(10)

plt.figure(figsize=(14, 7))

x = np.arange(len(top))
width = 0.35

plt.bar(x + width/2, top['n_routes_in'], width, label='Incoming Routes')
plt.bar(x - width/2, top['n_routes_out'], width, label='Outgoing Routes')

plt.xticks(x, top['name'], rotation=90)

plt.title("Top 10 Airports: Incoming vs Outgoing Routes")
plt.xlabel("Airport Name")
plt.ylabel("Number of Routes")

plt.legend()
plt.tight_layout()
plt.show()


# In[61]:


plt.figure(figsize=(10,6))

plt.scatter(data['n_routes_in'], data['n_routes_out'])

plt.title("Incoming Routes vs Outgoing Routes")
plt.xlabel("Incoming Routes")
plt.ylabel("Outgoing Routes")
plt.gcf().set_size_inches(10,5)

plt.show()


# In[62]:


data['n_routes_in'].corr(data['n_routes_out'])


# In[63]:


corr = data.select_dtypes(include=np.number).corr()

corr


# In[64]:


Q1 = data['n_routes_out'].quantile(0.25)
Q3 = data['n_routes_out'].quantile(0.75)

IQR = Q3 - Q1

lower = Q1 - 1.5 * IQR
upper = Q3 + 1.5 * IQR

print("Lower:", lower)
print("Upper:", upper)


# In[66]:


plt.figure(figsize=(10,5))

plt.hist(data['n_routes_out'], bins=30)

plt.title("Distribution of Outgoing Routes")
plt.xlabel("Outgoing Routes")
plt.ylabel("Number of Airports")

plt.show()


# ## Analysis and Findings

# In[68]:


# 1. Total airports
print("Total Airports:", len(data))

# 2. Total countries
print("Total Countries:", data['country'].nunique())

# 3. Country with maximum airports
print("Country with most airports:")
print(data['country'].value_counts().head(1))

# 4. Airport with maximum outgoing routes
print("Highest outgoing routes:")
print(data.loc[data['n_routes_out'].idxmax(),
               ['name', 'country', 'n_routes_out']])

# 5. Airport with maximum incoming routes
print("Highest incoming routes:")
print(data.loc[data['n_routes_in'].idxmax(),
               ['name', 'country', 'n_routes_in']])

# 6. Average outgoing routes
print("Average outgoing routes:", data['n_routes_out'].mean())

# 7. Average incoming routes
print("Average incoming routes:", data['n_routes_in'].mean())

# 8. Correlation
print("Correlation:",
      data['n_routes_in'].corr(data['n_routes_out']))


# In[69]:


data.to_csv("cleaned_airports.csv", index=False)


# ## conclusion
# The Airports EDA project analyzes airport distribution, route connectivity, country-wise airport counts,
# and airport traffic patterns. Using Python, NumPy, Pandas and Matplotlib, we identified major airport hubs, 
# explored relationships between incoming and outgoing routes, and detected potential outliers.
# The analysis helps understand global airport connectivity and distribution.
