#!/usr/bin/env python
# coding: utf-8

# In[1]:


import pandas as pd


# In[2]:


import numpy as np


# In[3]:


import matplotlib.pyplot as plt


# In[4]:


from sklearn.datasets import fetch_california_housing


# In[5]:


from sklearn.datasets import fetch_california_housing


# In[6]:


from sklearn.linear_model import LinearRegression


# In[7]:


from sklearn.metrics import mean_squared_error, r2_score


# In[8]:


from sklearn.model_selection import train_test_split


# In[9]:


import joblib


# In[10]:


data = fetch_california_housing()

X = pd.DataFrame(data.data, columns=data.feature_names)
y = pd.Series(data.target)


# In[11]:


print(X.head())


# In[12]:


print(y.head())


# In[13]:


print(X.isnull().sum())


# In[14]:


X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42)


# In[15]:


model = LinearRegression()
model.fit(X_train, y_train)


# In[16]:


y_pred = model.predict(X_test)


# In[17]:


rmse = np.sqrt(mean_squared_error(y_test, y_pred))
r2 = r2_score(y_test, y_pred)


# In[18]:


print("RMSE:", rmse)


# In[35]:


print("R2 Score:", r2)


# In[36]:


sample_house = X.iloc[0].values.reshape(1, -1)
prediction = model.predict(sample_house)
print("Predicted Price:", prediction)


# In[37]:


joblib.dump(model, "house_price_model.pkl")


# In[38]:


dataset = X.copy()
dataset["Price"] = y
dataset.to_csv("housing_dataset.csv", index=False)


# In[ ]:




