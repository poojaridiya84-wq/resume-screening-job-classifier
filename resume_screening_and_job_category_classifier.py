#!/usr/bin/env python
# coding: utf-8

# In[ ]:





# In[ ]:


import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import os

sns.set_style("whitegrid")


# In[2]:


df=pd.read_csv("C:\\Users\\Dell\\Downloads\\UpdatedResumeDataSet.csv.zip")
df


# In[3]:


df.head()


# In[4]:


df.shape


# In[5]:


df.describe()


# In[6]:


df.info()


# In[7]:


df.isnull().sum()


# In[8]:


sns.histplot(df['Category'])


# In[9]:


sns.countplot(x=df["Category"])


# In[10]:


df['category']=df['Category'].apply(len)
df['resume']=df['Resume'].apply(len)


# In[12]:


plt.figure(figsize=(8,5))
sns.boxplot(data=df,x="category",y="resume")
plt.title("")
plt.xlabel("category")
plt.ylabel("resume")
plt.show()


# In[ ]:





# In[ ]:





# In[ ]:




