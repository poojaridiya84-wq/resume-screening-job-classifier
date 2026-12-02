#!/usr/bin/env python
# coding: utf-8

# ---
# ## step 1- understand the problem
# |question|answer|
# |---|---|
# |Target(what we predict)|types of job you get based on resume|
# |Task| **classification** -17 categories (multi-class)|
# |Features (clues)| Category,Resume|
# |Mesures| **Accuracy,Precision,Recall** |
# |user| those who are searching for job |

# ---
# ## step 2-import libraries and load the data

# In[33]:


import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import os

sns.set_style("whitegrid")


# In[68]:


df=pd.read_csv("C:\\Users\\Dell\\Downloads\\UpdatedResumeDataSet.csv\\UpdatedResumeDataSet.csv")

df.shape
df.head()


# ---
# ## step 3-Explore the data

# In[69]:


df.info()
print("\n Missing values:\n" ,df.isnull().sum())
print("\n duplicate row \n",df.duplicated().sum())
df.describe()


# In[70]:


sns.histplot(df["Category"],bins=40,kde=True)
plt.title("job category")
plt.show()


# In[71]:


df['category']=df['Category'].apply(len)
df['resume']=df['Resume'].apply(len)


# In[72]:


plt.figure(figsize=(8,5))
sns.boxplot(data=df,x="category",y="resume")
plt.title("job based on resume")
plt.xlabel("category")
plt.ylabel("resume")
plt.show()


# In[73]:


print(df["Category"].value_counts())
df["Category"].value_counts().plot(kind="bar",title="job based on resume")
plt.show()


# In[74]:


from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay
import matplotlib.pyplot as plt


df = df.dropna(subset=['Category', 'Resume'])


X = df['Resume']
y = df['Category']


tfidf = TfidfVectorizer(stop_words='english')
X = tfidf.fit_transform(X)


X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)


model = LogisticRegression(max_iter=1000)
model.fit(X_train, y_train)


y_pred = model.predict(X_test)


cm = confusion_matrix(y_test, y_pred)

disp = ConfusionMatrixDisplay(
    confusion_matrix=cm,
    display_labels=model.classes_
)

disp.plot(xticks_rotation=90)
plt.title("Confusion Matrix")
plt.show()


# In[75]:


print(df["Category"].value_counts())


# ---
# ## step 4-clean the data

# In[ ]:





# In[ ]:


import re
df = df.drop_duplicates(subset="Resume")

def clean_text(text):
    text = str(text).lower()
    text = re.sub(r"http\S+", " ", text)
    text = re.sub(r"[^a-zA-Z]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text

df["clean_text"] = df["Resume"].apply(clean_text)
df[["Resume", "clean_text", "Category"]].head()


# In[ ]:





# In[ ]:





# In[ ]:





# In[ ]:




