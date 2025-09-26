# import the libraries

import pandas as pd # pyright: ignore[reportMissingModuleSource]
import numpy as np         
from sklearn.linear_model import LogisticRegression # pyright: ignore[reportMissingModuleSource]
import joblib # type: ignore

# Load the dataset
df = pd.read_csv("https://raw.githubusercontent.com/datasciencedojo/datasets/master/titanic.csv")

#Simple preprocessing
df = df[["Sex","Fare","Survived"]].dropna() # pyright: ignore[reportUndefinedVariable]
df['Sex'] = df["Sex"].map({'male':0,'female':1})

x = df[['Sex', 'Fare']]
y = df['Survived']

# train the model and dump it in pickle file

model = LogisticRegression()
model.fit(x,y)
joblib.dump(model, 'titanic_model.pkl')