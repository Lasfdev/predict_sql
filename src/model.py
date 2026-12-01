# %%
import os
from pathlib import Path
from dotenv import load_dotenv
import pandas as pd
import mlflow
import mlflow.sklearn
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
import matplotlib.pyplot as plt

# %%
# carregando o dataset 
load_dotenv(dotenv_path=".env")

# %%
path = os.getenv("PATH_DATASET")

# %%
df = pd.read_csv(path,sep=',')
df.head()

# %%
# definindo o experimento 
mlflow.set_experiment("predic_price_car")
mlflow.sklearn.autolog()


# %%
df.isna().sum()

# %%
import seaborn as sns 

# %%


# %%
y = df['Price']

# %%
features = ['Manufacturer','Model','Prod. year','Category','Leather interior','Engine volume','Mileage','Cylinders','Gear box type','Drive wheels','Doors','Airbags']

# %%
# divisão 70% para treino e 30% para conunto temporário
X_train,X_temp,y_train,y_temp = train_test_split(X,y, test_size=0.30, random_state=42)

# %%

# dividindo o conjunto temporário em 15% test e 15% validação
X_val,X_test,y_val,y_test = train_test_split(X_temp,y_temp, test_size=0.50, random_state=42)