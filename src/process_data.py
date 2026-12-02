import pandas as pd

def clear_data(df):
    df = df.copy() # copiando o dataset para não mexer no original

    df['Mileage'] = df['Mileage'].str.replace('km','', regex=False).str.strip().astype(float)
    df['Doors'] = df['Doors'].astype(str).str.split('-').str[0].str.strip()
    df['Doors'] = df['Doors'].replace({'>5': '6'})
    df['Doors'] = df['Doors'].astype(float)

    df = df.drop(columns=['ID'],errors='ignore')

    return df 
