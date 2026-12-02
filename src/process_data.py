import pandas as pd

def clear_data(df):
    df = df.copy() # copiando o dataset para não mexer no original

    df['Doors'] = df['Doors'].str.split('-').str[0].str.strip()
    df['Mileage'] = df['Mileage'].str.replace('km','', regex=False).str.strip().astype(float)
    # df = df.drop(columns=['ID'],errors='ignore')

    return df 
