import pandas as pd
import numpy as np
from sklearn.preprocessing import MultiLabelBinarizer


def EDA(df):
    df.drop(columns=['Unnamed: 11'], inplace=True)
    mlb = MultiLabelBinarizer()
    df_labels = mlb.fit_transform(
        df['Finding Labels'].apply(
            lambda x: [] if x == 'No Finding'
            else x.split('|')
        )
    )
    df_labels = pd.DataFrame(df_labels, columns=mlb.classes_)
    df.drop(columns=['Finding Labels'], inplace=True)
    df = pd.concat([df, df_labels], axis=1)
    df.loc[(df['Patient Age'] >100) & (df['Follow-up #'] !=0),"Patient Age"] = np.nan
    df['Patient Age'] = df['Patient Age'].fillna(method='ffill')
    df.loc[df['Patient Age'] >100,"Patient Age"] = np.nan
    df['Patient Age'] = df['Patient Age'].fillna(df['Patient Age'].median())
    return df


if __name__ == "__main__":
    df = pd.read_csv("Data_Entry_2017.csv")
    print(df.info())
    print(df["Finding Labels"].value_counts())
    eda_df = EDA(df)
    print(eda_df.head())
