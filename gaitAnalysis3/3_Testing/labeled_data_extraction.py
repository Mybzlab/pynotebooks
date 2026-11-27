import pandas as pd
import numpy as np

def extract_data(df):
    bodyparts =['frontright', 'frontleft','midright', 'midleft', 'backright', 'backleft', 'head', 'tail']
    locations = {string: [] for string in bodyparts}
    print(df.head())

    for index, _ in df[2:].iterrows():
        for bodypart in bodyparts:
            # get x, y, and likelihood
            filter = df.loc[0] == bodypart
            bodypart_data = df.loc[index, filter]
            print(bodypart_data)
            # grab the x,y of the label
            if bodypart_data[0] is None or bodypart_data[1] is None:
                x = None
                y = None
            else:
                x = int(float(bodypart_data[0]))
                y = int(float(bodypart_data[1]))

            # add the location of the bodypart to the locations dictionary
            locations[bodypart].append((x, y))

            # add the likelihood of the bodypart to the likelihoods dictionary
    print(locations)
    return locations

if __name__ == '__main__':

    csv_path = r'A:\Uni hdd\Thesis\DLC\Models\Carpenter overfit-Mart-2025-06-08\labeled-data\goodFellah100HzMed_26517_1_89_cropped\CollectedData_Mart.csv'
    df = pd.read_csv(csv_path)
    df = df.replace({np.nan: None})
    data = extract_data(df)
