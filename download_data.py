import pandas as pd
import os
import requests

def download_data():
    url = "https://raw.githubusercontent.com/justmarkham/pycon-2016-tutorial/master/data/sms.tsv"
    response = requests.get(url)
    if response.status_code == 200:
        with open("dataset/sms.tsv", "wb") as f:
            f.write(response.content)
        
        # Convert to CSV for convenience
        df = pd.read_csv("dataset/sms.tsv", sep='\t', header=None, names=['label', 'message'])
        df.to_csv("dataset/spam.csv", index=False)
        print("Dataset downloaded and converted to dataset/spam.csv")
    else:
        print("Failed to download dataset")

if __name__ == "__main__":
    if not os.path.exists("dataset"):
        os.makedirs("dataset")
    download_data()
