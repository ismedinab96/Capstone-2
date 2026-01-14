"""
Download Life Expectancy dataset from Kaggle.
Requires:
- kaggle.json credentials configured (~/.kaggle/kaggle.json)
- kaggle package installed

Dataset:
https://www.kaggle.com/datasets/kumarajarshi/life-expectancy-who
"""

import os
from kaggle.api.kaggle_api_extended import KaggleApi

DATASET = "kumarajarshi/life-expectancy-who"
OUT_DIR = "data"

def main():
    api = KaggleApi()
    api.authenticate()
    api.dataset_download_files(DATASET, path=OUT_DIR, unzip=True)
    print("Dataset downloaded to data/")

if __name__ == "__main__":
    main()
