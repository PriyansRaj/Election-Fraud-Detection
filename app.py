from src.data_preprocessing import DataPreprocessing
import os
csv_path = os.path.abspath("data\\raw\\election.csv")

dp = DataPreprocessing(csv_path=csv_path)



dp.run()

