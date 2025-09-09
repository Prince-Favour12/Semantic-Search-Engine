import pandas as pd
from dataclasses import dataclass
import os

@dataclass
class DataLoader:
    file_path: str


    def load_data(self):
        try:
            if os.path.exists(self.file_path):
                data = pd.read_csv(self.file_path)
                return data
            else:
                raise FileNotFoundError(f"The file {self.file_path} does not exist.")
        except ValueError as ve:
            raise ValueError(f"ValueError: {ve}")
        except Exception as e:
            raise Exception(f"An error occurred: {e}")

def main(data_loader: DataLoader):
    data = data_loader.load_data()
    return data


if __name__ == "__main__":
    file_path: str = "data/raw/udemy_output_All_Finance__Accounting_p1_p626.csv"
    main(DataLoader(file_path=file_path))
