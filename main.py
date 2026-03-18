import sys
import os

sys.path.append(os.path.abspath(os.path.dirname(__file__)))
from src.components.data_ingestion import DataIngestion

if __name__ == "__main__":
    obj = DataIngestion()
    obj.initiate_data_ingestion()