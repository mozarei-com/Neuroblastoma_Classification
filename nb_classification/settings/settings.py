import os

from dotenv import load_dotenv

load_dotenv(override = True)

BASE_DATA_DIR = "./data"
RAW_DATA_TYPE = os.getenv("RAW_DATA_TYPE", "excel")
TARGET_VARIABLE = os.getenv("TARGET_VARIABLE", "Survival Status")
RANDOM_STATE = int(os.getenv("RANDOM_STATE", 42))