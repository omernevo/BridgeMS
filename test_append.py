import pandas as pd
from msp_parser import save_to_global_lib, parse_msp
import os

if os.path.exists("TestData/test_lib.pkl"):
    os.remove("TestData/test_lib.pkl")

df = parse_msp("TestData/export_4001_5000.msp")
print(f"Parsed {len(df)} records.")

save_to_global_lib(df, target_dir="TestData", filename="test_lib.pkl")

print("Appending second time...")
save_to_global_lib(df.head(10), target_dir="TestData", filename="test_lib.pkl")

df_final = pd.read_pickle("TestData/test_lib.pkl")
print(f"Final library has {len(df_final)} records.")
