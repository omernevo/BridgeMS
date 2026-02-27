import traceback
from msp_parser import parse_msp

try:
    df = parse_msp("TestData/export_4001_5000.msp")
    print(f"Parsed {len(df)} records successfully.")
except Exception as e:
    print("Error parsing:")
    traceback.print_exc()
