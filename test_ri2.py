import pandas as pd
import sys

print("Loading dataset...")
try:
    df = pd.read_pickle(r"C:\GitProjects\ChEvE\MassSpecLibs\global_MS_lib.pkl")
except Exception as e:
    print("FAILED TO LOAD DATASET:", e)
    sys.exit(1)
    
print(f"Loaded {len(df)} total entries.")

target = 'octadecanoic acid'
# Make sure matching ignores minor differences
r = df[df['Name'].astype(str).str.lower() == target]

if len(r) == 0:
    print(f"Could not find {target}!")
    sys.exit(1)

print(f"Found {len(r)} matching rows for {target}.")
target_row = r.iloc[0]

print("\n--- Array Checks ---\n")
cols = ['DB1-like', 'DB5-like', 'DBWax-like']
for c in cols:
    val = target_row.get(c, "MISSING_KEY")
    if isinstance(val, list):
        print(f"{c} List Size: {len(val)}")
        print(f"{c} Sample: {val[:5]}")
    else:
        print(f"{c} Output (TYPE={type(val)}): {val}")

# Global Check count
def get_len(x):
    if isinstance(x, list):
        return len(x)
    return 0

db1_count = sum(get_len(x) > 0 for x in df['DB1-like'])
db5_count = sum(get_len(x) > 0 for x in df['DB5-like'])
dbwax_count = sum(get_len(x) > 0 for x in df['DBWax-like'])

print(f"\n--- Coverage summary ---")
print(f"Rows with DB1: {db1_count} ({db1_count/len(df):.1%})")
print(f"Rows with DB5: {db5_count} ({db5_count/len(df):.1%})")
print(f"Rows with DBWax: {dbwax_count} ({dbwax_count/len(df):.1%})")
