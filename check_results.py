import pandas as pd
import sys

print("Loading dataset...")
try:
    df = pd.read_pickle('MassSpecLibs/global_MS_lib.pkl')
except FileNotFoundError:
    print("global_MS_lib.pkl not found!")
    sys.exit(1)

print(f"Loaded {len(df)} total entries.")

target = 'octadecanoic acid'
r = df[df['Name'].str.lower() == target]

if len(r) == 0:
    print(f"Could not find {target}!")
    sys.exit(1)

print(f"Found {len(r)} matching rows for {target}.")
target_row = r.iloc[0]

print("\n--- Array Checks ---\n")
print(f"DB1-like List Size: {len(target_row['DB1-like'])}")
print(f"DB1-like Sample: {target_row['DB1-like'][:5]}")

print(f"DB5-like List Size: {len(target_row['DB5-like'])}")
print(f"DB5-like Sample: {target_row['DB5-like'][:5]}")

print(f"DBWax-like List Size: {len(target_row['DBWax-like'])}")
print(f"DBWax-like Sample: {target_row['DBWax-like'][:5]}")

# Global Check count
db1_count = sum(len(x) > 0 for x in df['DB1-like'] if isinstance(x, list))
db5_count = sum(len(x) > 0 for x in df['DB5-like'] if isinstance(x, list))
dbwax_count = sum(len(x) > 0 for x in df['DBWax-like'] if isinstance(x, list))

print(f"\n--- Coverage summary ---")
print(f"Rows with DB1: {db1_count} ({db1_count/len(df):.1%})")
print(f"Rows with DB5: {db5_count} ({db5_count/len(df):.1%})")
print(f"Rows with DBWax: {dbwax_count} ({dbwax_count/len(df):.1%})")
