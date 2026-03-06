import pandas as pd
import sys

print("Loading dataset...")
df = pd.read_pickle('C:\\GitProjects\\ChEvE\\MassSpecLibs\\global_MS_lib.pkl')

target = 'octadecanoic acid'
r = df[df['Name'].apply(str).str.lower() == target]

print(f"Found {len(r)} matching rows for {target}.")
if len(r) == 0:
    sys.exit(0)

target_row = r.iloc[-1]

print("\n--- Array Checks ---\n")
print(f"DB1-like List Size: {len(target_row['DB1-like'])}")
print(f"DB1-like Sample: {target_row['DB1-like'][:5]}")

print(f"DB5-like List Size: {len(target_row['DB5-like'])}")
print(f"DB5-like Sample: {target_row['DB5-like'][:5]}")

print(f"DBWax-like List Size: {len(target_row['DBWax-like'])}")
print(f"DBWax-like Sample: {target_row['DBWax-like'][:5]}")

db1_count = df['DB1-like'].apply(lambda x: len(x) if isinstance(x, list) else 0).astype(bool).sum()
db5_count = df['DB5-like'].apply(lambda x: len(x) if isinstance(x, list) else 0).astype(bool).sum()
dbwax_count = df['DBWax-like'].apply(lambda x: len(x) if isinstance(x, list) else 0).astype(bool).sum()

print(f"\n--- Coverage summary ---")
print(f"Rows with DB1: {db1_count} ({db1_count/len(df):.1%})")
print(f"Rows with DB5: {db5_count} ({db5_count/len(df):.1%})")
print(f"Rows with DBWax: {dbwax_count} ({dbwax_count/len(df):.1%})")
