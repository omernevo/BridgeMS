import pandas as pd
import numpy as np

def calc_mean(lst):
    if isinstance(lst, list) and len(lst) > 0:
        return round(sum(lst) / len(lst), 1)
    return 'N/A'

try:
    df = pd.read_pickle('c:/GitProjects/ChEvE/MassSpecLibs/global_MS_lib.pkl')
    targets = ['eicosanoic acid', 'octadecanoic acid', 'hexadecanoic acid', 'palmitic acid']
    
    with open("ri_extracted.txt", "w", encoding="utf-8") as f:
        f.write('Extracting DB5 RI values:\n')
        for t in targets:
            # Let's try exact match first
            mask = df['Name'].str.lower() == t.lower()
            matches = df[mask]
            
            # if no exact match, try contains but only if it's not a common sub-word
            if matches.empty:
                mask = df['Name'].str.lower().str.contains(r'\b' + t.lower() + r'\b', regex=True, na=False)
                matches = df[mask]
                
            if not matches.empty:
                for _, row in matches.iterrows():
                    db5_raw = row.get('DB5-like', [])
                    db5_mean = calc_mean(db5_raw)
                    f.write(f"Name: {row['Name']}\n")
                    f.write(f"CAS: {row.get('CAS', 'N/A')}\n")
                    f.write(f"DB5 RI (mean): {db5_mean} (Raw data: {db5_raw})\n")
                    f.write('-' * 40 + '\n')
            else:
                f.write(f"Not found in library: {t}\n")
                f.write('-' * 40 + '\n')
except Exception as e:
    with open("ri_extracted.txt", "w", encoding="utf-8") as f:
        f.write(f'Error: {e}')
