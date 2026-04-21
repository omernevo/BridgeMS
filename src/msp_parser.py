import os
import re
import pandas as pd
import numpy as np
from pathlib import Path
import requests
import io
import urllib.parse
from concurrent.futures import ThreadPoolExecutor, as_completed
from bs4 import BeautifulSoup
import time
import random

def parse_msp(file_path, inchikey_dict_path="MassSpecLibs/inchikey_to_cas_dict.json.gz"):
    """
    Parses an MSP formatted mass spectrum library and extracts data into a pandas DataFrame.
    
    Expected extracted metadata:
    - Name
    - Formula
    - MW
    - CAS (searched in CAS, CAS#, CASNO, or Comments: cas=...)
    - RI (searched in RI, Retention Index)
    - InChiKey
    
    The mass spectrum itself is stored as nested numpy arrays (mz and intensity) directly within
    the DataFrame columns. NAs are used where metadata is absent.
    """
    records = []
    
    with open(file_path, 'r', encoding='utf-8', errors='ignore') as f:
        current_record = {}
        mz_list = []
        int_list = []
        in_spectrum = False
        
        for line in f:
            line = line.strip()
            
            # Skip empty lines
            if not line:
                if current_record:
                    # An empty line ends a record
                    current_record['mz'] = np.array(mz_list, dtype=np.float32)
                    current_record['intensity'] = np.array(int_list, dtype=np.int32)
                    records.append(current_record)
                    
                    # Reset for next record
                    current_record = {}
                    mz_list = []
                    int_list = []
                in_spectrum = False
                continue
            
            # If line starts with Name: it's a new record
            if line.lower().startswith('name:'):
                if current_record:
                    # Means the previous block didn't have a blank line at the end
                    current_record['mz'] = np.array(mz_list, dtype=np.float32)
                    current_record['intensity'] = np.array(int_list, dtype=np.int32)
                    records.append(current_record)
                    
                    current_record = {}
                    mz_list = []
                    int_list = []
                    
                current_record['Name'] = line.split(':', 1)[1].strip()
                in_spectrum = False
                continue
                
            if in_spectrum:
                # Parse m/z and intensity
                # Example: "73.0 1000;" or "73 1000" or "73 1000; 74 50"
                parts = line.split(';')
                for part in parts:
                    part = part.strip()
                    if not part: continue
                    tokens = part.split()
                    if len(tokens) >= 2:
                        try:
                            # It expects (mz, intensity) structure
                            mz_list.append(float(tokens[0]))
                            int_list.append(int(round(float(tokens[1]))))
                        except ValueError:
                            pass
                continue
                
            # Parse other metadata
            # We look for Formula, MW, CAS, RI, InChiKey
            if ':' in line:
                key, val = line.split(':', 1)
                key_lower = key.lower().strip()
                val = val.strip()
                
                if key_lower == 'formula':
                    current_record['Formula'] = val
                elif key_lower == 'mw':
                    current_record['MW'] = val
                elif key_lower in ['cas', 'casno', 'cas#']:
                    current_record['CAS'] = val
                elif key_lower in ['ri', 'retention index', 'retentionindex', 'synon: ri']:
                    current_record['RI'] = val
                elif key_lower == 'inchikey':
                    current_record['InChiKey'] = val
                elif key_lower == 'num peaks':
                    in_spectrum = True
                elif key_lower in ['comments', 'comment']:
                    # Extract CAS if inside comments e.g. "cas=123-45-6"
                    if 'cas=' in val.lower():
                        match = re.search(r'cas=([\d\-]+)', val, re.IGNORECASE)
                        if match and 'CAS' not in current_record:
                            current_record['CAS'] = match.group(1)
            # If the line represents a number structure and there was no "Num Peaks:" line
            elif line[0].isdigit() or line[0] == '.':
                in_spectrum = True
                parts = line.split(';')
                for part in parts:
                    part = part.strip()
                    if not part: continue
                    tokens = part.split()
                    if len(tokens) >= 2:
                        try:
                            mz_list.append(float(tokens[0]))
                            int_list.append(int(round(float(tokens[1]))))
                        except ValueError:
                            pass
                        
        # Append the very last record if there's no trailing blank line
        if current_record:
            current_record['mz'] = np.array(mz_list, dtype=np.float32)
            current_record['intensity'] = np.array(int_list, dtype=np.int32)
            records.append(current_record)
            
    # Process into dataframe
    df = pd.DataFrame(records)
    
    # Ensure all expected columns exist, even if missing in this particular MSP library (NAs permissible)
    expected_cols = ['Name', 'Formula', 'MW', 'CAS', 'RI', 'InChiKey', 'mz', 'intensity']
    for col in expected_cols:
        if col not in df.columns:
            df[col] = pd.NA
            
    # Rearrange columns into standard order and tack any other custom matched ones to the end
    actual_cols = [c for c in expected_cols if c in df.columns] + [c for c in df.columns if c not in expected_cols]
    df = df[actual_cols]
    
    # Fill NAs logically
    df.fillna(pd.NA, inplace=True)
    
    # Attempt to use InChiKey -> CAS dictionary if path is provided and file exists
    if inchikey_dict_path and os.path.exists(inchikey_dict_path):
        import gzip
        import json
        print(f"Loading InChiKey CAS dictionary from {inchikey_dict_path}...")
        try:
            with gzip.open(inchikey_dict_path, 'rt', encoding='utf-8') as dict_f:
                inchikey_to_cas = json.load(dict_f)
            
            # Find rows where we have InChiKey but NO CAS
            mask_needs_cas = pd.isna(df['CAS']) & ~pd.isna(df['InChiKey'])
            initial_missing = mask_needs_cas.sum()
            
            if initial_missing > 0:
                print(f"Found {int(initial_missing)} entries missing CAS but with InChiKey. Building block index...")
                
                # Build block fallback index since stereo/isotope suffixes often mismatch
                block_index = {}
                for k, v in inchikey_to_cas.items():
                    block = k.split('-')[0]
                    if block not in block_index:
                        block_index[block] = v
                        
                print("Looking up missing CAS numbers...")
                
                successful_count = 0
                for idx in df[mask_needs_cas].index:
                    raw_key = df.at[idx, 'InChiKey']
                    if pd.isna(raw_key): continue
                    
                    clean_key = str(raw_key).strip()
                    
                    # 1. Exact match attempt
                    cas_match = inchikey_to_cas.get(clean_key)
                    
                    # 2. Block fallback attempt
                    if not cas_match:
                        block = clean_key.split('-')[0]
                        cas_match = block_index.get(block)
                        
                    if cas_match and isinstance(cas_match, str) and len(cas_match) > 0:
                        df.at[idx, 'CAS'] = cas_match
                        successful_count += 1
                
                print(f"Rescued {int(successful_count)} CAS numbers using dictionary!")
                
        except Exception as e:
            print(f"Warning: Failed to apply InChiKey CAS lookup dictionary: {e}")
            
    # Initialize RI columns
    df['DB1-like'] = [[] for _ in range(len(df))]
    df['DB5-like'] = [[] for _ in range(len(df))]
    df['DBWax-like'] = [[] for _ in range(len(df))]
    df['nist_ri_extracted'] = 'no'
            
    # ------ Web Scraping Fallback for missing RIs ------
    print("\nStarting NIST web fallback for missing RIs...")
    df = _fetch_missing_nist_web_ri_parallel(df)
    
    return df

def _fetch_missing_nist_web_ri_parallel(df, max_workers=2):
    if 'DB1-like' not in df.columns or 'DB5-like' not in df.columns or 'DBWax-like' not in df.columns:
        return df

    if 'nist_ri_extracted' not in df.columns:
        df['nist_ri_extracted'] = 'no'

    missing_idx = df[df['nist_ri_extracted'] != 'yes'].index.tolist()
    if not missing_idx:
        print("No compounds to fetch from web.")
        return df
        
    print(f"Checking all {len(missing_idx)} compounds against NIST WebBook online...")
    
    def fetch_for_idx(idx):
        row = df.loc[idx]
        name = row.get('Name', '')
        cas_raw = str(row.get('CAS', '')).strip()
        
        urls_to_try = []
        inchikey = str(row.get('InChiKey', '')).strip()
        
        # 1. Highest Precision: InChIKey
        if inchikey and inchikey != 'nan' and inchikey != 'None' and inchikey != 'N/A':
            urls_to_try.append(f'https://webbook.nist.gov/cgi/cbook.cgi?InChI={inchikey}&Units=SI&Mask=2000')
            
        # 2. Medium Precision: CAS Number
        if cas_raw and cas_raw != 'nan' and cas_raw != 'None' and cas_raw != 'N/A':
            cas = cas_raw.replace('-', '')
            urls_to_try.append(f'https://webbook.nist.gov/cgi/cbook.cgi?ID=C{cas}&Units=SI&Mask=2000')
            
        # 3. Lowest Precision: Exact Name String
        if name and name != 'nan':
            encoded_name = urllib.parse.quote(name)
            urls_to_try.append(f'https://webbook.nist.gov/cgi/cbook.cgi?Name={encoded_name}&Units=SI&Mask=2000')
            
        headers = {'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64)'}
        result = {'DB1': [], 'DB5': [], 'DBWax': [], 'found': False}
        
        for url in urls_to_try:
            try:
                time.sleep(random.uniform(0.5, 1.5))  # Reduced delay for optimized extraction
                r_resp = requests.get(url, headers=headers, timeout=10)
                
                if r_resp.status_code == 200:
                    not_found = ("<title>Registry Number Not Found</title>" in r_resp.text or 
                                 "Name Not Found" in r_resp.text or 
                                 "No matching species" in r_resp.text)
                    
                    if not not_found:
                        if "<title>Search Results</title>" in r_resp.text:
                            soup = BeautifulSoup(r_resp.text, 'html.parser')
                            for a in soup.find_all('a', href=True):
                                href = a['href']
                                if 'cbook.cgi?ID=' in href:
                                    next_url = urllib.parse.urljoin(url, href)
                                    if 'Mask=2000' not in next_url:
                                        next_url += '&Mask=2000' if '?' in next_url else '?Mask=2000'
                                    if next_url not in urls_to_try:
                                        urls_to_try.append(next_url)
                                    break
                            continue
                            
                        if "Gas Chromatography" in r_resp.text:
                            soup = BeautifulSoup(r_resp.text, 'html.parser')
                            tables = soup.find_all('table', {'class': 'data'})
                            
                            found_any_in_tables = False
                            for t in tables:
                                # Filter by table title
                                aria_label = t.get('aria-label', '').lower()
                                if 'isotherm' in aria_label:
                                    continue
                                
                                # Convert raw table HTML back to Pandas dataframe
                                try:
                                    df_t = pd.read_html(io.StringIO(str(t)))[0]
                                except Exception:
                                    continue
                                    
                                val_col = 'I' if 'I' in df_t.columns else ('Value' if 'Value' in df_t.columns else None)
                                if not val_col or 'Active phase' not in df_t.columns:
                                    continue
                                    
                                for _, row in df_t.dropna(subset=[val_col, 'Active phase']).iterrows():
                                    v = row[val_col]
                                    phase_row = str(row['Active phase']).lower()
                                    
                                    # Categorize properly
                                    if 'db-1' in phase_row or 'db1' in phase_row or 'hp-1' in phase_row or 'rtx-1' in phase_row or 'cp-sil 5' in phase_row or 'squalane' in phase_row:
                                        result['DB1'].append(v)
                                        found_any_in_tables = True
                                    elif 'db-5' in phase_row or 'db5' in phase_row or 'hp-5' in phase_row or 'rtx-5' in phase_row or 'cp-sil 8' in phase_row or 'se-54' in phase_row:
                                        result['DB5'].append(v)
                                        found_any_in_tables = True
                                    elif 'wax' in phase_row or 'ffap' in phase_row or 'carbo' in phase_row or 'peg' in phase_row:
                                        result['DBWax'].append(v)
                                        found_any_in_tables = True
                                    
                            if found_any_in_tables:
                                result['found'] = True
                                # Stop searching fallback URLs: we successfully found data
                                break
            except Exception:
                pass
        
        return idx, result

    success_count = 0
    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        futures = {executor.submit(fetch_for_idx, idx): idx for idx in missing_idx}
        
        for i, future in enumerate(as_completed(futures)):
            if (i + 1) % 100 == 0:
                print(f"Processed {i + 1}/{len(missing_idx)} external requests...")
                
            idx, res = future.result()
            if res['found']:
                success_count += 1
                df.at[idx, 'DB1-like'] = list(dict.fromkeys(df.at[idx, 'DB1-like'] + res['DB1']))
                df.at[idx, 'DB5-like'] = list(dict.fromkeys(df.at[idx, 'DB5-like'] + res['DB5']))
                df.at[idx, 'DBWax-like'] = list(dict.fromkeys(df.at[idx, 'DBWax-like'] + res['DBWax']))
                df.at[idx, 'nist_ri_extracted'] = 'yes'

    print(f"Web scraping complete. Rescued RIs for {success_count} compounds.")
    return df

def save_to_global_lib(df, target_dir="MassSpecLibs", filename="global_MS_lib.pkl"):
    """
    Appends the given DataFrame into a global binary file (Pickle).
    Creates the file and directory if they don't exist.
    
    Given you might have up to 1 million entries, Pickle is used for its robust support
    of nested numpy arrays without strict type-schema validation requiring additional 
    setup like PyArrow (used in pure Parquet).
    
    If speed and load-memory becomes a problem when appending to a 1 million row library,
    consider transitioning to a Parquet Dataset partitioned layout where each save is a separate
    file inside the 'global_MS_lib' folder.
    """
    os.makedirs(target_dir, exist_ok=True)
    out_path = os.path.join(target_dir, filename)
    
    total_len = len(df)
    
    if os.path.exists(out_path):
        print(f"Loading existing database from {out_path}...")
        try:
            old_df = pd.read_pickle(out_path)
            # Append rows (ignore_index avoids overlapping indexes)
            df = pd.concat([old_df, df], ignore_index=True)
            total_len = len(df)
        except Exception as e:
            print(f"Failed to read existing library file. Error: {e}")
            return
            
    # Serialize back to disk
    print(f"Saving {total_len} total records to {out_path}...")
    df.to_pickle(out_path)
    print("Done.")

def load_msp_and_update_lib(file_path, target_dir="MassSpecLibs", filename="global_MS_lib.pkl"):
    """
    Helper function to load an MSP file and seamlessly append to global library.
    """
    print(f"Parsing {file_path} ...")
    df = parse_msp(file_path)
    print(f"Successfully extracted {len(df)} records.")
    
    save_to_global_lib(df, target_dir=target_dir, filename=filename)
    return df

if __name__ == "__main__":
    # Example usage:
    # df = load_msp_and_update_lib("example.msp")
    pass
