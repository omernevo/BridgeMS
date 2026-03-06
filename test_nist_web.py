import pandas as pd
import requests
import time
import io
import sys

print("Loading library...")
df = pd.read_pickle('MassSpecLibs/global_MS_lib.pkl')

r = lambda c: df[c].apply(lambda x: len(x) > 0 if isinstance(x, list) else False)
has_any_ri = r('DB1-like') | r('DB5-like') | r('DBWax-like')

no_ri_df = df[~has_any_ri]

sample_size = min(100, len(no_ri_df))
sample = no_ri_df.sample(sample_size, random_state=42)
headers = {'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64)'}

found_with_ri = 0
found_no_ri = 0
not_found = 0

print(f"Starting check for {sample_size} compounds...")

def check_url(url):
    try:
        r_resp = requests.get(url, headers=headers)
        if r_resp.status_code == 200:
            if "<title>Registry Number Not Found</title>" in r_resp.text or "Name Not Found" in r_resp.text or "No matching species" in r_resp.text:
                return "NOT_FOUND"
            elif "Gas Chromatography" not in r_resp.text:
                return "NO_GC"
            else:
                tables = pd.read_html(io.StringIO(r_resp.text))
                gc_tables = [t for t in tables if 'I' in t.columns or 'Value' in t.columns]
                if gc_tables:
                    return "FOUND_RI"
                else:
                    return "NO_RI_COLS"
    except Exception:
        pass
    return "ERROR"

for idx, row in sample.iterrows():
    name = row.get('Name', '')
    cas_raw = str(row.get('CAS', '')).strip()
    inchi = str(row.get('InChiKey', '')).strip()
    
    urls_to_try = []
    
    # 1. CAS
    if cas_raw and cas_raw != 'nan' and cas_raw != 'None' and cas_raw != 'N/A':
        cas = cas_raw.replace('-', '')
        urls_to_try.append(f'https://webbook.nist.gov/cgi/cbook.cgi?ID=C{cas}&Units=SI&Mask=2000')
        
    # 2. InChIKey (NIST actually accepts InChI directly via InChI= but here we have just Name or InChIKey)
    # NIST webbook search allows searching by Name string directly in the URL!
    if name and name != 'nan':
        import urllib.parse
        encoded_name = urllib.parse.quote(name)
        urls_to_try.append(f'https://webbook.nist.gov/cgi/cbook.cgi?Name={encoded_name}&Units=SI&Mask=2000')
        
    success = False
    
    for url in urls_to_try:
        res = check_url(url)
        if res == "FOUND_RI":
            found_with_ri += 1
            sys.stdout.write("R")
            success = True
            break
        elif res == "NO_GC" or res == "NO_RI_COLS":
            found_no_ri += 1
            sys.stdout.write("-")
            success = True
            break
        time.sleep(0.5)
        
    if not success:
        not_found += 1
        sys.stdout.write("N")
        
    sys.stdout.flush()
    time.sleep(0.5)

print("\n\n--- Final Results ---")
print(f"Total checked: {sample_size}")
print(f"Successfully found with RI data: {found_with_ri}")
print(f"Found in NIST but no GC/RI data: {found_no_ri}")
print(f"Not found in NIST (or invalid CAS/Name): {not_found}")
