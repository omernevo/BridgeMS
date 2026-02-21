import gzip
import shutil
import os

in_file = r'c:\GIT projects\ChEvE\MassSpec libraries\inchikey_to_cas_dict.json'
out_file = r'c:\GIT projects\ChEvE\MassSpec libraries\inchikey_to_cas_dict.json.gz'

print("Compressing JSON...")
with open(in_file, 'rb') as f_in:
    with gzip.open(out_file, 'wb') as f_out:
        shutil.copyfileobj(f_in, f_out)

print("Removing original uncompressed JSON...")
os.remove(in_file)

print("Done! File is compressed and ready to be tracked.")
