import sys
import os
import numpy as np

try:
    from gcms_loader import GCMSLoader
    from deconvolution import Deconvoluter
    import time

    print("Loading test file...")
    cdf_file = "linda_nt080-b_5.CDF"
    loader = GCMSLoader(cdf_file)
    loader.load()
    
    print("Compressing...")
    loader.compress(target_scans=15000)
    
    print("Cleaning...")
    loader.apply_spectral_cleaning(1.0)
    
    print("Deconvoluting (Full File)...")
    t0 = time.time()
    dec = Deconvoluter(loader.compressed_matrix, loader.retention_times, loader.mz_axis)
    peaks, df = dec.deconvolute(variance_threshold=1.0, noise_offset=1.0, minimum_area_threshold=100.0)
    t1 = time.time()
    
    print(f"Success! Found {len(peaks)} peaks in {t1-t0:.2f} seconds.")
    if len(peaks) > 0:
        print(df.head())
        
except Exception as e:
    import traceback
    traceback.print_exc()
    sys.exit(1)
