import sys
import os
import numpy as np

try:
    from gcms_loader import GCMSLoader
    from deconvolution import Deconvoluter

    print("Loading test file...")
    cdf_file = "linda_nt080-b_5.CDF"
    loader = GCMSLoader(cdf_file)
    loader.load()
    
    print("Compressing...")
    loader.compress(target_scans=15000)
    
    print("Cleaning...")
    loader.apply_spectral_cleaning(1.0)
    
    print("Deconvoluting...")
    dec = Deconvoluter(loader.compressed_matrix[:1000, :], loader.retention_times[:1000], loader.mz_axis)
    # We only process the first 1000 scans to be quick
    peaks, df = dec.deconvolute(variance_threshold=1.0, noise_offset=1.0, minimum_area_threshold=100.0)
    
    print(f"Success! Found {len(peaks)} peaks.")
    if len(peaks) > 0:
        print(df.head())
        
except Exception as e:
    import traceback
    traceback.print_exc()
    sys.exit(1)
