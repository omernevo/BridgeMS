import numpy as np
import pandas as pd
from gcms_loader import GCMSLoader
from deconvolution import Deconvoluter

cdf_file = "linda_nt080-b_5.CDF"
loader = GCMSLoader(cdf_file)
loader.load()
loader.compress(target_scans=15000)
loader.apply_spectral_cleaning(1.0)

tic = np.sum(loader.compressed_matrix, axis=1)

print(f"Max TIC: {np.max(tic)}")
dec = Deconvoluter(loader.compressed_matrix, loader.retention_times, loader.mz_axis)

# Case 1: Prominence 0.5%
print("\n--- Prominence 0.5%, VarThresh 1.0 ---")
peaks, df = dec.deconvolute(variance_threshold=1.0, prominence_factor=0.005)
print(f"Found {len(peaks)} peaks")

# Case 2: Prominence 0.05%
print("\n--- Prominence 0.05%, VarThresh 1.0 ---")
peaks_low, df_low = dec.deconvolute(variance_threshold=1.0, prominence_factor=0.0005)
print(f"Found {len(peaks_low)} peaks")

# Check if the absolute maximum TIC index is found in both
max_tic_idx = np.argmax(tic)
print(f"Max TIC index is {max_tic_idx} (TIC = {tic[max_tic_idx]})")

found_in_1 = any(abs(p['Scan_Index'] - max_tic_idx) < 10 for p in peaks)
found_in_2 = any(abs(p['Scan_Index'] - max_tic_idx) < 10 for p in peaks_low)
print(f"Max peak found in 0.5%? {found_in_1}")
print(f"Max peak found in 0.05%? {found_in_2}")

# Case 3: Prominence 0.05%, VarThresh 0.1% (more sensitive rank)
print("\n--- Prominence 0.05%, VarThresh 0.1 ---")
peaks_low_var, df_low_var = dec.deconvolute(variance_threshold=0.1, prominence_factor=0.0005)
print(f"Found {len(peaks_low_var)} peaks")
found_in_3 = any(abs(p['Scan_Index'] - max_tic_idx) < 10 for p in peaks_low_var)
print(f"Max peak found in 0.05%, var 0.1? {found_in_3}")
