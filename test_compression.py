import os
import sys
import numpy as np
import matplotlib.pyplot as plt
import netCDF4 as nc

sys.path.append(os.path.abspath("."))
from gcms_loader import GCMSLoader

file_path = "TestData/linda_nt022-b_3.CDF"
if not os.path.exists(file_path):
    print(f"File {file_path} not found.")
    sys.exit(1)

# 1. Load data and setup views
loader = GCMSLoader(file_path)
loader.load()

# Time slice details
target_rt = 4.4 * 60
min_rt = target_rt - 30
max_rt = target_rt + 30

# Original Slice
mask = (loader.original_retention_times >= min_rt) & (loader.original_retention_times <= max_rt)
orig_rt = loader.original_retention_times[mask]
orig_tic = loader.original_tic[mask]

# Pipeline Step 1: Compression
loader.compress(15000)
mask_comp = (loader.retention_times >= min_rt) & (loader.retention_times <= max_rt)
comp_rt = loader.retention_times[mask_comp]
comp_tic = loader.tic[mask_comp]

# Pipeline Step 2: Electric Noise Reduction (Savitzky-Golay, window=15)
loader.apply_noise_reduction(window_size=15)
mask_smooth = (loader.retention_times >= min_rt) & (loader.retention_times <= max_rt)
smooth_rt = loader.retention_times[mask_smooth]
smooth_tic = loader.tic[mask_smooth]

# Pipeline Step 3: Column Bleed Correction (window=31)
loader.apply_column_bleed_correction(window_size=31)
mask_bleed = (loader.retention_times >= min_rt) & (loader.retention_times <= max_rt)
bleed_rt = loader.retention_times[mask_bleed]
bleed_tic = loader.tic[mask_bleed]

# Pipeline Step 4: Spectral Cleaning (1.0%)
loader.apply_spectral_cleaning(cutoff_percentage=1.0)
mask_clean = (loader.retention_times >= min_rt) & (loader.retention_times <= max_rt)
clean_rt = loader.retention_times[mask_clean]
clean_tic = loader.tic[mask_clean]

# 2. Plotting
fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 10))

# Top Plot: Sequence of processing (Scale everything to roughly original intensity for easy viewing)
ax1.plot(orig_rt/60, orig_tic, label='1. Original TIC', color='black', alpha=0.3)
ax1.plot(comp_rt/60, comp_tic/np.max(comp_tic)*np.max(orig_tic), label='2. Compressed', color='blue', alpha=0.5)
ax1.plot(smooth_rt/60, smooth_tic/np.max(smooth_tic)*np.max(orig_tic), label='3. Smoothed (w=15)', color='orange', alpha=0.8, marker='.')
ax1.plot(bleed_rt/60, bleed_tic/np.max(bleed_tic)*np.max(orig_tic), label='4. Bleed Corrected (w=31)', color='red', marker='x')
ax1.set_xlim(4.35, 4.45)
ax1.legend()
ax1.set_title("Full Pipeline View - Scaled Intensities")

# Bottom Plot: The actual problem in the app uses the FINAL TIC
ax2.plot(orig_rt/60, orig_tic, label='Original TIC', color='black', alpha=0.5)
ax2.plot(clean_rt/60, clean_tic, label='Final Output TIC', color='darkgreen', marker='o')
ax2.set_xlim(4.35, 4.45)
ax2.legend()
ax2.set_title("Original vs Final Output")

plt.tight_layout()
plt.savefig('test_pipeline_plot.png')
print("Saved plot to test_pipeline_plot.png")
loader.close()
