import numpy as np
import matplotlib.pyplot as plt
from gcms_loader import GCMSLoader
import os

def find_major_peaks(mz, intensity, threshold=1.0, distance=10.0):
    """
    Identifies top peaks in groupings.
    (Copied from app.py for standalone testing)
    """
    peak_mz = []
    peak_int = []
    peak_labels = []
    
    # 1. Filter by threshold
    mask = intensity > threshold
    if not np.any(mask):
        return peak_mz, peak_int, peak_labels

    # Get indices of candidate peaks and their values
    candidate_indices = np.where(mask)[0]
    candidate_mz = mz[candidate_indices]
    candidate_int = intensity[candidate_indices]
    
    # Sort candidates by intensity (descending)
    sorted_order = np.argsort(candidate_int)[::-1]
    sorted_indices = candidate_indices[sorted_order]
    
    taken_mask = np.zeros(len(mz), dtype=bool)
    
    for idx in sorted_indices:
        if taken_mask[idx]:
            continue
            
        current_mz = mz[idx]
        current_int = intensity[idx]
        
        # Add to results
        peak_mz.append(current_mz)
        peak_int.append(current_int)
        peak_labels.append(f"{current_mz:.0f}") 
        
        # Mark neighbors as taken
        neighbor_mask = (np.abs(mz - current_mz) < distance)
        taken_mask[neighbor_mask] = True
        
    return peak_mz, peak_int, peak_labels

def main():
    cdf_file = r"c:\GIT projects\ChEvE\linda_nt080-b_5.CDF"
    print(f"Testing with file: {cdf_file}")
    
    if not os.path.exists(cdf_file):
        print("Error: File not found!")
        return

    try:
        # 1. Load File
        print("Loading file...")
        loader = GCMSLoader(cdf_file)
        loader.load()
        print("File loaded successfully.")

        # 2. Get TIC
        print("Extracting TIC...")
        rt, tic = loader.get_tic()
        rt = rt / 60.0 # Convert to minutes
        print(f"TIC extracted. {len(rt)} scans. RT range: {rt[0]:.2f} - {rt[-1]:.2f} min.")

        # 3. Find max intensity scan
        max_scan_idx = np.argmax(tic)
        print(f"Max intensity at scan {max_scan_idx} (RT: {rt[max_scan_idx]:.2f} min)")

        # 4. Get Spectrum for max scan
        print(f"Getting spectrum for scan {max_scan_idx}...")
        mz, intensity = loader.get_spectrum(max_scan_idx)
        print(f"Spectrum extracted. {len(mz)} data points.")

        # 5. Normalize Intensity
        max_int = np.max(intensity)
        rel_intensity = (intensity / max_int * 100) if max_int > 0 else intensity

        # 6. Find Peaks
        print("Finding major peaks...")
        p_mz, p_int, p_lbl = find_major_peaks(mz, rel_intensity, threshold=1.0)
        print(f"Found {len(p_mz)} major peaks: {p_lbl[:5]}...")

        # 7. Generate Plot
        print("Generating verification plot...")
        fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 8))
        
        # Plot TIC
        ax1.plot(rt, tic, label='TIC')
        ax1.scatter([rt[max_scan_idx]], [tic[max_scan_idx]], color='red', label='Selected Scan')
        ax1.set_title("Total Ion Chromatogram")
        ax1.set_xlabel("Retention Time (min)")
        ax1.set_ylabel("Intensity")
        ax1.legend()

        # Plot Spectrum
        ax2.bar(mz, rel_intensity, width=0.5, color='royalblue', alpha=0.7, label='Spectrum')
        ax2.scatter(p_mz, p_int, color='red', zorder=5)
        for m, i, l in zip(p_mz, p_int, p_lbl):
            if i > 10: # Only label significant ones to avoid clutter
                ax2.text(m, i, l, ha='center', va='bottom', fontsize=8)
        
        ax2.set_title(f"Mass Spectrum at {rt[max_scan_idx]:.2f} min")
        ax2.set_xlabel("m/z")
        ax2.set_ylabel("Relative Intensity (%)")
        ax2.set_xlim(0, max(mz) + 50)
        
        plt.tight_layout()
        output_file = "test_result.png"
        plt.savefig(output_file)
        print(f"Plot saved to {output_file}")
        
    except Exception as e:
        print(f"Test FAILED with error: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    main()
