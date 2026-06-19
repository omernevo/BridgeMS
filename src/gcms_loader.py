import numpy as np
import netCDF4 as nc
import matplotlib.pyplot as plt
import os
from scipy.signal import savgol_filter
from scipy.ndimage import minimum_filter1d

class CDFLoader:
    def __init__(self, file_path):
        self.file_path = file_path
        self.dataset = None
        self.tic = None
        self.retention_times = None
        self.n_scans = 0
        
        # Compressed Data
        self.is_compressed = False
        self.compressed_matrix = None # (n_bins, n_mz)
        self.mz_axis = None # m/z values corresponding to columns
        self.original_n_scans = 0
        self.original_retention_times = None
        self.original_tic = None

    def load(self):
        """Loads the CDF file and extracts basic metadata."""
        if not os.path.exists(self.file_path):
            raise FileNotFoundError(f"File not found: {self.file_path}")
        
        try:
            self.dataset = nc.Dataset(self.file_path, 'r')
            # Extract common variables in AndI/NetCDF GC-MS files
            # Note: Variable names might vary, common ones are 'scan_acquisition_time', 'total_intensity'
            self._extract_tic_data()
            self._extract_tic_data()
            self._extract_tic_data()
            self.n_scans = len(self.retention_times)
            self.original_n_scans = self.n_scans
            
            # Store original full data references for restoration/re-processing
            self.original_retention_times = self.retention_times
            self.original_tic = self.tic
            
            print(f"Loaded {self.file_path} successfully. Scans: {self.n_scans}")
        except Exception as e:
            print(f"Error loading file: {e}")
            raise e

    def _extract_tic_data(self):
        """Extracts Retention Time and Total Intensity variables."""
        # Common variable names for retention time
        if 'scan_acquisition_time' in self.dataset.variables:
            self.retention_times = self.dataset.variables['scan_acquisition_time'][:]
        elif 'scan_time' in self.dataset.variables:  # Fallback
             self.retention_times = self.dataset.variables['scan_time'][:]
        else:
            raise ValueError("Could not find retention time variable (scan_acquisition_time)")

        # Common variable names for Total Intensity
        if 'total_intensity' in self.dataset.variables:
            self.tic = self.dataset.variables['total_intensity'][:]
        elif 'tic' in self.dataset.variables:
             self.tic = self.dataset.variables['tic'][:]
        else:
            # Fallback: Compute sum of intensities if TIC not pre-calculated?
            # Usually TIC is present. If not, we might need to sum 'intensity_values' per scan
            print("Warning: 'total_intensity' not found. Attempting scan summation...")
            # This would be more complex as data is often stored in sparse arrays
            pass
            
    def compress(self, target_scans, min_rt=None, max_rt=None):
        """
        Compresses and filters the chromatogram.
        - target_scans: Roughly, the desired number of scans after compression.
        - min_rt: Minimum retention time (in seconds) to keep.
        - max_rt: Maximum retention time (in seconds) to keep.
        """
        if self.original_n_scans == 0:
            return

        # Always start from original data references
        # Calculate scan range based on RT cutoffs
        start_scan = 0
        end_scan = self.original_n_scans
        
        if min_rt is not None:
             # Find first scan >= min_rt
             # Assuming sorted RT
             idx = np.searchsorted(self.original_retention_times, min_rt, side='left')
             start_scan = max(start_scan, idx)
             
        if max_rt is not None:
             # Find first scan > max_rt (so we exclude it)
             idx = np.searchsorted(self.original_retention_times, max_rt, side='right')
             end_scan = min(end_scan, idx)
             
        if start_scan >= end_scan:
             print("Warning: Cutoff range resulted in empty selection.")
             # Reset to empty or handle gracefully? 
             # Let's just return empty results
             self.n_scans = 0
             self.retention_times = np.array([])
             self.tic = np.array([])
             self.is_compressed = True
             self.compressed_matrix = None
             return

        effective_n_scans = end_scan - start_scan
        print(f"Processing range: Scans {start_scan}-{end_scan} ({effective_n_scans} scans)")

        # Calculate bin size based on EFFECTIVE scans
        # We want roughly 'target_scans' bins for the VISIBLE portion
        # Or should target_scans apply to the WHOLE file? Usually "resolution" is relative to view.
        # But if user says "15000", they usually mean "I want 15000 points on screen".
        
        if target_scans >= effective_n_scans:
            # No compression needed for this subset, just slicing.
            # But we must populate 'compressed_matrix' structure or fallback to non-compressed behavior?
            # Our get_spectrum checks is_compressed.
            # Let's just treat bin_size=1
            bin_size = 1
        else:
            bin_size = int(np.ceil(effective_n_scans / target_scans))
            
        if bin_size < 1: bin_size = 1
            
        print(f"Compressing subset: Subset {effective_n_scans}, Target {target_scans}, Bin Size {bin_size}")

        n_bins = int(np.ceil(effective_n_scans / bin_size))
        
        # Prepare storage for compressed data
        
        # Optimization: Read ENTIRE arrays into memory once? 
        # Or read just the subset?
        # Subset might still be large.
        # Let's assume we read the subset of mass/intensity values corresponding to start_scan/end_scan
        
        scan_indices = self.dataset.variables['scan_index'][:]
        total_points_in_file = self.dataset.variables['mass_values'].shape[0] # To know max index
        
        p_start_file = scan_indices[start_scan]
        if end_scan < len(scan_indices):
             p_end_file = scan_indices[end_scan]
        else:
             p_end_file = total_points_in_file
             
        print(f"Reading subset data {p_start_file}-{p_end_file}...")
        
        # Check if range is valid
        if p_end_file <= p_start_file:
             # Empty
             self.n_scans = 0
             return

        all_masses = self.dataset.variables['mass_values'][p_start_file:p_end_file]
        all_intensities = self.dataset.variables['intensity_values'][p_start_file:p_end_file]
        
        # Determine local m/z range for this subset
        if len(all_masses) > 0:
            global_min = int(np.floor(np.min(all_masses)))
            global_max = int(np.ceil(np.max(all_masses)))
        else:
             global_min, global_max = 0, 1000
             
        self.mz_axis = np.arange(global_min, global_max + 1)
        n_mz = len(self.mz_axis)
        
        new_matrix = np.zeros((n_bins, n_mz), dtype=np.float32)
        new_rt = np.zeros(n_bins, dtype=np.float32)
        new_tic = np.zeros(n_bins, dtype=np.float32)
        
        # Since we sliced the huge arrays, our 'scan_indices' need to be adjusted relative to p_start_file!
        # The 'scan_indices' array contains absolute file positions.
        # We need to process 'effective_n_scans'. 
        
        # Scan 'i' in the subset (0 to effective_n_scans-1) corresponds to 'start_scan + i' in file.
        # Its data starts at 'scan_indices[start_scan + i]'.
        # Since 'all_masses' starts at 'scan_indices[start_scan]', the RELATIVE offset is:
        # relative_start = scan_indices[start_scan + i] - scan_indices[start_scan]
        
        subset_scan_indices = scan_indices[start_scan : end_scan + 1] # +1 to get the end boundary for the last scan
        # Handle case where end_scan is last scan
        if len(subset_scan_indices) < effective_n_scans + 1:
             # We need to append the total_points equivalent
             subset_scan_indices = np.append(subset_scan_indices, total_points_in_file)
             
        # Offset to 0
        base_offset = subset_scan_indices[0]
        subset_scan_indices = subset_scan_indices - base_offset

        # Iterate through bins
        for b_idx in range(n_bins):
            # Range relative to the SUBSET
            rel_start_scan = b_idx * bin_size
            rel_end_scan = min((b_idx + 1) * bin_size, effective_n_scans)
            
            # Aggregate RT: Average
            # Map back to original RTs
            abs_start_scan = start_scan + rel_start_scan
            abs_end_scan = start_scan + rel_end_scan
            
            rts = self.original_retention_times[abs_start_scan:abs_end_scan]     
            new_rt[b_idx] = np.mean(rts) if len(rts) > 0 else 0
            
            # Aggregate Spectra: Sum
            # Using subset arrays and subset indices
            p_start = subset_scan_indices[rel_start_scan]
            # specific logic for last scan in bin
            if rel_end_scan < len(subset_scan_indices):
                 p_end = subset_scan_indices[rel_end_scan]
            else:
                 p_end = len(all_masses) # Should match
            
            if p_end > p_start:
                 mz_block = all_masses[p_start:p_end]
                 int_block = all_intensities[p_start:p_end]
                 
                 # Binning
                 # We simply sum intensities for matching rounded m/z
                 # Fast way: bincount
                 # Offset mz to 0-based index
                 mz_indices = np.round(mz_block).astype(int) - global_min
                 
                 # Filter valid indices just in case
                 mask = (mz_indices >= 0) & (mz_indices < n_mz)
                 if np.any(mask):
                     mz_indices = mz_indices[mask]
                     int_block = int_block[mask]
                     
                     sums = np.bincount(mz_indices, weights=int_block, minlength=n_mz)
                     new_matrix[b_idx, :] = sums
            
            # Calculate new TIC for this bin (sum of the binned spectrum)
            new_tic[b_idx] = np.sum(new_matrix[b_idx, :])

        # Store results
        self.retention_times = new_rt
        self.tic = new_tic
        self.compressed_matrix = new_matrix
        self.n_scans = n_bins
        self.is_compressed = True
        print(f"Compressed to {self.n_scans} bins.")

    def apply_noise_reduction(self, window_size, poly_order=2):
        """
        Applies Savitzky-Golay smoothing to the COMPRESSED data.
        - window_size: The length of the filter window (must be odd).
        - poly_order: The order of the polynomial used to fit the samples.
        """
        if not self.is_compressed or self.compressed_matrix is None:
             print("Warning: Noise reduction requested but data is not compressed/loaded.")
             return

        n_scans, n_mz = self.compressed_matrix.shape
        
        # Ensure window_size is odd and within bounds
        if window_size % 2 == 0:
            window_size += 1
            
        if window_size > n_scans:
            # If window is larger than data, cap it to largest odd number < n_scans
            window_size = n_scans if n_scans % 2 != 0 else n_scans - 1
            
        if window_size < 3:
             print(f"Window size {window_size} too small for smoothing. Skipping.")
             return
             
        print(f"Applying Savitzky-Golay smoothing (window={window_size}, poly={poly_order})...")
        
        # Apply filter to each m/z channel (column)
        # axis=0 means we filter along the time dimension (scans)
        
        try:
            # Using scipy's savgol_filter which is vectorized
            # matrix is (n_scans, n_mz)
            smoothed_matrix = savgol_filter(self.compressed_matrix, window_length=window_size, polyorder=poly_order, axis=0)
            
            # Ensure non-negative results (smoothing can introduce negative artefacts)
            smoothed_matrix[smoothed_matrix < 0] = 0
            
            self.compressed_matrix = smoothed_matrix
            
            # Re-calculate TIC from smoothed data
            self.tic = np.sum(self.compressed_matrix, axis=1)
            
            print("Smoothing complete.")
            
        except Exception as e:
            print(f"Error during smoothing: {e}")

    def apply_column_bleed_correction(self, window_size):
        """
        Applies a rolling minimum subtraction to correct baseline/column bleed.
        - window_size: The window size for the minimum filter (in scans).
        """
        if not self.is_compressed or self.compressed_matrix is None:
             print("Warning: Bleed correction requested but data is not compressed/loaded.")
             return

        if window_size < 1:
            return
            
        print(f"Applying Column Bleed Correction (window={window_size})...")
        
        try:
            # Calculate baseline using a minimum filter, but specifically protected from gouging
            # into peaks by following it with a maximum filter (morphological opening/erosion-dilation).
            # This creates a "rolling minimum floor" that doesn't plunge back up the sides of peaks
            # as aggressively as a raw minimum filter.
            from scipy.ndimage import minimum_filter1d, maximum_filter1d
            
            # 1. Minimum filter to find local minimums (tends to widen valleys)
            local_min = minimum_filter1d(self.compressed_matrix, size=int(window_size), axis=0, mode='nearest')
            
            # 2. Maximum filter to restore the baseline width without climbing back up the peak
            # We use the same window size. This effectively forms a Morphological Opening 
            # (erosion followed by dilation) which estimates a smooth, non-gouging baseline.
            baseline = maximum_filter1d(local_min, size=int(window_size), axis=0, mode='nearest')
            
            # Subtract baseline
            corrected_matrix = self.compressed_matrix - baseline
            
            # Ensure non-negative (should be non-negative by definition if baseline <= val, but float errors)
            corrected_matrix[corrected_matrix < 0] = 0
            
            self.compressed_matrix = corrected_matrix
            
            # Re-calculate TIC from corrected data
            self.tic = np.sum(self.compressed_matrix, axis=1)
            
            print("Bleed correction complete.")
            
        except Exception as e:
            print(f"Error during bleed correction: {e}")

    def apply_spectral_cleaning(self, cutoff_percentage):
        """
        Sets small ion intensities to 0 based on a percentage of the max intensity PER SCAN.
        - cutoff_percentage: Threshold as a percentage (0-100) of the scan's max intensity.
        """
        if not self.is_compressed or self.compressed_matrix is None:
             print("Warning: Spectral cleaning requested but data is not compressed/loaded.")
             return

        if cutoff_percentage <= 0:
            return

        print(f"Applying Spectral Cleaning (cutoff={cutoff_percentage}%)...")
        
        try:
            # Iterate per scan (row)
            # matrix is (n_scans, n_mz)
            
            # Vectorized approach:
            # 1. Find max per row (scan)
            # keepdims=True to allow broadcasting
            max_intensities = np.max(self.compressed_matrix, axis=1, keepdims=True)
            
            # 2. Calculate threshold per scan
            thresholds = max_intensities * (cutoff_percentage / 100.0)
            
            # 3. Create mask where intensity < threshold
            mask = self.compressed_matrix < thresholds
            
            # 4. Apply mask (set to 0)
            # We modify in place
            self.compressed_matrix[mask] = 0
            
            # Re-calculate TIC
            self.tic = np.sum(self.compressed_matrix, axis=1)
            
            print("Spectral cleaning complete.")
            
        except Exception as e:
            print(f"Error during spectral cleaning: {e}")

    def apply_common_contaminants_removal(self):
        """
        Removes specific m/z columns that correspond to common contaminants.
        Contaminants: 18 (H2O), 28 (N2), 32 (O2), 40 (Ar), 44 (CO2).
        """
        if not self.is_compressed or self.compressed_matrix is None:
             print("Warning: Contaminant removal requested but data is not compressed/loaded.")
             return

        print("Removing common contaminants...")
        
        contaminants = [18, 28, 32, 40, 44]
        
        try:
            # Efficiently zero out columns corresponding to these m/z values
            # We need to find the column index for each m/z
            # self.mz_axis contains the m/z values for each column
            
            # Use np.isin to find indices of contaminants in mz_axis
            mask = np.isin(self.mz_axis, contaminants)
            
            if np.any(mask):
                # Set those columns to 0
                # self.compressed_matrix is (n_scans, n_mz)
                # We want to set columns where mask is True to 0
                self.compressed_matrix[:, mask] = 0
                
                # Re-calculate TIC
                self.tic = np.sum(self.compressed_matrix, axis=1)
                
                print(f"Removed contaminants: {self.mz_axis[mask]}")
            else:
                print("No common contaminants found in current m/z range.")
            
        except Exception as e:
            print(f"Error during contaminant removal: {e}")
            
    def get_tic(self):
        """Returns retention_times, tic."""
        return self.retention_times, self.tic

    def get_spectrum(self, scan_index):
        """
        Extracts mass spectrum for a given scan index.
        Returns: m/z array, intensity array
        """
        if scan_index < 0 or scan_index >= self.n_scans:
            print(f"IndexError: scan_index {scan_index} out of range (0-{self.n_scans})")
            return np.array([]), np.array([])
            
        if self.is_compressed:
             # Return from memory
             if self.compressed_matrix is None:
                 return np.array([]), np.array([])
                 
             intensities = self.compressed_matrix[scan_index, :]
             # Filter zeros to sparsify output
             mask = intensities > 0
             return self.mz_axis[mask], intensities[mask]
        
        # ... Original logic below ...
            
        # Handling the specific storage of NetCDF for mass specs
        # Often variables are: 'mass_values', 'intensity_values', 'scan_index'
        # 'scan_index' variable often points to the start index in the mass/intensity arrays
        
        # Optimization: Do NOT read the entire array every time
        # Access the NetCDF variable directly with slicing
        
        # We need scan_index_var to be cached
        if not hasattr(self, '_scan_indices_cache'):
             self._scan_indices_cache = self.dataset.variables['scan_index'][:]
             
        start_idx = self._scan_indices_cache[scan_index]
        
        # Determine end index
        if scan_index == self.n_scans - 1:
            end_idx = self.dataset.variables['mass_values'].shape[0]
        else:
            end_idx = self._scan_indices_cache[scan_index + 1]
            
        # Read only the slice from disk/file
        # This is much faster for large files
        mass_values = self.dataset.variables['mass_values'][start_idx:end_idx]
        intensity_values = self.dataset.variables['intensity_values'][start_idx:end_idx]
            
        return mass_values, intensity_values

    def close(self):
        if self.dataset:
            self.dataset.close()

class XMLLoader(CDFLoader):
    def __init__(self, file_path):
        super().__init__(file_path)
        self.reader = None
        self.scans_meta = [] # (scan_id)

    def load(self):
        """Loads the XML file and extracts basic metadata."""
        if not os.path.exists(self.file_path):
            raise FileNotFoundError(f"File not found: {self.file_path}")
        
        ext = self.file_path.lower()
        try:
            if ext.endswith('.mzxml') or ext.endswith('.xml'):
                from pyteomics import mzxml
                self.reader = mzxml.read(self.file_path)
            elif ext.endswith('.mzml'):
                from pyteomics import mzml
                self.reader = mzml.read(self.file_path)
            else:
                raise ValueError(f"Unsupported XML format: {ext}")

            rts = []
            tics = []
            self.scans_meta = []
            
            for scan in self.reader:
                rt_sec = 0.0
                if ext.endswith('.mzxml') or ext.endswith('.xml'):
                    rt = scan.get('retentionTime', 0)
                    rt_sec = float(rt) * 60.0
                    tic = scan.get('totIonCurrent', 0)
                elif ext.endswith('.mzml'):
                    scan_list = scan.get('scanList', {}).get('scan', [{}])[0]
                    rt = scan_list.get('scan start time', 0)
                    
                    if hasattr(rt, 'unit_info') and 'minute' in str(rt.unit_info):
                        rt_sec = float(rt) * 60.0
                    else:
                        rt_sec = float(rt) # Assume seconds if not minutes
                    
                    tic = scan.get('total ion current', 0)
                
                rts.append(rt_sec)
                tics.append(tic)
                self.scans_meta.append(scan['id'])
                
            self.retention_times = np.array(rts, dtype=np.float32)
            self.tic = np.array(tics, dtype=np.float32)
            self.n_scans = len(self.retention_times)
            self.original_n_scans = self.n_scans
            self.original_retention_times = self.retention_times
            self.original_tic = self.tic
            
            self.reader.reset()
            
            print(f"Loaded {self.file_path} successfully. Scans: {self.n_scans}")
        except Exception as e:
            print(f"Error loading file: {e}")
            raise e

    def compress(self, target_scans, min_rt=None, max_rt=None):
        if self.original_n_scans == 0:
            return

        start_scan = 0
        end_scan = self.original_n_scans
        
        if min_rt is not None:
             idx = np.searchsorted(self.original_retention_times, min_rt, side='left')
             start_scan = max(start_scan, idx)
             
        if max_rt is not None:
             idx = np.searchsorted(self.original_retention_times, max_rt, side='right')
             end_scan = min(end_scan, idx)
             
        if start_scan >= end_scan:
             self.n_scans = 0
             self.retention_times = np.array([])
             self.tic = np.array([])
             self.is_compressed = True
             self.compressed_matrix = None
             return

        effective_n_scans = end_scan - start_scan
        print(f"Processing range: Scans {start_scan}-{end_scan} ({effective_n_scans} scans)")

        if target_scans >= effective_n_scans:
            bin_size = 1
        else:
            bin_size = int(np.ceil(effective_n_scans / target_scans))
            
        if bin_size < 1: bin_size = 1

        n_bins = int(np.ceil(effective_n_scans / bin_size))
        
        global_min, global_max = 0, 1000 
        self.mz_axis = np.arange(global_min, global_max + 1)
        n_mz = len(self.mz_axis)
        
        new_matrix = np.zeros((n_bins, n_mz), dtype=np.float32)
        new_rt = np.zeros(n_bins, dtype=np.float32)
        new_tic = np.zeros(n_bins, dtype=np.float32)

        for b_idx in range(n_bins):
            rel_start = b_idx * bin_size
            rel_end = min((b_idx + 1) * bin_size, effective_n_scans)
            
            abs_start = start_scan + rel_start
            abs_end = start_scan + rel_end
            
            rts = self.original_retention_times[abs_start:abs_end]
            new_rt[b_idx] = np.mean(rts) if len(rts) > 0 else 0
            
            for scan_idx in range(abs_start, abs_end):
                scan_id = self.scans_meta[scan_idx]
                scan = self.reader.get_by_id(scan_id)
                mzs = scan.get('m/z array', np.array([]))
                ints = scan.get('intensity array', np.array([]))
                
                if len(mzs) > 0:
                    mask = (mzs >= global_min) & (mzs <= global_max)
                    mzs = mzs[mask]
                    ints = ints[mask]
                    
                    mz_indices = np.round(mzs).astype(int) - global_min
                    
                    if len(mz_indices) > 0:
                        sums = np.bincount(mz_indices, weights=ints, minlength=n_mz)
                        new_matrix[b_idx, :] += sums[:n_mz]
                        
            new_tic[b_idx] = np.sum(new_matrix[b_idx, :])
            
        self.retention_times = new_rt
        self.tic = new_tic
        self.compressed_matrix = new_matrix
        self.n_scans = n_bins
        self.is_compressed = True
        print(f"Compressed to {self.n_scans} bins.")

    def get_spectrum(self, scan_index):
        if scan_index < 0 or scan_index >= self.n_scans:
            return np.array([]), np.array([])
            
        if self.is_compressed:
             if self.compressed_matrix is None:
                 return np.array([]), np.array([])
             intensities = self.compressed_matrix[scan_index, :]
             mask = intensities > 0
             return self.mz_axis[mask], intensities[mask]
        
        scan_id = self.scans_meta[scan_index]
        scan = self.reader.get_by_id(scan_id)
        mzs = scan.get('m/z array', np.array([]))
        ints = scan.get('intensity array', np.array([]))
        return mzs, ints

    def close(self):
        if self.reader:
            try:
                self.reader.close()
            except:
                pass

def get_loader(file_path):
    ext = file_path.lower()
    if ext.endswith('.mzxml') or ext.endswith('.mzml') or ext.endswith('.xml'):
        return XMLLoader(file_path)
    else:
        return CDFLoader(file_path)

if __name__ == "__main__":
    # Test with the provided file
    cdf_file = "linda_nt080-b_5.CDF"
    
    if os.path.exists(cdf_file):
        loader = get_loader(cdf_file)
        loader.load()
        
        rt, tic = loader.get_tic()
        print(f"Values: RT range {np.min(rt):.2f}-{np.max(rt):.2f}, TIC max {np.max(tic)}")
        
        # Get a spectrum from the middle
        mid_scan = len(rt) // 2
        mz, intensity = loader.get_spectrum(mid_scan)
        print(f"Scan {mid_scan} at {rt[mid_scan]:.2f}s: {len(mz)} peaks")
        
        loader.close()
    else:
        print(f"File {cdf_file} not found locally.")
