import numpy as np
import netCDF4 as nc
import matplotlib.pyplot as plt
import os

class GCMSLoader:
    def __init__(self, file_path):
        self.file_path = file_path
        self.dataset = None
        self.tic = None
        self.retention_times = None
        self.n_scans = 0

    def load(self):
        """Loads the CDF file and extracts basic metadata."""
        if not os.path.exists(self.file_path):
            raise FileNotFoundError(f"File not found: {self.file_path}")
        
        try:
            self.dataset = nc.Dataset(self.file_path, 'r')
            # Extract common variables in AndI/NetCDF GC-MS files
            # Note: Variable names might vary, common ones are 'scan_acquisition_time', 'total_intensity'
            self._extract_tic_data()
            self.n_scans = len(self.retention_times)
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
            
    def get_tic(self):
        """Returns retention_times, tic."""
        return self.retention_times, self.tic

    def get_spectrum(self, scan_index):
        """
        Extracts mass spectrum for a given scan index.
        Returns: m/z array, intensity array
        """
        if scan_index < 0 or scan_index >= self.n_scans:
            raise IndexError("Scan index out of range")
            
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

if __name__ == "__main__":
    # Test with the provided file
    cdf_file = "linda_nt080-b_5.CDF"
    
    if os.path.exists(cdf_file):
        loader = GCMSLoader(cdf_file)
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
