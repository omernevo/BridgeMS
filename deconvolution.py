import numpy as np
import pandas as pd
from scipy.signal import find_peaks, peak_widths
from pymcr.mcr import McrAR
from pymcr.regressors import OLS
from pymcr.constraints import ConstraintNonneg, Constraint, ConstraintNorm
import logging

# Silence pymcr INFO/DEBUG logs
logging.getLogger('pymcr').setLevel(logging.ERROR)

class ConstraintUnimod(Constraint):
    """
    Custom Unimodality Constraint for PyMCR.
    Forces each column to have a single maximum, monotonically increasing before and decreasing after.
    """
    def __init__(self, copy=False):
        super(ConstraintUnimod, self).__init__()
        self.copy = copy

    def transform(self, A):
        if self.copy:
            A = A.copy()
        n_rows, n_cols = A.shape
        for j in range(n_cols):
            profile = A[:, j]
            max_idx = np.argmax(profile)
            # Force monotonically increasing before max
            for i in range(max_idx - 1, -1, -1):
                if profile[i] > profile[i+1]:
                    profile[i] = profile[i+1]
            # Force monotonically decreasing after max
            for i in range(max_idx + 1, n_rows):
                if profile[i] > profile[i-1]:
                    profile[i] = profile[i-1]
            A[:, j] = profile
        return A


class Deconvoluter:
    def __init__(self, data_matrix, retention_times, mz_axis):
        """
        data_matrix: 2D numpy array (scans x ions)
        retention_times: 1D array of retention times
        mz_axis: 1D array of m/z values corresponding to columns of data_matrix
        """
        self.data_matrix = data_matrix
        self.retention_times = retention_times
        self.mz_axis = mz_axis
        self.n_scans, self.n_mz = data_matrix.shape
        self.peaks = []
        self.tic = np.sum(self.data_matrix, axis=1)
        
    def segment_chromatogram(self, window_expansion=15, prominence_factor=0.01):
        """
        Calculates the 1D TIC and identifies Regions of Interest (ROIs).
        """
        # Peak detection on TIC
        prominence = np.max(self.tic) * prominence_factor
        peaks, _ = find_peaks(self.tic, prominence=prominence)
        
        # Calculate region widths
        widths, width_heights, left_ips, right_ips = peak_widths(self.tic, peaks, rel_height=0.95)
        
        rois = []
        for l, r in zip(left_ips, right_ips):
            start = max(0, int(np.floor(l)) - window_expansion)
            end = min(self.n_scans, int(np.ceil(r)) + window_expansion)
            rois.append([start, end])
            
        if not rois:
            return []
            
        # Merge overlapping ROIs
        rois.sort(key=lambda x: x[0])
        merged_rois = [rois[0]]
        for current_start, current_end in rois[1:]:
            last_start, last_end = merged_rois[-1]
            if current_start <= last_end:  # Overlap found
                merged_rois[-1] = [last_start, max(last_end, current_end)]
            else:
                merged_rois.append([current_start, current_end])
                
        return merged_rois

    def estimate_rank(self, roi_matrix, variance_threshold):
        """
        Determines the number of underlying chemical components (K) using SVD.
        """
        if roi_matrix.shape[0] < 2:
            return 1
            
        # Perform SVD
        # Centralizing the matrix is optional for rank estimation, but typically we do SVD on raw D
        U, S, Vt = np.linalg.svd(roi_matrix, full_matrices=False)
        
        # Calculate explained variance ratio
        explained_variance = (S ** 2) / np.sum(S ** 2) * 100
        
        # Count singular values exceeding threshold
        k = np.sum(explained_variance > variance_threshold)
        return max(1, k) # Ensure at least 1 component

    def simplisma(self, d, k, noise_offset=1.0):
        """
        Generates the initial guess for pure mass spectra (S^T) based on SIMPLISMA.
        Selects k pure variables and returns their corresponding mass spectra.
        """
        n_scans_roi, n_mz_roi = d.shape
        if k <= 0: return np.array([])
        if k == 1:
            row = np.mean(d, axis=0).reshape(1, -1)
            norm = np.sum(row)
            return row / norm if norm > 0 else row
            
        col_means = np.mean(d, axis=0)
        col_stds = np.std(d, axis=0)
        
        purity = col_stds / (col_means + noise_offset + 1e-8)
        pure_vars = []
        w = np.ones(n_mz_roi)
        
        for _ in range(k):
            # Modified purity
            mod_purity = purity * w
            idx = np.argmax(mod_purity)
            pure_vars.append(idx)
            
            # Select profile of chosen pure variable
            selected_profile = d[:, idx]
            norm = np.linalg.norm(selected_profile)
            if norm > 0:
                selected_profile = selected_profile / norm
                
            # Project out the selected profile's correlation to reduce weight of correlated variables
            projection = np.dot(selected_profile, d)
            norm_d = np.linalg.norm(d, axis=0) + 1e-8
            corr = projection / norm_d
            
            # Reduce weight for variables Highly correlated with chosen one
            w = w * (1 - corr**2)
            w[w < 0] = 0
            
        # Form initial ST by taking the mass spectrum at the scan where each pure variable is maximized
        initial_ST = np.zeros((k, n_mz_roi))
        for i, idx in enumerate(pure_vars):
            max_scan = np.argmax(d[:, idx])
            row = d[max_scan, :]
            norm = np.sum(row)
            initial_ST[i, :] = row / norm if norm > 0 else row
            
        return initial_ST

    def run_mcr_als(self, d, initial_ST):
        """
        Sets up and runs MCR-ALS loop using pymcr.
        """
        # Ensure float64 for PyMCR in-place math
        d = d.astype(np.float64)
        initial_ST = initial_ST.astype(np.float64)
        
        # Set constraints (Non-negativity for both, Unimodality for C, Norm for ST)
        mcrar = McrAR(
            c_regr=OLS(),
            st_regr=OLS(),
            c_constraints=[ConstraintNonneg(), ConstraintUnimod()],
            st_constraints=[ConstraintNonneg(), ConstraintNorm(axis=1)],
            max_iter=50,
            tol_increase=10.0 # Allow some residual increases to avoid early stopping
        )
        try:
            mcrar.fit(d, ST=initial_ST)
            return mcrar.C_opt_, mcrar.ST_opt_
        except Exception as e:
            print(f"MCR-ALS Optimization failed: {e}")
            return None, None

    def deconvolute(self, variance_threshold=1.0, noise_offset=1.0, minimum_area_threshold=100.0, prominence_factor=0.001):
        """
        Executes the full deconvolution pipeline on all segments.
        Returns a pandas DataFrame of results and populates self.peaks.
        """
        rois = self.segment_chromatogram(prominence_factor=prominence_factor)
        results = []
        peak_id = 1
        
        for start, end in rois:
            try:
                roi_matrix = self.data_matrix[start:end, :]
                if roi_matrix.shape[0] < 5:
                    continue
                    
                k = self.estimate_rank(roi_matrix, variance_threshold)
                initial_ST = self.simplisma(roi_matrix, k, noise_offset)
                
                if initial_ST is None or initial_ST.shape[0] == 0:
                    continue
                    
                C, ST = self.run_mcr_als(roi_matrix, initial_ST)
                
                if C is not None and ST is not None:
                    # Post-processing constraints & thresholding
                    for i in range(k):
                        c_profile = C[:, i]
                        s_profile = ST[i, :]
                        
                        area = np.sum(c_profile)
                        if area >= minimum_area_threshold:
                            local_max_idx = np.argmax(c_profile)
                            global_max_idx = start + local_max_idx
                            rt = self.retention_times[global_max_idx]
                            
                            # Pack global arrays to return for plotting
                            global_c_profile = np.zeros(self.n_scans)
                            global_c_profile[start:end] = c_profile
                            
                            results.append({
                                'Peak_ID': f"Peak_{peak_id}",
                                'RT': rt,
                                'Area': area,
                                'Scan_Index': global_max_idx,
                                'Profile': global_c_profile,
                                'Spectrum': s_profile
                            })
                            peak_id += 1
            except Exception as e:
                # Log error and skip this ROI
                print(f"Error processing ROI {start}-{end}: {e}")
                continue
                        
        self.peaks = results
        
        # Build summary dataframe
        df_summary = pd.DataFrame([{
            'Peak_ID': p['Peak_ID'], 
            'RT': p['RT'], 
            'Area': p['Area'],
            'Scan_Index': p['Scan_Index']
        } for p in results])
        
        return self.peaks, df_summary
