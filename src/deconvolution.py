import numpy as np
import pandas as pd
from scipy.signal import find_peaks, peak_widths
from scipy.ndimage import median_filter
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

def estimate_baseline_noise(tic, window_size=50):
    """
    Calculates the bottom-up baseline threshold using Median Absolute Deviation (MAD).
    This is highly robust to outliers (peaks) and finds the true baseline noise floor
    even in crowded chromatograms.
    """
    n_scans = len(tic)
    if n_scans < window_size * 2:
        return np.mean(tic) + 3 * np.std(tic)
        
    # 1. Break TIC into non-overlapping chunks to avoid correlation
    n_chunks = n_scans // window_size
    chunks = np.array_split(tic[:n_chunks*window_size], n_chunks)
    
    # 2. Calculate the median of each chunk
    chunk_medians = np.array([np.median(chunk) for chunk in chunks])
    
    # 3. Find the baseline chunks (the lowest 25% of medians)
    # Using 25% ensures we get enough baseline even in crowded runs, without catching peaks
    p25 = np.percentile(chunk_medians, 25)
    baseline_chunks = [c for c, m in zip(chunks, chunk_medians) if m <= p25]
    
    if not baseline_chunks:
        # Fallback if somehow empty
        baseline_chunks = chunks
        
    # 4. Flatten the baseline chunks into one array
    baseline_signal = np.concatenate(baseline_chunks)
    
    # 5. Calculate robust statistics on the pure baseline
    # Median is robust against rogue spikes
    b_med = np.median(baseline_signal)
    
    # Median Absolute Deviation (MAD) is a robust estimator of standard deviation
    # Standard deviation = 1.4826 * MAD
    mad = np.median(np.abs(baseline_signal - b_med))
    b_std = 1.4826 * mad
    
    # 6. Set threshold at Baseline Median + (X * Baseline StdDev)
    # 5 Sigma is a standard chemometric threshold for "Signal vs Noise"
    threshold = b_med + (5 * b_std)
    
    # Sanity check: ensure threshold isn't pathologically low (e.g. 0) or insanely high
    if threshold <= 0:
        threshold = np.mean(tic) + 3 * np.std(tic) # Fallback to naive stats
        
    return threshold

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
        
    def segment_chromatogram(self, window_expansion=5, baseline_threshold=100000, method='threshold', variance_threshold=1.0):
        """
        Calculates the 1D TIC and identifies Regions of Interest (ROIs) 
        using either a continuous intensity threshold or topological peak detection.
        """
        if method == 'threshold':
            threshold = baseline_threshold
            
            # Boolean array where TIC is above threshold
            is_above = (self.tic > threshold).astype(int)
            
            # Find contiguous regions (where is_above changes)
            padded = np.pad(is_above, (1, 1), mode='constant', constant_values=0)
            diff = np.diff(padded)
            
            starts = np.where(diff == 1)[0]
            ends = np.where(diff == -1)[0]
            
            # 1. Generate Raw Islands, Apply Padding, and Merge Overlaps
            raw_rois = []
            for s, e in zip(starts, ends):
                start = max(0, int(s) - int(window_expansion))
                end = min(self.n_scans, int(e) + int(window_expansion))
                if end > start:
                    raw_rois.append([start, end])
            
            if not raw_rois:
                return []
                
            merged_rois = [raw_rois[0]]
            for current_start, current_end in raw_rois[1:]:
                last_start, last_end = merged_rois[-1]
                if current_start <= last_end:  # Overlap found
                    merged_rois[-1] = [last_start, max(last_end, current_end)]
                else:
                    merged_rois.append([current_start, current_end])

            # 2. True Hybrid Split on the Mega-Blocks
            rois = []
            window_size = 5
            for s, e in merged_rois:
                block_len = e - s
                
                # Minimum length to run EFA is 3 points
                if block_len >= 3:
                     ranks = []
                     
                     # Slide window over the block
                     for i in range(s, e):
                         half_win = window_size // 2
                         win_start = max(s, i - half_win)
                         win_end = min(e, i + half_win + 1)
                         d_win = self.data_matrix[win_start:win_end, :]
                         
                         if d_win.shape[0] < 3:
                             ranks.append(1)
                         else:
                             # SVD rank estimation on the 2D window
                             rank = self.estimate_rank(d_win, variance_threshold, baseline_threshold)
                             ranks.append(rank)
                             
                     ranks = np.array(ranks)
                     
                     # Smooth rank fluctuations to prevent 1-scan artifact splits from static noise
                     ranks = median_filter(ranks, size=3)
                     
                     # 1. Chemical Split Points (SVD Rank Jumps)
                     rank_changes = np.where(np.diff(ranks) != 0)[0]
                     if len(rank_changes) > 0:
                         # Offset by 's' to get global indices, +1 because diff shifted by 1
                         svd_splits = rank_changes + s + 1
                     else:
                         svd_splits = np.array([], dtype=int)
                         
                     # 2. Topological Split Points (1D Valley Finding)
                     block_tic = self.tic[s:e]
                     valleys, _ = find_peaks(-block_tic, prominence=threshold)
                     if len(valleys) > 0:
                         topo_splits = valleys + s
                     else:
                         topo_splits = np.array([], dtype=int)
                         
                     # 3. Merge and Deduplicate Split Points
                     all_splits = np.sort(np.concatenate([svd_splits, topo_splits]))
                     
                     if len(all_splits) > 0:
                         final_splits = []
                         current_split = all_splits[0]
                         merge_tolerance = 3 # Avoid double-cutting identical features
                         
                         for split in all_splits[1:]:
                             if split - current_split <= merge_tolerance:
                                 # Average them and merge
                                 current_split = (current_split + split) // 2
                             else:
                                 final_splits.append(int(current_split))
                                 current_split = split
                         final_splits.append(int(current_split))
                         
                         # 4. Construct Sub-Blocks WITHOUT additional padding 
                         # (Mega-Block is already padded)
                         current_start = s
                         for c in final_splits:
                             end = int(c)
                             if end > current_start:
                                 rois.append([current_start, end])
                             current_start = c 
                         
                         end = int(e)
                         if end > current_start:
                             rois.append([current_start, end])
                             
                         continue # Skip the default single-block append below
                     
                # If no splits found, use the whole padded Mega-Block
                rois.append([s, e])
                
        else: # topological / find_peaks
            prominence = baseline_threshold
            peaks, _ = find_peaks(self.tic, prominence=prominence)
            
            # Calculate region widths
            widths, width_heights, left_ips, right_ips = peak_widths(self.tic, peaks, rel_height=0.95)
            
            rois = []
            for l, r in zip(left_ips, right_ips):
                start = max(0, int(np.floor(l)) - window_expansion)
                end = min(self.n_scans, int(np.ceil(r)) + window_expansion)
                rois.append([start, end])
            
            rois.sort(key=lambda x: x[0])

        if not rois:
            return []
            
        # Merge overlapping ROIs (applies to both methods)
        merged_rois = [rois[0]]
        for current_start, current_end in rois[1:]:
            last_start, last_end = merged_rois[-1]
            if current_start < last_end:  # Overlap found (strict inequality to save valley splits)
                merged_rois[-1] = [last_start, max(last_end, current_end)]
            else:
                merged_rois.append([current_start, current_end])
                
        return merged_rois

    def estimate_rank(self, roi_matrix, variance_threshold, baseline_threshold=0.0):
        """
        Determines the number of underlying chemical components (K) using SVD.
        Prevents noise-shattering by enforcing both a relative variance threshold
        and an absolute baseline intensity threshold.
        """
        if roi_matrix.shape[0] < 2:
            return 1
            
        # Perform SVD
        U, S, Vt = np.linalg.svd(roi_matrix, full_matrices=False)
        
        # Calculate explained variance ratio
        explained_variance = (S ** 2) / np.sum(S ** 2) * 100
        
        # 1. Check relative variance (Proposal 1)
        valid_variance = explained_variance > variance_threshold
        
        # 2. Check absolute intensity (Proposal 3)
        # S is the singular values. In raw SVD, S loosely correlates with the L2 norm of the components.
        # A more robust check is mapping Vt back to the data scale. 
        # Alternatively, simpler approach: Does the component's maximum absolute contribution exceed the baseline?
        # Component contribution = U * S * Vt
        valid_absolute = []
        for i in range(len(S)):
            if not valid_variance[i]:
                valid_absolute.append(False)
                continue
                
            # Reconstruct just this single rank component in 2D
            component_matrix = np.outer(U[:, i] * S[i], Vt[i, :])
            # Sum across the ions to get the component's 1D TIC
            component_tic = np.sum(component_matrix, axis=1)
            # Does its maximum absolute signal overcome the noise floor?
            if np.max(np.abs(component_tic)) > baseline_threshold:
                valid_absolute.append(True)
            else:
                valid_absolute.append(False)
        
        # Count singular values exceeding both thresholds
        k = np.sum(valid_absolute)
        return max(1, int(k)) # Ensure at least 1 component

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

    def deconvolute(self, variance_threshold=1.0, noise_offset=1.0, minimum_area_threshold=100.0, baseline_threshold=0.0, window_expansion=5, segmentation_method='threshold'):
        """
        Executes the full deconvolution pipeline on all segments.
        Returns a pandas DataFrame of results and populates self.peaks.
        """
        rois = self.segment_chromatogram(window_expansion=window_expansion, baseline_threshold=baseline_threshold, method=segmentation_method, variance_threshold=variance_threshold)
        results = []
        peak_id = 1
        
        for start, end in rois:
            try:
                roi_matrix = self.data_matrix[start:end, :]
                if roi_matrix.shape[0] < 5:
                    continue
                    
                k = self.estimate_rank(roi_matrix, variance_threshold, baseline_threshold)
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
