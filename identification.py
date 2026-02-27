import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix

class LibraryMatcher:
    def __init__(self, library_df: pd.DataFrame, max_mz: int = 2000):
        """
        Initializes the LibraryMatcher by pre-computing sparse matrices for fast cosine similarity.
        
        Args:
            library_df: Pandas DataFrame containing at least 'mz' and 'intensity' columns
                        where each entry is a numpy array.
            max_mz: The maximum m/z value to consider for binning (default 2000).
        """
        self.library_df = library_df.copy()
        self.max_mz = max_mz
        
        num_entries = len(self.library_df)
        
        # Prepare data for CSR matrix construction
        rows = []
        cols = []
        data = []
        
        for i in range(num_entries):
            mz_array = self.library_df['mz'].iloc[i]
            int_array = self.library_df['intensity'].iloc[i]
            
            if not isinstance(mz_array, np.ndarray) or not isinstance(int_array, np.ndarray):
                continue
                
            # Round m/z to integer bins
            mz_bins = np.round(mz_array).astype(int)
            
            # Filter out bins beyond max_mz and negative/zero m/z just in case
            valid_idx = (mz_bins >= 0) & (mz_bins < self.max_mz)
            unique_bins, indices = np.unique(mz_bins[valid_idx], return_inverse=True)
            
            if len(unique_bins) == 0:
                continue
                
            # Sum intensities that fall into the same bin
            binned_int = np.zeros(len(unique_bins), dtype=np.float32)
            np.add.at(binned_int, indices, int_array[valid_idx])
            
            rows.extend([i] * len(unique_bins))
            cols.extend(unique_bins)
            data.extend(binned_int)
            
        # Create CSR matrix (rows = library entries, cols = m/z bins)
        self.L = csr_matrix((data, (rows, cols)), shape=(num_entries, self.max_mz), dtype=np.float32)
        
        # Pre-calculate L2 norm for each library entry
        # L.multiply(L).sum(axis=1) is the sum of squared intensities for each row
        squared_norms = np.array(self.L.multiply(self.L).sum(axis=1)).flatten()
        
        # Avoid division by zero
        self.L_norm = np.sqrt(squared_norms)
        self.L_norm[self.L_norm == 0] = 1.0 
        
        # Create indicator matrix (1 where peak exists, 0 otherwise)
        # Used for reverse search masking
        mask_data = np.ones_like(data)
        self.L_mask = csr_matrix((mask_data, (rows, cols)), shape=(num_entries, self.max_mz), dtype=np.float32)

    def match_component(self, comp_mz: np.ndarray, comp_int: np.ndarray, 
                        forward_threshold: int = 800, reverse_threshold: int = 850) -> pd.DataFrame:
        """
        Compares a component's mass spectrum against the library and returns potential IDs.
        
        Args:
            comp_mz: Numpy array of m/z values for the component.
            comp_int: Numpy array of intensities for the component.
            forward_threshold: Minimum forward cosine score (0-999) to keep.
            reverse_threshold: Minimum reverse cosine score (0-999) to keep.
            
        Returns:
            Pandas DataFrame of library entries that meet both thresholds, 
            sorted by Forward_Score descending.
        """
        if len(comp_mz) == 0 or len(comp_int) == 0:
            return pd.DataFrame()
            
        # 1. Convert component to dense vector
        mz_bins = np.round(comp_mz).astype(int)
        valid_idx = (mz_bins >= 0) & (mz_bins < self.max_mz)
        
        C = np.zeros(self.max_mz, dtype=np.float32)
        np.add.at(C, mz_bins[valid_idx], comp_int[valid_idx])
        
        norm_C = np.linalg.norm(C)
        if norm_C == 0:
            return pd.DataFrame()
            
        C_squared = C**2
        
        # 2. Vectorized Dot Product (Numerator for both forward and reverse)
        # L is (N, max_mz), C is (max_mz,)
        # L.dot(C) yields an array of size (N,)
        dot_product = self.L.dot(C)
        
        # 3. Forward Comparison
        # Cosine = (A dot B) / (||A|| * ||B||)
        forward_cosine = dot_product / (self.L_norm * norm_C)
        forward_score = np.clip(forward_cosine * 1000, 0, 999).astype(int)
        
        # 4. Reverse Comparison
        # Denominator needs ||C_prime|| where C_prime only includes m/z present in the library entry
        # L_mask is 1 where library has a peak, 0 otherwise.
        # L_mask.dot(C_squared) sums the squared intensities of C only where library has peaks.
        squared_norm_C_prime = self.L_mask.dot(C_squared)
        norm_C_prime = np.sqrt(squared_norm_C_prime)
        
        # Avoid division by zero
        norm_C_prime[norm_C_prime == 0] = 1.0
        
        reverse_cosine = dot_product / (self.L_norm * norm_C_prime)
        reverse_score = np.clip(reverse_cosine * 1000, 0, 999).astype(int)
        
        # 5. Filtering
        mask = (forward_score >= forward_threshold) & (reverse_score >= reverse_threshold)
        
        # Extract passing rows
        passing_indices = np.where(mask)[0]
        
        if len(passing_indices) == 0:
            return pd.DataFrame()
            
        # Build output DataFrame
        results = self.library_df.iloc[passing_indices].copy()
        results['Forward_Score'] = forward_score[passing_indices]
        results['Reverse_Score'] = reverse_score[passing_indices]
        
        # Sort by Forward_Score descending
        results = results.sort_values(by='Forward_Score', ascending=False).reset_index(drop=True)
        
        return results
