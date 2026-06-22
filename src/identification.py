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
                        forward_threshold: int = 800, reverse_threshold: int = 850,
                        comp_ri: float = None, id_column: str = "DB5-like", ri_penalty: str = "standard") -> pd.DataFrame:
        """
        Compares a component's mass spectrum against the library and returns potential IDs.
        
        Args:
            comp_mz: Numpy array of m/z values for the component.
            comp_int: Numpy array of intensities for the component.
            forward_threshold: Minimum forward cosine score (0-999) to keep.
            reverse_threshold: Minimum reverse cosine score (0-999) to keep.
            comp_ri: The Retention Index of the sample component (can be None).
            id_column: The active phase column list to check RI against (e.g. 'DB5-like').
            ri_penalty: Tolerance strictness: "light", "standard", "heavy", or "None".
            
        Returns:
            Pandas DataFrame of library entries that meet both thresholds and RI tolerance.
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
        
        # Remove duplicates based on exact name (case-insensitive)
        if 'Name' in results.columns:
            # normalize spaces
            results['_TempName'] = results['Name'].astype(str).str.lower().str.strip()
            import re
            results['_TempName'] = results['_TempName'].apply(lambda x: re.sub(r'\s+', ' ', x))
            
            # Merge RI data for duplicates before dropping
            dup_mask = results.duplicated(subset=['_TempName'], keep=False)
            if dup_mask.any():
                ri_cols = [c for c in results.columns if str(c).endswith('-like')]
                for name, group_idx in results[dup_mask].groupby('_TempName').groups.items():
                    first_idx = list(group_idx)[0]
                    for ri_col in ri_cols:
                        merged_ris = []
                        for idx in group_idx:
                            val = results.at[idx, ri_col]
                            if isinstance(val, list):
                                merged_ris.extend(val)
                            elif pd.notna(val):
                                merged_ris.append(val)
                        if merged_ris:
                            valid_ris = []
                            for x in merged_ris:
                                if pd.notna(x):
                                    try:
                                        valid_ris.append(float(x))
                                    except (ValueError, TypeError):
                                        pass
                            if valid_ris:
                                cleaned_ris = sorted(list(set(valid_ris)))
                                if results[ri_col].dtype != 'object':
                                    results[ri_col] = results[ri_col].astype('object')
                                results.at[first_idx, ri_col] = cleaned_ris
                                
            results = results.drop_duplicates(subset=['_TempName']).drop(columns=['_TempName'])
            
        # Remove duplicates based on CAS number
        if 'CAS' in results.columns:
            # Drop duplicates but leave rows with no valid CAS alone
            is_valid_cas = (
                results['CAS'].notna() & 
                (results['CAS'].astype(str).str.strip() != '') & 
                (results['CAS'].astype(str).str.strip().str.lower() != 'n/a') &
                (results['CAS'].astype(str).str.strip().str.lower() != 'nan') &
                (results['CAS'].astype(str).str.strip().str.lower() != '<na>')
            )
            # Find duplicate CAS indices among the valid ones
            valid_cas_df = results[is_valid_cas]
            
            # Merge RI data for duplicates before dropping
            dup_cas_mask = valid_cas_df.duplicated(subset=['CAS'], keep=False)
            if dup_cas_mask.any():
                ri_cols = [c for c in results.columns if str(c).endswith('-like')]
                for cas, group_idx in valid_cas_df[dup_cas_mask].groupby('CAS').groups.items():
                    first_idx = list(group_idx)[0]
                    for ri_col in ri_cols:
                        merged_ris = []
                        for idx in group_idx:
                            val = results.at[idx, ri_col]
                            if isinstance(val, list):
                                merged_ris.extend(val)
                            elif pd.notna(val):
                                merged_ris.append(val)
                        if merged_ris:
                            valid_ris = []
                            for x in merged_ris:
                                if pd.notna(x):
                                    try:
                                        valid_ris.append(float(x))
                                    except (ValueError, TypeError):
                                        pass
                            if valid_ris:
                                cleaned_ris = sorted(list(set(valid_ris)))
                                if results[ri_col].dtype != 'object':
                                    results[ri_col] = results[ri_col].astype('object')
                                results.at[first_idx, ri_col] = cleaned_ris
                                
            dup_cas_idx = valid_cas_df[valid_cas_df.duplicated(subset=['CAS'])].index
            results = results.drop(index=dup_cas_idx)
            
        # 6. Apply RI Filtering
        # 6. Apply RI Filtering
        results['RI Verified'] = "No RI to verify"
        with open("ri_debug.txt", "a") as f:
            f.write(f"Match Component Called: comp_ri={comp_ri} (type={type(comp_ri)}), penalty={ri_penalty}, col={id_column}, rows={len(results)}\n")
        
        if comp_ri is not None and pd.notna(comp_ri) and id_column in results.columns:
            penalty_active = ri_penalty and str(ri_penalty).lower() != "none"
            adjusted_tolerance = 0.0
            
            if penalty_active:
                # Determine base tolerance
                penalty_map = {
                    "light": 40.0,
                    "standard": 20.0,
                    "heavy": 10.0
                }
                base_tol = penalty_map.get(str(ri_penalty).lower(), 20.0)
                
                # Apply early elution factor: +20% (x1.2) at beginning, dropping to 0 (x1.0) around RI = 800
                early_factor = 1.0 + max(0.0, 0.2 * (800.0 - comp_ri) / 800.0)
                adjusted_tolerance = base_tol * early_factor
                
            indices_to_drop = []
            
            # We need to iterate over results because we are editing elements
            for idx_label in results.index:
                ri_list = results.at[idx_label, id_column]
                
                if isinstance(ri_list, list) and len(ri_list) > 0:
                    # Clean out completely invalid RI values (NaNs, strings, etc.) just in case
                    valid_ris = [float(x) for x in ri_list if pd.notna(x)]
                    
                    if valid_ris:
                        # Calculate and format the delta (component RI - average library RI)
                        avg_ri = np.mean(valid_ris)
                        delta = comp_ri - avg_ri
                        results.at[idx_label, 'RI Verified'] = f"{delta:+.1f}"
                        
                        if penalty_active:
                            # Check if component RI falls within the allowed tolerance of ANY recorded RI value
                            is_verified = any((comp_ri >= (r - adjusted_tolerance)) and (comp_ri <= (r + adjusted_tolerance)) for r in valid_ris)
                            
                            if not is_verified:
                                # RI is outside the tolerance window for ALL recorded values; exclude candidate
                                indices_to_drop.append(idx_label)
                                
            if indices_to_drop:
                results = results.drop(index=indices_to_drop)
            
        return results.reset_index(drop=True)
