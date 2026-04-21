import pandas as pd
import numpy as np
from collections import defaultdict

def calculate_cosine_similarity(vec_a, vec_b):
    """
    Returns forward and reverse cosine similarity scores (0-1000).
    vec_a is treated as the 'library' (current_peak)
    vec_b is treated as the 'component' (candidate peak)
    """
    norm_a = np.linalg.norm(vec_a)
    norm_b = np.linalg.norm(vec_b)
    
    if norm_a == 0 or norm_b == 0:
        return 0, 0
        
    dot_product = np.dot(vec_a, vec_b)
    forward_score = int(np.clip((dot_product / (norm_a * norm_b)) * 1000, 0, 999))
    
    # Reverse score: Only use m/z channels where vec_a has non-zero intensity
    mask = vec_a > 0
    vec_b_prime = np.zeros_like(vec_b)
    vec_b_prime[mask] = vec_b[mask]
    norm_b_prime = np.linalg.norm(vec_b_prime)
    
    if norm_b_prime == 0:
        reverse_score = 0
    else:
        reverse_score = int(np.clip((dot_product / (norm_a * norm_b_prime)) * 1000, 0, 999))
        
    return forward_score, reverse_score

def get_matches(curr_key, curr_ri, spectra, df_unique, fwd_th, rev_th, ri_diff_th):
    curr_vec = spectra[curr_key]
    matches = []
    
    for _, row in df_unique.iterrows():
        cand_key = (row['sample file'], row['sample_peak_ID'])
        cand_ri = row['Retention index']
        
        # Check RI diff
        if pd.isna(cand_ri) or pd.isna(curr_ri):
            continue # If either lacks RI, we can't align via RI limits
            
        if abs(cand_ri - curr_ri) <= ri_diff_th:
            cand_vec = spectra[cand_key]
            fwd, rev = calculate_cosine_similarity(curr_vec, cand_vec)
            if fwd >= fwd_th and rev >= rev_th:
                matches.append(cand_key)
                
    return matches

def has_same_sample(match_list):
    samples = [k[0] for k in match_list]
    return len(samples) != len(set(samples))

def align_batch_peaks(excel_path):
    df_all = pd.read_excel(excel_path, sheet_name='peaks')
    
    # Pre-process unique peaks (since the same compound could match multiple IDs and spawn multiple rows)
    df_unique = df_all.drop_duplicates(subset=['sample file', 'sample_peak_ID']).copy()
    
    # Extract spectra vectors (m/z from 30 to 400)
    mz_cols = [str(i) for i in range(30, 401)]
    
    spectra = {}
    for _, row in df_unique.iterrows():
        key = (row['sample file'], row['sample_peak_ID'])
        vec = []
        for col in mz_cols:
            # Table might have column as int 30 or str "30"
            val = row.get(col, row.get(int(col), 0.0))
            vec.append(float(val) if pd.notna(val) else 0.0)
        spectra[key] = np.array(vec)

    assignments = {} # (sample_file, sample_peak_ID) -> global_id
    id_groups = defaultdict(set) # global_id -> set of (sample, peak_id)
    conflict_log = [] # list of dicts for the second sheet
    global_id_counter = 1
    
    unique_clusters_list = []
    generated_clusters_set = set()

    for idx, current_row in df_unique.iterrows():
        curr_key = (current_row['sample file'], current_row['sample_peak_ID'])
        curr_ri = current_row['Retention index']
        
        if pd.isna(curr_ri):
            continue
            
        # Level 0
        matches = get_matches(curr_key, curr_ri, spectra, df_unique, 850, 900, 7)
        criteria_used = "Standard (850/900, RI diff <= 7)"
        stricter_flag = False
        
        if len(matches) > 1 and has_same_sample(matches):
            stricter_flag = True
            matches = get_matches(curr_key, curr_ri, spectra, df_unique, 870, 920, 5)
            criteria_used = "Stricter 1 (870/920, RI diff <= 5)"
            if len(matches) > 1 and has_same_sample(matches):
                 matches = get_matches(curr_key, curr_ri, spectra, df_unique, 890, 930, 4)
                 criteria_used = "Stricter 2 (890/930, RI diff <= 4)"
                 if len(matches) > 1 and has_same_sample(matches):
                      matches = get_matches(curr_key, curr_ri, spectra, df_unique, 900, 950, 3)
                      criteria_used = "Stricter 3 (900/950, RI diff <= 3)"
                      if len(matches) > 1 and has_same_sample(matches):
                           criteria_used = "Stricter 3 (Failed to resolve same sample)"
                           
        if stricter_flag:
             conflict_log.append({
                 "Sample File": curr_key[0], 
                 "Sample Peak ID": curr_key[1], 
                 "Issue": f"Required stricter criteria: {criteria_used}",
                 "Matched Peaks": str(matches)
             })
             
        curr_already_assigned = curr_key in assignments
        
        if curr_already_assigned:
            curr_id = assignments[curr_key]
            existing_group = id_groups[curr_id]
            if set(matches) != existing_group:
                 conflict_log.append({
                     "Sample File": curr_key[0],
                     "Sample Peak ID": curr_key[1],
                     "Issue": "Already assigned peak generated a different match list on re-evaluation.",
                     "Global Peak ID": curr_id,
                     "Expected (Existing Group)": str(list(existing_group)),
                     "Actual (New Match List)": str(matches)
                 })
        else:
            already_assigned_in_matches = [(m, assignments[m]) for m in matches if m in assignments]
            unassigned_in_matches = [m for m in matches if m not in assignments]
            
            if len(already_assigned_in_matches) > 0:
                conflict_log.append({
                     "Sample File": curr_key[0],
                     "Sample Peak ID": curr_key[1],
                     "Issue": "Some matched peaks were already assigned to other Global IDs.",
                     "Global Peak ID": f"New ID {global_id_counter} given to remaining unassigned",
                     "Already Assigned Neighbors": str(already_assigned_in_matches)
                })
                
            if unassigned_in_matches:
                new_id = global_id_counter
                global_id_counter += 1
                for m in unassigned_in_matches:
                    assignments[m] = new_id
                    id_groups[new_id].add(m)
                    
        matches_set = frozenset(matches)
        if matches_set not in generated_clusters_set:
            generated_clusters_set.add(matches_set)
            unique_clusters_list.append(matches_set)

    # Calculate partial overlaps
    partial_overlaps = []
    n = len(unique_clusters_list)
    for i in range(n):
        for j in range(i+1, n):
            A = unique_clusters_list[i]
            B = unique_clusters_list[j]
            intersection = A.intersection(B)
            if len(intersection) > 0 and A != B:
                partial_overlaps.append({
                    "Cluster 1": str(list(A)),
                    "Cluster 2": str(list(B)),
                    "Shared Peaks": str(list(intersection)),
                    "Unique to Cluster 1": str(list(A.difference(B))),
                    "Unique to Cluster 2": str(list(B.difference(A)))
                })
                
    partial_overlaps_df = pd.DataFrame(partial_overlaps)
    if partial_overlaps_df.empty:
        partial_overlaps_df = pd.DataFrame(columns=["Cluster 1", "Cluster 2", "Shared Peaks", "Unique to Cluster 1", "Unique to Cluster 2"])

    # Map assignment back to full dataframe
    def get_global_id(row):
        key = (row['sample file'], row['sample_peak_ID'])
        return assignments.get(key, "")
        
    df_all['global_peak_ID'] = df_all.apply(get_global_id, axis=1)

    # Write back to Excel
    conflict_df = pd.DataFrame(conflict_log)
    if conflict_df.empty:
         conflict_df = pd.DataFrame(columns=["Sample File", "Sample Peak ID", "Issue", "Matched Peaks", "Global Peak ID", "Expected (Existing Group)", "Actual (New Match List)", "Already Assigned Neighbors"])

    with pd.ExcelWriter(excel_path, engine='openpyxl') as writer:
        df_all.to_excel(writer, sheet_name='peaks', index=False)
        partial_overlaps_df.to_excel(writer, sheet_name='alignment partial overlaps', index=False)
        conflict_df.to_excel(writer, sheet_name='potential alignment false positives and negatives', index=False)
