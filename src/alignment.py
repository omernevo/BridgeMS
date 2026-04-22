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

    # NEW LOGIC: Graph Construction
    adj_list = defaultdict(set)
    node_ri = {} # cache RI for later warnings

    for idx, current_row in df_unique.iterrows():
        curr_key = (current_row['sample file'], current_row['sample_peak_ID'])
        curr_ri = current_row['Retention index']
        
        if pd.isna(curr_ri):
            continue
            
        node_ri[curr_key] = curr_ri
            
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
             pass # Stricter criteria was applied

        # Add edges (undirected)
        for m in matches:
            adj_list[curr_key].add(m)
            adj_list[m].add(curr_key)

    # Find Connected Components
    visited = set()
    components = []
    all_nodes = set(node_ri.keys())
    
    for node in all_nodes:
        if node not in visited:
            comp = set()
            stack = [node]
            while stack:
                curr = stack.pop()
                if curr not in visited:
                    visited.add(curr)
                    comp.add(curr)
                    neighbors = [n for n in adj_list[curr] if n in all_nodes]
                    stack.extend(neighbors)
            components.append(comp)

    # Assign Global IDs and perform intra-cluster validation
    assignments = {}
    cluster_warnings = []
    global_id_counter = 1
    
    for comp in components:
        comp_list = list(comp)
        
        # Check for same sample conflict within the final connected component
        if has_same_sample(comp_list):
            pass # We could log this if needed, but the warnings sheet handles major issues
            
        # Intra-cluster validation (Anti-Chaining)
        max_ri_diff = 0
        min_fwd = 1000
        min_rev = 1000
        worst_pair = None
        
        n = len(comp_list)
        if n > 1:
            for i in range(n):
                for j in range(i+1, n):
                    u = comp_list[i]
                    v = comp_list[j]
                    
                    ri_diff = abs(node_ri[u] - node_ri[v])
                    
                    fwd, rev_uv = calculate_cosine_similarity(spectra[u], spectra[v])
                    _, rev_vu = calculate_cosine_similarity(spectra[v], spectra[u])
                    rev = max(rev_uv, rev_vu)
                    
                    is_worst = False
                    if ri_diff > max_ri_diff:
                        max_ri_diff = ri_diff
                        is_worst = True
                    if fwd < min_fwd:
                        min_fwd = fwd
                        is_worst = True
                    if rev < min_rev:
                        min_rev = rev
                        is_worst = True
                        
                    if is_worst and (ri_diff > 7 or fwd < 850 or rev < 900):
                        worst_pair = (u, v)

            if max_ri_diff > 7 or min_fwd < 850 or min_rev < 900:
                reasons = []
                if max_ri_diff > 7: reasons.append(f"Max RI Diff ({max_ri_diff:.1f}) > 7")
                if min_fwd < 850: reasons.append(f"Min Fwd Sim ({min_fwd}) < 850")
                if min_rev < 900: reasons.append(f"Min Rev Sim ({min_rev}) < 900")
                
                cluster_warnings.append({
                    "Global Peak ID": global_id_counter,
                    "Cluster Size": n,
                    "Max RI Diff": round(max_ri_diff, 1),
                    "Min Forward Sim": min_fwd,
                    "Min Reverse Sim": min_rev,
                    "Flagged Reason": ", ".join(reasons),
                    "Worst Pair": str(worst_pair)
                })

        # Assign IDs
        for node in comp:
            assignments[node] = global_id_counter
        global_id_counter += 1

    # Map assignment back to full dataframe
    def get_global_id(row):
        key = (row['sample file'], row['sample_peak_ID'])
        return assignments.get(key, "")
        
    df_all['global_peak_ID'] = df_all.apply(get_global_id, axis=1)

    # Write back to Excel
    warnings_df = pd.DataFrame(cluster_warnings)
    if warnings_df.empty:
        warnings_df = pd.DataFrame(columns=["Global Peak ID", "Cluster Size", "Max RI Diff", "Min Forward Sim", "Min Reverse Sim", "Flagged Reason", "Worst Pair"])

    with pd.ExcelWriter(excel_path, engine='openpyxl') as writer:
        df_all.to_excel(writer, sheet_name='peaks', index=False)
        warnings_df.to_excel(writer, sheet_name='Cluster Warnings', index=False)

