import pandas as pd
import numpy as np

try:
    df = pd.read_pickle('MassSpecLibs/global_MS_lib.pkl')
    
    palmitic_mask = df['Name'].str.lower() == 'palmitic acid'
    sub_df = df[palmitic_mask].copy()
    
    comp_ri = 1966.0
    ri_penalty = 'heavy'
    id_column = 'DB5-like'
    
    results = sub_df.copy()
    results['RI Verified'] = 'No RI to verify'
    
    base_tol = 10.0
    early_factor = 1.0 + max(0.0, 0.2 * (800.0 - comp_ri) / 800.0)
    adjusted_tolerance = base_tol * early_factor
    print(f'Adj tol: {adjusted_tolerance}')
    
    indices_to_drop = []
    
    for idx_label in results.index:
        ri_list = results.at[idx_label, id_column]
        print(f'Idx: {idx_label}, RI List: {ri_list}, Type: {type(ri_list)}')
        
        if isinstance(ri_list, list) and len(ri_list) > 0:
            valid_ris = [float(x) for x in ri_list if pd.notna(x)]
            if valid_ris:
                min_ri = np.min(valid_ris)
                max_ri = np.max(valid_ris)
                print(f'  Min RI: {min_ri}, Max RI: {max_ri}')
                
                if (comp_ri >= (min_ri - adjusted_tolerance)) and (comp_ri <= (max_ri + adjusted_tolerance)):
                    results.at[idx_label, 'RI Verified'] = 'Yes'
                    print('  Verified')
                else:
                    indices_to_drop.append(idx_label)
                    print('  Dropped')
        else:
            print('  Not a list or empty')
            
    print(f'To drop: {indices_to_drop}')
except Exception as e:
    import traceback
    traceback.print_exc()
