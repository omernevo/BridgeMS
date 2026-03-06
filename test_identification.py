import numpy as np
import pandas as pd
from identification import LibraryMatcher

def test_library_matcher():
    # Create mock library
    lib_data = {
        'Name': ['Compound A', 'Compound B', 'Compound C', 'CoMpOuNd B', 'cOmpoUND A'],
        'mz': [
            np.array([50, 60, 70]), # A: 3 peaks
            np.array([50, 70]),     # B: subset of A
            np.array([80, 90]),     # C: completely different
            np.array([50, 70]),     # Duplicate B (different case)
            np.array([50, 60, 70])  # Duplicate A (different case)
        ],
        'intensity': [
            np.array([100, 50, 80]), 
            np.array([100, 80]),
            np.array([100, 100]),
            np.array([100, 80]),
            np.array([100, 50, 80])
        ]
    }
    library_df = pd.DataFrame(lib_data)
    
    matcher = LibraryMatcher(library_df, max_mz=100)
    
    # 1. Exact match with A
    print("Testing Exact Match with Compound A...")
    comp_mz = np.array([50, 60, 70])
    comp_int = np.array([100, 50, 80])
    
    res = matcher.match_component(comp_mz, comp_int, forward_threshold=0, reverse_threshold=0)
    print(res[['Name', 'Forward_Score', 'Reverse_Score']])
    assert res.loc[res['Name'] == 'Compound A', 'Forward_Score'].values[0] > 990
    assert res.loc[res['Name'] == 'Compound A', 'Reverse_Score'].values[0] > 990
    
    # 2. Subset match (Component has A's peaks + extra peak at 65)
    print("\nTesting Component with extra peak (Match with A)...")
    comp_mz2 = np.array([50, 60, 65, 70])
    comp_int2 = np.array([100, 50, 100, 80])
    
    res2 = matcher.match_component(comp_mz2, comp_int2, forward_threshold=0, reverse_threshold=0)
    print(res2[['Name', 'Forward_Score', 'Reverse_Score']])
    
    a_fwd = res2.loc[res2['Name'] == 'Compound A', 'Forward_Score'].values[0]
    a_rev = res2.loc[res2['Name'] == 'Compound A', 'Reverse_Score'].values[0]
    
    print(f"Forward Score for A: {a_fwd}")
    print(f"Reverse Score for A: {a_rev}")
    assert a_rev > 990, "Reverse score should ignore the component's extra peak"
    assert a_fwd < 990, "Forward score should drop due to the component's extra peak"
    
    print("\nAll tests passed!")

if __name__ == "__main__":
    test_library_matcher()
