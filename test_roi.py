import numpy as np
from scipy.signal import find_peaks

tic = np.array([1, 2, 5, 20, 50, 100, 50, 20, 25, 60, 25, 10, 5, 2, 1])
threshold = 10
window_expansion = 1
prominence_factor = 0.05

is_above = (tic > threshold).astype(int)
padded = np.pad(is_above, (1, 1), mode='constant', constant_values=0)
diff = np.diff(padded)

starts = np.where(diff == 1)[0]
ends = np.where(diff == -1)[0]

rois = []
for s, e in zip(starts, ends):
    block_tic = tic[s:e]
    print(f"Block TIC ({s} to {e}): {block_tic}")
    
    if len(block_tic) >= 3:
        block_prominence = np.max(block_tic) * 0.05
        valleys, _ = find_peaks(-block_tic, prominence=block_prominence)
        print(f"Valleys found at relative indices: {valleys}")
        
        if len(valleys) > 0:
            global_valleys = valleys + s
            current_start = s
            for v in global_valleys:
                start = max(0, int(current_start) - (int(window_expansion) if current_start == s else 0))
                end = int(v)
                if end > start:
                    rois.append([start, end])
                current_start = v
            
            start = int(current_start)
            end = min(len(tic), int(e) + int(window_expansion))
            if end > start:
                rois.append([start, end])
                
            continue
            
    start = max(0, int(s) - int(window_expansion))
    end = min(len(tic), int(e) + int(window_expansion))
    if end > start:
        rois.append([start, end])

print("Raw ROIs:", rois)

# Merge overlapping ROIs
if rois:
    merged_rois = [rois[0]]
    for current_start, current_end in rois[1:]:
        last_start, last_end = merged_rois[-1]
        if current_start <= last_end:  # Overlap found
            merged_rois[-1] = [last_start, max(last_end, current_end)]
        else:
            merged_rois.append([current_start, current_end])
    print("Merged ROIs:", merged_rois)
