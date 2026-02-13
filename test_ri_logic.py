import numpy as np
from scipy.optimize import curve_fit

def _fit_rt_curve(known_alkanes):
    """
    Fits a curve to the known alkanes (Carbon Num vs RT).
    Returns a function that predicts RT given Carbon Num.
    """
    # Unpack
    c_nums = np.array([x[0] for x in known_alkanes])
    rts = np.array([x[1] for x in known_alkanes])
    
    # Model: RT = a * NC^2 + b * NC + c (Polynomial degree 2)
    # This captures the slight non-linearity often seen in GC.
    try:
        if len(known_alkanes) >= 3:
             z = np.polyfit(c_nums, rts, 2)
             p = np.poly1d(z)
             return p
        elif len(known_alkanes) == 2:
             z = np.polyfit(c_nums, rts, 1) # Linear fallback
             p = np.poly1d(z)
             return p
        else:
             return None
    except Exception as e:
        print(f"Error fitting curve: {e}")
        return None

def calculate_retention_index(current_rt, ri_markers):
    """
    Calculates RI for a given RT using standard markers.
    ri_markers: dict { "C8": 4.5, "C9": 5.2 ... }
    """
    if not ri_markers:
        return None
        
    # parse and sort
    # Expect keys in format "C8", "C9"
    parsed = []
    for k, t in ri_markers.items():
        try:
            nc = int(k[1:])
            parsed.append((nc, t))
        except:
            pass
            
    parsed.sort(key=lambda x: x[0])
    
    # Find bounding alkanes
    prev_alkane = None
    next_alkane = None
    
    # Exact match?
    for nc, rt in parsed:
        if abs(rt - current_rt) < 0.001:
            return nc * 100
            
    # Interpolation case
    for i in range(len(parsed) - 1):
        if parsed[i][1] < current_rt < parsed[i+1][1]:
            prev_alkane = parsed[i] # (nc, rt)
            next_alkane = parsed[i+1] # (nc, rt)
            break
            
    if prev_alkane and next_alkane:
        # Ri = ((RT(scan) - RT(prev))/(RT(next) - RT(prev)) + NC)*1000
        rt_scan = current_rt
        rt_prev = prev_alkane[1]
        rt_next = next_alkane[1]
        nc_prev = prev_alkane[0]
        
        ri = ((rt_scan - rt_prev) / (rt_next - rt_prev) + nc_prev) * 1000
        return ri

    # Extrapolation Case
    # We need to predict "virtual" alkanes
    predictor = _fit_rt_curve(parsed)
    if not predictor:
        return None
        
    # Is it below the first?
    if current_rt < parsed[0][1]:
        # We need virtual previous.
        # Check next available is the first known one? No, we need bounding.
        # If current_rt is 3.0, and C8 is 4.5.
        # We need to find a virtual alkane C_x such that RT(C_x) < 3.0.
        # We iterate downwards from C_first - 1
        
        c_first = parsed[0][0]
        
        # Next alkane is the first known one? Or do we need to bracket it tightly?
        # The formula requires bounding.
        # If we are below C8, we find C7. If C7 RT > current_RT, we go to C6.
        # Once we find C_low < current_RT, then C_high = C_low + 1.
        
        # Start search from C_first
        curr_c = c_first
        while True:
            curr_c -= 1
            pred_rt = predictor(curr_c)
            if pred_rt < current_rt:
                # Found the lower bound!
                prev_alkane = (curr_c, pred_rt)
                # Next bound is the subsequent carbon
                next_c = curr_c + 1
                # Should we use the KNOWN RT for next if available?
                # If next_c == c_first, YES use known.
                if next_c == c_first:
                     next_alkane = (next_c, parsed[0][1])
                else:
                     next_alkane = (next_c, predictor(next_c))
                break
                
            if curr_c < 1: # Safety break
                break
                
    # Is it above the last?
    elif current_rt > parsed[-1][1]:
        c_last = parsed[-1][0]
        curr_c = c_last
        
        while True:
            curr_c += 1
            pred_rt = predictor(curr_c)
            # IMPORTANT: For extrapolation upwards, we want the *next* alkane to be higher.
            # But we are iterating up. 
            # We want to find the pair (C_n, C_n+1) such that RT(C_n) <= RT_scan <= RT(C_n+1).
            
            # Since we are above c_last, we know current_RT > RT(c_last).
            # So c_last could be the 'previous' alkane if RT(c_last+1) > current_RT.
            
            # Use predictor for the potential next one
            rt_next_pred = predictor(curr_c) # e.g. c_last + 1
            
            # We need the previous one to be < current and next one to be > current
            # Check if this new bracket works
            if rt_next_pred > current_rt:
                # The bracket is (curr_c - 1, curr_c)
                next_alkane = (curr_c, rt_next_pred)
                
                prev_c = curr_c - 1
                if prev_c == c_last:
                    prev_alkane = (prev_c, parsed[-1][1])
                else:
                    prev_alkane = (prev_c, predictor(prev_c))
                break
                
            if curr_c > 100: # Safety
                break

    if prev_alkane and next_alkane:
        rt_scan = current_rt
        rt_prev = prev_alkane[1]
        rt_next = next_alkane[1]
        nc_prev = prev_alkane[0]
        
        try:
           ri = ((rt_scan - rt_prev) / (rt_next - rt_prev) + nc_prev) * 1000
           return ri
        except ZeroDivisionError:
           return None

    return None

# Test Interp
markers = {"C8": 4.0, "C9": 5.0, "C10": 6.2}
ri = calculate_retention_index(4.5, markers)
# Expect: ((4.5 - 4.0) / (5.0 - 4.0) + 8) * 1000 = (0.5/1.0 + 8) * 1000 = 850
print(f"Interpolation 4.5 -> {ri} (Expected 850.0)")

# Test Extrapolat Low
# C8=4.0. predict down. 
# Fit: roughly linear y=x-4? No.
# If C8=4, C9=5, C10=6.2. 
# poly fit.
ri_low = calculate_retention_index(3.5, markers)
print(f"Extrapolation Low 3.5 -> {ri_low}")
# Should find virtual C7 (approx RT 3.0) and uses that. C7 < 3.5 < C8(4.0)?

# Test Extrapolat High
markers_h = {"C8": 4.0, "C9": 5.0} # linear slope 1.
# C10 would be 6.0.
# Scan at 7.5. 
# Bracket should be C11 (7.0) and C12 (8.0).
# formula: ((7.5 - 7.0) / (8.0 - 7.0) + 11) * 1000 = (0.5 + 11)*1000 = 1150
ri_high = calculate_retention_index(7.5, markers_h)
print(f"Extrapolation High 7.5 -> {ri_high}")
