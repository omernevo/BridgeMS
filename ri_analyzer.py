import numpy as np
from scipy.signal import find_peaks
from scipy.optimize import curve_fit

class AlkaneStandardAnalyzer:
    def __init__(self, msp_filepath):
        self.msp_filepath = msp_filepath
        self.alkane_mw = {} # Dictionary: Name (e.g., "C8") -> MW (e.g., 114)
        self.load_msp()

    def load_msp(self):
        """Parses the alkanes.MSP file to build a map of Alkane -> MW."""
        try:
            with open(self.msp_filepath, 'r') as f:
                content = f.read()
            
            entries = content.split('\n\n')
            for entry in entries:
                lines = entry.splitlines()
                name = None
                mw = None
                formula = None
                
                peaks = []
                reading_peaks = False
                
                for line in lines:
                    if line.startswith('Name:'):
                        parts = line.split(' ')
                        if len(parts) > 1:
                            pass
                    
                    if line.startswith('Formula:'):
                        formula = line.split(':')[1].strip() # e.g. C8H18
                    
                    if line.startswith('MW:'):
                        try:
                            mw = int(line.split(':')[1].strip())
                        except:
                            pass

                    if line.startswith('Num peaks:'):
                        reading_peaks = True
                        continue

                    if reading_peaks and line.strip():
                        # Parse peak line: "41 526.80"
                        try:
                            p_parts = line.split()
                            if len(p_parts) >= 2:
                                p_mz = float(p_parts[0])
                                p_int = float(p_parts[1])
                                peaks.append((p_mz, p_int))
                        except:
                            pass
                
                if formula and mw:
                    # Parse C count from Formula (e.g., C8H18 -> C8)
                    import re
                    match = re.match(r'C(\d+)H', formula)
                    if match:
                        c_count = match.group(1)
                        key = f"C{int(c_count)}" # Store as "C8" not "C08"
                        
                        # Store MW and Spectrum
                        # Normalize Ref Spectrum to 100% relative intensity
                        if peaks:
                            max_p = max(p[1] for p in peaks)
                            norm_peaks = [(p[0], (p[1]/max_p)*100) for p in peaks]
                            # Sort by intensity descending for efficient matching
                            norm_peaks.sort(key=lambda x: x[1], reverse=True)
                        else:
                            norm_peaks = []
                            
                        self.alkane_mw[key] = {
                            'mw': mw,
                            'spectrum': norm_peaks
                        }

        except Exception as e:
            print(f"Error loading MSP: {e}")

    def find_potential_peaks(self, loader, min_height=1000):
        """Finds significant peaks in the TIC."""
        rt, tic = loader.get_tic()
        peaks, properties = find_peaks(tic, height=min_height, distance=50) # distance in scan points
        return peaks, rt, tic

    def identify_alkanes(self, loader):
        """
        Identifies peaks that correspond to alkanes using Reverse Search.
        Returns a dictionary: { "C8": rt_min, "C9": rt_min ... }
        """
        # Lower threshold to catch small peaks like C8 if they are small
        max_tic = np.max(loader.get_tic()[1])
        # Lower min_height further to catch C14 if it's small? 
        # But for n-alkanes in standard, they should be relatively visible.
        # Let's go to 0.1% to be safe.
        peaks, rt_arr, tic = self.find_potential_peaks(loader, min_height=max_tic * 0.001)
        
        candidates = [] 

        # Pre-process Peak Spectra
        for peak_idx in peaks:
            mz, intensity = loader.get_spectrum(peak_idx)
            if len(mz) == 0:
                continue
            
            # Normalize Scan Spectrum
            max_int = np.max(intensity)
            scan_rel_int = (intensity / max_int) * 100
            
            # Convert to dictionary for O(1) lookup
            scan_map = {}
            for m, i in zip(mz, scan_rel_int):
                # Lower noise filter to catch small M+?
                if i > 0.5: 
                    scan_map[int(round(m))] = i
            
            for name, data in self.alkane_mw.items():
                mw = data['mw']
                ref_spectrum = data['spectrum']
                
                # CRITICAL: Check M+ 
                m_plus_found = False
                if int(mw) in scan_map:
                    m_plus_found = True
                
                if not m_plus_found:
                    continue
                    
                # Heavier Ion Penalty
                # If scan has significant ions > MW + 10, reject.
                # This prevents identifying C16 (MW 226) as C7 (MW 100).
                has_heavy_ions = False
                for m, i in scan_map.items():
                    if m > mw + 10 and i > 2.0:
                         has_heavy_ions = True
                         break
                
                if has_heavy_ions:
                    continue
                    
                # Reverse Search Score
                matches = 0
                required = 0
                
                # Check top 15 major peaks from reference
                top_ref_peaks = ref_spectrum[:15] 
                
                for ref_mz, ref_int in top_ref_peaks:
                    if ref_int < 10.0: 
                        continue
                    
                    required += 1
                    rmz = int(round(ref_mz))
                    
                    if rmz in scan_map:
                        matches += 1
                
                if required > 0:
                    score = matches / required
                else:
                    score = 0
                
                # Threshold for a "Match"
                # Lower to 0.1 to be very permissive, we filter by TIC later.
                if score > 0.1:
                    candidates.append({
                        'name': name,
                        'c_num': int(name[1:]),
                        'scan_idx': peak_idx,
                        'rt': rt_arr[peak_idx] / 60.0,
                        'mw': mw,
                        'score': score,
                        'tic_height': tic[peak_idx] # Store TIC height
                    })

        # Sequence Validation
        candidates.sort(key=lambda x: x['c_num'])
        
        if not candidates:
            return {}

        from collections import defaultdict
        by_c = defaultdict(list)
        for c in candidates:
            by_c[c['c_num']].append(c)
            
        filtered_candidates = []
        for c_num, c_list in by_c.items():
            # Sort by Combined Score: MS_Score * Normalized_Intensity
            # We want high MS match AND high intensity (major peak)
            for c in c_list:
                # Normalize intensity relative to max_tic (global max)
                norm_int = c['tic_height'] / max_tic
                c['combined_score'] = c['score'] * norm_int
            
            # Sort descending by combined score
            c_list.sort(key=lambda x: x['combined_score'], reverse=True)
            filtered_candidates.extend(c_list[:5]) # Keep top 5 to be safe
            
        candidates = sorted(filtered_candidates, key=lambda x: x['c_num'])
        
        c_groups = defaultdict(list)
        for c in candidates:
            c_groups[c['c_num']].append(c)
        
        final_paths = []
        
        def get_dist(n1, n2):
            return n2['rt'] - n1['rt']

        def find_chain(current_chain):
            last_node = current_chain[-1]
            next_c = last_node['c_num'] + 1
            
            if next_c not in c_groups:
                final_paths.append(current_chain)
                return

            potential_next = [n for n in c_groups[next_c] if n['rt'] > last_node['rt']]
            
            found_extension = False
            for node in potential_next:
                valid = True
                if len(current_chain) >= 2:
                    prev = current_chain[-2]
                    d1 = get_dist(prev, last_node)
                    d2 = get_dist(last_node, node)
                    
                    # Decreasing distance rule: d2 < d1
                    # RELAXED: Allow d2 to be slightly larger than d1 (factor 1.2)
                    if d2 >= d1 * 1.2:
                        valid = False
                    
                    # Intensity Drop-off Rule
                    # A peak shouldn't be drastically smaller than the previous one in the series
                    # (unless distinct concentration differences exist, but usually standard is roughly equal)
                    # Let's say if intensity drops to < 20% of previous, it's likely noise/bleed
                    if node['tic_height'] < last_node['tic_height'] * 0.2:
                        valid = False
                
                if valid:
                    find_chain(current_chain + [node])
                    found_extension = True
            
            if not found_extension:
                final_paths.append(current_chain)

        # Optimization: Start chains only from the lowest found C-numbers
        if candidates:
            min_c = min(c['c_num'] for c in candidates)
            start_nodes = [c for c in candidates if c['c_num'] <= min_c + 2]
            
            for c in start_nodes:
                find_chain([c])
            
        if not final_paths:
            return {}
            
        def path_score(p):
            # Prioritize length, then total combined score (Intensity + MS)
            return (len(p), sum(n['combined_score'] for n in p))
            
        best_path = max(final_paths, key=path_score)
        
        return {item['name']: item['rt'] for item in best_path}

def _fit_rt_curve(known_alkanes):
    """
    Fits a curve to the known alkanes (Carbon Num vs RT).
    Returns a function that predicts RT given Carbon Num.
    """
    if not known_alkanes or len(known_alkanes) < 2:
        return None

    # Unpack
    c_nums = np.array([x[0] for x in known_alkanes])
    rts = np.array([x[1] for x in known_alkanes])
    
    # Model: RT = a * NC^2 + b * NC + c (Polynomial degree 2)
    try:
        if len(known_alkanes) >= 3:
             z = np.polyfit(c_nums, rts, 2)
             p = np.poly1d(z)
             return p
        else:
             z = np.polyfit(c_nums, rts, 1) # Linear fallback
             p = np.poly1d(z)
             return p
    except Exception as e:
        print(f"Error fitting curve: {e}")
        return None

def calculate_retention_index(current_rt, ri_markers):
    """
    Calculates RI for a given RT using standard markers.
    ri_markers: dict { "C8": 4.5, "C9": 5.2 ... } of identified alkanes.
    current_rt: float, retention time in minutes.
    
    Returns: float (RI) or None
    """
    if not ri_markers:
        return None
        
    # parse and sort
    parsed = []
    for k, t in ri_markers.items():
        try:
            nc = int(k[1:])
            parsed.append((nc, t))
        except:
            pass
            
    parsed.sort(key=lambda x: x[0])
    
    if not parsed:
        return None

    # Find bounding alkanes
    prev_alkane = None
    next_alkane = None
    
    # Exact match?
    for nc, rt in parsed:
        if abs(rt - current_rt) < 0.001:
            return nc * 100.0
    
    # Interpolation case
    for i in range(len(parsed) - 1):
        if parsed[i][1] <= current_rt <= parsed[i+1][1]:
            prev_alkane = parsed[i] # (nc, rt)
            next_alkane = parsed[i+1] # (nc, rt)
            break
            
    # Extrapolation or failed interpolation
    if not (prev_alkane and next_alkane):
        predictor = _fit_rt_curve(parsed)
        if not predictor:
            return None
            
        # Case: Below first alkane
        if current_rt < parsed[0][1]:
            c_first = parsed[0][0]
            curr_c = c_first
            
            # Walk backwards until we find a virtual alkane with RT < current_rt
            while True:
                curr_c -= 1
                pred_rt = predictor(curr_c)
                
                # Safety break for unreasonable searches
                if curr_c < 1: 
                    return None
                    
                if pred_rt < current_rt:
                    prev_alkane = (curr_c, pred_rt)
                    
                    # Next bound logic
                    next_c = curr_c + 1
                    if next_c == c_first:
                         next_alkane = parsed[0]
                    else:
                         next_alkane = (next_c, predictor(next_c))
                    break
        
        # Case: Above last alkane
        elif current_rt > parsed[-1][1]:
            c_last = parsed[-1][0]
            curr_c = c_last
            
            # Walk forward
            while True:
                curr_c += 1
                pred_rt = predictor(curr_c)
                
                if curr_c > 100: # Safety
                    return None
                    
                if pred_rt > current_rt:
                    next_alkane = (curr_c, pred_rt)
                    
                    prev_c = curr_c - 1
                    if prev_c == c_last:
                        prev_alkane = parsed[-1]
                    else:
                        prev_alkane = (prev_c, predictor(prev_c))
                    break

    if prev_alkane and next_alkane:
        rt_scan = current_rt
        rt_prev = prev_alkane[1]
        rt_next = next_alkane[1]
        nc_prev = prev_alkane[0]
        
        try:
           # Formula: ((RT(scan) - RT(prev))/(RT(next) - RT(prev)) + NC)*100
           fraction = (rt_scan - rt_prev) / (rt_next - rt_prev)
           ri = (fraction + nc_prev) * 100.0
           return ri
        except ZeroDivisionError:
           return None

    return None

