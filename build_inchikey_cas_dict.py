import gzip
import re
import json
from collections import defaultdict, Counter

def build_dict():
    synonym_file = r'c:\GIT projects\ChEvE\MassSpec libraries\CASfinder\CID-Synonym-filtered.gz'
    inchikey_file = r'c:\GIT projects\ChEvE\MassSpec libraries\CASfinder\CID-InChI-Key.gz'
    output_file = r'c:\GIT projects\ChEvE\MassSpec libraries\inchikey_to_cas_dict.json.gz'

    cas_regex = re.compile(r'^\d{2,7}-\d{2}-\d$')

    # STEP 1: Parse Synonyms -> CID -> list of valid CAS numbers
    cid_to_cas_list = defaultdict(list)
    print("PASS 1: Parsing Synonyms for CAS numbers...", flush=True)
    with gzip.open(synonym_file, 'rt', encoding='utf-8') as f:
        for line in f:
            parts = line.strip().split('\t')
            if len(parts) == 2:
                cid, syn = parts
                if cas_regex.match(syn):
                    cid_to_cas_list[cid].append(syn)
                    
    print(f"Found {len(cid_to_cas_list)} CIDs with at least one CAS.", flush=True)

    # STEP 2: Parse InChIKeys to build skeleton consensus
    print("PASS 2: Parsing InChIKeys to count CAS per skeleton...", flush=True)
    skeleton_to_cas_counter = defaultdict(Counter)
    
    with gzip.open(inchikey_file, 'rt', encoding='utf-8') as f:
        for line in f:
            parts = line.strip().split('\t')
            if len(parts) >= 3:
                cid, inchi, inchikey = parts
                if cid in cid_to_cas_list:
                    skeleton = inchikey.split('-')[0]
                    for cas in cid_to_cas_list[cid]:
                        skeleton_to_cas_counter[skeleton][cas] += 1
                        
    print(f"Counted CAS frequencies for {len(skeleton_to_cas_counter)} skeletons.", flush=True)

    # Resolve consensus
    skeleton_to_consensus_cas = {}
    for skeleton, counter in skeleton_to_cas_counter.items():
        if counter:
            best_cas, count = counter.most_common(1)[0]
            skeleton_to_consensus_cas[skeleton] = best_cas
            
    # Free memory
    del skeleton_to_cas_counter
    del cid_to_cas_list
    
    # STEP 3: Second pass over InChIKeys to build final dict for ALL keys
    print("PASS 3: Re-parsing InChIKeys to generate final dictionary mapping...", flush=True)
    
    inchikey_to_cas = {}
    with gzip.open(inchikey_file, 'rt', encoding='utf-8') as f:
        for line in f:
            parts = line.strip().split('\t')
            if len(parts) >= 3:
                inchikey = parts[2]
                skeleton = inchikey.split('-')[0]
                consensus_cas = skeleton_to_consensus_cas.get(skeleton)
                if consensus_cas:
                    # Overwriting is fine since all keys with this skeleton map to the same CAS
                    inchikey_to_cas[inchikey] = consensus_cas

    print(f"Final dictionary size: {len(inchikey_to_cas)} entries.", flush=True)

    print(f"Saving to {output_file}...", flush=True)
    with gzip.open(output_file, 'wt', encoding='utf-8') as f:
        json.dump(inchikey_to_cas, f)
        
    print("Done!", flush=True)

if __name__ == '__main__':
    build_dict()
