import gzip

def peek_file(filename, n_lines=20):
    print(f"--- First {n_lines} lines of {filename} ---")
    with gzip.open(filename, 'rt', encoding='utf-8') as f:
        for i, line in enumerate(f):
            if i >= n_lines:
                break
            print(repr(line.strip()))
            
if __name__ == '__main__':
    peek_file(r'c:\GIT projects\ChEvE\MassSpec libraries\CASfinder\CID-InChI-Key.gz')
    peek_file(r'c:\GIT projects\ChEvE\MassSpec libraries\CASfinder\CID-Synonym-filtered.gz')
