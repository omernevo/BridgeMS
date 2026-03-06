import nistchempy as nist, inspect
with open("nist_src.py", "w", encoding="utf-8") as f:
    f.write(inspect.getsource(nist.compound))
