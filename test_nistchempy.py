import nistchempy as nist
search = nist.search.run_search("67-64-1", "cas", cGC=True)
cmpd = search.compounds[0]
gc = cmpd.get_gas_chromatography()
print("getType gc:", type(gc))
for g in gc:
    print(g)
    print(dir(g))
    break
