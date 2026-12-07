"""Generate 250 *unseen* 14-storey FE cases using the same model assumptions.
The source values are design descriptors, not measured responses.
"""
from __future__ import annotations
from pathlib import Path
import importlib.util,csv,json
import pandas as pd
ROOT=Path(__file__).resolve().parents[1]
src=ROOT/"03_results"/"splits"/"14storey_challenge_design_250.csv"
dest=ROOT/"02_models"/"full_fe_inputs"/"generated_ood14_manifest.csv"
modulefile=ROOT/"02_models"/"generate_full_fe.py"
spec=importlib.util.spec_from_file_location("new_fe_generator",modulefile)
module=importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)
rows=[]
df=pd.read_csv(src,keep_default_na=False)
assert len(df)==250 and df.case_id.is_unique
for c in df.to_dict("records"):
    rows.append(module.produce(c))
assert all(c["storeys"]==14 for c in rows)
with dest.open("w",newline="",encoding="utf-8") as f:
    w=csv.DictWriter(f,fieldnames=list(rows[0]))
    w.writeheader();w.writerows(rows)
print("OOD_CREATED",len(rows),"FILE",dest,flush=True)
