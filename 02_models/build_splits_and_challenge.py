"""Prepare reproducible case-ID partitions; does not assume FE results exist."""
from pathlib import Path
import hashlib,json
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
ROOT=Path(__file__).resolve().parents[1]
source=ROOT/"02_models"/"design_grid_5016.csv"
out=ROOT/"03_results"/"splits"
out.mkdir(exist_ok=True,parents=True)
df=pd.read_csv(source)
assert len(df)==5016 and df.case_id.is_unique
seeds=[42,123,2026,3407,9999]
stratum=df.storeys.astype(str)+"_"+df.soil+"_"+df.system
idx=np.arange(len(df))
devcal,test=train_test_split(idx,test_size=753,
                              random_state=seeds[0],stratify=stratum)
dev,cal=train_test_split(devcal,test_size=752,
                          random_state=seeds[0],stratify=stratum.iloc[devcal])
fit,early=train_test_split(dev,test_size=352,
                            random_state=seeds[1],stratify=stratum.iloc[dev])
assert (len(dev),len(cal),len(test),len(fit),len(early))==(3511,752,753,3159,352)
sets=dict(development=dev,fit=fit,early_stopping=early,calibration=cal,test=test)
assert len(set(dev)&set(cal))==0 and len(set(dev)&set(test))==0
assert len(set(cal)&set(test))==0 and set(fit).isdisjoint(early)
for name,ix in sets.items():
    s=df.iloc[np.sort(ix)][["case_id","storeys","soil","system","placement"]]
    s.to_csv(out/(name+"_case_ids.csv"),index=False)
grouped=[]
for col in ("storeys","soil","placement"):
    for value in sorted(df[col].unique()):
        part=df.loc[df[col]==value,["case_id"]].copy()
        part["split_type"]=col
        part["held_out_group"]=str(value)
        grouped.append(part)
pd.concat(grouped,ignore_index=True).to_csv(out/"grouped_holdout_case_ids.csv",index=False)
assert sum(len(x) for x in grouped)==3*len(df)
# Explicit independent 14-storey design challenge. Results are not yet simulated.
challenge=df.loc[df.storeys==12].sample(n=250,random_state=2026).copy()
challenge["source_12storey_id"]=challenge["case_id"]
challenge["storeys"]=14
challenge["case_id"]="OOD14_"+challenge["source_12storey_id"]
challenge.to_csv(out/"14storey_challenge_design_250.csv",index=False)
manifest={
  "status":"DESIGN_SPLITS_ONLY_NO_FE_RESULTS",
  "design_sha256":hashlib.sha256(source.read_bytes()).hexdigest(),
  "split_seed":seeds[0],"inner_seed":seeds[1],"repeated_training_seeds":seeds,
  "n_planned":len(df),"n_development":len(dev),"n_calibration":len(cal),
  "n_test":len(test),"n_fit":len(fit),"n_early_stopping":len(early),
  "grouped_protocols": {
    "storeys":sorted(map(int,df.storeys.unique())),
    "soil":sorted(df.soil.unique().tolist()),
    "placement":sorted(df.placement.unique().tolist())
  },
  "challenge":{"height":14,"n":250,"seed":2026,
     "source":"randomly selected 12-storey design descriptors changed to 14 storeys",
     "status":"UNSIMULATED"}
}
(out/"split_manifest.json").write_text(json.dumps(manifest,indent=2),encoding="utf-8")
print(json.dumps(manifest,indent=2))
