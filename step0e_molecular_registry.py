"""Shared, read-only interface to Step 1 outputs. No molecular recuration."""
from step0d_result_layout import result_root
from pathlib import Path
import pandas as pd
import numpy as np

DEFAULT_DIR = Path(__file__).resolve().parent
SET_NAMES = ["Literature", "Approved", "ChEMBL", "DrugCentral"]
LEGACY_NAMES = {"Literature":"literature", "Approved":"approved", "ChEMBL":"chembl", "DrugCentral":"DrugCentral"}

def load_registry(data_dir=DEFAULT_DIR):
    root = result_root("1", Path(data_dir))
    path = root / "01 - dataset" / "ro5_physicochemical_descriptors.csv"
    if not path.is_file():
        raise FileNotFoundError(f"Run Step 1 first: {path}")
    ds = pd.read_csv(path, keep_default_na=False, dtype={"name":str,"inchikey":str,"smiles_std":str,"method":str})
    required = {"set","name","smiles_std","inchikey","method","MW","SlogP","HBD","HBA","TPSA","NRotB","ro5_class"}
    if required - set(ds.columns): raise ValueError(f"Missing Step 1 columns: {required-set(ds.columns)}")
    if set(ds.set) != set(SET_NAMES) or ds.duplicated(["set","inchikey"]).any(): raise ValueError("Invalid Step 1 collection registry")
    if not ds.inchikey.str.fullmatch(r"[A-Z]{14}-[A-Z]{10}-[A-Z]").all() or ds.smiles_std.eq("").any(): raise ValueError("Invalid Step 1 molecular identity")
    if not ds.loc[ds.set.eq("Literature"),"method"].isin(["CM","AIM"]).all(): raise ValueError("Missing or invalid Step 1 literature labels")
    report = pd.read_csv(root / "02 - curation audit" / "dedup_log.csv")
    removed = pd.read_csv(root / "02 - curation audit" / "removed_compounds.csv",keep_default_na=False)
    observed = ds.groupby("set").size().to_dict()
    if observed != report.set_index("set").n_final.to_dict(): raise ValueError("Step 1 registry/report counts differ")
    counts = removed.groupby("set").size().to_dict()
    if any(r.n_input != r.n_final+counts.get(r.set,0) for r in report.itertuples()): raise ValueError("Step 1 removal audit counts differ")
    keys = {k:set(v.inchikey) for k,v in ds.groupby("set")}
    overlap = {"literature & approved":len(keys["Literature"] & keys["Approved"]),"literature & chembl":len(keys["Literature"] & keys["ChEMBL"]),"approved & chembl":len(keys["Approved"] & keys["ChEMBL"])}
    if keys["DrugCentral"] & set.union(*(keys[k] for k in SET_NAMES[:3])): raise ValueError("Unexpected DrugCentral overlap")
    return ds,report,overlap,removed

def analysis_registry(data_dir=DEFAULT_DIR):
    ds,report,overlap,removed=load_registry(data_dir)
    d=ds.copy()
    d["smiles_raw"]=d["smiles"] if "smiles" in d else d["smiles_std"]
    d["input_smiles"]=d["smiles_raw"]
    d["smiles"]=d["smiles_std"]
    d["group"]=np.where(d.set.eq("Literature"),d.method,d.set)
    d["id"]=d.name.where(d.name.ne(""),d.set+"_"+d.index.astype(str))
    d["inchikey_flat"]=d.inchikey.str.split("-").str[0]
    d["row_index"]=np.arange(len(d))
    return d,report,overlap,removed

def dcns_registry(data_dir=DEFAULT_DIR):
    ds,report,overlap,_=load_registry(data_dir)
    ds["set"]=ds.set.map(LEGACY_NAMES)
    report["set"]=report.set.map(LEGACY_NAMES)
    return ds,report,overlap
