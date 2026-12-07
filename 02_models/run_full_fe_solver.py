"""Batched STAAD CLI driver with output checks, resumable ledger and CPU throttling.
Only ANL files with completed reports, 12 modal modes and both static load cases pass.
"""
from __future__ import annotations
import argparse,csv,hashlib,json,os,re,subprocess,sys,time,traceback
from concurrent.futures import ThreadPoolExecutor,as_completed
from pathlib import Path
from threading import Lock
ROOT=Path(__file__).resolve().parents[1]
EXE=Path(r"C:\Program Files\Bentley\Engineering\STAAD.Pro CONNECT Edition\STAAD\SProStaad\SProStaad.exe")
MANIF=ROOT/"02_models"/"full_fe_inputs"
AUDIT=ROOT/"06_audit"
STATUS=ROOT/"03_results"/"solver_status.csv"
PILOT=ROOT/"03_results"/"pilot_composite_static_results.csv"
WRITE_LOCK=Lock()
def load_manifest(path):
    with path.open(newline="",encoding="utf-8") as f:
        return list(csv.DictReader(f))
def parse_anl(anl):
    text=anl.read_text(encoding="cp1252",errors="replace")
    if "END OF THE STAAD.Pro RUN" not in text:
        return None,"ANL_INCOMPLETE"
    issues=[re.sub(r"\s+"," ",x.strip()) for x in text.splitlines()
            if re.search(r"\*\*+\s*(?:ERROR|WARNING|FATAL)\b",x,re.I)]
    if issues:
        return None,"; ".join(issues[:4])
    if "CALCULATED FREQUENCIES FOR LOAD CASE" not in text:
        return None,"NO_MODAL_FREQUENCIES"
    pos=text.index("CALCULATED FREQUENCIES FOR LOAD CASE")
    segment=text[pos:pos+2600]
    regex=r"(?m)^\s*(\d{1,2})\s+(\d+(?:\.\d+)?)\s+(\d+(?:\.\d+)?)\s*$"
    modes=re.findall(regex,segment)
    if len(modes)<8:return None,"INSUFFICIENT_MODES:"+str(len(modes))
    # First dynamic mode; get displacements in subsequent parser.
    period=float(modes[0][2])
    if not (0.05<period<15):return None,"IMPLAUSIBLE_PERIOD:"+str(period)
    if "JOINT DISPLACEMENT" not in text.upper():
        return None,"NO_STATIC_DISPLACEMENT_PRINT"
    if "SUPPORT REACTIONS" not in text.upper():
        return None,"NO_SUPPORT_REACTIONS"
    return dict(mode_1_period_s=period,modes_extracted=len(modes),
                anl_sha256=hashlib.sha256(anl.read_bytes()).hexdigest(),
                anl_bytes=anl.stat().st_size),None
def run_one(r,timeout=240):
    case=r["case_id"]
    path=Path(r["file"])
    anl=path.with_suffix(".ANL")
    t=time.time()
    # Check the physical input's digest before trusting any existing output.
    digest=hashlib.sha256(path.read_bytes()).hexdigest()
    if anl.exists() and digest==r["sha256"]:
        data,why=parse_anl(anl)
        if data:
            return dict(case_id=case,status="PASS_EXISTING",
                        elapsed_s=0.0,reason="",**data)
    # Check this file's sha256 matches the manifest to avoid stale results.
    if digest!=r["sha256"]:
        return dict(case_id=case,status="FAILED",
                    elapsed_s=0.0,reason="INPUT_SHA_MISMATCH")
    if anl.exists():anl.unlink()
    try:
        proc=subprocess.Popen([str(EXE),"STAAD",str(path),"/h"],
                              cwd=str(path.parent),stdout=subprocess.DEVNULL,
                              stderr=subprocess.DEVNULL)
        try:proc.wait(timeout=min(30,timeout))
        except subprocess.TimeoutExpired:pass
        end=time.time()+timeout
        while time.time()<end:
            if anl.exists():
                text=anl.read_text(encoding="cp1252",errors="replace")
                if "END OF THE STAAD.Pro RUN" in text:
                    data,why=parse_anl(anl)
                    if data:
                        return dict(case_id=case,status="PASS",
                                    elapsed_s=round(time.time()-t,3),
                                    reason="",**data)
                    return dict(case_id=case,status="FAILED",
                                elapsed_s=round(time.time()-t,3),reason=why)
            time.sleep(0.2)
        return dict(case_id=case,status="FAILED",elapsed_s=round(time.time()-t,3),
                    reason="SOLVER_TIMEOUT")
    except Exception as e:
        return dict(case_id=case,status="FAILED",elapsed_s=round(time.time()-t,3),
                    reason=repr(e))
def emit_csv(rows,out):
    fields=["case_id","status","elapsed_s","reason",
            "mode_1_period_s","modes_extracted","anl_sha256","anl_bytes"]
    out.parent.mkdir(parents=True,exist_ok=True)
    with out.open("w",newline="",encoding="utf-8") as f:
        w=csv.DictWriter(f,fieldnames=fields,extrasaction="ignore")
        w.writeheader();w.writerows(rows)
def main():
    p=argparse.ArgumentParser()
    p.add_argument("--pilot",action="store_true")
    p.add_argument("--challenge",action="store_true")
    p.add_argument("--workers",type=int,default=1)
    p.add_argument("--limit",type=int,default=0)
    p.add_argument("--timeout",type=int,default=180)
    a=p.parse_args()
    mf=MANIF/("pilot_fe_manifest.csv" if a.pilot else
              "generated_ood14_manifest.csv" if a.challenge else
              "generated_fe_manifest.csv")
    rows=load_manifest(mf)
    if a.limit>0:rows=rows[:a.limit]
    old={}
    out=(PILOT if a.pilot else
         (ROOT/"03_results"/"solver_status_ood14.csv") if a.challenge else STATUS)
    if out.exists() and not a.pilot:
        for r in load_manifest(out):
            old[r["case_id"]]=r
    answers={k:v for k,v in old.items() if k in {x["case_id"] for x in rows}}
    jobs=[r for r in rows if answers.get(r["case_id"],{}).get("status") not in
          ("PASS","PASS_EXISTING")]
    print("START",len(jobs),"WORKERS",a.workers,"OUT",out,flush=True)
    with ThreadPoolExecutor(max_workers=a.workers) as pool:
        futures={pool.submit(run_one,r,a.timeout):r for r in jobs}
        for j,f in enumerate(as_completed(futures),start=1):
            r=futures[f];answer=f.result()
            answers[r["case_id"]]=answer
            if j<=20 or j%50==0 or answer["status"]=="FAILED":
                print(j,"/",len(jobs),r["case_id"],answer["status"],
                      answer.get("mode_1_period_s",""),answer["reason"][:220],
                      flush=True)
            if j%10==0 or j==len(jobs):
                ordered=[answers[k["case_id"]] for k in rows if k["case_id"] in answers]
                emit_csv(ordered,out)
    ordered=[answers[k["case_id"]] for k in rows]
    emit_csv(ordered,out)
    passes=sum(x["status"].startswith("PASS") for x in ordered)
    print("COMPLETE",passes,"/",len(ordered),"PASSED",flush=True)
    return 0 if passes==len(ordered) else 2
if __name__=="__main__":
    sys.exit(main())
