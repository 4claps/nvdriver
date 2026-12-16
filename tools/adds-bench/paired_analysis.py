# SPDX-License-Identifier: MIT
"""Fail-closed paired run analysis; confidence intervals use independent pairs."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import statistics
from run import analyse

METRICS = {"completion_p50": lambda s:s["completion_interval_ns"]["p50"],
           "completion_p95": lambda s:s["completion_interval_ns"]["p95"],
           "completion_p99": lambda s:s["completion_interval_ns"]["p99"],
           "host_batch": lambda s:s["median_host_batch_ns"],
           "process_cpu": lambda s:s["median_process_cpu_ns"]}


def require(ok, message):
    if not ok:
        raise ValueError(message)


def median_ci(values):
    """Conservative distribution-free two-sided >=95% median interval."""
    require(len(values)>=8 and all(math.isfinite(v) and v>0 for v in values),
            "at least eight finite positive independent pair ratios required")
    ordered=sorted(values)
    n=len(ordered)
    k=1
    for candidate in range(1,n//2+1):
        tail=sum(math.comb(n,j) for j in range(candidate))
        if 40*tail>2**n:
            break
        k=candidate
    return {"median_ratio":statistics.median(ordered),
            "interval_95":[ordered[k-1],ordered[-k]],
            "nominal_coverage":1-2*sum(math.comb(n,j) for j in range(k))/2**n}


def read_run(path):
    m=json.loads((path/"metadata.json").read_text())
    require(m["status"]=="validated" and m["returncode"]==0,"run not validated")
    require(m["binding_before"]==m["binding_after"],"binding changed")
    raw=(path/"raw.csv").read_bytes()
    require(hashlib.sha256(raw).hexdigest()==m["raw_sha256"],"raw evidence hash mismatch")
    s=analyse(raw.decode(),m["rounds"],m["waiters"])
    require(s==json.loads((path/"summary.json").read_text()),"summary differs from raw evidence")
    return m,s


def compare(entries, root, case):
    require(case in {f"{m}-{n}-{p}" for m in ("stream","event","timeline") for n in (1,8,64,512) for p in ("idle","sparse","dense")}, "invalid case")
    results=[]
    ids=set()
    matched=None
    labels={}
    for e in entries:
        if e["case"]!=case:
            continue
        pair=e["pair"]
        require(type(pair) is int and pair>=0 and pair not in ids,"duplicate pair")
        ids.add(pair)
        order=e["order"]
        require(sorted(order)==["nvdriver","stock"],"invalid pair order")
        runs={}
        for arm in order:
            path=root/case/str(pair)/arm
            m,s=read_run(path)
            require(m["pair_id"]==pair and m["arm"]==arm,"pair or arm mismatch")
            require((m["mode"],m["waiters"],m["pattern"],m["rounds"])==
                    (e["mode"],e["waiters"],e["pattern"],e["rounds"]),"workload mismatch")
            require(case==f'{m["mode"]}-{m["waiters"]}-{m["pattern"]}',"case mismatch")
            require(isinstance(m["matched_config"],dict) and bool(m["matched_config"]),"missing configuration")
            b=m["binding_before"]
            require(b["pci_driver"]=="nvidia" if arm=="stock" else b["pci_driver"]=="nvidia_rs",
                    "unexpected driver arm")
            if arm=="stock":
                gpu=m.get("gpu_bdf_uuid_name_driver_util_clocks_temp")
                require(isinstance(gpu,list) and len(gpu)==8 and gpu[3]==m["matched_config"].get("stock_version"),
                        "stock driver version not observed")
            common={k:m[k] for k in ("kernel","binary_sha256","source_sha256","runner_sha256","shader_sha256","matched_config")}
            common["device"]={k:v for k,v in b.items() if k!="pci_driver"}
            if matched is None:
                matched=common
            require(common==matched,"unmatched configuration or binary")
            identity=(m["label"],b["pci_driver"],m.get("module_version"))
            require(arm not in labels or labels[arm]==identity,"mixed arm identity")
            labels[arm]=identity
            runs[arm]=(m,s)
        require(runs[order[0]][0]["utc_epoch"]<runs[order[1]][0]["utc_epoch"],"pair order mismatch")
        ratios={}
        for key,metric in METRICS.items():
            stock=metric(runs["stock"][1]); candidate=metric(runs["nvdriver"][1])
            ratios[key]=stock/candidate if stock>0 and candidate>0 else None
        results.append({"pair":pair,"order":order,"ratios":ratios})
    require(len(results)>=8,"insufficient complete pairs")
    require(sum(r["order"][0]=="stock" for r in results)*2==len(results),"unbalanced pair order")
    return {"case":case,"pairs":len(results),"ratios":results,"metrics":{
        key:median_ci([r["ratios"][key] for r in results]) if all(r["ratios"][key] is not None for r in results)
        else {"status":"unavailable_zero_metric"} for key in METRICS},
        "limitation":"Conditional on independent pairs and operator-declared configuration; no proof of fixed clocks or isolation."}


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--plan",type=Path,required=True)
    p.add_argument("--root",type=Path,required=True)
    p.add_argument("--case",required=True)
    p.add_argument("--output",type=Path,required=True)
    a=p.parse_args()
    result=compare(json.loads(a.plan.read_text())["entries"],a.root,a.case)
    with a.output.open("x") as f:
        json.dump(result,f,indent=2)
        f.write("\n")
