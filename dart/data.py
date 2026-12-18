"""Streamed data access. Every file is read over HTTPS into memory; nothing is written to disk.

Source: replication package of Salzano et al., "An Empirical Analysis of Vulnerability Detection Tools for Solidity Smart
Contracts Using Line Level Manually Annotated Vulnerabilities" (2026), github.com/fsalzano/Empirical-Analysis-of-
Vulnerability-Detection-Tools-for-Solidity-Smart-Contracts. It provides, for 2,182 contracts (SmartBugs-results sample,
SmartBugs-Curated, ZEUS), line-level manual labels, the source code, the DASP-mapped findings of 19 analysers from
SmartBugs 2.0, and GPT-4o detections.
"""
import io, json, re, urllib.request
import numpy as np
import pandas as pd

REPO = "fsalzano/Empirical-Analysis-of-Vulnerability-Detection-Tools-for-Solidity-Smart-Contracts"
COMMIT = "main"
BASE = f"https://raw.githubusercontent.com/{REPO}/{COMMIT}/"
CLASSES = ["access_control", "arithmetic", "denial_service", "reentrancy", "unchecked_low_calls", "bad_randomness",
           "front_running", "time_manipulation"]
_GPT_NAMES = {"reentrancy": "reentrancy", "access control": "access_control", "access_control": "access_control",
              "arithmetic": "arithmetic", "unchecked": "unchecked_low_calls", "unchecked_low_level_calls": "unchecked_low_calls",
              "front running": "front_running", "front_running": "front_running", "denial of service": "denial_service",
              "denial_of_service": "denial_service", "time manipulation": "time_manipulation",
              "time_manipulation": "time_manipulation", "bad randomness": "bad_randomness", "bad_randomness": "bad_randomness"}


def fetch(path, timeout=300):
    req = urllib.request.Request(BASE + path, headers={"User-Agent": "research-client"})
    return urllib.request.urlopen(req, timeout=timeout).read()


def _classes_in(text):
    return {m.strip() for m in re.findall(r":\s*([A-Za-z_ ]+?)\s*;", str(text))} & set(CLASSES)


def load():
    """Returns a dict with
    meta   DataFrame(index=contract id): source, code
    Y      DataFrame 0/1 gold labels (manual, line-level aggregated to contract) for the eight classes
    V      float array [n, tools, classes]: 1 flagged, 0 analysed and not flagged, nan tool failed / cannot report class
    tools  list of tool names; cover  DataFrame tools x classes (can the tool report the class at all, per DASP mapping)
    gpt    DataFrame 0/1 GPT-4o detections for the contracts it was run on
    """
    s = pd.read_csv(io.BytesIO(fetch("csvs/sample_of_interest_with_code.csv")))
    s = s.drop_duplicates("contract").set_index("contract")
    log = pd.read_csv(io.BytesIO(fetch("vulnerabilities_log.csv")))
    mp = pd.read_csv(io.BytesIO(fetch("smartbugs-results/metadata/vulnerabilities_mapping_DASP.csv")))
    keep = s.index.intersection(log["File name"].unique())
    s = s.loc[sorted(keep)]
    Y = pd.DataFrame([{c: int(c in _classes_in(t)) for c in CLASSES} for t in s.tag], index=s.index)

    tools = sorted(log.Tool.unique())
    cover = pd.DataFrame(0, index=tools, columns=CLASSES)
    mp["tool"] = mp.Tools.str.lower().str.strip()
    for t in tools:
        rows = mp[mp.tool == t.split("-")[0]]
        for c in CLASSES:
            cover.loc[t, c] = int(rows[c].astype(str).str.lower().eq("true").any()) if len(rows) else 0
    # a tool whose mapped output contains a class is able to report it, whatever the mapping file says
    for t, g in log.groupby("Tool"):
        for c in set().union(*[_classes_in(x) for x in g.Mapped_findings]):
            cover.loc[t, c] = 1

    pos = {k: i for i, k in enumerate(s.index)}; tix = {t: j for j, t in enumerate(tools)}
    V = np.full((len(s), len(tools), len(CLASSES)), np.nan)
    cov = cover.values.astype(bool)
    for t, f, m in zip(log.Tool, log["File name"], log.Mapped_findings.astype(str)):
        if f not in pos or "Error/Fail" in m:
            continue
        found = _classes_in(m); j = tix[t]
        V[pos[f], j, cov[j]] = 0.0
        for k, c in enumerate(CLASSES):
            if c in found:
                V[pos[f], j, k] = 1.0

    gpt_rows = {}
    for name in ("gpt_analysis/sb_gpt_results.json", "gpt_analysis/sb_gpt_curated_results.json"):
        for x in json.loads(fetch(name)):
            key = re.sub(r"\.sol$", "", str(x.get("name", "")))
            r = gpt_rows.setdefault(key, {c: 0 for c in CLASSES})
            c = _GPT_NAMES.get(str(x.get("vulnerability", "")).strip().lower())
            if c:
                r[c] = 1
    gpt = pd.DataFrame.from_dict(gpt_rows, orient="index").reindex(columns=CLASSES)
    gpt = gpt.loc[gpt.index.intersection(s.index)]
    meta = pd.DataFrame({"source": s.label, "code": s.contract_code.astype(str)})
    return dict(meta=meta, Y=Y, V=V, tools=tools, cover=cover, gpt=gpt)
