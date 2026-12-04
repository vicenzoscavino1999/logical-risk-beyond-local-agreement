"""Reconstruct the quantitative statements from the public data directory."""
from decimal import Decimal, localcontext
from fractions import Fraction
from functools import lru_cache
from pathlib import Path
import hashlib
import json
import re
import sys
import importlib.util

import networkx as nx
import numpy as np

HERE = Path(__file__).resolve().parent
PUBLIC = HERE.parent / "reproduccion_publica"
sys.dont_write_bytecode = True
sys.path.insert(0, str(PUBLIC))
from src.core.extracts import array, extract
from src.stage6_paper import verify_manuscript as archived
from src.stage5_deployable.comparisons import calculate
from src.stage5_deployable.statistics import exact_tail


def counts(n):
    return f"{int(n):,}".replace(",", "{,}")


def probability(value):
    if value < Fraction(1, 10**15):
        return r"<10^{-15}"
    with localcontext() as ctx:
        ctx.prec = 12
        d = Decimal(value.numerator) / Decimal(value.denominator)
        if d < Decimal(".001"):
            mantissa, exponent = format(d, ".2E").split("E")
            return mantissa + r"\times10^{" + str(int(exponent)) + "}"
        return format(d, ".3g")


@lru_cache(maxsize=1)
def matching_control():
    replay = json.loads((HERE / "nphys_matching_dem.json").read_bytes())
    source = extract("dem_control")
    assert replay["bootstrap"] == source["bootstrap"] and replay["seed"] == source["seed"]
    assert replay["shots"] == source["synthetic_shots_per_model"]
    points = {}
    for cell in ("w3Z10", "w5Z10", "w7Z10"):
        run, model = replay["cells"][cell], source["cells"][cell]["model"]
        assert (run["model"], run["syndromes"], run["outcomes"]) == (
            model["model_sha256"], model["syndromes_sha256"], model["logical_outcomes_sha256"])
        points[cell] = {row["retention"]: row for row in run["points"]}
        assert len(run["points"]) == 3 and set(points[cell]) == {90, 80, 50}
        for quota, row in points[cell].items():
            assert row["kept"] * 100 == quota * replay["shots"]
            assert 0 < row["gap"] <= row["kept"] and 0 <= row["lee"] <= row["kept"]
            assert row["rr"] == row["lee"] / row["gap"]
    return points


@lru_cache(maxsize=1)
def common_noise():
    data = json.loads((HERE/"nphys_common_noise.json").read_text("utf8"))
    assert [v["distance"] for v in data["cells"]] == [3,5,7]
    for row in data["cells"]:
        assert row["kept"] == retained(data["shots"],90)
        assert row["lee"]-row["gap"] == row["lee_only"]-row["gap_only"]
        assert row["ratio"] == row["lee"]/row["gap"] and row["defined"] == 4000
    return data


def archive_macros(text):
    return dict(re.findall(r"\\csname [qx]:(\w+)\\endcsname\{(.*)\}$",text,re.M))


@lru_cache(maxsize=1)
def archived_tables():
    return archived.expected(), archived.transfer_blocks()


def surface_tie():
    from itertools import combinations
    from functools import reduce
    from operator import xor
    from src.core.codes import build_surface_code_circuit, extract_exact_observable_sector_dem
    from src.core.island_decoder import IslandDecoder
    model, _ = extract_exact_observable_sector_dem("surface Z", build_surface_code_circuit(5, 3, .002))
    assert not model.silent_probs
    columns = [sum(1 << v for v in ends) for ends in model.mech_dets]
    faults = (0, 1, 34, 158)
    syndrome = reduce(xor, (columns[e] for e in faults))
    bits = np.array([(syndrome >> i) & 1 for i in range(model.num_detectors)], dtype=np.uint8)
    decoded = IslandDecoder(model, inner="mlc").decode_shot(bits)
    assert decoded.structural_zero and not decoded.mle_fallbacks and decoded.max_post_fail_exact == 0
    inside = sorted(e for island in decoded.islands for e in island.mechs)
    correct = next(h for h in combinations(inside, 4) if reduce(xor,(columns[e] for e in h)) == syndrome)
    assert int(np.bitwise_xor.reduce(model.mech_obs[list(correct)])) == int(decoded.obs_pred[0]) == 1
    assert int(np.bitwise_xor.reduce(model.mech_obs[list(faults)])) == 0
    pairs = {a ^ b for a, b in combinations(columns, 2)}
    assert syndrome and syndrome not in columns and syndrome not in pairs
    assert all((syndrome ^ v) not in pairs for v in columns)
    return syndrome, faults, correct



from src.stage5_deployable.comparisons import mask, retained, seed


def paired_curve(group, weights, fail, left, right, reference, pool=None):
    nb = weights.shape[1]
    totals = np.column_stack([np.bincount(group[m], minlength=nb)
                              for m in (left, left & fail, right, right & fail)])
    boot = weights @ totals.astype(float)
    if pool is not None:
        pool.append(boot)
    with np.errstate(divide="ignore", invalid="ignore"):
        ratios = (boot[:, 1] / boot[:, 0]) / (boot[:, 3] / boot[:, 2])
    good = ratios[~np.isnan(ratios)]
    def number(x):
        return float(x) if np.isfinite(x) else "+inf"
    ci = [number(x) for x in np.quantile(good, [.025, .975], method="inverted_cdf")] if len(good) else None
    kl, kg = int((left & fail).sum()), int((right & fail).sum())
    rr = kl / kg if kg else ("+inf" if kl else None)
    assert ci == reference["IC95_RR"] and len(good) == reference["replicas_RR_definidas"]
    assert rr == reference["RR"]
    return dict(n=int(left.sum()), lee=kl, gap=kg, rr=rr, ci=ci, defined=len(good))


@lru_cache(maxsize=1)
def evidence():
    dep, hw = extract("deployable"), extract("hardware")
    files, curves, halves = {}, {}, {}
    boot_pools={"w":[],"k":[]}
    for key, cell in dep["cells"].items():
        y, lee = array(cell["y"]), array(cell["lee"])
        pos = np.arange(cell["n"]) if cell["position"] is None else array(cell["position"])
        ties = np.random.default_rng(seed("empates/" + key)).permutation(cell["n"])[pos]
        order = np.lexsort((ties, lee))
        if key == "k4Z2":
            ids = np.sort(array(hw["cells"][key]["rows"]["idx"]))
            length = hw["validation"]["instancias"][key]["poblacion_publicada"]
        else:
            ids, length = pos, cell["n"]
        blocks, group = np.unique(ids // 1000, return_inverse=True)
        group = group.ravel()
        rng = np.random.default_rng(seed("bootstrap/" + key))
        weights = rng.multinomial(len(blocks), np.full(len(blocks), 1/len(blocks)), size=4000).astype(float)
        blind, bp = (array(cell[k]).astype(bool) for k in ("blind","bp"))
        bp_order = np.lexsort((ties, ~bp))
        own = array(cell["pred"]["BP+LSD"]) != y
        hardware = key.startswith(("w","k"))
        for j, (predictor, packed) in enumerate(cell["pred"].items()):
            failure = array(packed) != y
            gap = array(cell["gap"][min(j, len(cell["gap"])-1)])
            # BB score columns are ordinal codes in the extract, like hardware gaps.
            ranking = np.lexsort((ties, -gap.astype(np.int64)))
            for q, entry in dep["pilot"]["celdas"][key]["decodificadores"][predictor]["curvas"].items():
                size = int(bp.sum()) if q == "BP_nativo" else retained(len(y), int(q))
                a, b = mask(order, size), mask(ranking, size)
                accumulate=boot_pools[key[0]] if hardware and j==0 and q=="90" else None
                point = paired_curve(group, weights, failure, a, b, entry["pares"]["Lee/G"],accumulate)
                bp_mask=mask(bp_order,size)
                assert int((bp_mask & failure).sum())==entry["riesgos"]["BP"]["k"]
                if key[0]=="k" and j==0:
                    paired_curve(group,weights,failure,bp_mask,b,entry["pares"]["BP/G"])
                assert (point["lee"], point["gap"]) == (entry["riesgos"]["Lee"]["k"], entry["riesgos"]["G"]["k"])
                curves[key, predictor, q] = point
                if hardware and j == 0 and q == "90":
                    def count(m): return int(np.count_nonzero(m))
                    u, v = a & blind, a & ~blind
                    files[key] = dict(total=len(y), kept=size, u=count(u), v=count(v),
                                      fu=count(u & own), fv=count(v & own), xu=count(u & failure),
                                      xv=count(v & failure), compatible=count(u & failure & ~own),
                                      exterior=count(u & failure & own))
                    half = ids < length // 2
                    halves[key] = [[count(h & m),count(h & m & failure)] for h in (half,~half) for m in (a,b)]
    pools = {tag: {field:sum(v[field] for key,v in files.items() if key.startswith(tag))
                   for field in next(iter(files.values()))} for tag in ("w","k")}
    _, interior, _ = calculate()
    assert [pools[tag]["compatible"] for tag in ("w","k")] == [interior["Willow"], interior["Kunlun"]]
    for prefix,name in (("w","Willow"),("k","Kunlun")):
        bn,bk,gn,gk=np.sum(boot_pools[prefix],axis=0).T
        rr=(bk/bn)/(gk/gn)
        reference=dep["pilot"]["primaria"][name]
        ci=np.quantile(rr,[.025,.975],method="inverted_cdf")
        np.testing.assert_array_equal(ci,reference["contrastes"]["Lee"]["IC95_RR"])
        assert pools[prefix]["xu"]+pools[prefix]["xv"]==reference["errores"]["Lee"]
    for basis,distances in (("Z",(3,5,7)),("X",(3,5))):
        for predictor in ("PyMatching","Google-RL"):
            for q in ("90","80","50"):
                series=[curves[f"w{d}{basis}10",predictor,q] for d in distances]
                assert all(a["rr"]<b["rr"] for a,b in zip(series,series[1:]))
                if q!="50":
                    assert all(a["ci"][1]<b["ci"][0] for a,b in zip(series,series[1:]))
    data=dep["bb144"]
    rows={k:array(v) for k,v in data.items() if isinstance(v,dict)}
    nb,group=np.unique(rows["id"]//1000,return_inverse=True)
    entropy=str(dep["second"]["calibracion"]["semilla"])+"/boot/main"
    seed_bb=int.from_bytes(hashlib.blake2s(entropy.encode(),digest_size=4).digest(),"little")
    weights=np.random.default_rng(seed_bb).multinomial(len(nb),np.full(len(nb),1/len(nb)),size=4000).astype(float)
    lo=np.lexsort((rows["ties"],rows["lee"]))
    for j,(pred,col) in enumerate((("BP+LSD","ls"),("Relay-BP","rc"))):
        fail=rows[col]!=rows["y"]
        gaps=rows["g"][:,j]
        go=np.lexsort((rows["ties"],-gaps))
        for q,entry in dep["second"]["BB144"]["estadisticas"][pred]["curvas"].items():
            n=entry["retenidos"]
            lee,gap=mask(lo,n),mask(go,n)
            point=paired_curve(group.ravel(),weights,fail,lee,gap,entry["pares"]["Lee/G"])
            assert (point["lee"],point["gap"])==(entry["riesgos"]["Lee"]["k"],entry["riesgos"]["G"]["k"])
            curves["BB144",pred,q]=point
        for q,x in dep["second"]["pareto"]["BB144/"+pred]["retenciones"].items():
            quota=retained(len(lo),int(q))
            lee,full=mask(lo,quota),mask(go,quota)
            missed=~full & fail & rows["blind"].astype(bool)
            s80=mask(lo,retained(len(lo),80))
            deciles=x["deciles_ciegos_capturados_por_G"]
            assert (int(missed.sum()),int((missed&s80).sum()))==(deciles["n"],deciles["en_80_seguro"])
            for width,band in x["bandas"].items():
                direct=retained(len(lo),100-int(width))
                if direct>quota:
                    assert not band["factible"]
                    continue
                ids=lo[direct:]
                staged=mask(lo,direct)
                staged[ids[np.lexsort((rows["ties"][ids],-gaps[ids]))[:quota-direct]]]=True
                trial=paired_curve(group.ravel(),weights,fail,lee,staged,band["Lee_sobre_dos_etapas"])
                assert trial["gap"]==band["riesgo"]["k"]
    return files, pools, curves, halves


@lru_cache(maxsize=1)
def derive():
    existing, transfer = archived_tables()
    values = {**archive_macros(existing["claims"]), **archive_macros(transfer["values"])}
    dep, ctrl, hw = (extract(n) for n in ("deployable","dem_control","hardware"))
    paper = extract("paper_inputs")
    pilot, second = dep["pilot"], dep["second"]
    bb = second["BB144"]
    vals = hw["validation"]["instancias"]
    catalogue = extract("catalogues")
    groups, _, timing = calculate()
    pvalues = {k:exact_tail(tuple(v)) for k,v in groups.items()}
    def staged(key):
        return second["pareto"]["BB144/"+key]["retenciones"]["90"]["bandas"]["20"]
    # The public BB simulation filenames encode the physical rate in thousandths.
    bb72_key=next(k for k in dep["cells"] if k.startswith("b72_") and
                  len(array(dep["cells"][k]["y"]))==pilot["primaria"]["BB72"]["filas"])
    values.update(
        bbRate=str(bb["p"]), bbSmallRate=str(int(bb72_key.split("_")[-1])/1000),
        bbScored=counts(pilot["primaria"]["BB72"]["filas"]),
        simN=counts(ctrl["synthetic_shots_per_model"]), bbN=counts(bb["n"]),
        bbBandN=counts(staged("BP+LSD")["sondeados"]), bootstrap=counts(ctrl["bootstrap"]["replicates"]),
        blockN=counts(ctrl["bootstrap"]["block"]),
        distinctBB=counts(len({row[1] for row in catalogue["bb144"]})),
        minGap=str(min(row[1+catalogue["header"].index("Delta_lo")] for row in catalogue["intervals"])),
        nativeK=vals["k4Z1"]["control_autores"]["version"], prepK=counts(vals["k4Z1"]["control_autores"]["BP_fallos"]),
        pubK=counts(vals["k4Z1"]["control_autores"]["publicado_fallos_archivo"]),
        prepX=counts(vals["k6X1"]["control_autores"]["BP_fallos"]),pubX=counts(vals["k6X1"]["control_autores"]["publicado_fallos_archivo"]),
        timeRelay=f"{timing['Relay-BP']['speed']:.2f}",
    )
    bb72_witness = paper["science"]["b3_v5"]["payload"]["BB72_degree_example"]
    labels = lambda vals: r",\allowbreak ".join(str(x) for x in vals)
    syn5, wrong5, right5 = surface_tie()
    values.update(tieSyndrome=str(syn5), tieWrong=labels(wrong5), tieCorrect=labels(right5))
    example = catalogue["bb144"][0]
    assert len(example[0]) == 7 and example[4] == 5
    header = catalogue["header"]
    cases = [g for g in catalogue["groups"] if g[header.index("peso")] == 7]
    assert all(g[header.index("w_ext_fail_lo")] == g[header.index("w_ext_fail_hi")] == 7
               and g[header.index("w_global")] == g[header.index("w_loc")] == 5 for g in cases)
    values.update(exSmallFaults=labels(z["e"] for z in bb72_witness["X"]),
                  exSmallLocal=labels(z["e"] for z in bb72_witness["Y"]),
                  exSmallTrue=str(bb72_witness["true_class"]), exSmallPred=str(bb72_witness["prediction"]),
                  exLargeFaults=labels(example[0]))
    assert values["distinctBB"]=="3{,}533" and values["minGap"]=="2"
    values["comparisonsK"]=values["kAll"]
    values["tiesSurface"]=counts(paper["science"]["m2_punto_ciego_d5"]["fallos_aceptados"]["4"]["por_Delta"]["0"]["historias"])
    w=dep["witnesses"]["willow"]
    grid=max(abs(float.fromhex(e[2])) for e in w["edges"])/(2**24-1)
    graph=nx.MultiGraph()
    for a,b,weight,mark in w["edges"]:
        raw=float.fromhex(weight)
        graph.add_edge(a,w["nd"]+mark if b is None else b,raw=Fraction(raw),grid=round(raw/grid))
    for unit in ("raw","grid"):
        ds=nx.single_source_dijkstra_path_length(graph,77,weight=unit)
        values["gap"+unit]=f"{float(abs(ds[w['nd']]-ds[w['nd']+1])*(grid if unit=='grid' else 1)):.9f}"
    spec=importlib.util.spec_from_file_location("qec_public_statistics",PUBLIC/"tests/test_statistics.py")
    mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod)
    g0,g1=mod.kunlun_witness()
    values.update(kGlobal=f"{g0:+.5f}",kOutside=f"{g1:+.5f}")
    raw=dep["cells"]["k4Z1"];kw=dep["witnesses"]["kunlun"];hwk=hw["cells"]["k4Z1"]
    ordered=array(hwk["syndrome"])[np.argsort(array(hwk["rows"]["idx"]))]
    assert int.from_bytes(ordered[516].tobytes(),"little")==kw["target"] and array(raw["y"])[516]==kw["y"] and array(raw["pred"]["OSD-CS7"])[516]==kw["pred"]
    values.update(kTarget=str(kw["target"]),kPred=str(kw["pred"]),kObserved=str(kw["y"]))
    row=dep["bb144"];g=array(row["g"]);agree=array(row["ls"])==array(row["rc"])
    assert agree[65] and abs(array(row["wls"])[65]+g[65,0]-array(row["wr"])[65]-g[65,1])<1e-11
    values.update(gL=f"{g[65,0]:+.5f}",gR=f"{g[65,1]:+.5f}",classBB=str(array(row["ls"])[65]),
                  agreeBB=counts(agree.sum()),oppositeBB=counts((g[agree,0]*g[agree,1]<0).sum()))
    for key,value in pvalues.items():
        tag={"Willow":"W","Kunlun":"K","BB72":"S","BP+LSD":"L","Relay-BP":"R","band/BP+LSD":"BL","band/Relay-BP":"BR"}[key]
        values["test"+tag]=probability(value)
    files,pools,curves,_=evidence()
    for tag,v in pools.items():
        for field,num in v.items():
            values[tag+field.capitalize()]=counts(num)
        for field,num in dict(NonPct=100*v["v"]/v["kept"],BlindPct=100*v["fu"]/(v["fu"]+v["fv"]),
                              RiskU=100*v["fu"]/v["u"],RiskN=100*v["fv"]/v["v"]).items():
            values[tag+field]=f"{num:.2f}"
        values[tag+"StratRR"]=f"{(v['fv']/v['v'])/(v['fu']/v['u']):.1f}"
    for (k,p,q),row in curves.items():
        if k[0]=="w" and q in ("90","80","50"):
            prefix=k+{"Google-RL":"Google","PyMatching":"Match","BP+LSD":"LSD"}[p]+q
            for field in ("lee","gap"):values[prefix+field]=counts(row[field])
            values[prefix+"rr"]=f"{row['rr']:.2f}" if isinstance(row['rr'],(float,int)) else "--"
    for cell, quotas in matching_control().items():
        values[cell+"DemMatch90rr"] = f"{quotas[90]['rr']:.2f}"
    models=[c["DEM"]["BP+LSD"] for c in ctrl["cells"].values()]
    values.update(modelLow=f"{min(x['RR'] for x in models):.3f}", modelHigh=f"{max(x['RR'] for x in models):.3f}",
                  blindCeil=f"{max(x['blind_failure_share']['rate'] for x in models)*100:.0f}")
    for pred,tag in (("BP+LSD","L"),("Relay-BP","R")):
        values["msBand"+tag]=f"{timing[pred]['band_ms']:.2f}"
        values["msFull"+tag]=f"{timing[pred]['full_ms']:.2f}"
        values["errBand"+tag]=counts(staged(pred)["riesgo"]["k"])
        values["errFull"+tag]=counts(bb["estadisticas"][pred]["curvas"]["90"]["riesgos"]["G"]["k"])
    from nphys_hardware_strata import hardware_strata
    baseline, classes, exchanged = hardware_strata()
    for tag, processor in (("w", "Willow"), ("k", "Kunlun")):
        v = baseline[tag]
        for key in ("u","v","fu","fv"):
            values[tag+"Pre"+key.capitalize()] = counts(v[key])
        values[tag+"PreBlind"] = f"{100*v['fu']/(v['fu']+v['fv']):.2f}"
        risk = pilot["primaria"][processor]["errores"]
        values[tag+"Reduction"] = f"{100*(1-risk['G']/risk['Lee']):.1f}"
    values["allPreU"] = counts(sum(baseline[t]["u"] for t in ("w","k")))
    un = classes["Kunlun","unanimous"]
    for suffix, (den, fail) in zip(("Less", "Tie", "More"), un, strict=True):
        values["risk"+suffix] = f"{100*fail/den:.2f}"
    values["kunClassShots"] = f"{100*un[:2,0].sum()/un[:,0].sum():.2f}"
    values["kunClassErrors"] = f"{100*un[:2,1].sum()/un[:,1].sum():.2f}"
    from nphys_kunlun_calibration import calibration
    _, cal = calibration()
    assert cal["supported"] <= cal["test"] <= cal["kept"] <= cal["incoming"]
    values["kunTestYield"] = f"{100*cal['kept']/cal['incoming']:.2f}"
    values["kunSupportedPct"] = f"{100*cal['supported']/cal['test']:.2f}"
    values.update(kunBrierGain=f"{cal['gain']:.2f}", kunBrierLo=f"{cal['interval'][0]:.2f}",
                  kunBrierHi=f"{cal['interval'][1]:.2f}", kunBrierTrain=counts(cal["train"]),
                  kunBrierTest=counts(cal["test"]), kunBrierSupported=counts(cal["supported"]))
    all_kept = classes["Kunlun","all"]
    values["kunAllClassErrors"] = f"{100*all_kept[:2,1].sum()/all_kept[:,1].sum():.2f}"
    values["exchangeN"] = counts(exchanged["size"])
    for tag, pred in (("Google","Google-RL"),("Match","PyMatching")):
        delta = np.diff(exchanged[pred], axis=1).ravel()
        for label, n in zip(("Out","In","Other","Net"), [*delta, delta.sum()], strict=True):
            values["exchange"+tag+label] = counts(abs(n))
    comparisons = [paper["context"]["g3_tanda1_analisis/abierto_"+phase]["confirmatorios"]["O09_"+rule]
                   for phase in ("evaluation","validation") for rule in ("lee","xie")]
    assert all(x["fallos_aceptados_rival"] == 0 for x in comparisons)
    xie_n, = {x["aceptados_por_metodo"] for x in comparisons}
    values["xieKept"] = counts(xie_n)
    values["xieRate"] = "0.002"  # Physical rate in the separate three-round benchmark.
    uniform = common_noise()
    values["commonRate"] = str(uniform["rate"])
    values["commonN"] = counts(uniform["shots"])
    for row in uniform["cells"]:
        values["commonRR"+str(row["distance"])] = f"{row['ratio']:.2f}"
    record = {k:array(dep["bb144"][k]) for k in ("ties","lee","g","ls","rc","y")}
    local_order = np.lexsort((record["ties"],record["lee"]))
    n = len(local_order)
    low = retained(n,80)
    quota = retained(n,90)
    tail = local_order[low:]
    for j,(tag,field) in enumerate((("L","ls"),("R","rc"))):
        g = record["g"][:,j]
        full = mask(np.lexsort((record["ties"],-g)),quota)
        band = mask(local_order,low)
        band[tail[np.lexsort((record["ties"][tail],-g[tail]))[:quota-low]]] = True
        fail = record[field] != record["y"]
        assert (band & fail).sum() == int(values["errBand"+tag])
        assert (full & fail).sum() == int(values["errFull"+tag])
        values["fullOnly"+tag] = counts((full & ~band & fail).sum())
        values["bandOnly"+tag] = counts((band & ~full & fail).sum())
    rows=[]
    def table_row(name,ret,left,right,est):
        assert abs(left/right-est["RR"])<1e-12
        lo,hi=est["IC95_RR"]
        prefix="tab"+str(len(rows))
        printed=dict(Kept=counts(ret),Left=counts(left),Right=counts(right),RR=f"{est['RR']:.3f}",
                     Low=f"{lo:.3f}",High=f"{hi:.3f}")
        for key,value in printed.items():values[prefix+key]=value
        show=lambda key:r"\result{"+prefix+key+"}"
        rows.append(rf"{name} & {show('Kept')} & {show('Left')} & {show('Right')} & "
                    rf"\({show('RR')}\;[{show('Low')},\,{show('High')}]\) \\")
    for k,name in [("Kunlun","Kunlun, BP+OSD-CS-7"),("Willow","Willow, Google-RL"),("BB72","BB72, BP+LSD")]:
        x=pilot["primaria"][k]
        table_row(name,x["retenidos"],x["errores"]["Lee"],x["errores"]["G"],x["contrastes"]["Lee"])
    for pred in ("BP+LSD","Relay-BP"):
        x=bb["estadisticas"][pred]["curvas"]["90"]
        table_row("BB144, "+pred,x["retenidos"],x["riesgos"]["Lee"]["k"],x["riesgos"]["G"]["k"],x["pares"]["Lee/G"])
    rows.append(r"\addlinespace\multicolumn{5}{@{}l}{\emph{Probe the least confident fifth by cluster score}}\\")
    for pred in ("BP+LSD","Relay-BP"):
        x=staged(pred)
        table_row("BB144, "+pred,x["riesgo"]["n"],bb["estadisticas"][pred]["curvas"]["90"]["riesgos"]["Lee"]["k"],
                  x["riesgo"]["k"],x["Lee_sobre_dos_etapas"])
    return values,"\n".join(rows)+"\n"


def products(source):
    values,table=derive()
    used=set(re.findall(r"\\result\{(\w+)\}",source+"\n"+table))
    return {"nphys_values.tex":"".join(r"\expandafter\def\csname np@"+k+r"\endcsname{"+str(values[k])+"}\n" for k in sorted(used)),
            "nphys_table.tex":table}
