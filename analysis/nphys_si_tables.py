"""Typeset the per-file transfer and band measurements from the public extracts."""
import numpy as np
from nphys_numbers import array, extract, evidence, matching_control, common_noise
from nphys_hardware_strata import hardware_strata
from nphys_kunlun_calibration import calibration


def cell_name(key):
    if key.startswith("b") and "_" in key:
        code, rate = key[1:].split("_")
        return f"BB{code} (0.00{rate})"
    return key.upper() if key[0] in "wk" else key


def paired_tables():
    data = extract("deployable")
    files,pools,curves,halves=evidence()
    def line(items):
        return " & ".join(str(x) for x in items)+r" \\"
    def fmt(value):
        if value is None:return "--"
        if value=="+inf":return r"\(\infty\)"
        return f"{value:.3f}"
    def bounds(ci):
        return "--" if ci is None else "["+", ".join(fmt(v) for v in ci)+"]"
    def asrows(items):
        return [line(v) for v in items]
    before, classes, exchanges = hardware_strata()
    cross=[];sens=[]
    for k,v in [*files.items(),("Willow",pools["w"]),("Kunlun",pools["k"])]:
        cross.append(line([cell_name(k) if k in files else k, f'{v["xu"]+v["xv"]:,}',f'{v["xv"]:,}',
                           f'{v["xu"]:,}',f'{v["exterior"]:,}',f'{v["compatible"]:,}']))
        if k in halves:
            sens.append(line([cell_name(k),*[f"{err:,}/{n:,}" for n,err in halves[k]]]))
    both = []
    for k,v in [*files.items(),("Willow",pools["w"]),("Kunlun",pools["k"])]:
        tag = {"Willow":"w","Kunlun":"k"}.get(k,k)
        pre = before[tag]
        for label, group in (("All",pre),("90",v)):
            u,w,fu,fw = (group[z] for z in ("u","v","fu","fv"))
            rate = lambda x,n: f"{100*x/n:.2f}" if n else "--"
            both.append(line([cell_name(k) if k in files else k, label, f"{fu:,}/{u:,}",
                              f"{fw:,}/{w:,}",rate(u,u+w),rate(fu,fu+fw)]))
        assert pre["u"]+pre["v"] == v["total"]
    control=[]
    for k,models in extract("dem_control")["cells"].items():
        for which in ("hardware","DEM"):
            x=models[which]["BP+LSD"]
            def rate(f):return f'{x[f]["k"]:,}/{x[f]["n"]:,}'
            control.append(line([cell_name(k),which,rate("blind_retained"),rate("blind_failure_share"),
                                 x["lee"]["k"],x["gap"]["k"],fmt(x["RR"]),bounds(x["IC95_RR"])]))
    matching_rows = []
    matches = matching_control()
    for quota in (90,80,50):
        for cell, quotas in matches.items():
            sim = quotas[quota]
            hw = curves[cell,"PyMatching",str(quota)]
            assert hw["n"] == sim["kept"]
            matching_rows.append(line([cell_name(cell),quota,f'{sim["kept"]:,}',
                                       f'{sim["lee"]:,}',f'{sim["gap"]:,}',fmt(sim["rr"]),
                                       bounds(sim["ci"]),fmt(hw["rr"]),bounds(hw["ci"])]))
        if quota != 50:
            matching_rows.append(r"\addlinespace[2pt]")
    models_table = "\n".join([
        r"\begin{table}[H]\centering\small\setlength{\tabcolsep}{3pt}",
        r"\caption{Equal-yield comparisons on hardware and on samples from the calibrated detector error models (DEM). Lee and Gap count retained errors. Ratios divide risk under Lee by risk under the gap. Intervals resample paired blocks within each source.}\label{tab:models}",
        r"\begin{tabular}{@{}llrrrrrr@{}}",
        r"\multicolumn{8}{@{}l}{\textbf{a}\quad BP+LSD at 90\% retention}\\",
        r"\toprule File & Source & U/kept & U/errors & Lee & Gap & Ratio & 95\% interval\\\midrule",
        *control, r"\bottomrule\end{tabular}\par",
        r"\smallskip{\footnotesize U/kept and U/errors give the unanimous fractions of Lee-retained shots and errors.}\par\medskip",
        r"\begin{tabular}{@{}lrrrrrrrr@{}}",
        r"\multicolumn{9}{@{}l}{\textbf{b}\quad PyMatching on ten-round Willow \(Z\) memories}\\",
        r"\toprule & & & \multicolumn{4}{c}{DEM} & \multicolumn{2}{c}{Hardware}\\",
        r"\cmidrule(lr){4-7}\cmidrule(l){8-9}",
        r"File & Yield (\%) & Kept & Lee & Gap & Ratio & 95\% interval & Ratio & 95\% interval\\\midrule",
        *matching_rows, r"\bottomrule\end{tabular}\end{table}"])
    note2=[long_table("BP+LSD before selection (All) and at 90 per cent Lee retention per file. Counts are errors/shots within each stratum. The final columns give the unanimous shares of shots and of errors. Kunlun starts with the published leakage-filtered population. A dash denotes an empty denominator.",
              "tab:strata","llrrrr","File & Yield & Unanimous & Other & U/shots (\\%) & U/errors (\\%)",both),
           long_table("Errors at the same Lee quota for Google-RL on Willow and BP+OSD-CS-7 on Kunlun. Other and Unanimous refer to the BP+LSD support. The final columns count unanimous errors whose measured outcome requires an exterior label or admits an interior explanation.",
              "tab:cross","lrrrrr","File & Errors & Other & Unanimous & Exterior-required & Interior-compatible",cross),
           long_table("Acquisition-order sensitivity of the external predictor at 90 per cent. Cells give errors/kept. Both halves inherit the full-file rankings. The split uses the original acquisition index, including in the sampled Kunlun file.",
              "tab:halves","lrrrr","File & First, Lee & First, gap & Second, Lee & Second, gap",sens),
           models_table]
    rows=[]
    datasets=[(key,item["decodificadores"]) for key,item in data["pilot"]["celdas"].items()]
    bb=data["second"]["BB144"]
    datasets.append((f'BB144 ({bb["p"]})',bb["estadisticas"]))
    for key,decoders in datasets:
        for predictor,stats in decoders.items():
            for q,x in stats["curvas"].items():
                g=x["pares"]["Lee/G"]; rates=x["riesgos"]
                v=curves.get((key,predictor,q),dict(n=rates["Lee"]["n"],lee=rates["Lee"]["k"],
                             gap=rates["G"]["k"],rr=g["RR"],ci=g["IC95_RR"]))
                rows.append(line([cell_name(key),predictor.replace("OSD-CS7","BP+OSD-CS-7"),
                                  "Native" if q=="BP_nativo" else q,f'{v["n"]:,}',
                                  f'{v["lee"]:,}',f'{v["gap"]:,}',fmt(v["rr"]),bounds(v["ci"])]))
    first_table=long_table("Lee and gap selection for each file and predictor. Native is the retention set by belief-propagation convergence. Lee and Gap count errors at equal retention. The ratio divides risk under Lee by risk under the gap. A positive risk divided by zero gives infinity. If both risks vanish, the ratio and interval are undefined. Willow X at distance seven has one round.",
                           "tab:all-transfer","lllrrrrr","File & Predictor & Quota & Kept & Lee & Gap & Ratio & 95\\% interval",rows)
    kunlun=[]
    for key,item in datasets:
        if not key.startswith("k"):continue
        for q,x in item["OSD-CS7"]["curvas"].items():
            r=x["riesgos"];p=x["pares"]
            assert r["G"]["k"]<min(r["Lee"]["k"],r["BP"]["k"])
            kunlun.append(line([cell_name(key),"Native" if q=="BP_nativo" else q,r["Lee"]["n"],r["Lee"]["k"],
                                r["BP"]["k"],r["G"]["k"],fmt(p["Lee/G"]["RR"]),bounds(p["Lee/G"]["IC95_RR"]),
                                fmt(p["BP/G"]["RR"]),bounds(p["BP/G"]["IC95_RR"])]))
    assert len(kunlun)*2==60
    ktable=long_table("Kunlun BP+OSD-CS-7 at equal retention. Lee, BP and Gap count errors under the cluster score, convergence flag and exact signed gap. The two ratios divide the corresponding risks by the risk under the gap. Intervals resample paired blocks.",
                      "tab:kunlun","llrrrrrrrr","File & Quota & Kept & Lee & BP & Gap & Lee/G & Interval & BP/G & Interval",kunlun)
    bands = ("15", "20", "30", "50", "100")
    rows = []
    for key, data_set in data["second"]["pareto"].items():
        dataset, predictor = key.split("/")
        for quota, entry in data_set["retenciones"].items():
            columns = []
            for width in bands:
                band = entry["bandas"][width]
                if band["factible"]:
                    assert band["riesgo"]["n"] == entry["Lee"]["n"]
                    columns.append(str(band["riesgo"]["k"]))
                else:
                    columns.append("--")
            rows.append(" & ".join([cell_name(dataset), predictor.replace("OSD-CS7", "BP+OSD-CS-7"), quota, f'{entry["Lee"]["n"]:,}',
                                    str(entry["Lee"]["k"]), *columns]) + r" \\")
    second_table = long_table(
        "Retained errors under selective gap scoring. The numbered columns give the "
        "percentage probed after ranking by Lee. A dash means that direct acceptance alone "
        "exceeds the final quota. The full-width column ranks all rows by gap.",
        "tab:all-bands", "llrrrrrrrr", r"File & Predictor & Quota (\%) & Kept & Lee & 15 & 20 & 30 & 50 & 100", rows)

    packed = data["bb144"]
    order = np.lexsort((array(packed["ties"]), array(packed["lee"])))
    n = len(order)
    timed = []
    for j, predictor in enumerate(("BP+LSD", "Relay-BP")):
        base = array(packed["tlee"]).sum() + (array(packed["trelay"]).sum() if j else 0.0)
        probe = array(packed["per"])[:, j]
        points = data["second"]["pareto"]["BB144/"+predictor]["retenciones"]["90"]["bandas"]
        times = []
        for width in bands:
            size = points[width]["sondeados"]
            idx = order[n-size:]
            times.append(f"{1000*(base + probe[idx].sum())/n:.2f}")
        timed.append(" & ".join([predictor, *times]) + r" \\")
    time_table = long_table(
        "Measured BB144 milliseconds per incoming shot at 90 per cent retention. Every "
        "column includes the base scoring time on all shots and the probe times on the "
        "searched shots. Column headings give the percentage probed.",
        "tab:band-times", "lrrrrr", "Predictor & 15 & 20 & 30 & 50 & 100", timed)
    class_rows=[]
    for key in [k for k,l in classes if l=="unanimous"]:
        for scope in ("all","unanimous"):
            strata = classes[key,scope]
            cells = [f"{f:,}/{n:,}" if n else "--" for n,f in strata]
            total = strata[:,1].sum()
            share = f"{100*strata[:2,1].sum()/total:.2f}" if total else "--"
            class_rows.append(line([key.upper() if key!="Kunlun" else key, scope, *cells, share]))
    class_table = long_table(r"BP+LSD at 90 per cent Lee retention. Columns give measured errors/shots by the minimum fault counts in the model. The last column is the percentage of the indicated errors with \(F\le C\). Dashes denote empty strata or zero total errors.",
        "tab:classrisk","llrrrr",r"File & Kept subset & \(F<C\) & \(F=C\) & \(F>C\) & Share (\%)",class_rows)
    exchange_rows=[]
    for pred in ("Google-RL","PyMatching","BP+LSD"):
        for label, (left,right) in zip(("Exterior required","Interior compatible","Non-unanimous"),exchanges[pred],strict=True):
            exchange_rows.append(line([pred,label,left,right,f"{right-left:+d}"]))
    exchange_table=long_table("W3X10 at 80 per cent retention. Errors on shots kept exclusively by Lee or by the matching gap. Change counts additional errors retained on switching to the gap. The support is that of BP+LSD for every predictor.",
        "tab:swaps","llrrr","Predictor & Measured class & Lee only & Gap only & Change",exchange_rows)
    uniform_rows=[line([v["distance"],f'{v["kept"]:,}',f'{v["lee"]:,}',f'{v["gap"]:,}',
                        f'{v["ratio"]:.3f}',bounds(v["ci"]),v["lee_only"],v["gap_only"]])
                  for v in common_noise()["cells"]]
    uniform_table=long_table("Common circuit-noise control. PyMatching errors at 90 per cent retention in simulated ten-round surface memories. Ratios divide Lee risk by gap risk. The last columns give discordant errors; intervals resample paired blocks.",
        "tab:commonnoise","rrrrrrrr","Distance & Kept & Lee & Gap & Ratio & 95\\% interval & Lee only & Gap only",uniform_rows)
    calibration_files, pooled = calibration()
    brier_rows = []
    for key, row in [*calibration_files.items(), ("Pooled", pooled)]:
        brier_rows.append(line([cell_name(key), f'{100*row["kept"]/row["incoming"]:.2f}', f'{row["train"]:,}', f'{row["test"]:,}',
                                f'{row["supported"]:,}', f'{row["base"]:.5f}', f'{row["adjusted"]:.5f}',
                                f'{row["gain"]:.2f}']))
    brier_rows += [r"\midrule", line(["Pooled (bands)", f'{100*pooled["kept"]/pooled["incoming"]:.2f}', f'{pooled["train"]:,}', f'{pooled["test"]:,}',
                                     r"\textemdash", f'{pooled["band_base"]:.5f}',
                                     f'{pooled["band_adjusted"]:.5f}', f'{pooled["band_gain"]:.2f}'])]
    brier_table = long_table(r"Held-out failure-risk estimates on locally unanimous Kunlun shots retained by Lee. Kept is the percentage of incoming test shots passing the training cutoff before restriction to unanimity. Supported counts test shots eligible for the within-score adjustment. Brier scores average squared error over every test shot. Gain is the percentage reduction from the Lee-only score. The final row uses Lee quantile bands; its adjustment requires no exact-score match.",
        "tab:calibration","lrrrrrrr",r"File & Kept (\%) & Training & Test & Supported & Lee only & Lee + sign & Gain (\%)", brier_rows)
    return {"si_strata_controls.tex":"\n\n".join((class_table,exchange_table,uniform_table,brier_table))+"\n",
            "si_hardware_tables.tex":"\n\n".join(note2)+"\n",
            "si_operating_points.tex":"\n\n".join((first_table,ktable,second_table,time_table))+"\n"}


def long_table(caption, label, alignment, heading, rows):
    return "\n".join([r"\begingroup\small\setlength{\tabcolsep}{3pt}",
                      r"\setlength{\LTcapwidth}{.94\linewidth}",
                      r"\begin{longtable}{@{}" + alignment + r"@{}}",
                      r"\caption{" + caption + r"}\label{" + label + r"}\\",
                      r"\toprule " + heading + r" \\\midrule\endfirsthead",
                      r"\multicolumn{" + str(len(alignment)) + r"}{l}{\emph{Supplementary Table \thetable\ (continued)}}\\",
                      r"\toprule " + heading + r" \\\midrule\endhead",
                      r"\bottomrule\endfoot", *rows, r"\end{longtable}\endgroup"])
