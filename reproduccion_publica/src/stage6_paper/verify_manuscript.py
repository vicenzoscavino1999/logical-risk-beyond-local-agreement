"""Audit the arXiv source, its numerical tables, original files and compiled citations."""
import hashlib
import json
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
from fractions import Fraction
from math import ceil, exp, floor, log

sys.dont_write_bytecode = True
sys.set_int_max_str_digits(0)
from . import generar_figuras as plots
from ..core.extracts import extract
from ..core.finite_model import ROOT

HERE = ROOT / "manuscript"
BASE = "fb3178f8160f30797fd1a074a4163af11d3b0adfebf6490a9f5546fe95854cf9"
FIGS = "f90abf8ac20c552376f6f1979cd8e81f7263a65a942caa0768755e2c3ba95f75"
MARK = re.compile(r"^%<data:(\w+)>\n(.*?)^%</data>$", re.M | re.S)
SEALED_BLOCKS = "c4ef59ef315b8061284a161262f004e4110fbef9f31164e9d40062e6ce0c5aaa"
NUMERICAL_PROSE = "68b4ce3b423a2b5458355e2d32f0169e9dddf19008f7a7823f78a1a1c3910a76"
CELLS = "w3Z10 w3X10 w5Z10 w5X10 w7Z1 w7X1 w7Z10 k4Z1 k4X1 k4Z2 k6Z1 k6X1".split()
LABELS = "W3Z10 W3X10 W5Z10 W5X10 W7Z1 W7X1 W7Z10 K4Z1 K4X1 K4Z2 K6Z1 K6X1".split()
ROWS = list(zip(CELLS, LABELS))


def digest(content):
    return hashlib.sha256(content).hexdigest()


def row(*fields):
    return " & ".join(map(str, fields)) + r" \\"


def percent(value, places=3):
    return "--" if value is None else f"{100 * value:.{places}f}"


def ci(pair):
    return "--" if pair is None else "[" + ", ".join(percent(x) for x in pair) + "]"


def ratio(k, n, k0, n0):
    return f"{k*n0/(n*k0):.2f}" if n and n0 and k0 else "--"


def upper(x, digits):
    whole, frac = divmod(ceil(x * 10**digits), 10**digits)
    return f"{whole}.{frac:0{digits}d}"




def curve(label, published):
    """Paired vector traces on linear axes. Collapse only identical successive coordinates."""
    styles = [("[] 0 d", published["A_nulidad"])]
    variants = published["B_tamano"]
    styles.extend(zip(("[4 2] 0 d", "[1 1.4] 0 d", "[4 1 1 1] 0 d"), variants.values()))
    assert list(variants)==["dentro_de_aceptados","sin_corte_pfail_con_MLC","solo_tamano_incluye_fallback"]
    full=published["sin_postseleccion"]
    ymax=max(row[d]["tasa"] or 0 for series in [r for _,r in styles]+[[full]]
             for row in series for d in ("islas","comparador"))
    top=max(1,ceil(100*ymax)) if ymax>=.01 else max(.01,ceil(10000*ymax)/100)
    draw=["0.82 G 0.35 w 0 0 m 0 70 l 180 70 l S 0 0 m 180 0 l S 90 0 m 90 -2 l S"]
    for d,color in (("islas","0.09 0.35 0.57"),("comparador","0.71 0.22 0.18")):
        draw.append(color+" RG 0.75 w")
        for dash,series in styles:
            points=[]
            for r in series:
                if r[d]["n"]:
                    xy=f"{180*r['retencion']['tasa']:.4f} {7000*r[d]['tasa']/top:.4f}"
                    if not points or xy!=points[-1]:
                        points.append(xy)
            if points:
                draw.append(dash+" "+points[0]+" m "+" ".join(x+" l" for x in points[1:])+" S")
                if series is published["A_nulidad"]:
                    for xy in points:
                        x,y=map(float,xy.split())
                        draw.append(f"{x-.60:.4f} {y-.60:.4f} 1.2 1.2 re S")
        y=7000*full[d]["tasa"]/top
        draw.append(f"[] 0 d 178.3 {y-1.4:.4f} m 181.7 {y+1.4:.4f} l 178.3 {y+1.4:.4f} m 181.7 {y-1.4:.4f} l S")
    return r"\curvepanel{"+label+"}{"+f"{top:g}"+ "}{"+ "\n".join(draw)+"}"


def expected():
    db = plots.Sources()
    manifest = extract("paper_inputs")
    data, tables = [], {}
    for entry, build in zip(manifest["figures"], (plots.fig1, plots.fig2, plots.fig3, plots.fig4, plots.fig5), strict=True):
        db.used.clear()
        fig, values = build(db)
        plots.plt.close(fig)
        assert json.loads(json.dumps(values)) == entry["plotted_data"], entry["name"]
        assert {f"results/{k}.json": db.hashes[k] for k in db.used} == entry["inputs"]
        data.append(entry["plotted_data"])
    assert len(db.cache) == 19
    a, b, _, d, e = data
    h = db.read("b3_residuo_pesado")["payload"]
    ext = db.read("b3_exterior_l_ext")["payload"]["syndromes"]
    validation=db.read("b4_hardware_validacion")
    temporal=db.read("b4_hardware_robustez")
    v,rb=validation["instancias"],temporal["instancias"]
    checked = db.read("b2_varios_solvers_vectorial_resumen")["hgp10"]["contencion_exacta"]
    pay = db.read("b3_distancia_k8")["payload"]
    assert checked["fallos"] == 0 and pay["lower"] == 9 and pay["upper"] == 11
    nulls = h["structure"]["good_interior_radius2_nullity"].values()
    screen = h["census"]["screen"]
    assert plots.rat(screen["relative_error_upper"]) < Fraction("3.742e-14")
    assert all(x["four_row_positive_DP_matches"] for x in ext.values())
    control_rows = h["controls"]["independent_coefficients"].values()
    assert len(control_rows) == 4 and all(len(weights) == 7 for weights in control_rows)
    assert h["controls"]["normal_and_reverse_agree"] and h["controls"]["number_independent"] == 28

    comparison = h["equal_acceptance"]
    through_five = plots.rat(comparison["G4_mass_le5"]["wrong"][1])
    joint_dem = through_five + plots.rat(h["U_light_upper"]) + plots.rat(h["U_heavy_upper"])
    assert upper(through_five * 10**9, 6) == "5.749913"
    assert upper(joint_dem * 10**8, 8) == "7.88701119"
    for law, values in comparison["laws"].items():
        transport = plots.rat(comparison["transport_B2"]["d7"][1]) if law == "ley_circuito" else 1
        joint = plots.rat(values["joint_failure_d7"][1])
        assert joint == transport * joint_dem
        assert plots.rat(values["risk_d7"][1]) == joint / plots.rat(values["acceptance_d7"][0])
    rr = [rb[k]["lecturas"][d["readings"][k]["source_reading"]]["2_punto_ciego"]["con_pfail_definido"]["islas"]
          for k in CELLS]
    rr = [x["RR_cero_sobre_positivo"]["valor"] for x in rr if x["pfail_positivo"]["k"] and x["pfail_cero"]["k"]]
    claims = dict(speed=f"{100*a['recurrence_fraction_saved']:.1f}", old=f"{a['recurrence_seconds'][0]/60:.1f}",
                  new=f"{a['recurrence_seconds'][1]/60:.1f}", exact=checked["comprobados"],
                  calls=f"{e['evaluations']:,}", straddle=e["threshold_straddling"],
                  margin=f"{min(min(z.values()) for z in e['minimum_relative_margins'].values())*1e7:.2f}",
                  sizehi=f"{100*b['mass_fraction_by_size']['6'][0]:.1f}", sizelo=f"{100*b['mass_fraction_by_size']['6'][1]:.1f}",
                  gainhi=f"{b['exterior_bound_gain']['0.002']:.2f}", gainlo=f"{b['exterior_bound_gain']['1e-05']:.1f}",
                  small=f"{b['bb72_gap_counts'][0]:,}", large=f"{sum(t[-1] for t in b['bb144_gap_intervals']):,}",
                  local=sum(b["witness_local_weights"]), low=pay["lower"], high=pay["upper"],
                  deltaA=plots.outward_floor(plots.rat(ext["16778323"]["lower_delta"]["0.0005"]),9),
                  deltaB=plots.outward_floor(plots.rat(ext["16778323"]["lower_delta"]["0.002"]),9),
                  projA=upper(plots.rat(ext["14"]["comparisons"]["4"]["upper_conditional_failure"]),6),
                  projB=upper(plots.rat(ext["14"]["comparisons"]["12"]["upper_conditional_failure"]),6),
                  factor=f"{float(plots.rat(h['T6_over_upper'])):.2f}", tail=f"{float(plots.rat(h['T6']))*1e6:.5f}",
                  heavy=upper(plots.rat(h["U_heavy_upper"])*10**8,6),
                  risk=upper(max(plots.rat(z["risk_d7"][1]) for z in h["equal_acceptance"]["laws"].values())*10**8,6),
                  tailnine=f"{float(plots.rat(h['T9_at_0.002_only']))*1e5:.3f}",
                  centers=len(nulls), minnu=min(nulls), maxnu=max(nulls), pairs=len(h["structure"]["odd_motifs"]),
                  census=f"{sum(h['census']['counts'].values()):,}", retained=f"{h['physical_intervals']['row_count']:,}",
                  controls=h["controls"]["number_independent"], 
                  willow=f"{sum(v[k]['principal']['n'] for k in CELLS if k.startswith('w')):,}",
                  kunlun=f"{sum(v[k]['principal']['n'] for k in CELLS if k.startswith('k')):,}",
                  total=f"{sum(z['principal']['n'] for z in v.values()):,}", pilot=sum(z['piloto']['n'] for z in v.values() if z.get('piloto')),
                  ranks=f"{sum(z['principal']['punto_ciego']['rango_cotejado'] for z in v.values()):,}",
                  above=d['cells_above_threshold'], rrmin=f"{min(rr):.3f}", rrmax=f"{max(rr):.3f}",
                  exlo=f"{d['zero_score_exceedance_factors'][0]*0.1:.3f}", exhi=f"{d['zero_score_exceedance_factors'][1]*0.1:.3f}")
    assert len(rr) == 9 and sum(z["principal"]["punto_ciego"]["cero_no_estructural"] +
                                z["principal"]["punto_ciego"]["estructural_no_cero"] for z in v.values()) == 0
    for key in ("w","k"):
        s = [v[k]["principal"]["punto_ciego"]["fallos_cero_entre_fallos_aceptados"] for k in CELLS if k.startswith(key)]
        claims[key+"share"] = percent(sum(x["k"] for x in s)/sum(x["n"] for x in s),2)
    for rule in ("R0","R1","R2"):
        x=min(plots.rat(law["rules"][rule]["factor_lower"]) for law in h["equal_acceptance"]["laws"].values())
        claims["sep"+rule[-1]] = f"{plots.outward_floor(x,5):.5f}"
    # Construct printed physical witnesses, policy and sampling parameters from the archives.
    structure=h["structure"]
    bb=db.read("b3_distancia_circuito")["payload"]["BB72"]
    assert bb["lower"]==bb["upper"] and h["controls"]["physical_bit"]==0 and h["controls"]["accepted_prediction"]==1
    assert ext["14"]["predicted"]==1 and ext["14"]["true_bit"]==0
    def labels(values):
        return ",".join(map(str,values))
    claims.update(ticks=structure["accepted_max_ticks"],excluded=structure["excluded_centres"],
                  outer=h["currents"]["domains"][0],middle=h["currents"]["domains"][1],
                  ii=structure["pairs_interior_interior"],ib=structure["pairs_interior_boundary"],
                  band=f"{h['controls']['rational_900_to_999']:,}", physical=labels(h["controls"]["physical_witness"]),
                  inside=labels(ext["16778323"]["Y"]),outside=labels(ext["16778323"]["X"]),wrong=labels(ext["14"]["X_wrong"]),
                  bbsmall=bb["lower"],pilotWthree=v["w3Z10"]["piloto"]["n"],pilotWfive=v["w5Z10"]["piloto"]["n"],
                  pilotKfour=v["k4Z1"]["piloto"]["n"],probeseed=validation["semilla"],bootseed=temporal["metodo"]["semilla"],
                  nprobe=f"{v['w7Z10']['principal']['n']:,}",globalmin=db.read("b3_v5")["payload"]["W_observed"]["w_global"],
                  cap=validation["politica"]["cap_nulidad"],reps=f"{temporal['metodo']['replicas']:,}")
    assert h["currents"]["domains"][-1]==h["currents"]["domains"][0]
    for k in ("w3Z10","w5Z10","w7Z10"):
        claims[k+"coverage"]=percent(v[k]["principal"]["aceptacion"]["tasa"],2)
    pair=v['k4Z1']['confirmatorio_sin_piloto']['aceptados']
    k4=rb['k4Z1']['lecturas']['confirmatorio_sin_piloto']
    kr=k4['1_dependencia_temporal']['aceptados']
    claims.update(kb=kr['b'],kc=kr['c'],kd=percent(kr['delta_R']),ki=ci(kr['B1000']['IC95']),
                  kp=f"{float(pair['mcnemar_exacto']['p_bilateral'])*1e30:.2f}",
                  multiple=f"{1000*k4['2_punto_ciego']['aceptados']['islas']['pfail_cero']['tasa']:.1f}",
                  rejected=f"{v['w7Z10']['principal']['rechazos']['nulidad_mayor_12']:,}")
    for code in ('k4Z1','k6X1'):
        audit=v[code]['control_autores']
        claims[code+'diff']=abs(audit['BP_fallos']-audit['publicado_fallos_archivo'])
    classes=rb['w7X1']['lecturas']['principal']['3_tamano_exacto']['por_entero']
    failures=sum(i['islas']['k'] for i in classes)
    assert failures == sum(i['islas']['k'] for i in classes if 5<=i['tamano']<=8)==4
    claims['fourcp']=f"{100*.025**(1/failures):.1f}"
    tables['claims']=[r"\expandafter\def\csname q:"+k+r"\endcsname{"+str(x)+"}" for k,x in sorted(claims.items())]
    tables['gap']=[row(lo,hi,f"{n:,}") for lo,hi,n in b['bb144_gap_intervals']]
    tables['projection']=[row(s,z['L_ext'],k,upper(plots.rat(ext[s]['comparisons'][str(k)]['upper_delta']),6),
                              upper(plots.rat(ext[s]['comparisons'][str(k)]['upper_conditional_failure']),6))
                          for s,z in b['projected_bounds'].items() for k,_ in z['delta']]
    tables['supports']=[row(label,f"{h['census']['counts'][key]:,}",f"{h['census']['path_support_pairs'][key]:,}")
                        for key,label in zip("6 7 8 9 10".split(),("6","7",r"8, screen below 900",r"8, exact review",r"8, retained"))]
    tables['cutoffs']=[row(k,*[upper(plots.rat(x[f])*10**8,6) for f in
                ('accepted_failure_sum','non_neutral_background','tail','upper')]) for k,x in h['cutoffs'].items()]
    tables['accept']=[row(label,x['acceptance_d7'][0]['decimal'][0],x['acceptance_d7'][1]['decimal'][1])
                      for key,label in [('ley_dem','DEM'),('ley_circuito','Circuit')] for x in [h['equal_acceptance']['laws'][key]]]
    tables['bridge']=[]
    for distance,inst in db.read('b2_factores_r')['instancias'].items():
        for rate,x in inst['tasas'].items():
            lo=Fraction(x['R_min_certificado'][0]); hi=Fraction(x['R_max_certificado'][1])
            tables['bridge'].append(row(distance[1:],rate,upper((1-lo)*10**12,6),upper((hi-1)*10**12,6)))
    tables['bench']=[]
    # Use short outward enclosures for the printed benchmark, preserving both endpoints.
    for name,cutoffs in a['certified_intervals'].items():
        cols=[]
        for cut in ('4','6'):
            lo,hi=map(Fraction,cutoffs[cut])
            cols.append("["+f"{plots.outward_floor(lo*10**11,3):.3f}"+", "+upper(hi*10**11,3)+"]")
        tables['bench'].append(row(name,*cols))
    for code,label in ROWS + [(x,y+r"$^*$") for x,y in ROWS if v[x].get("piloto")]:
        name="confirmatorio_sin_piloto" if "*" in label else "principal"
        reading=rb[code]["lecturas"][name]
        t=reading["1_dependencia_temporal"]
        for group in ("todos","aceptados"):
            x=t[group]
            paired=v[code][name]["sin_postseleccion" if group=="todos" else "aceptados"]
            assert (x["n"],x["b"],x["c"])==(paired["n"],paired["solo_falla_islas"],paired["solo_falla_comparador"])
            assert x["islas"]["k"]-x["comparador"]["k"]==x["b"]-x["c"]
            tables.setdefault("delta"+group,[]).append(row(label,x["n"],x["islas"]["k"],x["comparador"]["k"],
                    x["b"],x["c"],percent(x["delta_R"]),ci(x["B1000"]["IC95"]),ci(x["B500"]["IC95"])))
            drift=t["deriva"]
            half=[drift[side][group] for side in ("primera_mitad","segunda_mitad")]
            tables.setdefault("drift"+group,[]).append(row(label,*[percent(y[k]) for y in half for k in
                ("riesgo_islas","riesgo_comparador")],percent(drift["sd_entre_bloques_B1000"][group]["delta_R"]["sd"])))
        for group in ("aceptados","con_pfail_definido"):
            data=reading["2_punto_ciego"][group]
            for dec in ("islas","comparador"):
                x=data[dec]; lo,hi=x["pfail_cero"],x["pfail_positivo"]
                def stratum(y):
                    return f"{y['k']}/{y['n']}",ci(y['B1000']['IC95']),ci(y['IC95_CP'])
                tables.setdefault(group+dec,[]).append(row(label,*stratum(lo),*stratum(hi),ratio(lo['k'],lo['n'],hi['k'],hi['n'])))
        strata=reading["2_punto_ciego"]
        for dec in ("islas","comparador"):
            assert strata["aceptados"][dec]["pfail_cero"]==strata["con_pfail_definido"][dec]["pfail_cero"]
        tables.setdefault("sens",[]).append(row(label,*[
            ci(strata[population][dec][score]["B500"]["IC95"])
            for population,score in (("aceptados","pfail_cero"),("con_pfail_definido","pfail_positivo"),
                                     ("aceptados","pfail_positivo")) for dec in ("islas","comparador")]))
        sizes=reading["3_tamano_exacto"]["por_entero"]
        counts=[]
        for dec in ("islas","comparador"):
            groups=[[i[dec] for i in sizes if test(i['tamano'])] for test in
                    (lambda s:s==0,lambda s:s<=4,lambda s:s>4)]
            z,l,g=[(sum(x['k'] for x in group),sum(x['n'] for x in group)) for group in groups]
            counts.extend([f"{g[0]}/{g[1]}",ratio(*g,*z),ratio(*g,*l)])
        tables.setdefault("lifts",[]).append(row(label,*counts))
        series=tables.setdefault('curves'+('one' if code.startswith('w') and '*' not in label else 'two'),[])
        series.append(curve(label,reading['4_curvas']) + (r" \par" if len(series)%2 else r" \hfill"))
    tables['hashes']=[row(label,r"\texttt{"+entry['files']['pdf']['sha256'][:32]+r"}\phantom{0}\texttt{"+entry['files']['pdf']['sha256'][32:]+"}")
                      for label,entry in zip(range(1,6),manifest['figures'])]
    topics=("Certified exponential, distance five","Certified exponential, distance seven","Circuit likelihood ratios",
            "Vector recurrence","Vector benchmark","Circuit distances","Weight-eight distance search",
            "Exterior projections","Heavy residual","Class minima","Final-readout consolidation",
            "Temporal hardware analysis","Paired hardware validation","Bicycle readout catalogue",
            "Surface weight-five catalogue","Three-round surface catalogue","Blind bicycle triples",
            "Exterior veto","Surface blind strata")
    tables['inputs']=[row(topic,r"\texttt{"+hsh+"}") for topic,(_,hsh) in zip(topics,sorted(db.hashes.items()),strict=True)]
    return {k:"\n".join(v) for k,v in tables.items()}


DEVELOPMENT_TERMS = re.compile(
    r"\b(?:frozen|lanes?|regressions?|audit(?:ed|ing|s|or|ors)?|authenticated|verifiers?|sealed|phases?|paper\s+[12])\b",
    re.I,
)
SAMPLE_TERMS = re.compile(r"\b(?:pilots?|confirmatory|probes?)\b", re.I)


TRANSFER = re.compile(r"^%<transfer:(\w+)>\n(.*?)^%</transfer>$", re.M | re.S)


def hardware_unanimity(pilot, hardware):
    """Verify the full LSD union against the syndrome and observed class on each failure."""
    from collections import Counter
    import numpy as np
    from ..core.extracts import array
    from ..stage5_deployable.comparisons import mask, rank, retained, seed

    d = extract("deployable")
    hw = extract("hardware")["cells"]
    proofs = extract("paper_inputs")["unanimous_unions"]
    assert set(proofs) == set(hw)
    totals = {prefix:Counter() for prefix in ("w","k")}
    for key in hardware["instancias"]:
        cell, cert = d["cells"][key], proofs[key]
        y, own = array(cell["y"]), array(cell["pred"]["BP+LSD"])
        external = array(cell["pred"]["Google-RL" if key.startswith("w") else "OSD-CS7"])
        ties = np.random.default_rng(seed("empates/"+key)).permutation(len(y))
        keep = mask(np.lexsort((ties,array(cell["lee"]))),retained(len(y),90))
        unanimous = keep & array(cell["blind"]).astype(bool)
        own_error, external_error = own != y, external != y
        relevant = unanimous & (own_error | external_error)
        if key == "w7Z10":
            packed = array(d["willow_long_events"])
        else:
            packed = array(hw[key]["syndrome"])[np.argsort(array(hw[key]["rows"]["idx"]))]
        cols = [sum(1<<i for i in ds) for ds in cell["geometry"]["detectors"]]
        marks = cell["geometry"]["marks"]
        nd = hw[key]["nd"]
        rows, inverse = np.unique(packed[relevant],axis=0,return_inverse=True)
        assert len(rows) == len(cert)
        classes = []
        for s in rows:
            inside, correction = cert[s.tobytes().hex()]
            assert set(correction) <= set(inside)
            assert rank(cols[e] for e in inside) == rank(cols[e] | (marks[e]<<nd) for e in inside)
            syndrome = logical = 0
            for e in correction:
                syndrome ^= cols[e]
                logical ^= marks[e]
            assert syndrome == int.from_bytes(s.tobytes(),"little")
            classes.append(logical)
        assert np.array_equal(np.asarray(classes,dtype=int)[inverse.ravel()],own[relevant])
        self_ref = pilot["celdas"][key]["decodificadores"]["BP+LSD"]["ciegos"]["Lee90"]
        assert (int((unanimous & own_error).sum()),int((keep & own_error).sum())) == (self_ref["ciegos"],self_ref["fallos"])
        totals[key[0]].update(retained=int(keep.sum()),unanimous=int(unanimous.sum()),
                              own_errors=int((keep & own_error).sum()),own_blind=int((unanimous & own_error).sum()),
                              external_only=int((unanimous & external_error & ~own_error).sum()),
                              exterior_required=int((unanimous & external_error & own_error).sum()))
    return totals


def transfer_blocks():
    """Build the new text substitutions and the two tables from their scientific sources."""
    package = extract("deployable")
    pilot, second = package["pilot"], package["second"]
    control, hardware = extract("dem_control"), extract("hardware")["validation"]
    pr, cells = pilot["primaria"], pilot["celdas"]
    bb, bands = second["BB144"], second["pareto"]
    assert bb["p"] == second["calibracion"]["elegida"] == .0055 and bb["iter_sonda"] == 30
    assert control["seed"] == 2026120203 and control["bootstrap"]["replicates"] == 4000
    assert all(t["filas"] == sum(c["n_archivo"] for k, c in cells.items() if k.startswith(prefix))
               for t, prefix in [(pr["Willow"], "w"), (pr["Kunlun"], "k")])
    def comma(x):
        return f"{x:,}"
    def tex_count(x):
        return comma(x).replace(",", "{,}")
    def fraction(x, n, digits):
        return f"{100*x/n:.{digits}f}"
    def curve(cell, decoder, q):
        return cells[cell]["decodificadores"][decoder]["curvas"][str(q)]
    def rr(cell, decoder, q):
        return curve(cell, decoder, q)["pares"]["Lee/G"]["RR"]
    def lee_blind(cell, decoder):
        return cells[cell]["decodificadores"][decoder]["ciegos"]["Lee90"]
    from ..stage5_deployable.comparisons import earlier_comparisons, bb144_comparisons
    primary_logp, interior = earlier_comparisons(pilot)
    bb_logp, times = bb144_comparisons(second)

    def probability(logp):
        exponent = floor(logp / log(10))
        if exponent >= -3:
            return f"{exp(logp):.3g}"
        mantissa = exp(logp - exponent * log(10))
        return rf"{mantissa:.2f}\times10^{{{exponent}}}"
    def displayed_p(logp):
        return r"< 10^{-15}" if logp < -15*log(10) else probability(logp)

    wg = curve("w7Z10", "Google-RL", 50)["riesgos"]
    assert wg["G"]["n"] == wg["Lee"]["n"] == 25000
    obs = [(v["principal"]["punto_ciego"]["fallos_cero_entre_fallos_aceptados"]) for k,v in hardware["instancias"].items() if k.startswith("w")]
    bb_lsd = bb["estadisticas"]["BP+LSD"]
    lsd_band = bands["BB144/BP+LSD"]["retenciones"]["90"]
    blind = lsd_band["deciles_ciegos_capturados_por_G"]
    def safe_share(tag):
        return bands[tag]["retenciones"]["90"]["deciles_ciegos_capturados_por_G"]["fraccion80"]*100
    diag = second["diagnostico_willow"]
    x3 = diag["w3X10"]
    masks = x3["cortes"]["80"]
    assert masks["n_Lee_solo"] == masks["n_G_solo"] == 5058
    for predictor in ("Google-RL", "PyMatching"):
        scores = masks["predictores"][predictor]
        assert scores["Lee"]["n"] == scores["G"]["n"] == 40000
        assert scores["Lee"]["n"] - masks["n_Lee_solo"] == 34942
    kunlun_quotas = {"99", "95", "90", "80", "50", "BP_nativo"}
    assert all(set(cell["decodificadores"]["OSD-CS7"]["curvas"]) == kunlun_quotas
               for k, cell in cells.items() if k.startswith("k"))
    compared = [v["pares"][reference + "/G"]["RR"] > 1
                for k,cell in cells.items() if k.startswith("k")
                for v in cell["decodificadores"]["OSD-CS7"]["curvas"].values()
                for reference in ("Lee","BP")]
    assert all(compared) and len(compared)==60
    off = bb_lsd["fallos_ciegos"]["Lee80"]
    assert off["fallos"] == off["ciegos"] and off["fallos"]
    def primary_blind(key, digits):
        x = pr[key]
        return fraction(x["ciegos_Lee90"],x["fallos_Lee90"],digits)
    metrics = dict(
        shots=tex_count(pr["Kunlun"]["filas"]+pr["Willow"]["filas"]),
        willowN=tex_count(pr["Willow"]["filas"]),kunlunN=tex_count(pr["Kunlun"]["filas"]),
        islandsBlind=fraction(sum(o["k"] for o in obs),sum(o["n"] for o in obs),1),
        kBlind=primary_blind("Kunlun",1),wBlind=primary_blind("Willow",1),
        kExact=primary_blind("Kunlun",2),wExact=primary_blind("Willow",2),
        kNZ=tex_count(pr["Kunlun"]["ciegos_no_nulos"]),wNZ=tex_count(pr["Willow"]["ciegos_no_nulos"]),
        wInterior=tex_count(interior["Willow"]),kInterior=tex_count(interior["Kunlun"]),
        wUnanimous=tex_count(pr["Willow"]["ciegos_Lee90"]),kUnanimous=tex_count(pr["Kunlun"]["ciegos_Lee90"]),
        wSevenBlind=fraction(lee_blind("w7Z10","Google-RL")["ciegos"],lee_blind("w7Z10","Google-RL")["fallos"],1),
        wN=tex_count(cells["w7Z10"]["n_archivo"]),wHalf=f"{rr('w7Z10','Google-RL',50):.2f}",
        wEighty=f"{rr('w7Z10','Google-RL',80):.2f}",wNinety=f"{rr('w7Z10','Google-RL',90):.2f}",
        wl=wg["Lee"]["k"],we=wg["G"]["k"],kHalf=f"{rr('k4Z1','OSD-CS7',50):.2f}",
        wHalfLow=f"{curve('w7Z10','Google-RL',50)['pares']['Lee/G']['IC95_RR'][0]:.2f}",
        wHalfHigh=f"{curve('w7Z10','Google-RL',50)['pares']['Lee/G']['IC95_RR'][1]:.2f}",
        bbGroups=bb["estadisticas"]["Relay-BP"]["bloques_1000"],
        kAll=f"{sum(compared)}/{len(compared)}",
        bbNew=f"{bb_lsd['curvas']['90']['pares']['Lee/G']['RR']:.2f}",
        bbBlind=f"{100*bb_lsd['fallos_ciegos']['Lee90']['fraccion']:.1f}",
        bbBoth=f"{off['ciegos']}/{off['fallos']}",
        bbSpeed=f"{times['BP+LSD']['speed']:.2f}",
        bbSafe=f"{100*blind['fraccion80']:.1f}",bbRelaySafe=f"{safe_share('BB144/Relay-BP'):.1f}",
        wSafeLo=f"{safe_share('w7Z10/Google-RL'):.0f}",wSafeHi=f"{safe_share('w5Z10/Google-RL'):.0f}",
        bbSmallN=tex_count(pr["BB144"]["filas"]),bb72Blind=primary_blind("BB72",1),
        smallL=f"{rr('b72_3','BP+LSD',90):.2f}",smallR=f"{rr('b72_3','Relay-BP',90):.2f}",
        smallE=f"{rr('b72_3','BP+LSD',80):.1f}",smallER=f"{rr('b72_3','Relay-BP',80):.2f}",
        oldL=f"{lee_blind('b144_4','BP+LSD')['ciegos']}/{lee_blind('b144_4','BP+LSD')['fallos']}",
        oldR=f"{lee_blind('b144_4','Relay-BP')['ciegos']}/{lee_blind('b144_4','Relay-BP')['fallos']}",
        xm=f"{x3['cortes']['80']['predictores']['PyMatching']['Lee_sobre_G']['RR']:.3f}",
        xg=f"{x3['cortes']['80']['predictores']['Google-RL']['Lee_sobre_G']['RR']:.3f}",
        xTies=tex_count(x3["empates"]["max_multiplicidad"]),
        xCut=tex_count(x3["cortes"]["50"]["n_empate_umbral"]),
        xDistinct=tex_count(x3["empates"]["valores_distintos"]),
        wDistinct=tex_count(diag["w7Z10"]["empates"]["valores_distintos"]))
    assert pr['BB144']['errores']['Lee']==pr['BB144']['errores']['G']==0
    assert all(lee_blind('b72_3',d)['fraccion']==1 for d in ('Relay-BP','BP+LSD'))
    # Pool counts across files, giving each hardware shot unit weight.
    totals = hardware_unanimity(pilot, hardware)
    for prefix, group in totals.items():
        name = "Willow" if prefix == "w" else "Kunlun"
        strata = [v["principal"]["punto_ciego"] for k,v in hardware["instancias"].items() if k.startswith(prefix)]
        def pooled(field, count):
            return sum(s[field][count] for s in strata)
        n0 = pooled("pfail_cero_entre_aceptados","k")
        n = pooled("pfail_cero_entre_aceptados","n")
        f0 = pooled("fallos_cero_entre_fallos_aceptados","k")
        f = pooled("fallos_cero_entre_fallos_aceptados","n")
        assert (group["external_only"],group["external_only"]+group["exterior_required"]) == (interior[name],pr[name]["ciegos_Lee90"])
        assert group["retained"] == pr[name]["retenidos"] and 1000*f0 > n0
        metrics[prefix+"IslandBase"] = fraction(n0,n,1)
        if prefix == "k":
            metrics["kIslandBlind"] = fraction(f0,f,1)
        else:
            assert metrics["islandsBlind"] == fraction(f0,f,1)
        metrics[prefix+"ZeroRisk"] = fraction(f0,n0,3)
        metrics[prefix+"PositiveRisk"] = fraction(f-f0,n-n0,3)
        metrics[prefix+"UnionBase"] = fraction(group["unanimous"],group["retained"],2)
        metrics[prefix+"SelfBlind"] = tex_count(group["own_blind"])
        metrics[prefix+"SelfErrors"] = tex_count(group["own_errors"])
        metrics[prefix+"ExteriorRequired"] = tex_count(group["exterior_required"])
    metrics.update(pKunlun=probability(primary_logp["Kunlun"]),pWillow=probability(primary_logp["Willow"]),
                   pBicycle=probability(bb_logp["BP+LSD"]),pBand=probability(times["BP+LSD"]["log_p"]))
    main_rows = []
    def main_row(label,n,accepted,k,g,test,digits,logp):
        assert abs(k/g-test['RR']) < 1e-9
        low,high=test['IC95_RR']
        return row(label,comma(n),comma(accepted),f"{comma(k)} / {comma(g)}",
                   rf"\({test['RR']:.{digits}f}\;[{low:.2f},{high:.2f}]\)",rf"\({displayed_p(logp)}\)")
    for name, label, places in [('Kunlun','Kunlun, BP+OSD-CS-7',3),('Willow','Willow, Google-RL',3),
                               ('BB72',r'BB72, BP+LSD (\(0.004\))',2)]:
        o=pr[name]
        main_rows.append(main_row(label,o['filas'],o['retenidos'],o['errores']['Lee'],o['errores']['G'],o['contrastes']['Lee'],places,primary_logp[name]))
    for predictor in ('BP+LSD','Relay-BP'):
        v=bb['estadisticas'][predictor]['curvas']['90']
        main_rows.append(main_row(rf'BB144, {predictor} (\(0.0055\))',bb['n'],v['retenidos'],v['riesgos']['Lee']['k'],
                                  v['riesgos']['G']['k'],v['pares']['Lee/G'],2,bb_logp[predictor]))
    control_rows = []
    clean_control = control["cells"]
    for key,label in [('w3Z10',r'Willow \(d=3\)'),('w5Z10',r'Willow \(d=5\)'),('w7Z10',r'Willow \(d=7\)'),
                      ('k4Z1',r'Kunlun \([[18,4,4]]\)'),('k6Z1',r'Kunlun \([[18,6,3]]\)')]:
        c=clean_control[key]
        filenames = hardware["instancias"][key]["archivos"]
        model_name = filenames[-1] if key.startswith("w") else filenames[0]
        assert c["model"]["model_sha256"] == hardware["entradas"][model_name]["sha256"]
        assert c["model"]["model_file"] == Path(model_name).name
        h,s=c["hardware"],c["DEM"]
        for origin in (h,s):
            islands,dep=origin['islands'],origin['BP+LSD']
            for item in (islands['acceptance'],islands['retained'],islands['zero_risk'],dep['blind_failure_share']):
                assert item['rate']==item['k']/item['n']
            assert dep['lee']['k']-dep['gap']['k']==dep['b']-dep['c']
            assert abs(dep['RR']-dep['lee']['k']/dep['gap']['k']) < 1e-12
        assert s['BP+LSD']['lee']['n']==s['BP+LSD']['gap']['n']==45000
        assert s['islands']['n']==(2000 if key=='w7Z10' else 50000) and s['BP+LSD']['n']==50000
        hw=hardware['instancias'][key]['principal']['punto_ciego']['riesgo_islas_pfail_cero']
        assert (hw['k'],hw['n'])==(h['islands']['zero_risk']['k'],h['islands']['zero_risk']['n'])
        assert h['BP+LSD']['RR']==rr(key,'BP+LSD',90)
        def pair(get,places):
            return ' / '.join(f"{get(x):.{places}f}" for x in (h,s))
        control_rows.append(row(label, pair(lambda x:100*x['islands']['zero_risk']['rate'],3),
                       pair(lambda x:100*x['BP+LSD']['blind_failure_share']['rate'],1),
                       pair(lambda x:x['BP+LSD']['RR'],3)))
    def dem_contrast(key,col,places):
        c=clean_control[key]
        d,h=[c[x]['islands']['zero_risk']['rate'] for x in ('DEM','hardware')]
        value=100*((d-.001) if col=='DEM_minus_local_cut_pp' else (h-d))
        assert abs(value-c['contrasts_pp']['island_zero'][col])<1e-12
        return f"{value:.{places}f}"
    metrics.update(wDEM=dem_contrast('w3Z10','DEM_minus_local_cut_pp',3),
                   wDiff=dem_contrast('w3Z10','hardware_minus_DEM_pp',3),
                   kDEM=dem_contrast('k4Z1','DEM_minus_local_cut_pp',3),
                   kDiff=dem_contrast('k4Z1','hardware_minus_DEM_pp',3),
                   blindFloor=f"{min(c['DEM']['BP+LSD']['blind_failure_share']['rate'] for c in clean_control.values())*100:.1f}",
                   distanceCap=clean_control['w7Z10']['DEM']['islands']['acceptance']['k'],
                   distanceHW=clean_control['w7Z10']['hardware']['islands']['acceptance']['k'])
    assert all(clean_control['w7Z10'][pop]['islands']['retained']['k']==0 for pop in ('hardware','DEM'))
    staged = []
    for predictor in ('BP+LSD','Relay-BP'):
        opts=bands['BB144/'+predictor]['retenciones']['90']['bandas']
        b=opts['20']; comp=b['Lee_sobre_dos_etapas']
        measured=times[predictor]
        p=rf"\({displayed_p(measured['log_p'])}\)"
        staged.append(row(predictor,f"{b['riesgo']['k']} / {opts['100']['riesgo']['k']}",
                          rf"\({comp['RR']:.2f}\) ({p})",
                          f"{measured['band_ms']:.2f} / {measured['full_ms']:.2f}"))
    return dict(values="\n".join(rf"\expandafter\def\csname x:{k}\endcsname{{{v}}}" for k,v in sorted(metrics.items())),
                primary="\n".join(main_rows),control="\n".join(control_rows),stages="\n".join(staged))










