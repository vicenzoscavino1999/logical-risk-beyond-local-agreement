"""Vector figures for the Nature Physics Article, drawn from the public replay."""
from pathlib import Path
from fractions import Fraction
import json
import shutil
import subprocess
from tempfile import TemporaryDirectory
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.transforms import Bbox
from matplotlib.ticker import FixedLocator, FuncFormatter, NullFormatter
import numpy as np
from nphys_numbers import extract, evidence
from nphys_hardware_strata import hardware_strata
from src.stage5_deployable.comparisons import calculate

HERE=Path(__file__).resolve().parent
BLUE,RED,GREEN,PURPLE,INK,GRAY="#0072B2","#D55E00","#009E73","#CC79A7","#202830","#64717A"
PRED=(("Google-RL",BLUE,"o"),("PyMatching",RED,"s"),("BP+LSD",GREEN,"^"))
BANDS=(15,20,30,50,100)

def canvas(h):
    plt.rcdefaults()
    plt.rcParams.update({"font.family":"DejaVu Sans","font.size":9,"axes.spines.top":False,
                         "axes.spines.right":False,"text.color":INK,"axes.labelcolor":INK,"axes.edgecolor":"#959FA5",
                         "axes.linewidth":.7,"xtick.major.size":3,"ytick.major.size":3,"pdf.fonttype":42})
    return plt.figure(figsize=(7.35,h),facecolor="white")

def title(fig,x,y,tag,words):
    fig.text(x,y,tag,weight="bold",size=15,va="center")
    fig.text(x+.039,y,words,weight="bold",size=10.8,va="center")

def surface(ax):
    ax.set(xlim=(0,1),ylim=(0,1))
    ax.axis("off")

def xytext(ax,x,y,s,**kw):
    ax.text(x,y,s,transform=ax.transAxes,**kw)

def mechanism():
    f=canvas(5.35)
    title(f,.025,.432,"b","Exact risk at fixed syndrome")
    title(f,.545,.432,"c","Measured risk on Kunlun")
    data=json.loads((HERE/"nphys_witness_curves.json").read_bytes())
    p=[float(Fraction(row["scale"])) for row in data["points"]]
    risks=[[float(Fraction(v)) for v in row["risks"]] for row in data["points"]]
    ax=f.add_axes([.106,.11,.345,.246])
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set(xlim=(.013,1.12),ylim=(.000003,1.65),ylabel=r"Failure probability  $P(B\mid s)$")
    ax.set_xticks([1/64,1/8,1],labels=["1/64","1/8","1"])
    ax.set_yticks([1e-5,.001,.1,1],labels=[r"$10^{-5}$",r"$10^{-3}$",r"$10^{-1}$","1"])
    ax.minorticks_off()
    ax.tick_params(labelsize=8)
    ax.grid(axis="y",color="#DCE1E3",linewidth=.6)
    ax.set_xlabel(r"Scale of model fault rates  $\lambda$",labelpad=2)
    labels=((RED,"-",r"$F<C$",.23),(PURPLE,"--",r"$F=C$",.029),(BLUE,"-.",r"$C<F$",.00020))
    for row, column, (colour,style,label,ypos) in zip(data["witnesses"],zip(*risks),labels):
        ax.plot(p,column,ls=style,color=colour,lw=1.6,marker="o",ms=2.6)
        ax.text(.019,ypos,label+f"   s = {row['syndrome']}",color=colour,fontsize=7.5)
    strata = hardware_strata()[1]["Kunlun","unanimous"]
    rates = 100 * strata[:,1]/strata[:,0]
    measured = f.add_axes([.64,.11,.318,.246])
    measured.barh([2,1,0], rates, color=[RED,PURPLE,BLUE], height=.48)
    for y, rate in zip((2,1,0),rates):
        measured.text(rate+1.5, y, f"{rate:.2f}%", va="center", size=7.6)
    measured.set(yticks=[2,1,0], yticklabels=[r"$F<C$",r"$F=C$",r"$C<F$"],
                 xlim=(0,111), xticks=[0,50,100], xlabel="BP+LSD error risk (%)")
    measured.tick_params(labelsize=8)
    measured.set_axisbelow(True)
    measured.grid(axis="x", color="#DCE1E3", linewidth=.6)
    f.text(.106,.017,"Kunlun model, rescaled fault probabilities",size=7.5,color=GRAY)
    f.text(.64,.017,"Unanimous shots at 90% Lee retention",size=7.5,color=GRAY)
    return f

def unanimity():
    f=canvas(5.25); files,pools,_,_=evidence()
    title(f,.02,.956,"a","Individual risk and prevalence at 90% Lee retention")
    ax=f.add_axes([.085,.614,.44,.245]);y=np.array([1.,0.])
    for shift,den,err,label,color in ((.14,"u","fu","Unanimous",BLUE),(-.14,"v","fv","Non-unanimous",RED)):
        vals=[100*pools[k][err]/pools[k][den] for k in "wk"]
        ax.barh(y+shift,vals,height=.235,color=color,label=label)
        for yy,v in zip(y+shift,vals):ax.text(v+1.1,yy,f"{v:.1f}%",va="center",fontsize=8,color=color)
    ax.set(yticks=y,yticklabels=["Willow","Kunlun"],xlim=(0,90),xticks=[0,25,50,75],xlabel="BP+LSD error risk (%)")
    ax.legend(frameon=False,loc="lower left",bbox_to_anchor=(-.025,1.01),ncol=2,fontsize=8,handlelength=1.2)
    b=f.add_axes([.61,.58,.38,.31]);surface(b)
    for j,(tag,name) in enumerate((("w","Willow"),("k","Kunlun"))):
        v=pools[tag];r=(v["fv"]/v["v"])/(v["fu"]/v["u"]); share=100*v["v"]/v["kept"]; frac=100*v["fu"]/(v["fu"]+v["fv"])
        yy=.91-j*.5
        xytext(b,.01,yy,f"{name}   {r:.1f}× higher risk",weight="bold",color=RED,fontsize=10)
        xytext(b,.01,yy-.16,f"{share:.2f}% of kept shots non-unanimous",fontsize=8.4)
        xytext(b,.01,yy-.30,f"{frac:.2f}% of errors unanimous",fontsize=8.4)
    title(f,.02,.452,"b","What explains failures of an external predictor?")
    a=f.add_axes([.104,.18,.388,.177])
    for i,k in enumerate(("k","w")):
        v=pools[k];fr=100*v["exterior"]/v["xu"]
        a.barh(i,fr,color=BLUE,height=.43);a.barh(i,100-fr,left=fr,color=GREEN,height=.43)
        a.text(fr/2,i,f'{v["exterior"]:,}',color="white",ha="center",va="center",weight="bold",fontsize=8.2)
        a.text(fr+(100-fr)/2,i,f'{v["compatible"]:,}',color=INK,ha="center",va="center",weight="bold",fontsize=7)
    a.set(yticks=[0,1],yticklabels=["Kunlun","Willow"],xlim=(0,100),xticks=[0,50,100],xlabel="Share of unanimous errors (%)")
    f.text(.069,.045,"Exterior-required",color=BLUE,fontsize=8.3,weight="bold")
    f.text(.274,.045,"Interior-compatible",color=GREEN,fontsize=8.3,weight="bold")
    b=f.add_axes([.59,.135,.395,.231]);surface(b)
    ctrl=[c["DEM"]["BP+LSD"] for c in extract("dem_control")["cells"].values()]
    v=[c["blind_failure_share"]["rate"]*100 for c in ctrl];r=[c["RR"] for c in ctrl]
    xytext(b,0,.92,"Matched noise simulations",weight="bold")
    xytext(b,0,.55,f"{min(v):.1f}–{max(v):.0f}%",size=15,color=BLUE,weight="bold")
    xytext(b,0,.34,"of retained BP+LSD errors unanimous",size=8.2)
    xytext(b,0,.025,f"Lee / gap risk ratio   {min(r):.3f}–{max(r):.3f}",size=8.2)
    return f

def logaxis(ax,ticks):
    ax.set_yscale("log")
    ax.yaxis.set_major_locator(FixedLocator(ticks))
    ax.yaxis.set_major_formatter(FuncFormatter(lambda x,pos:f"{x:g}"))
    ax.yaxis.set_minor_formatter(NullFormatter())
    ax.axhline(1,color=GRAY,ls=":",lw=.9)
    ax.grid(axis="y",alpha=.13)

def distance():
    f=canvas(6.45); _,_,curves,_=evidence();d=extract("deployable")
    title(f,.023,.962,"a","Willow Z memory • ten rounds")
    handles=[Line2D([],[],color=c,marker=m,lw=1.5,ms=4,label=p) for p,c,m in PRED]
    f.legend(handles=handles,loc="upper right",bbox_to_anchor=(.978,.985),frameon=False,ncol=3,fontsize=7.5,columnspacing=.9)
    def trend(ax,basis,q,ds,ticks,lim):
        for j,(pred,c,m) in enumerate(PRED):
            data=[curves[f"w{v}{basis}10",pred,str(q)] for v in ds]
            y=np.array([point["rr"] for point in data])
            ci=np.array([point["ci"] for point in data],float)
            ax.errorbar(np.array(ds)+.11*(j-1),y,yerr=[y-ci[:,0],ci[:,1]-y],color=c,marker=m,lw=1.25,ms=4.0,capsize=2)
        logaxis(ax,ticks);ax.set(xticks=ds,xlim=(ds[0]-.43,ds[-1]+.44),ylim=lim,xlabel="Code distance")
        ax.set_title(f"{q}% retained",loc="left",size=9.5,weight="bold")
    for i,q in enumerate((90,80)):
        ax=f.add_axes([.091+i*.323,.629,.258,.237]);trend(ax,"Z",q,[3,5,7],[1,2,4,8],(.77,12))
        if not i:ax.set_ylabel("Risk ratio, Lee / gap")
    b=f.add_axes([.712,.605,.273,.272]);surface(b)
    xytext(b,0,.96,"50% retained • d = 7",weight="bold",size=9)
    for j,(pred,c,_) in enumerate(PRED[:2]):
        z=curves["w7Z10",pred,"50"];lo,hi=z["ci"];yy=.75-j*.43
        xytext(b,0,yy,pred,color=c,weight="bold",size=8.5)
        xytext(b,0,yy-.145,f'{z["lee"]} vs {z["gap"]} errors',size=8.5)
        xytext(b,0,yy-.27,f'{z["rr"]:.2f}×  [{lo:.1f}, {hi:.1f}]',size=7.8)
    title(f,.023,.492,"b","Willow X memory and bicycle-code benchmarks")
    for i,q in enumerate((90,80)):
        ax=f.add_axes([.087+i*.249,.143,.185,.258]);trend(ax,"X",q,[3,5],[1,2,3],(.74,3.8))
        if not i:ax.set_ylabel("Risk ratio, Lee / gap")
    b=f.add_axes([.745,.133,.225,.267])
    entries=[("Kunlun [[18,4,4]], Z", d["pilot"]["celdas"]["k4Z1"]["decodificadores"]["OSD-CS7"]["curvas"]["90"]["pares"]["Lee/G"]),
             ("Kunlun pooled",d["pilot"]["primaria"]["Kunlun"]["contrastes"]["Lee"])]
    for pred,abbr in (("BP+LSD","LSD"),("Relay-BP","Relay")):
        entries.append(("BB72 "+abbr,d["pilot"]["celdas"]["b72_4"]["decodificadores"][pred]["curvas"]["90"]["pares"]["Lee/G"]))
    for pred,abbr in (("BP+LSD","LSD"),("Relay-BP","Relay")):
        entries.append(("BB144 "+abbr,d["second"]["BB144"]["estadisticas"][pred]["curvas"]["90"]["pares"]["Lee/G"]))
    for i,(label,r) in enumerate(entries):
        lo,hi=map(float,r["IC95_RR"]);y=len(entries)-1-i; val=r["RR"]
        b.plot([lo,min(hi,16)],[y,y],color=PURPLE);b.plot(val,y,"o",color=PURPLE,ms=4)
        if hi>16:b.annotate("",(17,y),(13,y),arrowprops=dict(arrowstyle="->",color=PURPLE))
    b.axvline(1,color=GRAY,ls=":",lw=.8); b.set(xscale="log",xlim=(.82,18),ylim=(-.6,5.6),yticks=range(6),yticklabels=[r[0] for r in entries[::-1]],xlabel="Risk ratio, Lee / gap")
    b.set_xticks([1,2,4,8,16],labels=["1","2","4","8","16"]);b.xaxis.set_minor_formatter(NullFormatter())
    b.set_title("90% retained",loc="left",size=9.5,weight="bold");b.tick_params(axis="y",labelsize=7.4)
    f.text(.065,.036,"Points show paired risks on equal quotas. Whiskers give 95% file-index block intervals.",size=8,color=GRAY)
    return f

def twostage():
    f=canvas(5.6);dep=extract("deployable");data=dep["second"]["pareto"]
    series=(("w5Z10/Google-RL","Willow d = 5",BLUE,"o","-"),("w7Z10/Google-RL","Willow d = 7",GREEN,"s","--"),
            ("BB144/BP+LSD","BB144 BP+LSD",RED,"^","-"),("BB144/Relay-BP","BB144 Relay-BP",PURPLE,"D","--"))
    title(f,.025,.961,"b","Which gap-rejected errors lie in Lee’s safest 80%?")
    a=f.add_axes([.215,.637,.68,.218])
    for i,(key,name,col,_,_) in enumerate(series):
        item=data[key]["retenciones"]["90"]["deciles_ciegos_capturados_por_G"]
        x=100*item["fraccion80"];y=3-i
        a.barh(y,x,color=col,height=.51);a.text(x+.85,y,f'{x:.1f}%   ({item["en_80_seguro"]}/{item["n"]})',va="center",size=8.3)
    a.set(yticks=range(4),yticklabels=[g[1] for g in series[::-1]],xlim=(0,53),xticks=[0,10,20,30,40,50],xlabel="Share of unanimous errors rejected by full gap (%)")
    title(f,.025,.48,"c","Cost and error reduction at a fixed 90% yield")
    a=f.add_axes([.09,.155,.429,.227]);b=f.add_axes([.67,.155,.302,.227])
    for key,name,col,m,ls in series:
        y=[100*data[key]["retenciones"]["90"]["bandas"][str(q)]["fraccion_ganancia"] for q in BANDS]
        a.plot(BANDS,y,marker=m,ms=4,lw=1.4,ls=ls,color=col,label=name)
    a.axhline(100,color=GRAY,lw=.75,ls=":");a.set(xticks=[20,30,50,100],xlim=(11,104),ylim=(0,145),yticks=[0,50,100],xlabel="Incoming shots probed (%)",ylabel="Full-gap gain recovered (%)")
    a.set_xticks([15],minor=True)
    f.legend(*a.get_legend_handles_labels(),loc="lower left",bbox_to_anchor=(.06,.003),frameon=False,ncol=2,fontsize=7.6,columnspacing=1.1,handlelength=2)
    _,_,timing=calculate()
    for i,name in enumerate(("BP+LSD","Relay-BP")):
        t=timing[name];y=1-i
        for dy,tag,col in ((.16,"band_ms",BLUE),(-.16,"full_ms",GRAY)):
            ms=t[tag];b.barh(y+dy,ms,height=.235,color=col)
            b.text(ms+13,y+dy,f"{ms:.2f}",va="center",size=7.1)
        b.text(10,y+.34,f"{t['speed']:.2f}×",color=BLUE,size=8,weight="bold")
    b.set(yticks=[0,1],yticklabels=["Relay-BP","BP+LSD"],ylim=(-.35,1.66),xlim=(0,1240),xticks=[0,500,1000],xlabel="ms per incoming shot")
    b.tick_params(axis="y",labelsize=8);b.set_title("BB144 scoring time",loc="left",size=9.2,weight="bold")
    f.text(.656,.065,"20% probed",color=BLUE,size=8,weight="bold")
    f.text(.812,.065,"Full gap",color=GRAY,size=8,weight="bold")
    return f

FIGURES={"mechanism":mechanism,"unanimity":unanimity,"distance":distance,"twostage":twostage}
def render_composite(figure, key, folder):
    # Preserve the data panels as vectors and render both output formats from
    # the same complete page. The two diagrams are editable native TikZ.
    panel = {"mechanism": r"\MechanismScheme", "twostage": r"\SelectionScheme"}[key]
    bounds = Bbox.from_bounds(0, 0, 7.35, 2.50) if key == "mechanism" else None
    template = r"""\documentclass[border=0pt]{standalone}
\usepackage[T1]{fontenc}
\usepackage{lmodern,tikz,graphicx}
\usetikzlibrary{arrows.meta}
\pdfinfoomitdate=1
\pdftrailerid{}
\pdfsuppressptexinfo=15
\input{figure_schemes}
\begin{document}
\vbox{\offinterlineskip\hbox{PANEL}\vskip 4bp\hbox{\includegraphics[width=529.2bp]{data_panels.pdf}}}
\end{document}
"""
    with TemporaryDirectory() as work:
        work = Path(work)
        figure.savefig(work/"data_panels.pdf", bbox_inches=bounds,
                       metadata={"Creator":"Matplotlib","CreationDate":None,"ModDate":None})
        shutil.copyfile(HERE/"figures"/"figure_schemes.tex", work/"figure_schemes.tex")
        (work/"sheet.tex").write_text(template.replace("PANEL",panel),encoding="utf8")
        proc = subprocess.run(["pdflatex","-interaction=nonstopmode","-halt-on-error","sheet.tex"],
                              cwd=work,stdout=subprocess.PIPE,stderr=subprocess.STDOUT)
        if proc.returncode:
            raise RuntimeError(proc.stdout.decode("utf8",errors="replace")[-3500:])
        subprocess.run(["pdftoppm","-r","300","-png","-singlefile","sheet.pdf","preview"],
                       cwd=work,check=True,stdout=subprocess.DEVNULL)
        shutil.copyfile(work/"sheet.pdf", folder/f"fig_np_{key}.pdf")
        shutil.copyfile(work/"preview.png", folder/f"fig_np_{key}.png")


def render(folder):
    folder.mkdir(parents=True,exist_ok=True)
    for key,draw in FIGURES.items():
        f=draw()
        if key in ("mechanism", "twostage"):
            render_composite(f, key, folder)
        else:
            f.savefig(folder/f"fig_np_{key}.pdf",metadata={"Creator":"Matplotlib","CreationDate":None,"ModDate":None})
            f.savefig(folder/f"fig_np_{key}.png",dpi=300,metadata={"Software":"Matplotlib"})
        plt.close(f)
if __name__=="__main__":
    render(HERE/"figures")
