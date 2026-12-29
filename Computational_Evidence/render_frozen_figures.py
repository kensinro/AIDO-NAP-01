from pathlib import Path
import zipfile
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FixedLocator,FixedFormatter,NullFormatter
root=Path(__file__).resolve().parent.parent
out=root/"Figures"
with zipfile.ZipFile(root/"Computational_Evidence"/"Simulation_Evidence.zip") as z:
 s=pd.read_csv(z.open("summary.csv"));g=pd.read_csv(z.open("gaps.csv"));t=pd.read_csv(z.open("truth.csv"))
plt.rcParams.update({"font.family":"Liberation Sans","font.size":10,"pdf.fonttype":42,"ps.fonttype":42,"axes.spines.top":False,"axes.spines.right":False,"axes.labelsize":10,"legend.fontsize":9,"figure.figsize":(7.2,4.5)})
alt=s[s.family.isin(["F1","F2","F3","F4"])]
methods=["G_full","Pearson_full","G_test","Predictive","Bonferroni"]
means=100*alt.groupby("method").rate.mean().reindex(methods)
assert len(alt)==60 and len(means)==5
assert np.allclose(means,[60.5,60.25,34.9583333333,42.875,56.9583333333])
ns=[80,320,1280]
for gray in (False,True):
 suffix="_BW" if gray else ""
 def finish(fig,num):
  fig.tight_layout(pad=0.9)
  fig.savefig(out/f"Figure{num}{suffix}.pdf")
  if not gray:fig.savefig(out/f"Figure{num}_review.png",dpi=300)
  plt.close(fig)
 fig,ax=plt.subplots(); bars=ax.bar(range(5),means,color="#777777" if gray else "#286b93",edgecolor="#222222",linewidth=.5)
 ax.set_xticks(range(5),["Full G","Full Pearson","Subset G","Predictive","Bonferroni"],rotation=15,ha="right");ax.set_ylabel("Mean alternative rejection (%)");ax.set_ylim(0,75)
 ax.bar_label(bars,fmt="%.2f",padding=3);finish(fig,1)
 fig,ax=plt.subplots();styles=[("o","-"),("s","--"),("^","-."),("D",":")];cols=["#286b93","#b86d20","#237d62","#b34349"]
 for i,f in enumerate(["F1","F2","F3","F4"]):
  x=alt[(alt.family==f)&(alt.method=="G_full")].sort_values("n");assert list(x.n)==ns
  y=x.rate.to_numpy()*100;lo=x.wilson_lo.to_numpy()*100;hi=x.wilson_hi.to_numpy()*100
  ax.errorbar(x.n,y,yerr=[np.maximum(0,y-lo),np.maximum(0,hi-y)],label=f,marker=styles[i][0],linestyle=styles[i][1],color="black" if gray else cols[i],capsize=3,linewidth=1.3,markersize=5)
 ax.set_xscale("log");ax.xaxis.set_major_locator(FixedLocator(ns));ax.xaxis.set_major_formatter(FixedFormatter([str(n) for n in ns]));ax.xaxis.set_minor_formatter(NullFormatter());ax.set_ylim(0,105);ax.set_xlabel("Sample size");ax.set_ylabel("Rejection rate (%)");ax.legend(title="Alternative family",loc="upper left");finish(fig,2)
 x=g[(g.family=="F4")&(g.measure=="expected_gap")].sort_values("n");assert list(x.n)==ns
 loss=t.loc[t.family=="F4","loss"].iloc[0]; y=x["mean"].to_numpy();lo=x.bootstrap_lo.to_numpy();hi=x.bootstrap_hi.to_numpy()
 assert np.allclose(y,[-.018796,.020802,.042288],atol=5e-7)
 fig,ax=plt.subplots();col="black" if gray else "#286b93"
 ax.axhline(0,color="#555555",linestyle=":",label="Equal predictive risk");ax.axhline(loss,color="#555555" if gray else "#286b93",linestyle="--",label="Population information loss")
 ax.errorbar(x.n,y,yerr=[y-lo,hi-y],color=col,marker="o",capsize=3,linewidth=1.4,label="Expected reduced − raw risk")
 ax.set_xscale("log");ax.xaxis.set_major_locator(FixedLocator(ns));ax.xaxis.set_major_formatter(FixedFormatter([str(n) for n in ns]));ax.xaxis.set_minor_formatter(NullFormatter());ax.set_xlabel("Sample size");ax.set_ylabel("Log-loss difference (nats)");ax.set_ylim(-.027,.055);ax.legend(loc="lower right");finish(fig,3)
