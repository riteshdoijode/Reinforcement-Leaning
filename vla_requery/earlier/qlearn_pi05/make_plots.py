import math, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
out = "/mnt/project-files/reports/team_share/"
# method: (none, mild, moderate, overall, q/ep)
D = {"h50":(93.3,86.7,36.7,72.2,3.9),"h16":(100,100,83.3,94.4,10.1),"h8":(100,93.3,73.3,88.9,20.3),
     "h4":(96.7,96.7,76.7,90.0,41.1),"h1":(93.3,80.0,53.3,75.6,189.9),
     "Q seed0":(86.7,86.7,70.0,81.1,14.1),"Q seed1":(93.3,96.7,63.3,84.4,13.2),"Q seed2":(96.7,90.0,66.7,84.4,10.1)}
def wilson(p, n=90, z=1.96):
    p/=100; d=1+z*z/n; c=(p+z*z/(2*n))/d; h=z*math.sqrt(p*(1-p)/n+z*z/(4*n*n))/d
    return 100*(c-h), 100*(c+h)
# Fig 1: success vs queries
fig, ax = plt.subplots(figsize=(7,4.5))
fx=["h50","h16","h8","h4","h1"]
ax.plot([D[k][4] for k in fx],[D[k][3] for k in fx],"-",color="#888",lw=1,zorder=1)
for k,v in D.items():
    lo,hi=wilson(v[3]); q=k.startswith("Q")
    ax.errorbar(v[4],v[3],yerr=[[v[3]-lo],[hi-v[3]]],fmt="s" if q else "o",
                color="#d1495b" if q else "#2e86ab",ms=8,capsize=3,zorder=2)
    ax.annotate(k,(v[4],v[3]),textcoords="offset points",xytext={"Q seed2":(-58,-4),"Q seed1":(-10,10),"Q seed0":(8,-12)}.get(k,(7,5)),fontsize=9)
ax.set_xscale("log"); ax.set_xlabel("VLA queries per episode (log scale)  -> more compute")
ax.set_ylabel("Test success rate (%)  [all conditions, n=90]")
ax.set_title("Success vs. query cost (blue: fixed h, red: learned Q scheduler)")
ax.set_ylim(55,102); ax.grid(alpha=.3)
fig.tight_layout(); fig.savefig(out+"fig1_success_vs_queries.png",dpi=160)
# Fig 2: by condition
fig, ax = plt.subplots(figsize=(8,4.5))
order=["h50","h16","h8","h4","h1","Q seed0","Q seed1","Q seed2"]
conds=["none","mild (1-2cm)","moderate (2-4cm)"]; cols=["#9ecae1","#4292c6","#08519c"]
w=0.26
for i,c in enumerate(conds):
    xs=[j+(i-1)*w for j in range(len(order))]
    b=ax.bar(xs,[D[k][i] for k in order],w,label=c,color=cols[i])
    if i==2: ax.bar_label(b,fmt="%.0f",fontsize=8)
ax.set_xticks(range(len(order))); ax.set_xticklabels(order)
ax.set_ylabel("Test success rate (%)  [n=30 per bar]"); ax.set_ylim(0,120)
ax.set_title("Success rate by perturbation condition (labels: moderate)")
ax.legend(loc="upper center",ncol=3,fontsize=9); ax.grid(axis="y",alpha=.3)
fig.tight_layout(); fig.savefig(out+"fig2_success_by_condition.png",dpi=160)
