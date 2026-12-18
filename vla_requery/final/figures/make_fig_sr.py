# Numbers copied from fit_sr.py / analyze_info.py output on full256 (2026-12-16 02:58 UTC). Linear-r model.
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
r=[4,8,12,16,20,28,40]; mild=[85,86,86,87,87,88,89]; mod=[60,61,62,63,63,65,68]
tg=["async h8","async h16","oracle τ=0","oracle τ=8","oracle τ=16","random"]
g=[-1.4,-0.7,-2.0,-0.9,-0.2,-0.0]; lo=[-10.5,-4.6,-15.8,-5.6,-0.9,-0.2]; hi=[3.7,1.9,5.1,2.4,0.6,0.1]
B=7.0  # sqrt(I/2) for async_h8_fixed4 divergence, in pp
C1,C2,TX,TX2="#257de0","#f47230","#191919","#666666"
plt.rcParams.update({"font.size":10,"axes.edgecolor":"#bbbbbb","axes.labelcolor":TX,"xtick.color":TX2,"ytick.color":TX2})
f,(a,b)=plt.subplots(1,2,figsize=(10,3.8))
a.plot(r,mild,color=C1,lw=2,marker="o",ms=5); a.plot(r,mod,color=C2,lw=2,marker="o",ms=5)
a.text(40.5,mild[-1],"mild push",color=TX,va="center"); a.text(40.5,mod[-1],"moderate push",color=TX,va="center")
a.set_xlim(0,52); a.set_ylim(0,100); a.set_xlabel("reaction time r (steps, 50 ms each)"); a.set_ylabel("predicted success S(r) %")
a.set_title("(a) Fitted S(r): flat (slope +0.10 / 10 steps,\n90% CI [-0.26, +0.97])",fontsize=10,color=TX,loc="left")
a.grid(axis="y",color="#eeeeee"); a.spines[["top","right"]].set_visible(False)
y=list(range(len(tg)))[::-1]
for yi,gi,l,h in zip(y,g,lo,hi):
    b.plot([l,h],[yi,yi],color=C1,lw=2); b.plot(gi,yi,"o",color=C1,ms=7)
b.axvline(0,color=TX2,lw=1); b.axvline(B,color=TX2,lw=1,ls="--"); b.axvline(-B,color=TX2,lw=1,ls="--")
b.text(B+0.3,len(tg)-0.6,"bound √(I/2)\n(our divergence)",fontsize=8,color=TX2)
b.set_yticks(y); b.set_yticklabels(tg); b.set_xlabel("predicted gain vs async h24 (pp, pushed episodes)")
b.set_title("(b) Predicted gains, 90% bootstrap CI",fontsize=10,color=TX,loc="left"); b.set_xlim(-18,12)
b.spines[["top","right"]].set_visible(False)
f.tight_layout(); f.savefig("fig_sr_prediction.png",dpi=200)
