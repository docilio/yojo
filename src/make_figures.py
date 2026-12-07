import sys, math; sys.path.insert(0,'.')
from lib import *
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
import os; os.makedirs('figs',exist_ok=True); OUT='figs/'
b,q,d=load_tables(); F=pd.read_csv('fidelity_edges.csv')
names={1:'Yas',2:'Saadiyat',3:'Jubail',4:'Fahid',5:'Reem',6:'Musaffah',7:'Mina Port'}
# ---- Fig: fidelity (scatter + bars)
fig,ax=plt.subplots(1,2,figsize=(7.2,3.0))
fin=F[np.isfinite(F.osm)&(F.gdist>0)&(F.osm>0)]
a=fin[~fin.det_google]; c=fin[fin.det_google]
ax[0].loglog(a.osm,a.gdist,'.',ms=2,color='#7f8c8d',alpha=.5,label='other edges'); ax[0].loglog(c.osm,c.gdist,'.',ms=3,color='#c0392b',alpha=.7,label='detour (Google test)')
ax[0].plot([20,3e4],[20,3e4],'k-',lw=.6); ax[0].set_xlim(20,3e4); ax[0].set_ylim(20,3e4)
ax[0].set_xlabel('OSM path between representatives (m)'); ax[0].set_ylabel('Google driving distance (m)'); ax[0].legend(fontsize=7,frameon=False,loc='upper left')
scc={1:0.1,2:0.0,3:0.0,4:0.0,5:0.0,6:0.0,7:0.0}
x=np.arange(7); w=0.27
g=[100*F[F.mid==m].det_google.mean() for m in range(1,8)]; o=[100*F[F.mid==m].det_osm.mean() for m in range(1,8)]
ax[1].bar(x-w,g,w,color='#c0392b',label='naive, Google test'); ax[1].bar(x,o,w,color='#e59866',label='naive, OSM test'); ax[1].bar(x+w,[scc[m] for m in range(1,8)],w,color='#2a6f2a',label='scc split, OSM test')
ax[1].set_xticks(x); ax[1].set_xticklabels([names[m] for m in range(1,8)],rotation=30,ha='right',fontsize=7); ax[1].set_ylabel('detour edges (%)'); ax[1].set_ylim(0,31); ax[1].legend(fontsize=7,frameon=False,loc='upper right')
for a_ in ax:
    for s in ('top','right'): a_.spines[s].set_visible(False)
fig.tight_layout(); fig.savefig(OUT+'fig_fidelity.png',dpi=200)
# ---- Fig: Yas map with detour edges
G0,G,sup,phi,mem=load_map(1); f=F[F.mid==1].set_index(['u','v'])
fig,ax=plt.subplots(figsize=(3.5,3.2))
for u,v in G.edges():
    det=bool(f.det_google.get((u,v),False))
    ax.plot([sup[u][1],sup[v][1]],[sup[u][0],sup[v][0]],'-',color='#c0392b' if det else '#bdc3c7',lw=1.2 if det else .5,zorder=2 if det else 1)
ax.plot([sup[s][1] for s in sup],[sup[s][0] for s in sup],'.',ms=1.5,color='#2c3e50',zorder=3)
ax.set_aspect(1/math.cos(math.radians(24.49))); ax.set_xticks([]); ax.set_yticks([])
for s in ax.spines.values(): s.set_visible(False)
fig.tight_layout(pad=0.1); fig.savefig(OUT+'fig_yas_detours.png',dpi=220)
# ---- Fig: value of traffic information (headroom bars + incident curve)
fig,ax=plt.subplots(1,2,figsize=(7.2,2.8))
dist=['Yas','Saadiyat','Jubail','Fahid','Reem','Musaffah']; orc=[0.23,0.39,0.02,0.05,0.02,0.25]; rea=[0.11,0.27,0.00,0.01,0.00,0.10]; orc2=[0.31,0.93,0.02,0.02,0.21,0.28]
x=np.arange(6); w=0.27
ax[0].bar(x-w,rea,w,color='#5c8fcc',label='reactive'); ax[0].bar(x,orc,w,color='#2c3e50',label='oracle'); ax[0].bar(x+w,orc2,w,color='#95a5a6',label='oracle, detours removed')
ax[0].set_xticks(x); ax[0].set_xticklabels(dist,rotation=30,ha='right',fontsize=7); ax[0].set_ylabel('gain over free-flow route (%)'); ax[0].set_ylim(0,1.2); ax[0].legend(fontsize=7,frameon=False)
k=[1.5,2,3,5,9]; gain=[0.7,1.4,4.6,8.7,12.2]
ax[1].plot(k,gain,'o-',color='#c0392b',label='trips leaving the venue'); ax[1].plot(k,[0]*5,'s-',color='#7f8c8d',label='trips elsewhere')
ax[1].axhline(0.23,color='#2c3e50',lw=.7,ls='--'); ax[1].text(5.2,0.6,'observed ceiling (0.23%)',fontsize=7)
ax[1].set_xlabel('slowdown factor within 1.2 km of the venue'); ax[1].set_ylabel('gain of traffic-aware route (%)'); ax[1].legend(fontsize=7,frameon=False)
for a_ in ax:
    for s in ('top','right'): a_.spines[s].set_visible(False)
fig.tight_layout(); fig.savefig(OUT+'fig_value.png',dpi=200)
print('figures ok')
