# -*- coding: utf-8 -*-
"""⭐ ГРАНИЦА НЕ ДЕТЕКТИРУЕТСЯ, А ЕСТЬ МЕСТО, ГДЕ НЕ СХОДЯТСЯ ДВЕ ПРИНАДЛЕЖНОСТИ  (08-20)

Рамка Игоря: «вещи не надо нарезать в мире, они как бы непрерывны». Три теста на ОДНОЙ популяции:
    НОЖ   |d_j − d_i|                      — локальный; им живут `edge` и `seam_space_probe`
    ЦВЕТ  |I_j − I_i|                      — лучший плоский признак
    КЛЕЙ  |экстраполяция СЛЕВА − СПРАВА|   — нелокальный, каждая сторона строит СВОЮ поверхность
Запуск: `python scripts/seam_bind_probe.py <σ шума px> <D в клетках>` — например `0.37 4`.

ВЫВОД (`planning/roadmap.md`, узел «ВЕЩЬ ЕСТЬ ТЕЛО В ПРОСТРАНСТВЕ»): на земле нож даёт **0.149 при
ИДЕАЛЬНОЙ глубине**, и шум его УЛУЧШАЕТ к монете ⇒ он не шумен, а НЕВЕРЕН ПО ПОСТРОЕНИЮ. Та же
глубина клеем даёт **0.952** и бьёт цвет (0.795). Цена точности названа числами: 0.37 px → 0.611 ·
0.10 → 0.834 · 0 → 0.952.
"""
import numpy as np, sys
SUB, F_PX, B_M = 4, 1024.0, 0.12
FRAMES = (0, 20, 40, 60, 80, 100); SKY = 11; FLOOR = {1, 24, 25}
SG = float(sys.argv[1]) if len(sys.argv) > 1 else 0.37
D  = int(sys.argv[2]) if len(sys.argv) > 2 else 4          # v kletkah (x SUB px)
dep=np.load('media/carla_truth_2048/depths.npy',mmap_mode='r')
sem=np.load('media/carla_truth_2048/semantic.npy',mmap_mode='r')
rgb=np.load('media/carla_truth_2048/frames.npy',mmap_mode='r')
def sh(a,k,ax):
    o=np.full_like(a,np.nan)
    if k==0: return a.copy()
    s1,s2=(slice(k,None),slice(None,-k)) if k>0 else (slice(None,k),slice(-k,None))
    if ax==0: o[s2]=a[s1]
    else: o[:,s2]=a[:,s1]
    return o
def auc(s,same):
    m=np.isfinite(s); s,same=s[m],same[m]; n1,n0=int(same.sum()),int((~same).sum())
    if n1<200 or n0<200: return float('nan')
    r=np.empty(s.size); r[np.argsort(-s,kind='stable')]=np.arange(1,s.size+1)
    return float((r[same].sum()-n1*(n1+1)/2.0)/(n1*n0))
def side(d,sgn,ax):
    """Naklon storony po tochkam sgn*D,2D,3D i EKSTRAPOLYACIYA v p. Shov ne peresekaetsya."""
    t=np.array([1.,2.,3.])*sgn*D
    P=[sh(d,int(round(v)),ax) for v in t]
    n=np.isfinite(P[0])&np.isfinite(P[1])&np.isfinite(P[2])
    Y=np.stack(P); tb=t.mean(); yb=np.nanmean(Y,0)
    g=(((t-tb)[:,None,None]*(Y-yb)).sum(0))/np.sum((t-tb)**2)
    return np.where(n, yb-g*tb, np.nan)                     # znachenie linii v p (t=0)
for ax,nm in ((0,"vertikal"),(1,"gorizontal")):
    L={k:[] for k in ("N","C","G","s","f")}
    for f in FRAMES:
        Z=np.asarray(dep[f],np.float32)[::SUB,::SUB]; S=np.asarray(sem[f])[::SUB,::SUB]
        I=np.asarray(rgb[f],np.float32)[::SUB,::SUB].mean(-1)
        good=(S!=SKY)&(Z<300.)&(Z>.5)
        d=np.where(good,F_PX*B_M/np.maximum(Z,1e-3),np.nan)+np.random.default_rng(7+f).normal(0,SG,Z.shape)
        lab=np.where(np.isin(S,list(FLOOR)),1,S.astype(np.int32)+100).astype(np.float64)
        di,dj=sh(d,-D,ax),sh(d,D,ax); Ii,Ij=sh(I,-D,ax),sh(I,D,ax)
        li,lj=sh(lab,-D,ax),sh(lab,D,ax); gi,gj=sh(good.astype(float),-D,ax),sh(good.astype(float),D,ax)
        N=np.abs(dj-di); C=np.abs(Ij-Ii); G=np.abs(side(d,+1,ax)-side(d,-1,ax))
        ok=np.isfinite(N)&np.isfinite(C)&np.isfinite(G)&np.isfinite(li)&np.isfinite(lj)&(gi>0)&(gj>0)
        for k,v in (("N",N),("C",C),("G",G)): L[k].append(v[ok])
        L["s"].append(li[ok]==lj[ok]); L["f"].append((li[ok]==1)|(lj[ok]==1))
    N,C,G=[np.concatenate(L[k]) for k in "NCG"]; sm=np.concatenate(L["s"]); fl=np.concatenate(L["f"])
    print("%-11s shum %.2f · D=%d kletki (%d px mezhdu parami)  NOZH %.3f  CVET %.3f  KLEY %.3f   (par %d/%d)"
          % (nm,SG,D,2*D*SUB,auc(N,sm),auc(C,sm),auc(G,sm),int(sm.sum()),int((~sm).sum())))
    print("%-11s   iz nih tam, gde odna storona ZEMLYA:      NOZH %.3f  CVET %.3f  KLEY %.3f"
          % ("",auc(N[fl],sm[fl]),auc(C[fl],sm[fl]),auc(G[fl],sm[fl])))
