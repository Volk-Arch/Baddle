# -*- coding: utf-8 -*-
"""⭐ ГЛУБИНА + ЦВЕТ НА ПОВЕРХНОСТИ: ТА ЖЕ ЛИ ЭТО СМЕСЬ, ЧТО У ОБЪЕКТНОГО ЭТАЖА?  (08-20)

Вопрос Игоря: «может это так же как объектный этаж? глубина + цвет + ещё что-то?»
Запуск: `python scripts/surface_cue_probe.py <R окна> <σ шума px>` — например `8 0.37` (наш паспорт).

ВЫВОД (`planning/roadmap.md`, узел «ОРГАН ПЛОСКОСТИ» §①ter): ДА, но вес цвета есть ФУНКЦИЯ
ручательства глубины, а не константа. На истине цвет — обуза (0.964 против 0.992), под паспортом
0.37 px — прибыток (0.933 против 0.886).
⚠ Окно градиента НАКРЫВАЕТ ШОВ: тротуар при R = 1·2·4·8 даёт 0.733·0.670·0.596·0.543 — лестница
ЗАГРЯЗНЕНИЯ, а не свойство мира. Мерить шов широким окном нельзя.
"""
import numpy as np
SUB, F_PX, B_M = 4, 1024.0, 0.12
FRAMES = (0, 20, 40, 60, 80, 100); SKY = 11; FLOOR = {1, 24, 25}
dep = np.load('media/carla_truth_2048/depths.npy', mmap_mode='r')
sem = np.load('media/carla_truth_2048/semantic.npy', mmap_mode='r')
rgb = np.load('media/carla_truth_2048/frames.npy', mmap_mode='r')
print("frames:", rgb.shape, rgb.dtype)
def shift(a, dy, dx=0):
    o = np.full_like(a, np.nan)
    o[:-dy or None] = a[dy:] if dy > 0 else a
    return o
def grad(d, R=8):
    sw=np.zeros_like(d); syy=np.zeros_like(d); sy=np.zeros_like(d)
    for k in range(-R, R+1):
        for j in range(-R, R+1):
            v=np.full_like(d, np.nan)
            ys,yd=(slice(k,None),slice(None,-k or None)) if k>=0 else (slice(None,k),slice(-k,None))
            xs,xd=(slice(j,None),slice(None,-j or None)) if j>=0 else (slice(None,j),slice(-j,None))
            v[yd,xd]=d[ys,xs]; m=np.isfinite(v)
            sw+=m; sy+=np.where(m,v,0.0)*k; syy+=m*k*k
    ok=sw>=(2*R+1)**2*0.6
    return np.where(ok&(syy>0), sy/np.maximum(syy,1e-9), np.nan)
def auc(s, same):
    m=np.isfinite(s); s,same=s[m],same[m]; n1,n0=int(same.sum()),int((~same).sum())
    if n1<200 or n0<200: return float('nan')
    r=np.empty(s.size); r[np.argsort(-s,kind='stable')]=np.arange(1,s.size+1)
    return float((r[same].sum()-n1*(n1+1)/2.0)/(n1*n0))
def rank01(x):
    r=np.empty(x.size); o=np.argsort(x,kind='stable'); r[o]=np.arange(x.size)
    return r/max(x.size-1,1)
DY=8
import os
import sys
# ⊗ ДОВОДЫ БЫЛИ ОБЯЗАТЕЛЬНЫМИ И БЕЗ УМОЛЧАНИЙ — проба падала на `sys.argv[1]` у всякого, кто звал
#   её без слов, то есть у прибора запускаемости в том числе. Ручки остались ручками, но у каждой
#   есть значение: RR — радиус окна градиента, SG — шум диспаритета в пикселях (0 = чистая истина).
RR = int(sys.argv[1]) if len(sys.argv) > 1 else int(os.environ.get("SC_RR", 2))
SG = float(sys.argv[2]) if len(sys.argv) > 2 else float(os.environ.get("SC_SG", 0.0))
L={k:[] for k in ("A","B","C","s","c")}
for f in FRAMES:
    Z=np.asarray(dep[f],np.float32)[::SUB,::SUB]; S=np.asarray(sem[f])[::SUB,::SUB]
    I=np.asarray(rgb[f],np.float32)[::SUB,::SUB]
    if I.ndim==2: I=I[...,None]
    good=(S!=SKY)&(Z<300.0)&(Z>0.5)
    d=np.where(good, F_PX*B_M/np.maximum(Z,1e-3), np.nan)+np.random.default_rng(7+f).normal(0,SG,Z.shape)
    lab=np.where(np.isin(S,list(FLOOR)),1,S.astype(np.int32)+100).astype(np.float64)
    gy=grad(d,RR); dj=shift(d,DY); lj=shift(lab,DY)
    A=np.abs(dj-d); B=np.abs(dj-(d+gy*DY))
    Ij=np.stack([shift(I[...,c],DY) for c in range(I.shape[2])],-1)
    C=np.sqrt(np.nansum((Ij-I)**2,axis=-1)); C=np.where(np.isfinite(Ij).all(-1),C,np.nan)
    ok=np.isfinite(A)&np.isfinite(B)&np.isfinite(C)&np.isfinite(lj)&good
    for k,v in (("A",A),("B",B),("C",C)): L[k].append(v[ok])
    L["s"].append(lab[ok]==lj[ok]); L["c"].append(S[ok])
A,B,C=[np.concatenate(L[k]) for k in "ABC"]; sm=np.concatenate(L["s"]); cl=np.concatenate(L["c"])
BC=0.5*(rank01(B)+rank01(C))
NAME={1:"doroga",2:"TROTUAR(shov)",3:"zdaniya",6:"stolby",9:"rastitelnost",20:"static",24:"RAZMETKA(kontrol)"}
print("\n  shum 0 · dy=8 (32 px) · AUC 'odna poverhnost'")
print("  %-18s %7s %7s %7s %8s %8s" % ("klass centra","A_glub","B_hod","C_cvet","B+C","kletok"))
for c in sorted(set(cl.tolist())):
    m=cl==c
    if m.sum()<3000 or c not in NAME: continue
    print("  %-18s %7.3f %7.3f %7.3f %8.3f %8d" % (NAME[int(c)], auc(A[m],sm[m]), auc(B[m],sm[m]),
                                                    auc(C[m],sm[m]), auc(BC[m],sm[m]), int(m.sum())))
