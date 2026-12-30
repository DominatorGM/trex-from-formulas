#!/usr/bin/env python3
"""
trex_body.py: a T-Rex sculpted from formulas. No 3D editor, no downloaded model.

The body is 72 simple shapes (53 rounded cones and 19 ellipsoids) written as signed
distance functions. Only one half is described, x = abs(x) mirrors it. One formula,
smin(), melts the shapes into each other. Noise adds folds and wrinkles. The head is
lofted from profile curves, the 54 teeth and the claws are bent cones.

    pip install numpy scipy numba scikit-image
    python trex_body.py                      # writes trex_body.obj
    python trex_body.py -o my.obj -q 2       # coarser and faster
    python trex_body.py --body-only          # the 72 shapes, no head, eyes, teeth or claws
    python trex_body.py --smooth             # without the noise

Axes: x right, y up, z forward. The animal is about 12 units long.

SPDX-License-Identifier: MIT
"""
import argparse
import numpy as np, numba as nb
from scipy.interpolate import PchipInterpolator
from skimage.measure import marching_cubes

ap=argparse.ArgumentParser(description="Sculpt a T-Rex from cones, ellipsoids and noise, save it as .obj")
ap.add_argument('-o','--out',default='trex_body.obj',help='output file')
ap.add_argument('-q','--step',type=float,default=1.5,help='grid step: 1 = finest (slow, big file), 3 = rough preview')
ap.add_argument('--body-only',action='store_true',help='only the 72 shapes: no head, eyes, teeth or claws')
ap.add_argument('--smooth',action='store_true',help='no folds and wrinkles')
ARGS=ap.parse_args()
WITH_HEAD=not ARGS.body_only

# ---------------- skeleton (x right, y up, z forward) ----------------
BONES = [ # name, parent, position
 ('hips',None,(0,3.25,0)),
 ('spine1','hips',(0,3.38,0.75)),('spine2','spine1',(0,3.42,1.5)),('chest','spine2',(0,3.45,2.15)),
 ('neck1','chest',(0,3.62,2.75)),('neck2','neck1',(0,3.98,3.25)),('neck3','neck2',(0,4.32,3.68)),
 ('head','neck3',(0,4.52,4.08)),('jaw','head',(0,4.52-0.10*1.14,4.08+0.12*1.14)),
 ('tail1','hips',(0,3.32,-0.75)),('tail2','tail1',(0,3.34,-1.55)),('tail3','tail2',(0,3.33,-2.35)),('tail4','tail3',(0,3.30,-3.15)),
 ('tail5','tail4',(0,3.27,-3.95)),('tail6','tail5',(0,3.25,-4.75)),('tail7','tail6',(0,3.24,-5.55)),
]
for s,n in ((1,'L'),(-1,'R')):
    BONES += [
     ('thigh'+n,'hips',(s*0.44,3.12,0.05)),('shin'+n,'thigh'+n,(s*0.56,1.98,0.72)),('meta'+n,'shin'+n,(s*0.52,0.98,-0.34)),('foot'+n,'meta'+n,(s*0.52,0.20,0.10)),
     ('arm'+n,'chest',(s*0.50,2.72,2.30)),('fore'+n,'arm'+n,(s*0.60,2.34,2.12)),('hand'+n,'fore'+n,(s*0.55,2.20,2.42)),
    ]
NAMES=[b[0] for b in BONES]; IDX={n:i for i,n in enumerate(NAMES)}
POS={b[0]:np.array(b[2],float) for b in BONES}

# ---------------- primitives on the x>=0 half ----------------
# type 0: rounded cone a,b,ra,rb ; type 1: ellipsoid c, r, with pitch rotation (about x) in radians ; k smoothing
P=[]
def cone(b,a,c,ra,rb,k=0.12,sx=1.0): P.append((0,IDX[b],*a,*c,ra,rb,k,sx))
def ell(b,c,r,pitch=0.0,k=0.15,yaw=0.0): P.append((1,IDX[b],*c,*r,pitch,yaw,k,1.0))
# torso
ell('spine1',(0,2.96,0.55),(0.66,0.86,1.20),0.05,0.25)
ell('spine2',(0,2.98,1.45),(0.76,0.96,1.18),0.02,0.25)
ell('chest',(0,3.08,2.20),(0.56,0.74,0.70),-0.25,0.25)
ell('hips',(0,3.20,-0.20),(0.55,0.76,1.05),0.0,0.25)
ell('hips',(0,2.72,-0.38),(0.26,0.34,0.60),0.35,0.28)
cone('hips',(0,3.50,-1.3),(0,3.66,-0.4),0.20,0.27,0.30)
cone('spine1',(0,3.66,-0.4),(0,3.70,0.8),0.27,0.27,0.32)
cone('spine2',(0,3.70,0.8),(0,3.74,1.8),0.27,0.28,0.32)
cone('chest',(0,3.74,1.8),(0,3.92,2.5),0.28,0.27,0.30)
ell('chest',(0.40,3.22,2.05),(0.27,0.60,0.52),-0.2,0.16)
ell('chest',(0.36,2.72,2.35),(0.22,0.34,0.40),0.2,0.14)
# neck
cone('neck1',(0,3.42,2.35),(0,3.76,3.0),0.60,0.50,0.22)
cone('neck2',(0,3.76,3.0),(0,4.14,3.48),0.50,0.425,0.2)
cone('neck3',(0,4.14,3.48),(0,4.46,3.98),0.425,0.37,0.18)
cone('neck1',(0,3.95,2.4),(0,4.22,3.02),0.26,0.24,0.18)
cone('neck2',(0,4.22,3.02),(0,4.56,3.55),0.24,0.21,0.16)
cone('neck3',(0,4.56,3.55),(0,4.70,4.05),0.21,0.18,0.14)
cone('neck1',(0,3.02,2.6),(0,3.52,3.25),0.34,0.26,0.18)
cone('neck2',(0,3.52,3.25),(0,3.90,3.70),0.26,0.22,0.16)
cone('neck3',(0,3.90,3.70),(0,4.14,4.12),0.22,0.17,0.14)
cone('neck2',(0.20,3.55,2.85),(0.20,4.20,3.75),0.24,0.20,0.12)
# tail
tz=[-0.55,-1.35,-2.15,-2.95,-3.75,-4.55,-5.35,-6.35]
tr=[0.56,0.475,0.385,0.30,0.225,0.155,0.10,0.030]
ty=[3.22,3.22,3.23,3.23,3.22,3.215,3.215,3.22]
for i in range(7):
    b='tail%d'%(i+1)
    cone(b,(0,ty[i],tz[i]),(0,ty[i+1],tz[i+1]),tr[i],tr[i+1],0.16,1.12)
    cone(b,(0,ty[i]+tr[i]*0.72,tz[i]),(0,ty[i+1]+tr[i+1]*0.72,tz[i+1]),tr[i]*0.42,tr[i+1]*0.42,0.10)
cone('tail1',(0.22,3.02,-0.4),(0.17,3.06,-1.5),0.32,0.20,0.16)
# leg
cone('thighL',(0.40,3.18,-0.02),(0.55,2.36,0.44),0.60,0.42,0.18,1.12)
cone('thighL',(0.40,2.95,-0.30),(0.54,2.10,0.42),0.47,0.28,0.16,1.05)
cone('thighL',(0.50,2.75,0.36),(0.565,2.02,0.70),0.37,0.245,0.14)
ell('thighL',(0.565,2.00,0.735),(0.21,0.235,0.225),0.4,0.10)
cone('shinL',(0.555,1.92,0.58),(0.525,1.02,-0.30),0.265,0.150,0.10)
cone('shinL',(0.555,1.78,0.30),(0.525,1.28,-0.12),0.285,0.165,0.14)
cone('shinL',(0.555,1.90,0.68),(0.53,1.38,0.10),0.18,0.11,0.08)
cone('shinL',(0.53,1.42,-0.18),(0.522,1.00,-0.42),0.105,0.095,0.07)
cone('metaL',(0.52,0.98,-0.34),(0.52,0.30,0.06),0.180,0.178,0.08)
cone('metaL',(0.52,0.92,-0.27),(0.52,0.36,0.10),0.14,0.15,0.05)
ell('footL',(0.52,0.17,0.10),(0.265,0.17,0.27),0.0,0.08)
ell('footL',(0.52,0.09,-0.02),(0.21,0.10,0.22),0.0,0.06)
def toe(ang,L,r,ox):
    d=np.array([np.sin(ang),0,np.cos(ang)]); o=np.array([0.52+ox,0.15,0.16])
    pts=[o, o+d*L*0.42+np.array([0,0.035,0]), o+d*L*0.72+np.array([0,0.0,0]), o+d*L+np.array([0,-0.045,0])]
    for j in range(3): cone('footL',pts[j],pts[j+1],r*(1-0.14*j),r*(1-0.14*(j+1)),0.045)
    for j,q in ((1,0.98),(2,0.86),(3,0.74)): ell('footL',pts[j]-np.array([0,0.045,0]),(r*q,r*0.72*q,r*1.15*q),0,0.03,ang)
    return pts[3]+d*0.02,d
TOES=[toe(0.0,0.72,0.138,0.0),toe(0.46,0.58,0.124,0.11),toe(-0.46,0.55,0.124,-0.11)]
cone('footL',(0.40,0.30,-0.10),(0.35,0.20,-0.30),0.065,0.045,0.04)
# arm
cone('armL',(0.46,2.80,2.28),(0.60,2.36,2.12),0.17,0.10,0.09)
cone('foreL',(0.60,2.36,2.12),(0.555,2.20,2.40),0.105,0.066,0.04)
cone('handL',(0.555,2.20,2.40),(0.55,2.13,2.53),0.066,0.058,0.03)
cone('handL',(0.575,2.13,2.52),(0.60,2.05,2.63),0.036,0.028,0.02)
cone('handL',(0.525,2.13,2.52),(0.51,2.05,2.64),0.036,0.028,0.02)
PR=np.array(P,dtype=np.float64)


# ---------------- head: profile curves along the skull (top, bottom, width) ----------------
HEAD=np.array([0,4.52,4.08]); JAW=np.array([0,4.42,4.20]); JOPEN=0.30; HS=1.14  # JAW is the hinge in unscaled head space
HL=1.50
ku=np.linspace(-0.2,1.02,123)
def prof(keys):
    a=np.array(keys,float)
    f=PchipInterpolator(a[:,0],a[:,1]); u=np.clip(ku,a[0,0],a[-1,0]); return f(u)
Ttop=prof([(-0.2,0.20),(-0.1,0.28),(0,0.34),(0.12,0.365),(0.25,0.365),(0.36,0.345),(0.5,0.315),(0.65,0.30),(0.8,0.275),(0.89,0.225),(0.955,0.145),(1.0,0.03)])
Tbot=prof([(-0.2,-0.02),(0,-0.09),(0.2,-0.115),(0.38,-0.095),(0.55,-0.135),(0.72,-0.135),(0.86,-0.095),(0.95,-0.06),(1.0,-0.02)])
Twid=prof([(-0.2,0.24),(-0.1,0.31),(0,0.37),(0.13,0.415),(0.26,0.375),(0.38,0.300),(0.5,0.262),(0.65,0.242),(0.8,0.222),(0.9,0.185),(0.96,0.125),(1.0,0.03)])
Jtop=prof([(-0.06,-0.14),(0.05,-0.14),(0.2,-0.145),(0.38,-0.125),(0.55,-0.165),(0.72,-0.165),(0.86,-0.125),(0.93,-0.10),(0.97,-0.12)])
Jbot=prof([(-0.06,-0.24),(0.02,-0.37),(0.12,-0.425),(0.3,-0.40),(0.5,-0.345),(0.7,-0.325),(0.85,-0.325),(0.92,-0.275),(0.97,-0.18)])
Jwid=prof([(-0.06,0.20),(0.02,0.32),(0.13,0.365),(0.28,0.31),(0.42,0.24),(0.6,0.195),(0.78,0.170),(0.88,0.135),(0.94,0.085),(0.97,0.03)])
u0=ku[0]; du=ku[1]-ku[0]


# ---------------- the formulas ----------------
@nb.njit(fastmath=True)
def lut(a,u):
    f=(u-u0)/du
    if f<=0: return a[0]
    if f>=len(a)-1.001: return a[-1]
    i=int(f); t=f-i
    return a[i]*(1-t)+a[i+1]*t
@nb.njit(fastmath=True)
def smin(a,b,k):
    h=max(k-abs(a-b),0.0)/k
    return min(a,b)-h*h*h*k/6.0
@nb.njit(fastmath=True)
def smax(a,b,k): return -smin(-a,-b,k)
@nb.njit(fastmath=True)
def ellip(x,y,z,cx,cy,cz,rx,ry,rz):
    px=(x-cx)/rx; py=(y-cy)/ry; pz=(z-cz)/rz
    k0=np.sqrt(px*px+py*py+pz*pz)
    k1=np.sqrt((px/rx)**2+(py/ry)**2+(pz/rz)**2)
    if k1<1e-9: return -min(rx,min(ry,rz))
    return k0*(k0-1.0)/k1
@nb.njit(fastmath=True)
def rcone(px,py,pz,ax,ay,az,bx,by,bz,ra,rb,sx):
    bax=bx-ax; bay=by-ay; baz=bz-az
    pax=(px-ax)*sx; pay=py-ay; paz=pz-az
    bax*=sx
    l2=bax*bax+bay*bay+baz*baz
    t=(pax*bax+pay*bay+paz*baz)/l2
    t=min(1.0,max(0.0,t))
    dx=pax-bax*t; dy=pay-bay*t; dz=paz-baz*t
    return np.sqrt(dx*dx+dy*dy+dz*dz)-(ra+(rb-ra)*t)

@nb.njit(fastmath=True)
def h3(i,j,k):
    n=(i*73856093)^(j*19349663)^(k*83492791)
    n=(n^(n>>13))*1274126177
    n=n^(n>>16)
    return (n&0xffff)/65535.0
@nb.njit(fastmath=True)
def noise(x,y,z):
    i=int(np.floor(x)); j=int(np.floor(y)); k=int(np.floor(z))
    fx=x-i; fy=y-j; fz=z-k
    fx=fx*fx*(3-2*fx); fy=fy*fy*(3-2*fy); fz=fz*fz*(3-2*fz)
    r=0.0
    for a in range(2):
        for b in range(2):
            for c in range(2):
                w=(fx if a else 1-fx)*(fy if b else 1-fy)*(fz if c else 1-fz)
                r+=w*h3(i+a,j+b,k+c)
    return r*2-1
@nb.njit(fastmath=True)
def fbm(x,y,z):
    return noise(x,y,z)*0.55+noise(x*2.1+5,y*2.1,z*2.1)*0.28+noise(x*4.3,y*4.3+9,z*4.3)*0.17

@nb.njit(fastmath=True)
def loft(x,y,u,top,bot,wid,taper,p):
    m=(top+bot)*0.5; h=(top-bot)*0.5
    v=(y-m)/h
    vv=max(-1.0,min(1.0,v))
    w=wid*(1-taper*(vv*0.5+0.5)**1.5)
    q=((abs(x)/w)**p+abs(v)**p)**(1.0/p)
    return (q-1.0)*min(w,h)

@nb.njit(fastmath=True)
def head_upper(x,y,z):  # local coords, x>=0
    u=z/HL
    uc=min(1.0,max(-0.2,u))
    taper=0.30 if uc<0.3 else 0.30+0.14*min(1.0,(uc-0.3)/0.2)
    d=loft(x,y,uc,lut(Ttop,uc),lut(Tbot,uc),lut(Twid,uc),taper,2.5)
    if u>1.0: d=np.sqrt(max(d,0.0)**2+((u-1)*HL)**2)
    if u<-0.2: d=np.sqrt(max(d,0.0)**2+((-0.2-u)*HL)**2)
    # brows, cheeks
    d=smin(d,ellip(x,y,z,0.205,0.318,0.500,0.066,0.060,0.135),0.075)
    d=smin(d,ellip(x,y,z,0.250,0.305,0.290,0.075,0.060,0.120),0.085)
    d=smin(d,ellip(x,y,z,0.370,-0.02,0.24,0.075,0.10,0.16),0.10)
    d=smin(d,ellip(x,y,z,0.25,0.12,0.0,0.17,0.20,0.20),0.10)
    # maxilla bulge above teeth
    d=smin(d,ellip(x,y,z,0.150,-0.045,0.93,0.090,0.085,0.30),0.08)
    # nasal ridge bumps
    for i in range(9):
        zz=0.62+i*0.082; r=0.034+0.012*np.sin(i*2.3)
        ty=lut(Ttop,zz/HL)
        d=smin(d,ellip(x,y,z,0.018+0.016*np.sin(i*4.1),ty-0.012,zz,r*1.25,r,r*1.3),0.035)
    # hollows
    d=smax(d,-ellip(x,y,z,0.300,0.150,0.745,0.075,0.080,0.150),0.09)
    d=smax(d,-ellip(x,y,z,0.420,0.130,0.170,0.075,0.080,0.090),0.08)
    # eye socket + lids
    d=smax(d,-ellip(x,y,z,0.330,0.235,0.420,0.088,0.062,0.085),0.05)
    d=smin(d,ellip(x,y,z,0.268,0.276,0.425,0.046,0.020,0.082),0.035)
    d=smin(d,ellip(x,y,z,0.270,0.193,0.420,0.040,0.018,0.074),0.035)
    # nostril
    d=smin(d,ellip(x,y,z,0.118,0.175,1.335,0.052,0.052,0.085),0.05)
    d=smax(d,-ellip(x,y,z,0.166,0.182,1.342,0.034,0.026,0.045),0.025)
    # lip scales
    if 0.25<u<0.98:
        lb=lut(Tbot,uc); s=z*21.0; f=s-np.floor(s)-0.5
        d-=0.0075*np.exp(-((y-lb-0.03)/0.028)**2)*(1-4*f*f)
    # mouth cavity
    if u>0.02:
        c=loft(x,y,uc,lut(Tbot,uc)+0.085,lut(Tbot,uc)-0.12,lut(Twid,uc)*0.70,0.35,2.2)
        c=max(c,(0.06-u)*HL); c=max(c,(u-0.93)*HL)
        d=smax(d,-c,0.022)
    return d
@nb.njit(fastmath=True)
def to_jaw(y,z):  # undo opening around hinge (local head coords)
    hy=JAW[1]-HEAD[1]; hz=JAW[2]-HEAD[2]
    yy=y-hy; zz=z-hz; c=np.cos(JOPEN); s=np.sin(JOPEN)
    # jaw rotated down by JOPEN: closed->open  y'=y c - z s ; z'= y s + z c ; inverse:
    return yy*c+zz*s+hy, -yy*s+zz*c+hz
@nb.njit(fastmath=True)
def head_lower(x,y0,z0):
    y,z=to_jaw(y0,z0)
    u=z/HL; uc=min(0.97,max(-0.06,u))
    d=loft(x,y,uc,lut(Jtop,uc),lut(Jbot,uc),lut(Jwid,uc),-0.16,2.4)
    if u>0.97: d=np.sqrt(max(d,0.0)**2+((u-0.97)*HL)**2)
    if u<-0.06: d=np.sqrt(max(d,0.0)**2+((-0.06-u)*HL)**2)
    d=smin(d,ellip(x,y,z,0.255,-0.26,0.22,0.115,0.12,0.24),0.08)
    if 0.25<u<0.93:
        lb=lut(Jtop,uc); s=z*21.0+0.5; f=s-np.floor(s)-0.5
        d-=0.0065*np.exp(-((y-lb+0.035)/0.028)**2)*(1-4*f*f)
    c=loft(x,y,uc,lut(Jtop,uc)+0.12,lut(Jtop,uc)-0.105,lut(Jwid,uc)*0.70,-0.2,2.2)
    c=max(c,(0.06-u)*HL); c=max(c,(u-0.885)*HL)
    d=smax(d,-c,0.022)
    # tongue
    t=1e9
    t=rcone(x,y,z,0.0,-0.24,0.20,0.0,-0.205,0.60,0.105,0.105,0.95)
    t=smin(t,rcone(x,y,z,0.0,-0.205,0.60,0.0,-0.215,1.08,0.10,0.055,0.85),0.05)
    t=smax(t,-rcone(x,y,z,0.0,-0.095,0.3,0.0,-0.145,1.1,0.02,0.02,1.0),0.03)
    return smin(d,t,0.012)
@nb.njit(fastmath=True)
def cheek(x,y0,z0):
    y,z=to_jaw(y0,z0)
    a=rcone(x,y0,z0,0.29,0.08,0.10,0.27,-0.22,0.13,0.12,0.11,1.0)
    b=rcone(x,y0,z0,0.27,0.02,0.24,0.25,-0.24,0.27,0.065,0.065,1.2)
    return smin(a,b,0.10)
@nb.njit(fastmath=True)
def head_all(x,y,z):
    X=(x-HEAD[0])/HS; Y=(y-HEAD[1])/HS; Z=(z-HEAD[2])/HS
    a=head_upper(X,Y,Z); b=head_lower(X,Y,Z); c=cheek(X,Y,Z)
    d=smin(a,c,0.07); d=smin(d,b,0.05 if Z<0.42 else 0.003)
    return d*HS,a*HS,min(b,c+0.05)*HS
@nb.njit(fastmath=True)
def prim(p,x,y,z):
    if p[0]==0:
        return rcone(x,y,z,p[2],p[3],p[4],p[5],p[6],p[7],p[8],p[9],p[11])
    dx=x-p[2]; dy=y-p[3]; dz=z-p[4]
    if p[9]!=0:
        c=np.cos(p[9]); s=np.sin(p[9]); dx,dz=c*dx-s*dz,s*dx+c*dz
    if p[8]!=0:
        c=np.cos(p[8]); s=np.sin(p[8]); dy,dz=c*dy-s*dz,s*dy+c*dz
    return ellip(dx,dy,dz,0.,0.,0.,p[5],p[6],p[7])
@nb.njit(fastmath=True)
def body(x,y,z):
    d=1e3
    for i in range(PR.shape[0]):
        p=PR[i]; d=smin(d,prim(p,x,y,z),p[10])
    return d
@nb.njit(fastmath=True)
def full(x0,y,z,detail):
    x=abs(x0)
    if WITH_HEAD and z>3.15 and y>3.3:
        b=body(x,y,z); h,_,_=head_all(x,y,z)
        d=smin(b,h,0.14*max(0.02,min(1.0,(4.75-z)/0.45)))
    else: d=body(x,y,z)
    if detail and abs(d)<0.12:
        # broad lumps so that it does not look mathematically smooth
        d+=0.012*fbm(x0*3.1,y*3.1,z*3.1)
        # neck folds
        if 2.2<z<4.3 and y>2.8:
            a=(z-2.2)*0.80+(y-3.4)*0.62
            w=np.exp(-((z-3.35)/0.55)**2)
            under=0.5+0.5*max(0.0,min(1.0,(3.95+ (z-3.3)*0.8 -y)/0.4))
            ph=a*21.0+2.4*noise(x0*2.0,y*2.0,z*2.0)
            d-=0.012*w*under*(abs(np.sin(ph))**0.6-0.6)
        # elbow/hip skin folds between thigh and flank
        if 0.2<z<1.3 and 2.2<y<3.2:
            w=np.exp(-((z-0.72)/0.22)**2)*np.exp(-((y-2.75)/0.35)**2)
            d-=0.010*w*np.sin((z*0.9+y*0.35)*34+2*noise(x0*3,y*3,z*3))
        # ribs
        if 0.4<z<2.1 and 2.5<y<3.7:
            w=np.exp(-((z-1.2)/0.55)**2)*np.exp(-((y-3.1)/0.35)**2)
            d-=0.007*w*np.sin((z+0.35*(y-3.1))*24)
        # wrinkles at joints (ankle, toes)
        if y<1.35:
            d-=0.004*np.sin(y*85+3*noise(x0*7,y*7,z*7))*np.exp(-((y-0.98)/0.16)**2)
            if y<0.36: d-=0.0045*np.sin(z*95+x*20)*max(0.0,min(1.0,(y-0.12)/0.06))
        # fine crease network
        n=1-abs(noise(x0*9,y*9,z*9)); n2=1-abs(noise(x0*17+3,y*17,z*17))
        d+=0.0045*(n**6)+0.0028*(n2**5)
    return d

@nb.njit(parallel=True,fastmath=True)
def field(xs,ys,zs,detail):
    out=np.empty((len(xs),len(ys),len(zs)),np.float32)
    for i in nb.prange(len(xs)):
        for j in range(len(ys)):
            k=0
            while k<len(zs):
                v=full(xs[i],ys[j],zs[k],detail); out[i,j,k]=v
                # skip far from surface
                if v>0.35:
                    e=zs[k]+v*0.55-0.12; k+=1
                    while k<len(zs) and zs[k]<e: out[i,j,k]=v; k+=1
                else: k+=1
    return out
@nb.njit(parallel=True,fastmath=True)
def grads(V,e,detail):
    N=np.empty_like(V)
    for i in nb.prange(V.shape[0]):
        x,y,z=V[i]
        gx=full(x+e,y,z,detail)-full(x-e,y,z,detail); gy=full(x,y+e,z,detail)-full(x,y-e,z,detail); gz=full(x,y,z+e,detail)-full(x,y,z-e,detail)
        l=np.sqrt(gx*gx+gy*gy+gz*gz)+1e-12
        N[i,0]=gx/l; N[i,1]=gy/l; N[i,2]=gz/l
    return N

# ---------------- teeth and claws ----------------
def horn(base,d,side,L,r,curve,seg=9,ring=9,flat=0.72):
    """curved tapered cone; d direction, side = direction of the bend"""
    d=np.array(d,float); d/=np.linalg.norm(d); s=np.array(side,float); s-=d*s.dot(d); s/=np.linalg.norm(s)+1e-9; b=np.cross(d,s)
    vs=[];ts=[];tt=[]
    for i in range(seg+1):
        t=i/seg; ce=np.array(base)+d*L*t+s*curve*L*t*t; rr=r*(1-t)**0.75*(1.0 if t<1 else 0)+0.0008
        for j in range(ring):
            a=2*np.pi*j/ring; vs.append(ce+rr*(np.cos(a)*s+np.sin(a)*b*flat)); tt.append(t)
    for i in range(seg):
        for j in range(ring):
            p=i*ring+j; q=i*ring+(j+1)%ring; ts+= [(p,q,p+ring),(q,q+ring,p+ring)]
    vs=np.array(vs); ts=np.array(ts); n=np.zeros_like(vs); f=np.cross(vs[ts[:,1]]-vs[ts[:,0]],vs[ts[:,2]]-vs[ts[:,0]])
    if (f[0]*(vs[ts[0,0]]-np.array(base))).sum()<0: ts=ts[:,::-1]; f=-f
    for k in range(3): np.add.at(n,ts[:,k],f)
    n/=np.linalg.norm(n,axis=1,keepdims=True)+1e-12
    return vs,n,ts,np.array(tt)
def jawpt(p): # closed local -> open world
    y,z=p[1]-(JAW[1]-HEAD[1]),p[2]-(JAW[2]-HEAD[2]); c_,s_=np.cos(JOPEN),np.sin(JOPEN)
    return np.array([p[0],y*c_-z*s_+(JAW[1]-HEAD[1]),y*s_+z*c_+(JAW[2]-HEAD[2])])*HS+HEAD
def jawdir(d): c_,s_=np.cos(JOPEN),np.sin(JOPEN); return np.array([d[0],d[1]*c_-d[2]*s_,d[1]*s_+d[2]*c_])

def eyes(n=20):
    """two balls that sit in the eye sockets"""
    out=[]
    for s in (1,-1):
        c=np.array([0.253*s,0.235,0.424])*HS+HEAD; vs=[]; ts=[]
        for i in range(n+1):
            for j in range(2*n):
                a=np.pi*i/n; b=np.pi*j/n; vs.append((np.sin(a)*np.cos(b),np.cos(a),np.sin(a)*np.sin(b)))
        for i in range(n):
            for j in range(2*n):
                p=i*2*n+j; q=i*2*n+(j+1)%(2*n); ts+=[(p,q,p+2*n),(q,q+2*n,p+2*n)]
        nr=np.array(vs); out.append((c+nr*0.053*HS,nr,np.array(ts)))
    return out

LEN=[0.055,0.075,0.100,0.095,0.125,0.150,0.135,0.155,0.115,0.130,0.090,0.095,0.065,0.05]
def hard_parts():
    """27 teeth and 6 claws on each side"""
    rng=np.random.default_rng(4); out=[]
    for s in (1,-1):
        if WITH_HEAD:
            n=14
            for i in range(n):
                u=0.975-0.60*(i/(n-1))**1.02; w=float(np.interp(u,ku,Twid))
                x=max(0.022,w*0.80)*s; y=float(np.interp(u,ku,Tbot))+0.030; z=u*HL
                L=LEN[i]*(0.92+0.16*rng.random())+0.030
                out.append(horn(np.array([x,y,z])*HS+HEAD,(0.05*s,-1,-0.05+0.25*(u>0.93)),(0,0.0,-1),L,0.0195+0.05*(L-0.08)*0.5,0.20+0.08*rng.random()))
            n=13
            for i in range(n):
                u=0.945-0.57*(i/(n-1)); w=float(np.interp(u,ku,Jwid))
                x=max(0.018,w*0.78)*s; y=float(np.interp(u,ku,Jtop))-0.030; z=u*HL
                L=(0.075+0.045*np.sin(i*1.9+1)**2)*(1-0.35*(i/(n-1)))+0.028
                out.append(horn(jawpt(np.array([x,y,z])),jawdir((0.02*s,1,-0.02)),jawdir((0,0,-1)),L,0.0175,0.22))
        for (p,d),r in zip(TOES,(0.076,0.066,0.066)):
            P0=(p-d*0.045+np.array([0,0.01,0]))*np.array([s,1,1])
            h=horn(P0,(d[0]*s,-0.10,d[2]),(0,-1,0),0.27,r,0.26,10,10,0.8); h[0][:,1]=np.maximum(h[0][:,1],0.004); out.append(h)
        out.append(horn((0.352*s,0.21,-0.285),(-0.2*s,-0.5,-1),(0,-1,0),0.13,0.036,0.25))
        for q in ((0.60,2.055,2.62),(0.51,2.055,2.63)):
            out.append(horn((q[0]*s,q[1],q[2]),(0,-0.45,1),(0,-1,-0.3),0.135,0.026,0.45,8,8))
    return out

# ---------------- grid -> triangles -> file ----------------
def axis(segs):
    out=[segs[0][0]]
    for a,b,h in segs:
        n=max(1,int(round((b-a)/h))); out+=list(np.linspace(a,b,n+1)[1:])
    return np.array(out)

def largest(V,T):
    """keep the largest connected piece"""
    import scipy.sparse as sp, scipy.sparse.csgraph as cg
    E=np.concatenate([T[:,[0,1]],T[:,[1,2]]]); G=sp.coo_matrix((np.ones(len(E)),(E[:,0],E[:,1])),shape=(len(V),)*2)
    _,lab=cg.connected_components(G,directed=False); keep=lab==np.argmax(np.bincount(lab))
    m=np.cumsum(keep)-1; return V[keep],m[T[keep[T[:,0]]]]

def main():
    q=ARGS.step
    xs=axis([(-1.2,-0.48,0.024*q),(-0.48,0.48,0.0125*q),(0.48,1.2,0.024*q)])
    ys=axis([(-0.04,0.45,0.0165*q),(0.45,3.6,0.025*q),(3.6,5.02,0.0125*q)])
    zs=axis([(-6.5,-0.6,0.030*q),(-0.6,1.0,0.020*q),(1.0,3.7,0.024*q),(3.7,5.94,0.0125*q)])
    kinds=[p[0] for p in P]
    print('shapes: %d (%d cones, %d ellipsoids), bones: %d'%(len(P),kinds.count(0),kinds.count(1),len(BONES)))
    print('grid: %d x %d x %d'%(len(xs),len(ys),len(zs)))
    F=field(xs,ys,zs,not ARGS.smooth)
    V,T,_,_=marching_cubes(F,0.0)
    V=np.stack([np.interp(V[:,i],np.arange(len(a)),a) for i,a in enumerate((xs,ys,zs))],1)
    V,T=largest(V,T)
    N=grads(V,0.006,not ARGS.smooth)
    if (np.cross(V[T[:,1]]-V[T[:,0]],V[T[:,2]]-V[T[:,0]])*N[T[:,0]]).sum()<0: T=T[:,::-1]
    parts=[('body',V,N,T)]
    if not ARGS.body_only:
        for i,(v,n,t) in enumerate(eyes()): parts.append(('eye%d'%(i+1),v,n,t))
        nt=27
        for i,(v,n,t,_) in enumerate(hard_parts()): parts.append((('tooth%02d' if i%(nt+6)<nt else 'claw%02d')%(i+1),v,n,t))
    off=1
    with open(ARGS.out,'w') as f:
        f.write('# T-Rex sculpted from formulas by trex_body.py\n')
        for name,v,n,t in parts:
            f.write('o %s\n'%name)
            np.savetxt(f,v,'v %.5f %.5f %.5f'); np.savetxt(f,n,'vn %.4f %.4f %.4f')
            t=np.asarray(t)+off; np.savetxt(f,np.stack([t[:,0],t[:,0],t[:,1],t[:,1],t[:,2],t[:,2]],1),'f %d//%d %d//%d %d//%d'); off+=len(v)
    print('saved %s: %d points, %d triangles'%(ARGS.out,off-1,sum(len(p[3]) for p in parts)))

if __name__=='__main__': main()
