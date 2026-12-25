"""Section 6: numbers of onsets for the invariant modes, D = 2N+3. FLOATING POINT, no error bounds; no theorem uses this program. Python 3 with NumPy.

y = r^2, r_+ = 1, r_-^2 = 1-2d, y = 1+d(cosh eta-1). The five equations of the paper in the frame components; five regular solutions are integrated from the horizon, five decaying ones inwards from r = X (Runge-Kutta, Gram-Schmidt),
and the sign of a 10x10 determinant at r^2 = 1.3 is followed in mu = k^2. Each change of sign is refined three times.
Limits set before the run: Ricci below 1e-8; two step sizes give the same number and roots within 1e-4; published values (arXiv:2211.02672): 1.268916 without rotation, 2.533565 at Omega_H r_+ = .66,
3.767342 (largest root) at .999996 of the extremal Omega_H, within 1e-4.
Control: for N = 1 the coefficient of V in the equation for A2 with the wrong sign has to miss the second published value."""
import numpy as np, sys, time
t0=time.time(); ok=True; WRONG=1.
def bg(et,N,d):
    ym=1-2*d; p=np.array([sum(ym**k for k in range(N-i)) for i in range(N)])   # P(y)=sum_i y^i sum_{k<=N-1-i} ym^k
    M2=sum(ym**j for j in range(N+1)); c=M2-1; A=np.sqrt(M2*c)                  # M2=2M, c=2Ma^2, A=2Ma
    sh,ch=np.sinh(et),np.cosh(et); y=1+d*(ch-1); y1=d*sh; y2=d*ch
    Py=sum(p[i]*y**i for i in range(N)); Pd=sum(i*p[i]*y**(i-1) for i in range(1,N)); Pdd=sum(i*(i-1)*p[i]*y**(i-2) for i in range(2,N))
    ch_=lambda Fy,Fyy:(Fy*y1,Fyy*y1*y1+Fy*y2)                                  # d/d eta, d^2/d eta^2
    ly=ch_(1/y,-1/y**2); lP=ch_(Pd/Py,Pdd/Py-(Pd/Py)**2); u=y**(N+1)+c; v=(N+1)*y**N/u; lu=ch_(v,(N+1)*N*y**(N-1)/u-v*v)
    lh=[.5*(lu[i]-N*ly[i]) for i in (0,1)]; lE=.5*lP[0]-.5*N*ly[0]
    ls=(ch/sh,-1/sh**2); lf=[ls[i]+.5*lP[i]-.5*N*ly[i]-lh[i] for i in (0,1)]     # f = r sqrt W/h
    E=2*np.sqrt(Py)*y**(-N/2); D=lambda z:(E*z[0],E*E*(z[1]+lE*z[0]))
    al,al1=D(lf); gg,gg1=D(lh); ga,ga1=D([.5*ly[0],.5*ly[1]]); be=2*A*(N+1)/u; be1=-be*lu[0]*E; a=np.sqrt(u/y**N)/y
    return al,be,gg,ga,a,1/y,al1,be1,gg1,ga1,E,y
def mats(et,N,d):
    al,be,gg,ga,a,k,al1,be1,gg1,ga1,E,y=bg(et,N,d); th=al+gg+2*N*ga; K1=al1+al**2-.75*be**2; K2=al*gg+be**2/4; K3=gg1+gg**2+be**2/4; K4=be1/2+be*gg; c1=be1+th*be; I=np.eye(5)
    A0,A1,A2,V,F=I; P=al*(A0+A1)+be*V/2; Q=al*V+be*(A2-A1)/2; Pt=-be*(A0+A1)/2+gg*V; Qt=-be*V/2+gg*(A2-A1)
    C0=np.array([c1*V+be**2*(A0+A2)/2-2*al*P-be*Pt+2*(K1*A1+K2*A2+2*N*al*ga*F),
     -2*al*P-be*Q-be*Pt+2*gg*Qt+4*N*ga**2*(F-A1)+2*(K1*A0-K3*A2+2*K4*V-2*N*(ga1+ga**2)*F),
     c1*V+be**2*(A0+A2)/2+be*Q-2*gg*Qt-4*N*a**2*(A2-F)+2*(K2*A0-K3*A1+2*N*(a**2-gg*ga)*F),
     c1*(A0+A2)/2+be**2*V-al*Q+be*P/2-be*Qt/2-gg*Pt-2*N*a**2*V+2*(K2*V-K4*A1-N*be*ga*F),
     2*a**2*(A2-F)-2*ga**2*(F-A1)+2*(al*ga*A0+be*ga*V+(a**2-gg*ga)*A2-(ga1+ga**2)*A1+F*((2*N+2)*k-3*a**2-(2*N-1)*ga**2))])
    C1=th*I+np.array([2*be*V,0*V,WRONG*2*be*V,be*(A0+A2),0*V])
    ric=max(abs(K1+K2+2*N*al*ga),abs(-K1-K3-2*N*(ga1+ga**2)),abs(-K2-K3+2*N*(a**2-gg*ga)),abs(K4+N*be*ga),abs(-al*ga-ga1-ga**2-gg*ga+(2*N+2)*k-2*a**2-(2*N-1)*ga**2))
    return C0,C1,E,ric
def flow(U,ets,N,d,mu):
    """RK4 along the grid ets (ets[i], midpoint, ets[i+1]); Gram-Schmidt with positive diagonal"""
    global rc
    n=len(mu); Id=np.eye(5)
    def A(et):
        global rc
        C0,C1,E,ric=mats(et,N,d); rc=max(rc,ric/(1+1/et**2)); M=np.zeros((n,10,10)); M[:,:5,5:]=Id/E; M[:,5:,:5]=(-C0+mu[:,None,None]*Id)/E; M[:,5:,5:]=-C1/E; return M
    M0=A(ets[0])
    for i in range(len(ets)-1):
        H=ets[i+1]-ets[i]; Mh=A(.5*(ets[i]+ets[i+1])); M1=A(ets[i+1]); a=M0@U; b=Mh@(U+H/2*a); c=Mh@(U+H/2*b); e=M1@(U+H*c); U=U+H/6*(a+2*b+2*c+e); M0=M1
        if i%6==5 or i==len(ets)-2: U,R=np.linalg.qr(U); U=U*np.sign(np.diagonal(R,axis1=1,axis2=2))[:,None,:]
    return U
def dets(N,d,mu,H=.04,X=None,ymid=1.3):
    global rc
    rc=0; X=X or (5. if N==1 else 3.); inv=lambda y:np.arccosh((y-1)/d+1); em=inv(ymid); eX=inv(X*X); e0=1e-3
    e1=min(1.,em/2); g1=np.geomspace(e0,e1,int(np.log(e1/e0)/.05)+2); g2=np.linspace(e1,em,int((em-e1)/H)+2); G=np.concatenate([g1,g2[1:]])
    E=mats(e0,N,d)[2]; h=np.array([[-1,1,0,0,0],[0,0,1,0,0],[0,0,0,0,1],[0,0,0,e0,0],[e0*e0,0,0,0,0]],float).T; dh=np.array([[0]*5]*3+[[0,0,0,1,0],[2*e0,0,0,0,0]],float).T
    U=np.repeat(np.vstack([h,E*dh])[None],len(mu),0); U=flow(U,G,N,d,mu)
    O=np.zeros((len(mu),10,5)); O[:,:5]=np.eye(5); O[:,5:]=-np.sqrt(mu)[:,None,None]*np.eye(5); O=flow(O,np.linspace(eX,em,int((eX-em)/(H/3))+2),N,d,mu)
    return np.linalg.det(np.concatenate([U,O],axis=2)),rc
def roots(N,d,lo,hi,H,n=150):
    """changes of sign between mu = lo and hi, refined"""
    mu=np.geomspace(lo,hi,n); D,r=dets(N,d,mu,H); j=np.nonzero(D[1:]*D[:-1]<0)[0]; br=[(mu[i],mu[i+1]) for i in j]
    for _ in range(3):
        if not br: break
        g=[np.linspace(a,b,9) for a,b in br]; D,_r=dets(N,d,np.concatenate(g),H); D=D.reshape(len(g),9); nb=[]
        for x,v in zip(g,D):
            i=np.nonzero(v[1:]*v[:-1]<0)[0]; i=int(i[0]) if len(i) else 0; z=(x[i]*v[i+1]-x[i+1]*v[i])/(v[i+1]-v[i]); nb.append((x[i],x[i+1],z))
        br=[(a,b) for a,b,_z in nb]
    return np.sqrt([z for *_x,z in nb]) if br else np.array([]),r
if __name__=='__main__':
    rot=lambda w:(1-2*w)/(2*(1-w)); ends={1:(.798,15.),2:(2.874,42.18),3:(6.28,81.97)}                 # ends of the interval of the paper, in mu
    print('ratio to extremal Omega_H at d=1/1000: %.7f, at 8e-6: %.7f'%tuple(np.sqrt((1-2*d)/(1-d)) for d in (1e-3,8e-6)))
    cases=[(1,.5,1.268916),(1,rot(.66**2),2.533565)]+[(1,d,None) for d in (1e-2,1.8e-3,1.2e-3,1e-3,1e-4,1.3e-5)]+[(1,rot(.999996**2/2),3.767342)]+[(1,d,None) for d in (1e-6,1e-8,1e-10)]+[(2,d,None) for d in (1e-2,1e-4,1e-6,1e-8,1e-10)]+[(3,d,None) for d in (1e-2,1e-4,1e-6,1e-8,1e-10)]
    for N,d,pub in cases:
        lo,hi=ends[N]; lo,hi=(.3,16.) if d>.05 else (.8*lo,1.1*hi); z,r=roots(N,d,lo,hi,.03); z2,_=roots(N,d,lo,hi,.02); g=r<1e-8 and len(z)==len(z2) and np.allclose(z,z2,atol=1e-4,rtol=0) and (pub is None or (abs(z2.max()-pub)<1e-4 and (d<.05 or len(z)==1))); ok&=bool(g)
        print('D=%d d=%.4g number %d k r_+ = %s%s %s'%(2*N+3,d,len(z2),np.round(z2,5).tolist(),'' if pub is None else ' published %.6f'%pub,'ok' if g else 'CHECK FAILED'),flush=True)
    WRONG=-1.; z,_=roots(1,rot(.66**2),.3,16.,.03); g=not any(abs(z-2.533565)<1e-3); ok&=bool(g); print('CONTROL wrong sign: k r_+ = %s: %s'%(np.round(z,4).tolist(),'published value missed, as it must be' if g else 'FAILED'))
    print('RESULT ALL CHECKS PASSED' if ok else 'RESULT FAILED'); sys.exit(0 if ok else 1)
