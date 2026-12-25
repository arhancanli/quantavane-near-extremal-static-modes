"""Theorem 1: the equations for the static invariant modes, exactly modulo the prime 2^61-1. Python 3 with python-flint (only for test C, which reads certified_onsets.py).

Frame e0 = f dt, e1 = dr/sqrt W, e2 = h(sigma-Om dt), e^i = r e^i(CP^N): de0 = al e1e0, de2 = gg e1e2+be e1e0+a J_ij e^ie^j, de^i = ga e1e^i+(connection of CP^N), k = 1/r^2, d^2 = 0 gives e1(a) = (gg-2ga)a.
The connection of CP^N acts trivially on tensors with the symmetry of the hole; its curvature k(dd-dd+JJ-JJ+2JJ) is added. Functions of r are triples (value, e1, e1e1).
Connection, curvature and second covariant derivative come from the structure functions only.
TEST A (any functions of r): (nabla^2+2Riem)h and Ricci equal the formulas of the paper (function hand); random values.
TEST B (throat): Ric = l eta; the closed form of the throat tensor: trace 0, divergence 0, (nabla^2+2Riem)h = mu h, all components.
TEST C (the hole itself, y = r^2): Ric = L g for the metric with cosmological constant L = -(2N+2)g; for L = 0 the matrices used by certified_onsets.py give the same tensor as the structure functions.
TEST D (throat): det(lam-M(s)) = -(1/N)(lam+2l)^2 C(lam), M(s) the 5x5 matrix of the throat equations, C the cubic of the paper.
N = 1, 2, 3, 4 (D = 5, 7, 9, 11), 20 random points for each. N enters A and B only through sums over the base, which are linear in N, and D linearly in 1/N.
Controls: the cyclic identity of the curvature must hold; mu+1 and V -> -V must fail in B; -2 instead of 2 in front of al P must fail in A; one wrong sign in the matrices must fail in C; 2l+1 for 2l must fail in D."""
import random,sys,time
from flint import nmod
from certified_onsets import Hole
p=2**61-1; rnd=random.Random(17); t0=time.time(); ok=True; inv=lambda x:pow(x%p,p-2,p); r=lambda:rnd.randrange(1,p)
def sq(x):
    x%=p; y=pow(x,(p+1)//4,p); return y if y*y%p==x else None
jm=lambda x,y:(x[0]*y[0]%p,(x[0]*y[1]+x[1]*y[0])%p,(x[0]*y[2]+2*x[1]*y[1]+x[2]*y[0])%p)
ja=lambda x,y:((x[0]+y[0])%p,(x[1]+y[1])%p,(x[2]+y[2])%p); js=lambda c,x:(c*x[0]%p,c*x[1]%p,c*x[2]%p); dj=lambda x:(x[1],x[2],0)
def add(D,i,v): D[i]=ja(D[i],v) if i in D else v
half=inv(2)
def tensor(N,q,h5):
    """q: dict of jets; h5: jets A0,A1,A2,V,F. returns E, div, Ric (values mod p), trace, Bianchi flag. Values need one derivative of omega and two of h: jets of order 2 suffice."""
    n=3+2*N; et=[-1]+[1]*(n-1); f={}; B=range(3,n); J={}
    def w(P,b,c,v): add(f,(P,b,c),v); add(f,(P,c,b),js(-1,v))
    w(0,1,0,q['al']); w(2,1,2,q['gg']); w(2,1,0,q['be'])
    for m in range(N): i=3+2*m; J[i,i+1]=1; J[i+1,i]=-1; w(2,i,i+1,js(2,q['a']))
    for i in B: w(i,1,i,q['ga'])
    om={}
    for (a,b,c),v in f.items(): v=js(et[a]*half,v); add(om,(a,b,c),v); add(om,(b,a,c),js(-1,v)); add(om,(b,c,a),js(-1,v))
    ou={(a,b,c):js(et[a],v) for (a,b,c),v in om.items()}; by={}; fb={}; ob={}
    for (d,a,c),v in ou.items(): by.setdefault(d,[]).append((a,c,v)); ob.setdefault(d,[]).append((a,c,v))
    for (e,c,d),v in f.items(): fb.setdefault(e,[]).append((c,d,v))
    def nab(T):
        o={}
        for ix,v in T.items():
            add(o,(1,)+ix,dj(v))
            for m in range(len(ix)):
                for a,c,u in by.get(ix[m],()): add(o,(c,)+ix[:m]+(a,)+ix[m+1:],js(-1,jm(u,v)))
        return o
    R={}
    for (a,b,e),v in om.items():
        add(R,(a,b,1,e),dj(v)); add(R,(a,b,e,1),js(-1,dj(v)))
        for c,d,u in fb.get(e,()): add(R,(a,b,c,d),jm(u,v))
    for (a,e,c),v in om.items():
        for b,d,u in ob.get(e,()): x=jm(u,v); add(R,(a,b,c,d),x); add(R,(a,b,d,c),js(-1,x))
    dl=lambda i,j:int(i==j); jj=lambda i,j:J.get((i,j),0)
    for i in B:
        for j in B:
            for P in B:
                for Q in B:
                    c=dl(i,P)*dl(j,Q)-dl(i,Q)*dl(j,P)+jj(i,P)*jj(j,Q)-jj(i,Q)*jj(j,P)+2*jj(i,j)*jj(P,Q)
                    if c: add(R,(i,j,P,Q),js(c,q['k']))
    g=lambda *x:R[x][0] if x in R else 0
    bi=all((g(a,b,c,d)+g(a,c,d,b)+g(a,d,b,c))%p==0 for (a,b,c,d) in R)
    h={(0,0):h5[0],(1,1):h5[1],(2,2):h5[2],(0,2):h5[3],(2,0):h5[3]}; h.update({(i,i):h5[4] for i in B})
    T1=nab(h); T2=nab(T1); E={}; dv={}; Ric={}
    for (c,d,a,b),v in T2.items():
        if c==d: E[a,b]=(E.get((a,b),0)+et[c]*v[0])%p
    for (a,c,b,d),v in R.items():
        if (c,d) in h: E[a,b]=(E.get((a,b),0)+2*et[c]*et[d]*v[0]*h[c,d][0])%p
        if a==b: Ric[c,d]=(Ric.get((c,d),0)+et[a]*v[0])%p
    for (c,a,b),v in T1.items():
        if c==a: dv[b]=(dv.get(b,0)+et[c]*v[0])%p
    tr=sum(et[a]*h[a,a][0] for a in range(n))%p
    return {x:v for x,v in E.items() if v},{x:v for x,v in dv.items() if v},{x:v for x,v in Ric.items() if v},tr,bi,h,n
def hand(N,q,h5,c=2):
    al,be,gg,ga,a,k=[q[x][0] for x in ('al','be','gg','ga','a','k')]; al1,be1,gg1,ga1=[q[x][1] for x in ('al','be','gg','ga')]; b2=be*half
    A0,A1,A2,V,F=[x[0] for x in h5]; A0p,A1p,A2p,Vp,Fp=[x[1] for x in h5]; H=[x[2]+(al+gg+2*N*ga)*x[1] for x in h5]; th=al+gg+2*N*ga; qu=be*be*inv(4)
    P=al*(A0+A1)+b2*V; Q=al*V+b2*(A2-A1); Pt=-b2*(A0+A1)+gg*V; Qt=-b2*V+gg*(A2-A1); K1=al1+al*al-3*qu; K2=al*gg+qu; K3=gg1+gg*gg+qu; K4=be1*half+be*gg; c1=be1+th*be
    E={(0,0):H[0]+2*be*Vp+c1*V+2*qu*(A0+A2)-c*al*P-be*Pt+2*(K1*A1+K2*A2+2*N*al*ga*F),
     (1,1):H[1]-c*al*P-be*Q-be*Pt+2*gg*Qt+4*N*ga*ga*(F-A1)+2*(K1*A0-K3*A2+2*K4*V-2*N*(ga1+ga*ga)*F),
     (2,2):H[2]+2*be*Vp+c1*V+2*qu*(A0+A2)+be*Q-2*gg*Qt-4*N*a*a*(A2-F)+2*(K2*A0-K3*A1+2*N*(a*a-gg*ga)*F),
     (0,2):H[3]+be*(A0p+A2p)+c1*half*(A0+A2)+4*qu*V-al*Q+b2*P-b2*Qt-gg*Pt-2*N*a*a*V+2*(K2*V-K4*A1-N*be*ga*F)}; E[2,0]=E[0,2]
    x=H[4]+2*a*a*(A2-F)-2*ga*ga*(F-A1)+2*(al*ga*A0+be*ga*V+(a*a-gg*ga)*A2-(ga1+ga*ga)*A1+F*((2*N+2)*k-3*a*a-(2*N-1)*ga*ga))
    Rc={(0,0):K1+K2+2*N*al*ga,(1,1):-K1-K3-2*N*(ga1+ga*ga),(2,2):-K2-K3+2*N*(a*a-gg*ga),(0,2):-K4-N*be*ga}; Rc[2,0]=Rc[0,2]; y=-al*ga-ga1-ga*ga-gg*ga+(2*N+2)*k-2*a*a-(2*N-1)*ga*ga
    for i in range(3,3+2*N): E[i,i]=x; Rc[i,i]=y
    cl=lambda D:{i:v%p for i,v in D.items() if v%p}
    return cl(E),cl(Rc)
KS=6
class S:
    """power series in y-y0 modulo p"""
    def __init__(s,c): s.c=[int(x)%p for x in c]+[0]*(KS-len(c))
    def __add__(s,o): o=o if isinstance(o,S) else S([o]); return S([a+b for a,b in zip(s.c,o.c)])
    __radd__=__add__
    def __mul__(s,o): o=o if isinstance(o,S) else S([o]); return S([sum(s.c[i]*o.c[n-i] for i in range(n+1)) for n in range(KS)])
    __rmul__=__mul__
    def __neg__(s): return s*(-1)
    def __sub__(s,o): return s+(-o if isinstance(o,S) else -int(o))
    def __rsub__(s,o): return -s+o
    def rec(s):
        q=[]; b=inv(s.c[0])
        for n in range(KS): q.append(((n==0)-sum(q[i]*s.c[n-i] for i in range(n)))*b%p)
        return S(q)
    def __truediv__(s,o): return s*(o.rec() if isinstance(o,S) else inv(o))
    def __rtruediv__(s,o): return s.rec()*o
    def __pow__(s,n):
        o=S([1])
        for _ in range(n): o=o*s
        return o
    def d(s): return S([(n+1)*s.c[n+1] for n in range(KS-1)])
    def root(s):
        a=sq(s.c[0])
        if a is None: return None
        o=[a]; h=inv(2*a)
        for n in range(1,KS): o.append((s.c[n]-sum(o[i]*o[n-i] for i in range(1,n)))*h%p)
        return S(o)
def hole(N,g):
    """random metric of the family, cosmological constant -(2N+2)g; returns the structure functions as triples, sqrt(G), y"""
    while True:
        y=S([r(),1]); M2,ao=r(),r(); C=M2*ao*ao%p
        if g==0:                                                                       # r_+ = 1: 1-M2+C = 0, A^2 = M2 C; random parameter c = r_-^2
            c=r(); M2=sum(pow(c,j,p) for j in range(N+1))%p; C=(M2-1)%p; A=sq(M2*C)
            if A is None: continue
        else: A=M2*ao%p; c=0
        u=y**(N+1)+C; W=1+g*y-M2*(1-ao*ao*g)/y**N+C/y**(N+1); G=4*y*W; h2=u/y**N; s=G.root(); a=(h2/(y*y)).root()
        if s is None or a is None: continue
        lg=lambda q:s*q.d()/q/2; e=lambda q:s*q.d(); t=lambda q:(q.c[0],e(q).c[0],e(e(q)).c[0])
        q=dict(al=t(lg(y*W/h2)),gg=t(lg(h2)),ga=t(lg(y)),be=t(4*A*(N+1)*half/u*1),a=t(a),k=t(1/y)); return q,s,G,y,c,M2,C,A,t
def testC(N,wrong=False):
    q,s,G,y,c,M2,C,A,t=hole(N,0); u=[S([r() for _ in range(KS)]) for _ in range(5)]; h5=[t(G*u[1]-u[0]),t(u[0]),t(u[2]),t(s*u[3]),t(u[4])]; E,dv,Ric,tr,bi,h,n=tensor(N,q,h5)
    m=lambda x:nmod(x%p,p); H=Hole.__new__(Hole); H.N=N; H.c=m(c); H.m2=m(M2); H.C=m(C); H.A=m(A); H.wrong=wrong; H.p=[sum((m(c)**k for k in range(N-i)),m(0)) for i in range(N)]
    C1,C0,g=H.matrices(m(y.c[0]),m(y.c[0]-1)); G0=m(G.c[0]); v=[[m(x.c[0]),m(x.c[1]),m(2*x.c[2])] for x in u]
    L=[G0*v[i][2]+sum((C1[i][j]*v[j][1]+C0[i][j]*v[j][0] for j in range(5)),m(0)) for i in range(5)]; e=lambda i,j:m(E.get((i,j),0))
    return Ric=={} and g*m(y.c[0]-1)==G0 and [e(1,1),(e(0,0)+e(1,1))/G0,e(2,2),e(0,2)/m(s.c[0]),e(3,3)]==L
def testRic(N):
    g=r(); q=hole(N,g)[0]; z=[(0,0,0)]*5; Ric=tensor(N,q,z)[2]; return Ric=={(i,i):(-(2*N+2)*g*(1 if i else -1))%p for i in range(3+2*N)}
def testD(N,sh=0):
    l,s,lam=r(),r(),r(); b=1+l; a2=2*(1+2*l); mu=s*(s+1)-lam; iN=inv(N); m=lambda x:nmod(x%p,p)
    M=[[2*(1-b),2*b,-2*b,-2*s,0],[2*b,2*(1-b),2*b,2,0],[-2*b,2*b,a2-2*b,-2*(s+1),-2*a2],[-2*b*(s+1),-2*b,-2*b*s,-2*b,0],[0,0,-a2*iN,0,a2*iN-2*l]]       # unknowns A0, A1, A2, U = be V, F
    B=[[m((lam if i==j else 0)-M[i][j]) for j in range(5)] for i in range(5)]; det=m(1)
    for i in range(5):
        k=next((k for k in range(i,5) if B[k][i]!=0),None)
        if k is None: return False
        if k!=i: B[i],B[k]=B[k],B[i]; det=-det
        det*=B[i][i]
        for k in range(i+1,5):
            f=B[k][i]/B[i][i]; B[k]=[x-f*z for x,z in zip(B[k],B[i])]
    c0=N*lam+2*N*l-a2; return det==m(-iN*(lam+2*l+sh)**2*((2*N*a2-c0)*(lam*lam-2*lam-4*b*mu)+4*b*mu*c0))
if __name__=='__main__':
    for N in (1,2,3,4):
        nA=nB=cA=cB=0; bia=True
        for _ in range(20):
            q={x:(r(),r(),r()) for x in ('al','be','gg','ga','k')}; a=r(); u=ja(q['gg'],js(-2,q['ga'])); a1=u[0]*a%p; q['a']=(a,a1,(u[1]*a+u[0]*a1)%p); h5=[(r(),r(),r()) for _ in range(5)]
            E,dv,Ric,tr,bi,h,n=tensor(N,q,h5); X,Y=hand(N,q,h5); nA+=(E==X and Ric==Y); cA+=(hand(N,q,h5,-2)[0]!=E); bia&=bi
        m=0
        while m<20:
            be=r(); l=(be*be*half-1)%p; a=sq((1+2*l)*inv(2*N)); lam=r(); b=1+l; a2=2*(1+2*l); c0=(N*lam+2*N*l-a2)%p
            mu=(2*N*a2-c0)*lam*(lam-2)*inv(4*b*(2*N*a2-2*c0))%p; z=sq(1+4*(lam+mu))
            if a is None or z is None: continue
            m+=1; s=(z-1)*half%p; U=s*(2-lam)*inv(lam-2*s)%p; A0=(-(s+1)-U)%p; A2=(lam+2*l+2*b*(s+1)+2*l*U)*inv(2*b)%p; F=(A0-1-A2)*inv(2*N)%p; V=U*inv(be)%p
            con=lambda x:(x%p,0,0); q=dict(al=con(1),be=con(be),gg=con(0),ga=con(0),a=con(a),k=con((l+2*a*a)*inv(2*N+2))); e=lambda x:(x%p,s*x%p,s*s*x%p)
            E,dv,Ric,tr,bi,h,n=tensor(N,q,[e(A0),e(1),e(A2),e(V),e(F)]); mh=lambda m_:{x:m_*v[0]%p for x,v in h.items() if m_*v[0]%p}
            nB+=(Ric=={(i,i):(l if i else -l)%p for i in range(n)} and tr==0 and dv=={} and E==mh(mu) and bi)
            E2,dv2,*_=tensor(N,q,[e(A0),e(1),e(A2),e(-V),e(F)]); cB+=(E!=mh(mu+1) and (E2!=mh(mu) or dv2!={}))
        T=lambda f,*a:sum(bool(f(N,*a)) for _ in range(20)); nC,cC,nR,nD,cD=T(testC),T(testC,True),T(testRic),T(testD),T(testD,1)
        g=nA==nB==cA==cB==nC==nR==nD==20 and bia and cC==cD==0; ok&=g
        print('N=%d D=%d: A %d/20, Bianchi %s, B %d/20, C %d/20, Ricci with cosmological constant %d/20, D %d/20; controls rejected: A %d, B %d, C %d, D %d of 20: %s'%(N,2*N+3,nA,bia,nB,nC,nR,nD,cA,cB,20-cC,20-cD,'ok' if g else 'FAILED'),flush=True)
    print('RESULT ALL CHECKS PASSED' if ok else 'RESULT FAILED'); sys.exit(0 if ok else 1)
