"""Theorem 3: signs that prove several onsets at one temperature, in ball arithmetic. Python 3 with python-flint (Arb).

Units: r_+ = 1, y = r^2, x = y-1, d = (r_+^2-r_-^2)/(2 r_+^2), r_-^2 = c = 1-2d. Dimension D = 2N+3, equal spins, no cosmological constant.
W = 1-m2/y^N+C/y^(N+1), C = m2-1, G = 4yW, e_1 = sqrt(G) d/dy. Frame components of h: A0 = h00, A1 = h11, A2 = h22, V = h02, F = h33 = ... .
Unknowns that are analytic at the horizon: u = (A1, b, A2, w, F) with A0+A1 = G b, V = sqrt(G) w. The five equations (nabla^2+2 Riem) h = mu h become
G u_yy+C1 u_y+C0 u = mu u; the matrices are written out in matrices(). For (u, x u_y) this is x v' = B(x) v with B analytic at x = 0.
(1) Horizon. B(0) has only eigenvalues <= 0, so every value of u at x = 0 gives one analytic solution. Power series; if |B| <= beta on |x| <= R0 and beta q/(1-q) <= n-|B(0)|
    for all n > O, q = R1/R0, then |v_n| <= K/R1^n for all n, where K is the largest |v_n| R1^n with n <= O.
(2) Steps. If |v'| <= beta |v| on the disc |y-y0| <= R, then |v| <= exp(beta R)|v(y0)| there, and Cauchy's formula bounds the rest of the Taylor series.
(3) Outer end y = Y. In the proper distance l, with a = j^(-1/2) phi, j'/j = th, the equations are phi'' = (mu+E0) phi+E1 phi'. The decaying solutions are phi' = (-k+Z) phi, k = sqrt(mu),
    |Z| <= z, if (|E0-k E1|+|E1| z+z^2)/(2k) <= z and (|E1|+2z)/(2k) < 1 for all y >= Y (contraction, integral equation from infinity). Norm: largest sum of a row.
    The matrices E0, E1 are typed separately (function far); function compare() tests them against matrices().
(4) If phi, phi' are the 5x5 matrices of the regular solutions at Y, there is an onset where det(phi'+(k-Z)phi) = 0. The program decides its sign for all |Z| <= z at once. The determinant is continuous
    in mu, so between two values of mu with different signs there is an onset.
Nothing is assumed about the numbers mu that are tested; they were found by counting programs in rounded numbers. All balls contain the exact values.
At much smaller d (tried: 8/1000000) the balls grow too much with this precision and the program does not decide.
Controls: without rotation (d = 1/2) the onset of the static string k r_+ = 1.268916 is enclosed; at Omega_H r_+ = 0.66 the value 2.533565 of arXiv:2211.02672 is enclosed;
with one wrong sign in the equations (term b in the equation for w) the second one is missed."""
import sys, time
from flint import arb, acb, arb_series, arb_mat, fmpq, ctx
ctx.prec=300; O=80; t0=time.time()
def Q(s): return arb(fmpq(*map(int,s.split('/')))) if '/' in s else arb(int(s))
def up(v): return arb(abs(v).upper())
class Hole:
    def __init__(s,N,d,wrong=False):
        s.N=N; s.d=d; s.c=c=1-2*d; s.m2=sum((c**j for j in range(N+1)),arb(0)); s.C=s.m2-1; s.A=(s.m2*s.C).sqrt(); s.wrong=wrong
        s.p=[sum((c**k for k in range(N-i)),arb(0)) for i in range(N)]                              # W y^(N+1) = (y-1)(y-c) sum p_i y^i
    def matrices(s,y,x):
        """C1, C0 (lists of rows) and g = G/x at y = 1+x; y and x are power series, or complex balls"""
        N=s.N; P=sum((s.p[i]*y**i for i in range(1,N)),s.p[0]+0*y); P1=sum((s.p[i]*i*y**(i-1) for i in range(1,N)),0*y); P2=sum((s.p[i]*i*(i-1)*y**(i-2) for i in range(2,N)),0*y)
        i=1/y; i2=i*i; R=4*(y-s.c)*P; R1=4*(P+(y-s.c)*P1); R2=4*(2*P1+(y-s.c)*P2); z=i**N; g=R*z; g1=(R1-N*R*i)*z; g2=(R2-2*N*R1*i+N*(N+1)*R*i2)*z
        G=x*g; G1=g+x*g1; G2=2*g1+x*g2; n=y**N; U=1/(n*y+s.C); v=(N+1)*n*U                          # G, G', G''; v = d/dy ln(y^(N+1)+C)
        q=(v-N*i)/2; q1=((N+1)*N*n*i*U-v*v+N*i2)/2; e=i/2; e1=-i2/2; be=2*(N+1)*s.A*U; b1=-be*v; a2=(n*y+s.C)*i2*z; bb=be*be   # q = (ln h)', e = (ln r)', a2 = a^2
        t=G1/2-G*q; dq=G*q1+G1*q/2; de=G*e1+G1*e/2; K1=G2/2-G*q1-3*G1*q/2+G*q*q-3*bb/4; D=2*N*e*G; o=0*y; sg=-1 if s.wrong else 1
        C1=[[G1+D,o,o,o,o],[o,3*G1+D,o,2*be,o],[o,o,G1+D,2*be*G,o],[-be,be*G*sg,be,2*G1+D,o],[o,o,o,o,G1+D]]
        C0=[[bb/2-2*G*q*q-4*N*G*e*e-2*K1, -2*t*t+G*bb/2+2*K1*G, -bb-2*dq, -2*t*be+G*(2*be*q+2*b1), -4*N*de],
            [-2*q*q-4*N*e*e, 2*G2+2*N*e*G1+G1*q-2*G*(q1+q*q), -2*(q*q+q1), 3*b1+4*be*q+2*N*be*e, -4*N*(q*e+e1)],
            [-2*bb-2*t*q-2*dq, G*(bb+2*t*q), bb-2*G*q*q-4*N*a2, 2*be*G1+G*b1+D*be, 8*N*a2-4*N*G*q*e],
            [-b1/2-N*e*be-b1-2*be*q, (3*be*G1/2+G*b1/2+N*e*G*be)*sg, b1/2+N*e*be, G2/2+N*e*G1+2*G1*q-4*G*q*q+2*bb-2*N*a2, -2*N*be*e],
            [-2*t*e-2*de, 2*t*e*G, 4*a2-2*G*q*e, 2*be*e*G, 4*(N+1)*i-8*a2-4*N*G*e*e]]
        return C1,C0,g
    def B(s,mu,y,x):
        """x (u, x u_y)' = B (u, x u_y)"""
        C1,C0,g=s.matrices(y,x); w=1/g; o=0*y; M=[[o]*5+[o+1 if i==j else o for j in range(5)] for i in range(5)]
        for i in range(5): M.append([x*w*((mu if i==j else 0)-C0[i][j]) for j in range(5)]+[(1 if i==j else 0)-w*C1[i][j] for j in range(5)])
        return M
def norm(M,wt): return max_([sum((up(M[i][j])*wt[i]/wt[j] for j in range(len(wt))),arb(0)) for i in range(len(wt))])
def max_(v):
    r=arb(0)
    for t in v: r=arb(r.max(t).upper())
    return r
def series(M):
    """Taylor coefficients of the two lower 5x5 blocks of B"""
    c=[[e.coeffs() if isinstance(e,arb_series) else [arb(e)] for e in r] for r in M[5:]]
    return [[arb_mat([[c[i][j+s][n] if n<len(c[i][j+s]) else arb(0) for j in range(5)] for i in range(5)]) for s in (0,5)] for n in range(O+1)]
def width(v,wt): return max_([up(v[a][i,j])*wt[i+5*a] for a in (0,1) for i in range(5) for j in range(5)])
def value(v,h,r,wt):
    """sum of the Taylor polynomials at h, plus the bound r for the rest"""
    out=[]
    for a in (0,1):
        S=v[O][a]
        for n in range(O-1,-1,-1): S=S*h+v[n][a]
        out.append(arb_mat([[S[i,j]+arb(0,(r/wt[i+5*a]).upper()) for j in range(5)] for i in range(5)]))
    return out
def tidy(v,wt):
    """v T with an exact upper triangular matrix T with positive diagonal (rounded Gram-Schmidt): the same five-dimensional space, the same sign of determinants"""
    c=[[ (v[a][i,j]*wt[i+5*a]).mid() for a in (0,1) for i in range(5)] for j in range(5)]; T=[[arb(int(i==j)) for j in range(5)] for i in range(5)]; dot=lambda p,q:sum((x*y for x,y in zip(p,q)),arb(0)).mid()
    for j in range(5):
        for _ in (0,1):
            for l in range(j):
                f=dot(c[l],c[j]); c[j]=[(x-f*y).mid() for x,y in zip(c[j],c[l])]
                for i in range(5): T[i][j]=(T[i][j]-f*T[i][l]).mid()
        n=(1/dot(c[j],c[j]).sqrt()).mid(); c[j]=[(x*n).mid() for x in c[j]]
        for i in range(5): T[i][j]=(T[i][j]*n).mid()
    assert all(T[i][i]>0 for i in range(5)) and all(T[i][j]==0 for i in range(5) for j in range(i)); T=arb_mat(T); return [v[0]*T,v[1]*T]
def circle(H,mu,x0,R,wt,m=64):
    """bound for |B| (x0 = 0) or |B/x| (x0 > 0) on the disc |x-x0| <= R. The norm of an analytic matrix takes its maximum on the circle, by symmetry on the upper half, which is covered by m boxes"""
    p=ctx.prec; ctx.prec=80; r=[]
    for j in range(m):
        a=arb(fmpq(2*j+1,2*m),fmpq(101,200*m)); X=acb(x0+R*a.cos_pi(),R*a.sin_pi()); M=H.B(mu,1+X,X); r.append(norm(M,wt)*(1 if x0==0 else 1/abs(X)))
    r=max_(r); ctx.prec=p; return r
def regular(H,mu,Y):
    """(u, x u_y) at y = Y for the five regular solutions: two 5x5 matrices"""
    ctx.cap=O+1; d=H.d; one=[arb(1),(d*d).mid(),arb(1),d.mid(),arb(1)]*2; x=arb_series([arb(0),d]); M=H.B(mu,1+x,x); Bn=series(M); R0=Q('4/5'); R1=Q('2/5'); q=R1/R0   # variable x/d, singular points at 0 and -2
    beta=circle(H,mu,arb(0),d*R0,one); b0=norm([[e.coeffs()[0] if isinstance(e,arb_series) and len(e.coeffs()) else arb(e if not isinstance(e,arb_series) else 0) for e in r] for r in M],one)
    if not beta*q/(1-q)<=O+1-b0: raise SystemExit('bound at the horizon')
    I=arb_mat([[int(i==j) for j in range(5)] for i in range(5)]); v=[[arb_mat([[1/one[i] if i==j else 0 for j in range(5)] for i in range(5)]),I*0]]
    for n in range(1,O+1):                                                                                # n u = p, n p = sum B'_j u+B''_j p; B'_0 = 0
        s=Bn[1][0]*v[n-1][0]+Bn[1][1]*v[n-1][1]
        for j in range(2,n+1): s+=Bn[j][0]*v[n-j][0]+Bn[j][1]*v[n-j][1]
        p=(I*n-Bn[0][1]).solve(s); v.append([p*(arb(1)/n),p])
    K=max_([width(v[n],one)*R1**n for n in range(O+1)]); h=Q('1/10'); V=value(v,h,(K*(h/R1)**(O+1)/(1-h/R1)).upper(),one); x0=h*d; steps=0
    while True:
        last=bool(x0*Q('6/5')>=Y-1); h=(Y-1-x0) if last else (x0*Q('4/25')).mid(); g0=H.matrices(1+x0,x0)[2]*x0; kp=(1+(x0*mu).sqrt()/2).mid()
        wt=[arb(1),g0.mid(),arb(1),g0.sqrt().mid(),arb(1)]; wt+=[t/kp for t in wt]; R=(x0*Q('13/20')).mid(); s=arb_series([x0,arb(1)]); Bn=series(H.B(mu,1+s,s)); beta=circle(H,mu,x0,R,wt); V=tidy(V,wt); v=[V]
        for n in range(O):                                                                                # (x0+s) u' = p, (x0+s) p' = B' u+B'' p
            t=Bn[0][0]*v[n][0]+Bn[0][1]*v[n][1]; c=1/(x0*(n+1))
            for j in range(1,n+1): t+=Bn[j][0]*v[n-j][0]+Bn[j][1]*v[n-j][1]
            v.append([(v[n][1]-n*v[n][0])*c,(t-n*v[n][1])*c])
        q=up(h)/R; V=value(v,h,((beta*R).exp()*width(V,wt)*q**(O+1)/(1-q)).upper(),wt); x0=x0+h; steps+=1
        if last: return V,steps
def far(H,t0,r):
    """E0, E1, th, th' for 1/y in the ball t0, r = its square root"""
    N=H.N; ctx.cap=3; t=arb_series([t0,arb(1)]); f=lambda e:(e+arb_series([0])).coeffs()+[arb(0)]*3; val=lambda e:f(e)[0]; der=lambda e:f(e)[1]
    W=1-H.m2*t**N+H.C*t**(N+1); W1=arb_series([der(W),2*f(W)[2]]); u=1+H.C*t**(N+1); al=-(W1/W-(N+1)*H.C*t**N/u)/2; ga=((N+1)/u-N)/2; bs=2*(N+1)*H.A*t**(N+1)/u   # al^ = t^2 al, g^ = t ga
    t_=t0; w=val(W); sw=w.sqrt(); w1=val(W1); m=w-t_*w1          # r = t^(1/2)
    L=2*sw*r*t_*val(al); g=2*sw*r*val(ga); e=sw*r; be=val(bs); a2=t_*val(u)
    L1=-4*w*t_**2*(2*val(al)+t_*der(al))+2*m*t_**2*val(al); g1=-4*w*t_*(val(ga)+t_*der(ga))+2*m*t_*val(ga); e1=-2*w*t_+m*t_; b1=-2*sw*r*t_*der(bs); k0=t_
    th=L+g+2*N*e; th1=L1+g1+2*N*e1; K1=L1+L*L-3*be*be/4; K2=L*g+be*be/4; K3=g1+g*g+be*be/4; K4=b1/2+be*g; c1=b1+th*be; Z=arb(0)
    E=lambda i:[arb(int(j==i)) for j in range(5)]; li=lambda *p:[sum((c*v[j] for c,v in p),Z) for j in range(5)]; A0,A1,A2,V,F=map(E,range(5)); b2=be/2; bb=be*be
    P=li((L,A0),(L,A1),(b2,V)); S=li((L,V),(b2,A2),(-b2,A1)); Pt=li((-b2,A0),(-b2,A1),(g,V)); St=li((-b2,V),(g,A2),(-g,A1))
    M0=[li((c1,V),(bb/2,A0),(bb/2,A2),(-2*L,P),(-be,Pt),(2*K1,A1),(2*K2,A2),(4*N*L*e,F)),
        li((-2*L,P),(-be,S),(-be,Pt),(2*g,St),(4*N*e*e,F),(-4*N*e*e,A1),(2*K1,A0),(-2*K3,A2),(4*K4,V),(-4*N*(e1+e*e),F)),
        li((c1,V),(bb/2,A0),(bb/2,A2),(be,S),(-2*g,St),(-4*N*a2,A2),(4*N*a2,F),(2*K2,A0),(-2*K3,A1),(4*N*(a2-g*e),F)),
        li((c1/2,A0),(c1/2,A2),(bb,V),(-L,S),(b2,P),(-b2,St),(-g,Pt),(-2*N*a2,V),(2*K2,V),(-2*K4,A1),(-2*N*be*e,F)),
        li((2*a2,A2),(-2*a2,F),(-2*e*e,F),(2*e*e,A1),(2*L*e,A0),(2*be*e,V),(2*(a2-g*e),A2),(-2*(e1+e*e),A1),(2*((2*N+2)*k0-3*a2-(2*N-1)*e*e),F))]
    Mo=[li((2*be,V)),[Z]*5,li((2*be,V)),li((be,A0),(be,A2)),[Z]*5]
    E1=[[-Mo[i][j] for j in range(5)] for i in range(5)]; E0=[[-(M0[i][j]-((th1/2+th*th/4) if i==j else 0)-Mo[i][j]*th/2) for j in range(5)] for i in range(5)]; return E0,E1,th,th1
def outer(H,k,Y):
    """bound z for |Z| on y >= Y, for this k and all larger ones"""
    T=arb((1/Y).upper()); q=arb(T.sqrt().upper()); E0,E1,_,_=far(H,T/2+arb(0,(T/2).upper()),q/2+arb(0,(q/2).upper())); one=[arb(1)]*5
    e0=norm(E0,one); n1=norm(E1,one); z=e0/k
    for _ in range(60):
        n=arb((((e0+k*n1+n1*z+z*z)/(2*k))*Q('101/100')).upper())
        if n>100: return None
        z=n
    return z if (e0+k*n1+n1*z+z*z)/(2*k)<=z and (n1+2*z)/(2*k)<1 else None
def compare(H,y):
    """the equations of far() against matrices() at one point y, for ten independent values of (u, u_y): largest difference, or None"""
    E0,E1,th,th1=far(H,1/y,1/y.sqrt()); C1,C0,g=H.matrices(y,y-1); ctx.cap=4; N=H.N; s=arb_series([y,arb(1)]); G=(4*s*(1-H.m2/s**N+H.C/s**(N+1))); q=G.sqrt(); g0,g1,g2=[G.coeffs()[i]*(1,1,2)[i] for i in range(3)]; q0,q1,q2=[q.coeffs()[i]*(1,1,2)[i] for i in range(3)]; m=arb(0)
    for n in range(10):
        u=[arb(int(n==i)) for i in range(5)]; p=[arb(int(n==i+5)) for i in range(5)]; v=[-sum((C0[i][l]*u[l]+C1[i][l]*p[l] for l in range(5)),arb(0))/g0 for i in range(5)]             # u_yy for mu = 0
        a=[g0*u[1]-u[0],u[0],u[2],q0*u[3],u[4]]; b=[g0*p[1]+g1*u[1]-p[0],p[0],p[2],q0*p[3]+q1*u[3],p[4]]; c=[g0*v[1]+2*g1*p[1]+g2*u[1]-v[0],v[0],v[2],q0*v[3]+2*q1*p[3]+q2*u[3],v[4]]
        d1=[q0*t for t in b]; d2=[g0*z+g1/2*t for z,t in zip(c,b)]; f1=[z+th/2*t for z,t in zip(d1,a)]; f2=[z+th*t+(th1/2+th*th/4)*r for z,t,r in zip(d2,d1,a)]            # phi' and phi'' divided by j^(1/2)
        for i in range(5):
            e=f2[i]-sum((E0[i][l]*a[l]+E1[i][l]*f1[l] for l in range(5)),arb(0))
            if not e.contains(0): return None
            m=max_([m,up(e)])
    return m
def sign(H,mu,Y,zeta=None):
    """sign of det(phi'+(k-Z)phi) at y = Y for all |Z| <= zeta, or None"""
    N=H.N; k=mu.sqrt(); z=outer(H,k,Y) if zeta is None else zeta; Vv,steps=regular(H,mu,Y); ctx.cap=3; x=Y-1; s=arb_series([Y,arb(1)]); W=1-H.m2/s**N+H.C/s**(N+1); G=(4*s*W).coeffs(); q=G[0].sqrt()
    u=Y**(N+1)+H.C; th=q*(G[1]/(2*G[0])+N/Y); a=[]; b=[]                                             # th = al+g+2N ga
    A=Vv[0].tolist(); D=(Vv[1]*(1/x)).tolist()
    a=[[G[0]*A[1][j]-A[0][j] for j in range(5)],A[0],A[2],[q*A[3][j] for j in range(5)],A[4]]
    b=[[q*(G[0]*D[1][j]+G[1]*A[1][j]-D[0][j]) for j in range(5)],[q*t for t in D[0]],[q*t for t in D[2]],[G[0]*D[3][j]+G[1]/2*A[3][j] for j in range(5)],[q*t for t in D[4]]]
    phi=arb_mat(a); dphi=arb_mat(b)+phi*(th/2); d0=phi.det()
    if z is None or d0.contains(0): return None,z,steps
    M=dphi*phi.inv(); m=arb_mat([[M[i,j]+(k if i==j else 0)+arb(0,z.upper()) for j in range(5)] for i in range(5)]).det()
    if m.contains(0): return None,z,steps
    return (1 if d0>0 else -1)*(1 if m>0 else -1),z,steps
if __name__=='__main__':
    good=True; rot=lambda s:(lambda w:(1-2*w)/(2*(1-w)))(Q(s)**2)                                    # d from Omega_H r_+ (N = 1): Omega_H^2 = c/(1+c)
    rows=[(1,Q('1/2'),['1.26891','1.26892'],1,False,'CONTROL D=5 without rotation, 1.268916'),(1,rot('66/100'),['2.53356','2.53357'],1,False,'CONTROL D=5, Omega_H r_+=.66, 2.533565'),
          (1,rot('66/100'),['2.53356','2.53357'],0,True,'CONTROL the same with a wrong sign'),(1,Q('1/1000'),['1.3','2','3.2','3.8'],3,False,'D=5, d=1/1000')]
    if len(sys.argv)>1: rows=[rows[int(a)] for a in sys.argv[1:]]                                    # row numbers 0 to 3; without them all rows
    for N,d in ((1,Q('1/1000')),(1,rot('66/100')),(2,Q('1/10'))):
        m=[compare(Hole(N,d),Q(y)) for y in ('3','64','1000')]; w=compare(Hole(N,d,True),Q('64')); g=None not in m and max(map(float,m))<1e-40 and w is None; good&=g
        print('D=%d: the equations used at large r agree with those used from the horizon at r^2 = 3, 64, 1000: %s; control with a wrong sign %s'%(2*N+3,'yes' if g else 'FAILED','rejected' if w is None else 'NOT rejected'),flush=True)
    for N,d,ks,want,wrong,name in rows:
        H=Hole(N,d,wrong); kk=[Q(s.replace('.','')+'/1'+'0'*len((s+'.').split('.')[1])) for s in ks]; Y=Q('64'); z=outer(H,kk[0],Y); o=[sign(H,k*k,Y,z) for k in kk]; s=[t[0] for t in o]
        ch=sum(1 for i in range(len(s)-1) if None not in s and s[i]!=s[i+1]); g=None not in s and ch==want; good&=g
        print('%s: k r_+ = %s, signs %s, |Z| <= %.3f, %d steps: %s (%.0f s)'%(name,', '.join(ks),s,float(z) if z is not None else -1,o[0][2],('%d changes of sign, so at least %d onsets'%(ch,ch) if want else 'no change of sign, the wrong equations are rejected') if g else 'FAILED',time.time()-t0),flush=True)
    print('RESULT ALL CHECKS PASSED' if good else 'RESULT FAILED'); sys.exit(0 if good else 1)
