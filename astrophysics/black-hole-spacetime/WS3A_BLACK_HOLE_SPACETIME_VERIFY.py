import sympy as s

R,a,m,beta = s.symbols('R a m beta', positive=True, finite=True)
ell = s.symbols('ell', real=True)
pi=s.pi

# Published metric backbone
RR = s.sqrt(ell**2+a**2)
f = 1-2*m/RR

# 1. Throat causal character
f0=s.simplify(f.subs(ell,0))
assert s.simplify(f0-(1-2*m/a))==0

# 2. Horizon derivative and surface gravity
fp=s.diff(f,ell)
ellH=s.sqrt(4*m**2-a**2)
fpH=s.simplify(fp.subs(ell,ellH))
kappa=s.simplify(fpH/2)
assert s.simplify(kappa-ellH/(8*m**2))==0

# 3. Extremal throat expansion coefficient f ~ ell^2/(8m^2) at a=2m
fext=s.simplify(f.subs(a,2*m))
coef2=s.simplify(s.diff(fext,ell,2).subs(ell,0)/2)
assert s.simplify(coef2-1/(8*m**2))==0

# 4. Misner-Sharp identities
Mms = m + a**2/(2*R) - m*a**2/R**2
assert s.simplify(Mms.subs(R,a)-a/2)==0
assert s.simplify(Mms.subs(R,2*m)-m)==0
rho = a**2*(4*m-R)/(8*pi*R**5)
assert s.simplify(s.diff(Mms,R)-4*pi*R**2*rho)==0

# 5. Stress combinations
pr = -a**2/(8*pi*R**4)
pt = a**2*(R-m)/(8*pi*R**5)
assert s.simplify(rho+pr-a**2*(2*m-R)/(4*pi*R**5))==0
assert s.simplify(rho+pt-3*m*a**2/(8*pi*R**5))==0
active=s.simplify(rho+pr+2*pt)
assert s.simplify(active-m*a**2/(4*pi*R**5))==0

# 6. Komar mass and source balance
MK = m*s.sqrt(1-a**2/R**2)
MKH=s.simplify(MK.subs(R,2*m))
assert s.simplify(MKH-s.sqrt(4*m**2-a**2)/2)==0
AH=16*pi*m**2
assert s.simplify(MKH-kappa*AH/(4*pi))==0
# exterior active source integral: the radial integrand is exactly d M_K/dR
integrand = m*a**2/(R**3*s.sqrt(1-a**2/R**2))
assert s.simplify(integrand-s.diff(MK,R))==0
I=s.simplify(m-MKH)
Iw=s.simplify(m-MK.subs(R,a))
assert s.simplify(I-(m-MKH))==0
assert s.simplify(Iw-m)==0

# 7. Photon topology
q=(1-2*m/R)/R**2
qR=s.factor(s.diff(q,R))
assert s.factor(qR + 2*(R-3*m)/R**4)==0
# throat second derivative V/L^2 from q(R(ell))
qell=s.simplify(f/RR**2)
qell2=s.simplify(s.diff(qell,ell,2).subs(ell,0))
assert s.simplify(qell2-2*(3*m-a)/a**5)==0
bth2=s.simplify(a**2/(1-2*m/a))
assert s.simplify(bth2-a**3/(a-2*m))==0

# 8. Timelike throat topology
L=s.symbols('L', real=True)
V=s.simplify(f*(1+L**2/RR**2))
V2=s.simplify(s.diff(V,ell,2).subs(ell,0))
assert s.simplify(V2-2*(m*a**2+L**2*(3*m-a))/a**5)==0

# 9. Ringdown ratio
Omega=1/(3*s.sqrt(3)*m)
lambda_ph=Omega*s.sqrt(1-a**2/(9*m**2))
inv=s.simplify(3*s.sqrt(1-(lambda_ph/Omega)**2))
assert s.simplify(inv-a/m)==0

# 10. Far field g_RR expansion using u=1/R
u=s.symbols('u')
gRR=1/((1-2*m*u)*(1-a**2*u**2))
ser=s.series(gRR,u,0,3).removeO()
assert s.expand(ser-(1+2*m*u+(4*m**2+a**2)*u**2))==0

print('PASS: throat causal norm f(0) =', f0)
print('PASS: surface gravity =', kappa)
print('PASS: extremal f coefficient ell^2 =', coef2)
print('PASS: Misner-Sharp throat/horizon and density derivative')
print('PASS: active density =', active)
print('PASS: Komar mass =', MK)
print('PASS: horizon Komar =', MKH)
print('PASS: exterior source integral =', s.simplify(I))
print('PASS: wormhole-branch source integral =', s.simplify(Iw))
print('PASS: throat photon second derivative =', qell2)
print('PASS: throat timelike second derivative =', V2)
print('PASS: ringdown inversion beta = a/m')
print('PASS: g_RR far-field through R^-2 =', ser)
