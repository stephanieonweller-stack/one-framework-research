#!/usr/bin/env python3
"""Section 88: unit-weighted remainder, doubled min-cut persistency, block contraction."""
import itertools as it, random, json, argparse
from pathlib import Path
from functools import lru_cache
from fractions import Fraction
from math import prod
import networkx as nx
from ONE_clifford_signature_solver import primes, validate
from ONE_clifford_terminal_matching import signature_max, ports

def conflict(gs):
    G=nx.Graph(); G.add_nodes_from(range(len(gs))); stars={}
    for i,g in enumerate(gs):
        for p in g: stars.setdefault(p,[]).append(i)
    for star in stars.values(): G.add_edges_from(it.combinations(star,2))
    return G

def bip_cover(G,w,L,R):
    s,t=object(),object(); D=nx.DiGraph(); D.add_nodes_from([s,t]); M=1+sum(w[v] for v in G)
    for v in L: D.add_edge(s,v,capacity=w[v])
    for v in R: D.add_edge(v,t,capacity=w[v])
    for u,v in G.edges():
        if u not in L: u,v=v,u
        D.add_edge(u,v,capacity=M)
    cost,(S,T)=nx.minimum_cut(D,s,t,flow_func=nx.algorithms.flow.edmonds_karp)
    C=(set(L)&T)|(set(R)&S)
    assert cost==sum(w[v] for v in C) and all(u in C or v in C for u,v in G.edges())
    return cost,C

def doubled(G,w):
    D=nx.Graph(); L={(v,0) for v in G}; R={(v,1) for v in G}; D.add_nodes_from(L|R)
    for u,v in G.edges(): D.add_edge((u,0),(v,1)); D.add_edge((v,0),(u,1))
    val,C=bip_cover(D,{(v,i):w[v] for v in G for i in (0,1)},L,R)
    y={v:int((v,0) in C)+int((v,1) in C) for v in G}
    assert all(y[u]+y[v]>=2 for u,v in G.edges()) and val==sum(w[v]*y[v] for v in G)
    return val,y

def core(G,w,stats):
    G=G.subgraph([v for v in G if w[v]>0]).copy()
    if not G: return 0,()
    if nx.is_bipartite(G):
        col=nx.bipartite.color(G); L={v for v in G if col[v]==0}; R=set(G)-L
        val,C=bip_cover(G,w,L,R); stats['bipartite_cuts']+=1
        return sum(w[v] for v in G)-val,tuple(sorted(set(G)-C))
    val,y=doubled(G,w); stats['double_cuts']+=1
    zero={v for v in G if y[v]==0}; half={v for v in G if y[v]==1}
    stats['fixed_vertices']+=len(G)-len(half)
    if len(half)<len(G):
        a,I=core(G.subgraph(half),w,stats); return sum(w[v] for v in zero)+a,tuple(sorted(zero|set(I)))
    ids=sorted(G); ix={v:i for i,v in enumerate(ids)}
    a=[sum(1<<ix[u] for u in G[v]) for v in ids]; stats['signature_cores']+=1
    value,I=signature_max(a,[w[v] for v in ids],stats)
    return value,tuple(ids[i] for i in I)

def block_solve(G,w,stats):
    blocks=[frozenset(b) for b in nx.biconnected_components(G)]+[frozenset([v]) for v in G if G.degree(v)==0]
    mem={v:[] for v in G}
    for j,B in enumerate(blocks):
        for v in B: mem[v].append(j)
    stats['blocks']+=len(blocks); stats['max_block']=max([stats['max_block']]+list(map(len,blocks)))
    @lru_cache(None)
    def visit(j,parent,selected):
        B=blocks[j]; kids={v:[h for h in mem[v] if h!=j] for v in B if v!=parent}
        msg={v:[(sum(x[0] for x in a),sum((x[1] for x in a),())) for a in ([visit(h,v,s) for h in hs] for s in (0,1))] for v,hs in kids.items()}
        base=sum(msg[v][0][0] for v in kids); rw={v:w[v]+msg[v][1][0]-msg[v][0][0] for v in kids}
        allowed=set(kids)
        if parent is not None and selected: allowed-=set(G[parent])
        val,I=core(G.subgraph(allowed),rw,stats); I=set(I)
        witness=tuple(sorted(I))+sum((msg[v][int(v in I)][1] for v in sorted(kids)),())
        return base+val,witness
    total=0; witness=()
    for C in nx.connected_components(G):
        v,I=visit(mem[min(C)][0],None,0); total+=v; witness+=I
    assert len(witness)==len(set(witness)) and all(not G.has_edge(u,v) for u,v in it.combinations(witness,2))
    assert total==sum(w[v] for v in witness)
    return total,witness

def stats0(): return dict(blocks=0,max_block=0,bipartite_cuts=0,double_cuts=0,fixed_vertices=0,signature_cores=0,peak_fallback_signatures=0)

def solve(n,gs):
    gs=validate(n,gs); ps=primes(n); P=sum(p*p for p in ps); w={j:sum(ps[i]**2 for i in g) for j,g in enumerate(gs)}; G=conflict(gs); st=stats0()
    val,I=block_solve(G,w,st); covered={p for j in I for p in gs[j]}; assert len(covered)==3*len(I)
    R=P-val; assert R==sum(ps[i]**2 for i in range(n) if i not in covered)
    if R==0: assert prod(ps[i] for i in covered)==prod(ps)
    return dict(n=n,m=len(gs),numerator=R,denominator=P,decision=R==0,witness=list(I),**st)

def brute(G,w):
    ids=list(G); nb=[sum(1<<i for i,u in enumerate(ids) if G.has_edge(v,u)) for v in ids]
    @lru_cache(None)
    def go(mask):
        if not mask: return 0
        b=mask&-mask; i=b.bit_length()-1; tail=mask^b
        return max(go(tail),w[ids[i]]+go(tail&~nb[i]))
    return go((1<<len(ids))-1)

def ledger(G):
    gs=[[] for _ in G]; p=0
    for u,v in sorted(G.edges()): gs[u].append(p); gs[v].append(p); p+=1
    for v in G:
        while len(gs[v])<3: gs[v].append(p); p+=1
    while p%3: p+=1
    return p,[tuple(sorted(g)) for g in gs]

def audit():
    rng=random.Random(881127); out=dict(seed=881127,prime_ledgers=0,weighted_graphs=0,cut_checks=0,persistency_checks=0,commutator_checks=0,infinite_tail_checks=0,central_lock_checks=0,redistribution_checks=0,yes=0,no=0,structured=[],disagreements=0)
    rr=random.Random(88)
    for t in range(400):
        n=rng.choice([6,9,12,15]); gs=rng.sample(list(it.combinations(range(n),3)),rng.randrange(15))
        if t%2:
            p=list(range(n)); rng.shuffle(p); gs=list(dict.fromkeys(gs+[tuple(sorted(p[i:i+3])) for i in range(0,n,3)]))
        r=solve(n,gs); ps=primes(n); P=sum(p*p for p in ps); G=conflict(gs); w={j:sum(ps[i]**2 for i in g) for j,g in enumerate(gs)}; opt=brute(G,w)
        assert r['numerator']==P-opt; out['prime_ledgers']+=1; out['yes' if r['decision'] else 'no']+=1
        ws=[Fraction(p*p,P) for p in ps]; A0=set(rr.sample(range(n),rr.randrange(1,n))); u=sum(ws[i] for i in A0); r0=1-u
        f=[Fraction(rr.randint(-20,20),rr.randint(1,20)) for _ in ps]; mean=sum(a*b for a,b in zip(ws,f)); fa=sum(ws[i]*f[i] for i in A0)/u; fb=sum(ws[i]*f[i] for i in range(n) if i not in A0)/r0
        deposits=[Fraction(1)]+[1-sum(ws[:i+1]) for i in range(n)]
        assert r0==sum(deposits[i]-deposits[i+1] for i in range(n) if i not in A0)
        assert sum(ws[i]*(f[i]-mean) for i in A0)==u*r0*(fa-fb);out['central_lock_checks']+=1
        q=primes(n+1)[-1];rho=Fraction(P,P+q*q);assert sum(rho*a for a in ws)+(1-rho)==1;out['redistribution_checks']+=1
        val,y=doubled(G,w); assert 2*opt<=2*sum(w.values())-val; out['cut_checks']+=1
        A={v for v in G if y[v]==0}; H={v for v in G if y[v]==1}; assert opt==sum(w[v] for v in A)+brute(G.subgraph(H),w); out['persistency_checks']+=1
        for g in gs:
            S=set(rng.sample(range(n),rng.randrange(n+1))); R=sum(ps[i]**2 for i in range(n) if i not in S)
            if not S.intersection(g): assert sum(ps[i]**2 for i in range(n) if i not in S.union(g))-R==-sum(ps[i]**2 for i in g); out['commutator_checks']+=1
        K=nx.gnp_random_graph(rng.randrange(1,13),rng.random(),seed=rng.randrange(1<<30)); rw={v:rng.randrange(1,100) for v in K}; st=stats0(); assert block_solve(K,rw,st)[0]==brute(K,rw); out['weighted_graphs']+=1
    ps=primes(1001); v=Fraction(0)
    for i in range(1000):
        v+=4*(Fraction(1,ps[i]**2)-Fraction(1,ps[i+1]**2)); assert v+Fraction(4,ps[i+1]**2)==1; out['infinite_tail_checks']+=1
    for r in (10,40,100):
        G=nx.Graph(); G.add_nodes_from(range(3*r))
        for j in range(r): G.add_edges_from([(3*j,3*j+1),(3*j+1,3*j+2),(3*j+2,3*j)])
        for j in range(r-1): G.add_edge(3*j+1,3*(j+1))
        n,gs=ledger(G); res=solve(n,gs); ps=primes(n); w={i:sum(ps[p]**2 for p in g) for i,g in enumerate(gs)}
        dp={None:0}
        for j in range(r): dp={v:max(a+(w[v] if v is not None else 0) for u,a in dp.items() if not (u==3*(j-1)+1 and v==3*j)) for v in [None,3*j,3*j+1,3*j+2]}
        assert sum(p*p for p in ps)-res['numerator']==max(dp.values()); assert not res['decision']
        res.pop('witness'); res.update(family='triangle_chain',three_ports=sum(len(p)>2 for p in ports(gs,range(len(gs)))[0].values()),deletion_lower_bound=r//2); out['structured'].append(res)
    for r in (12,30,60):
        G=nx.circular_ladder_graph(r); n,gs=ledger(G); res=solve(n,gs); assert res['decision']; res.pop('witness'); res.update(family='even_prism',three_ports=len(gs),deletion_lower_bound=(len(gs)+3)//4); out['structured'].append(res)
    return out
if __name__=='__main__':
    p=argparse.ArgumentParser(); p.add_argument('--audit',action='store_true'); a=p.parse_args()
    if a.audit:
        r=audit(); Path(__file__).with_name('ONE_unit_remainder_results.json').write_text(json.dumps(r,indent=2)+'\n'); print(json.dumps(r,indent=2))
