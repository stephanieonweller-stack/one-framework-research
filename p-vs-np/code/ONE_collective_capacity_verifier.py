"""Independent finite checks for the new ONE monograph. Standard library only."""
from itertools import combinations, product
from functools import lru_cache
from random import Random
from math import prod
from collections import defaultdict
from fractions import Fraction


def direct(n, triples):
    masks = tuple(sum(1 << i for i in t) for t in triples)
    @lru_cache(None)
    def go(rest):
        if not rest: return 1
        bit = rest & -rest
        return sum(go(rest ^ t) for t in masks if t & bit and t & rest == t)
    return go((1 << n) - 1)


def squarefree(n, triples):
    states = {0: 1}
    for t in triples:
        a = sum(1 << i for i in t)
        out = states.copy()
        for s, c in states.items():
            if not s & a: out[s | a] = out.get(s | a, 0) + c
        states = out
    return states.get((1 << n) - 1, 0)


def frontier(n, triples):
    if set().union(*map(set, triples)) != set(range(n)): return 0
    last = {i: max(j for j,t in enumerate(triples) if i in t) for i in range(n)}
    states = {0: 1}
    for j,t in enumerate(triples):
        a = sum(1 << i for i in t)
        forget = sum(1 << i for i in t if last[i] == j)
        out = defaultdict(int)
        for s,c in states.items():
            for v in [s] + ([s|a] if not s&a else []):
                if v&forget == forget: out[v&~forget] += c
        states = out
    return states.get(0,0)


def affine_floor(n, triples):
    # independent exhaustive parity-floor test; enumeration only for the finite test
    q = n//3
    return sum(all(sum(i in triples[g] for g in G)%2 for i in range(n))
               for G in combinations(range(len(triples)),q))


def radix(n, triples):
    base = max(2,len(triples)+1)
    target = sum(base**i for i in range(n))
    w = [sum(base**i for i in t) for t in triples]
    return sum(sum(w[g] for g in G)==target for G in combinations(range(len(triples)),n//3))


def receipt(n, triples):
    primes = [2,3,5,7,11,13,17,19,23,29,31,37][:n]
    weights = [prod(primes[i] for i in t) for t in triples]
    target = prod(primes)
    return sum(prod(weights[g] for g in G)==target for G in combinations(range(len(triples)),n//3))


def main():
    rng=Random(20261127)
    yes=no=0
    largest=0
    for j in range(1000):
        n=rng.choice([3,6,9,12]); universe=list(combinations(range(n),3))
        m=rng.randint(1,min(len(universe),18)); ts=rng.sample(universe,m)
        if j%3==0:
            labels=list(range(n));rng.shuffle(labels)
            ts=list(dict.fromkeys(ts+[tuple(sorted(labels[i:i+3])) for i in range(0,n,3)]))
        rng.shuffle(ts)
        a=direct(n,ts)
        assert a==squarefree(n,ts)==frontier(n,ts)==affine_floor(n,ts)==radix(n,ts)==receipt(n,ts),(n,ts,a)
        yes+=a>0;no+=a==0;largest=max(largest,a)
    # finite-difference examples, exact rational gap checks
    from math import comb
    for r in range(2,13):
        for d in range(r):
            assert sum((-1)**j*comb(r,j)*(2*j)**d for j in range(r+1))==0
    assert 2*Fraction(15,232)<Fraction(1,2)
    assert 8*Fraction(15,232)<1
    print('seed=20261127; ledgers=1000; yes=%d; no=%d; max_count=%d'%(yes,no,largest))
    print('six independent readouts agree on all ledgers: direct recursion, square-free, frontier, parity floor, radix, prime receipt')
    print('moment and rational contact-gap checks passed')
if __name__=='__main__':main()
