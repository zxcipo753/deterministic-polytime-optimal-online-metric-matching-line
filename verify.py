#!/usr/bin/env python3
"""Deterministic online metric matching on the line and exact finite checks."""
from bisect import bisect_right
from collections import Counter, defaultdict
from fractions import Fraction as Q
from functools import lru_cache
from itertools import combinations, combinations_with_replacement, product
from random import Random

C = Counter()
ALPHA = Q(1, 2**22)
BETA = Q(9, 8)
KAPPA = 2**17
EPS = Q(1, 2**14)
ZERO = Q(0)


def clip(z, lo, hi):
    assert lo <= hi
    return max(lo, min(hi, z))


def ceilq(z):
    return -(-z.numerator // z.denominator)


def powers(b):
    a = 1
    while a <= b:
        yield a
        a *= 2


def opt(servers, requests):
    """Sorted injection DP with a witness, sorted by coordinate then label."""
    order = sorted(range(len(servers)), key=lambda j: (servers[j], j))
    r = sorted(requests)
    row = [(0, ())] * (len(order) + 1)
    for i, a in enumerate(r, 1):
        nxt = [None] * (len(order) + 1)
        for j in range(i, len(order) + 1):
            k = order[j - 1]
            before, ids = row[j - 1]
            use = (before + abs(a - servers[k]), ids + (k,))
            nxt[j] = use if j == i else min(nxt[j - 1], use)
        row = nxt
    return row[-1]


def brute_cost(s, r):
    """Independent subset DP in request order, without sorting."""
    states = {0: 0}
    for a in r:
        out = {}
        for mask, cost in states.items():
            for i, x in enumerate(s):
                if mask >> i & 1:
                    continue
                key = mask | (1 << i)
                v = cost + abs(a - x)
                out[key] = min(out.get(key, v), v)
        states = out
    return min(states.values())


def integer_fit(f, lengths, m, theta):
    # Equal consecutive cuts are stored with multiplicity.
    num, den = theta.numerator, theta.denominator
    start, counts = 0, [0] * (len(f) + 1)
    for k in range(1, m + 1):
        best, pos, total = 0, len(f), 0
        for x in reversed(range(len(f))):
            total += lengths[x] * (den * (f[x] < k) - num)
            if total < best:
                best, pos = total, x
        assert pos >= start
        start = pos
        counts[pos] += 1
    y, q = 0, []
    for x, value in enumerate(f):
        y += counts[x]
        q.append(value - y)
    return tuple(q)


def constant_min(c, d, kinks, m):
    # Derivative to the left is c*y - d + number of kinks below y.
    previous = 0
    for a, weight in sorted(kinks.items()):
        if c * a >= d - previous:
            return clip((d - previous) / c, 0, m)
        previous += weight
        if c * a >= d - previous:
            return clip(a, 0, m)
    return clip((d - previous) / c, 0, m)


def quadratic_fit(f, lengths, m, ell, h, g, xi, signed):
    blocks = []
    for i, a in enumerate(f):
        w = lengths[i]
        c = w * g / h[i]
        d = w * (xi + signed[i]) + c * (a - ell[i])
        kinks = Counter({a: w})
        left = i
        y = constant_min(c, d, kinks, m)
        while blocks and blocks[-1][-1] > y:
            left, _, old_c, old_d, old_kinks, _ = blocks.pop()
            c += old_c
            d += old_d
            kinks.update(old_kinks)
            y = constant_min(c, d, kinks, m)
        blocks.append((left, i + 1, c, d, kinks, y))
    return tuple(f[x] - y for l, r, _, _, _, y in blocks for x in range(l, r))


def penalty(q, ell, h):
    a = q - ell
    p = clip(Q(a, h), 0, 1)
    return a * p - h * p * p * Q(1, 2)


def stats(pairs):
    # Sort once to compute half the expectation of the absolute difference.
    mass, mean, width = ZERO, ZERO, Q(1)
    for value, weight in sorted(pairs):
        width += weight * (mass * value - mean)
        mass += weight
        mean += weight * value
    assert mass == 1
    return mean, width


@lru_cache(None)
def tier_data(n, bcount):
    last = (2 * n - 1).bit_length()
    idx = range(-last, last + 1)
    raw = {i: Q(1, 2**(4 * abs(i))) for i in idx}
    norm = sum(raw.values())
    rows = []
    for i in idx:
        j = abs(i)
        center = Q(1, 2) + ((i > 0) - (i < 0)) * (1 - Q(1, 2**j)) / 4
        g = Q(1, 2**(j + 7))
        sub = tuple(center + g * (Q(k, 2 * bcount) - Q(2, 5))
                    for k in range(bcount))
        rows.append((i, center, g, raw[i] / norm, sub))
    return rows


def feasible(q, f, m):
    y = [a - b for a, b in zip(f, q)]
    return 0 <= y[0] and y[-1] <= m and y == sorted(y)


class Fits:
    """Update only from the prefix. Split a run of equal data at each new request."""
    def __init__(self, servers, M, B):
        self.servers = servers
        self.M, self.B = M, B
        self.n = len(servers)
        self.data = tier_data(self.n, B)
        self.pos = [0]
        self.requests = []
        self.old = {}
        self.outer = [(0,), (0,)]
        self.lower, self.upper = (0,), (0,)
        self.costs = defaultdict(int)
        self.drift = defaultdict(int)
        self.outer_tv = [0, 0]
        self.joint = ZERO

    def advance(self, request, deep=False, compact=False):
        self.requests.append(request)
        m, B = self.n - len(self.requests), self.B
        pos = sorted(({0} | set(self.servers) | set(self.requests)) - {self.M})
        prev = [bisect_right(self.pos, x) - 1 for x in pos]
        self.pos = pos
        lengths = [y - x for x, y in zip(pos, pos[1:] + [self.M])]
        cells = range(len(pos))

        def lift(row):
            return tuple(row[k] for k in prev)

        f = tuple(sum(s <= x for s in self.servers)
                  - sum(a <= x for a in self.requests) for x in pos)
        optimum, used = opt(self.servers, self.requests)
        witness = tuple(sum(self.servers[k] <= x for k in used)
                        - sum(a <= x for a in self.requests) for x in pos)
        assert sum(l * abs(z) for l, z in zip(lengths, witness)) == optimum
        assert feasible(witness, f, m)
        cache = {}

        def base(theta):
            if theta not in cache:
                cache[theta] = integer_fit(f, lengths, m, theta)
            return cache[theta]

        for j, (lo, hi) in enumerate(((Q(1, 16), Q(1, 8)), (Q(7, 8), Q(15, 16)))):
            old = lift(self.outer[j])
            self.outer[j] = tuple(clip(p, a, b)
                                  for p, a, b in zip(old, base(hi), base(lo)))
            self.outer_tv[j] += sum(lengths[x] * abs(old[x] - self.outer[j][x])
                                    for x in cells)
            assert self.outer_tv[j] <= 32 * optimum
        self.lower = tuple(map(min, lift(self.lower), *self.outer))
        self.upper = tuple(map(max, lift(self.upper), *self.outer))
        record = [[[] for _ in range(4)] for x in cells]
        E = [ZERO] * len(pos)
        widths = []
        for i, center, g, weight, prices in self.data:
            inner_lo, inner_hi = base(center + 2*g), base(center - 2*g)
            ext_lo, ext_hi = base(center + 4*g), base(center - 4*g)
            if i in self.old:
                old_l, old_u, old_z = self.old[i]
                old_l, old_u = lift(old_l), lift(old_u)
                old_z = [lift(row) for row in old_z]
            else:
                old_l = old_u = (0,) * len(pos)
                old_z = [old_l] * B
            ell = tuple(map(clip, old_l, ext_lo, inner_lo))
            upper = tuple(map(clip, old_u, inner_hi, ext_hi))
            h = tuple(1 + y - x for x, y in zip(ell, upper))
            lam = tuple(ALPHA * g * clip(Q(2**(2*abs(i)), v), Q(1, B), 1)
                        for v in h)
            widths.append((i, weight, h, lam))
            self.drift[i] += sum(lengths[x] * (abs(old_l[x] - ell[x]) +
                                 abs(old_u[x] - upper[x])) for x in cells)
            assert g * self.drift[i] <= 2 * optimum
            mu = weight / B
            next_z = []
            locked = inner_lo == inner_hi
            previous_lo = None
            for b, xi in enumerate(prices):
                if locked:
                    lo = hi = inner_lo
                else:
                    lo = quadratic_fit(f, lengths, m, ell, h, g, xi, lam)
                    hi = quadratic_fit(f, lengths, m, ell, h, g, xi, tuple(-v for v in lam))
                    C['quadratic_solves'] += 2
                    assert feasible(lo, f, m) and feasible(hi, f, m)
                z = tuple(map(clip, old_z[b], lo, hi))
                next_z.append(z)
                movement = 0
                for x in cells:
                    assert self.lower[x] <= ell[x] <= inner_lo[x] <= lo[x] <= z[x]
                    assert z[x] <= hi[x] <= inner_hi[x] <= upper[x] <= self.upper[x]
                    # The two ends of the new interval suffice for every clipped competitor.
                    old_marker = old_z[b][x]
                    dl, du = abs(ell[x] - old_l[x]), abs(upper[x] - old_u[x])
                    farthest = max(upper[x] - old_l[x], old_u[x] - ell[x])
                    assert max(abs(lo[x] - old_marker), abs(hi[x] - old_marker)) <= farthest
                    assert farthest <= h[x] - 1 + max(dl, du) <= h[x] + dl + du
                    C['marker_intervals'] += 1
                    if previous_lo is not None:
                        assert hi[x] - previous_lo[x] <= 2 * ALPHA * 2**(2*abs(i))
                        C['adjacent_price'] += 1
                    delta = abs(z[x] - old_z[b][x])
                    if delta:
                        E[x] += mu * delta
                        movement += lengths[x] * lam[x] * delta
                    if not locked:
                        mid = (Q(lo[x]) + hi[x]) / 2
                        for row, value in zip(record[x], (lo[x], hi[x], mid, z[x])):
                            row.append((value, mu))
                previous_lo = lo
                key = (i, b)
                self.costs[key] += movement
                assert self.costs[key] <= 7 * optimum
                if deep:
                    # (1) at the sorted witness and both extremizers.
                    for candidate in {lo, hi, witness}:
                        lhs = 3*g*self.drift[i]
                        rhs = self.costs[key]
                        for x, q in enumerate(candidate):
                            lhs += lengths[x] * (xi*q + max(0, -q) + g*penalty(q, ell[x], h[x]))
                            rhs += lengths[x] * lam[x] * abs(q - z[x])
                        assert lhs >= rhs
                        C['potential_witness'] += 1
            if locked:
                for x in cells:
                    for row in record[x]:
                        row.append((inner_lo[x], weight))
            self.old[i] = (ell, upper, next_z)
        snapshot = []
        before = None
        for x in cells:
            a, b, p, z = [stats(row) for row in record[x]]
            v = self.upper[x] - self.lower[x]
            span = b[0] - a[0]
            assert 0 <= span <= 4 * ALPHA + Q(v, B)
            for v1 in (a, b, p, z):
                assert a[0] <= v1[0] <= b[0] and 1 <= v1[1] <= 1 + Q(v, 2)
            for q in (p, z):
                assert abs(q[1] - a[1]) <= q[0] - a[0]
                assert abs(q[1] - b[1]) <= b[0] - q[0]
            if before is not None:
                for prev_fit, cur in zip(before, (a, b, p)):
                    assert f[x] - cur[0] - (f[x-1] - prev_fit[0]) >= abs(cur[1] - prev_fit[1])
            before = a, b, p
            for i, weight, h, lam in widths:
                assert weight * h[x] <= 65 * p[1]
                assert weight * (Q(1, B) + 1/p[1]) <= 2**40 * Q(1, 2**abs(i)) * lam[x]
            self.joint += lengths[x] * E[x] * (Q(1, B) + 1/p[1])
            snapshot.append((f[x], a, b, p, z, E[x], span))
        assert self.joint <= 2**45 * optimum
        assert sum(lengths[x]*(self.upper[x]-self.lower[x]) for x in cells) <= 64*optimum
        C['grid_prefixes'] += 1
        if compact:
            return snapshot
        return [v for v, size in zip(snapshot, lengths) for _ in range(size)]

    def range_history(self):
        ends = self.pos[1:] + [self.M]
        return [(l, u) for l, u, x, y in zip(self.lower, self.upper, self.pos, ends)
                for _ in range(y-x)]


def tent(a, d):
    d = Q(d)
    return max(0, min(1, (2*d-a)/a, (4*a-d)/(2*a)))


def scale_bound(M):
    B = 8
    while BETA**(B*B) <= M:
        B *= 2
    return B


@lru_cache(None)
def epoch(B, a, j):
    L = B // a
    e = j // L
    R = ceilq(BETA**((e+1)*L))
    W = 2**12 * L * R
    return L, e, R, W


def window(B, a, j, x):
    L, e, R, W = epoch(B, a, j)
    left = ((x + W//2)//W)*W - W//2
    dist2 = min(2*(x-left)+1, 2*(left+W-x)-1)
    return (a, e, left), min(1, Q(dist2, 512*R)), W


def field(bits, B, j, x, d):
    best, best_a = ZERO, 1
    for a in powers(B):
        key, psi, _ = window(B, a, j, x)
        if key in bits:
            val = psi * tent(a, d)
            if val > best:
                best, best_a = val, a
    return -Q(1, 8) + Q(best, 4), best_a


class Grid:
    def __init__(self, servers, M, deep=False, testing=True):
        self.testing = testing
        self.S = tuple(servers)
        self.M, self.B = M, scale_bound(M)
        assert M >= 1 and self.S and all(0 <= z <= M for z in self.S)
        self.free = set(range(len(self.S)))
        self.fit = Fits(self.S, M, self.B)
        self.bits, self.seen = set(), set()
        self.votes = Counter()
        self.labels = []
        self.hist, self.steps, self.hits = [], [], []
        self.G = [0] * M
        self.Ghist = []
        self.cross = defaultdict(list)
        self.Wtog = self.A = self.ext = self.long = 0
        self.deep = deep

    def serve(self, r):
        assert self.free and 0 <= r <= self.M
        frame = self.fit.advance(r, self.deep)
        self.hist.append(frame)
        t, B = len(self.hist)-1, self.B
        sites = {self.S[i] for i in self.free}
        u = sum(self.S[i] <= r for i in self.free)
        inner = min(sites) < r < max(sites) and r not in sites
        gap, j = None, None
        if inner:
            l = max(x for x in sites if x < r)
            h = min(x for x in sites if x > r)
            gap = (l, h)
            j = 0
            while BETA**(j+1) <= h-l:
                j += 1
            assert j < B*B

            def test_y(x, index):
                val, width = frame[x][index]
                return frame[x][0] - val + field(self.bits, B, j, x, width)[0]

            left = test_y(r-1, 1) <= u - Q(1, 2) - Q(1, 256)
            right = test_y(r, 2) >= u - Q(1, 2) + Q(1, 256)
            take_left = left if left != right else r-l <= h-r
            s = l if take_left else h
            C['interior'] += 1
        elif r in sites:
            s = r
        else:
            s = min(sites, key=lambda x: abs(x-r))
        label = min(i for i in self.free if self.S[i] == s)
        self.labels.append(label)
        self.free.remove(label)
        cost, sign = abs(s-r), 1 if s < r else -1
        longer = inner and 2*cost > h-l
        self.A += cost
        self.long += cost * longer
        self.ext += cost * (not inner)
        self.steps.append((min(s, r), max(s, r), gap, j))
        vote = Counter()
        for x in range(min(s, r), max(s, r)):
            self.G[x] += sign
            k = self.G[x] + (sign < 0)
            f, low, high, mid, marker, _, span = frame[x]
            assert k == f - u + 1
            assert self.G[x] == f - sum(self.S[i] <= x for i in self.free)
            if not inner:
                assert low[0] >= k if sign > 0 else high[0] <= k-1
                continue
            center = k - Q(1, 2)
            bx, best_a = field(self.bits, B, j, x, mid[1])
            c = marker[0] - field(self.bits, B, j, x, marker[1])[0]
            z = mid[0] - bx
            assert abs(z-c) <= Q(3, 2)*span
            for value in (z, c):
                assert sign*(value-center) >= -Q(1, 128) - Q(3, 2)*span
                if longer:
                    assert sign*(value-center) >= Q(1, 512)
            marked = (4*(x-s if sign > 0 else s-x-1) < cost)
            self.cross[x].append((t, j, k, sign, c, marked, longer, gap))
            if marked and (x, j) not in self.seen and abs(z-center) <= Q(1, 64):
                self.seen.add((x, j))
                a = best_a if bx > 0 else next((a for a in powers(B)
                                                if a <= mid[1] < 2*a), None)
                key = None
                if a is not None:
                    key, psi, W = window(B, a, j, x)
                    assert Q(a, 2) <= mid[1] <= 4*a
                    if bx > 0 or psi == 1:
                        assert (key in self.bits) == (bx > 0)
                        vote[key, W] += 1
                        C['off_votes' if bx > 0 else 'on_votes'] += 1
                self.hits.append((t, x, j, k, key, bx))
        for (key, W), count in vote.items():
            assert count <= W
            self.votes[key] += count
            if self.votes[key]*KAPPA >= W:
                self.votes[key] = 0
                self.bits.symmetric_difference_update([key])
                self.Wtog += W
                C['toggles'] += 1
        assert self.Wtog <= KAPPA*len(self.hits)
        self.Ghist.append(tuple(self.G))
        C['hits'] += sum(1 for hit in self.hits if hit[0] == t)
        optimum = opt(self.S, self.fit.requests)[0]
        if self.testing and len(self.S) <= 9:
            assert optimum == brute_cost(self.S, self.fit.requests)
            C['grid_brute_prefix'] += 1
        assert self.A <= (2**132)*B*optimum
        return label

    def audit(self):
        if not self.hist:
            return
        B = self.B
        optval = opt(self.S, self.fit.requests)[0]
        if not self.free:
            assert self.A >= sum(map(abs, self.G)) == optval
        bounds = self.fit.range_history()
        vtot = sum(u-l for l, u in bounds)
        assert vtot <= 64*optval and self.ext <= vtot
        touches = {x for row in self.Ghist for x, val in enumerate(row) if val}
        marks, F1, V, missing_all = 0, 0, ZERO, 0
        for x in sorted(touches):
            l, u = bounds[x]
            assert l < u and all(l <= row[x] <= u for row in self.Ghist)
            v = u-l
            rows = self.cross[x]
            var = sum(abs(b[4]-a[4]) for a, b in zip(rows, rows[1:]))
            V += var
            spread = max(frame[x][-1] for frame in self.hist)
            light = v <= B and spread <= Q(1, 2**16)
            if not light:
                assert 2**18*v > B
            distinct = set()
            far, near = 0, 0
            for ii, (_, j, k, sign, z, marked, longer, gap) in enumerate(rows):
                if ii:
                    last = rows[ii-1][-1]
                    assert last[0] >= gap[0] and last[1] <= gap[1]
                if not marked:
                    continue
                for row in rows:
                    if row[1] == j and row[3] != sign:
                        assert row[6]
                marks += 1
                if (j, k) not in distinct:
                    distinct.add((j, k))
                    if abs(z - k + Q(1, 2)) > Q(1, 80) + Q(3, 2)*spread:
                        assert sign*(z - k + Q(1, 2)) > 0
                        far += 1
                    else:
                        near += 1
                        if light:
                            assert (x, j) in self.seen
            assert far <= v + 512*var
            xhits = [hit for hit in self.hits if hit[1] == x]
            if light:
                assert near <= len(xhits)+2*var
            F1 += len(distinct)
            if not light:
                continue
            p = 0
            motion = [frame[x][5] for frame in self.hist]
            paid = set()
            while p < len(self.hist):
                q, total = p, ZERO
                while q+1 < len(self.hist) and total + motion[q+1] <= EPS:
                    total += motion[q+1]
                    q += 1
                C['time_blocks'] += 1
                d0 = self.hist[p][x][3][1]
                for which in (0, 1):
                    vals = [self.hist[r][x][3][which] for r in range(p, q+1)]
                    assert max(vals)-min(vals) < Q(1, 1000)
                if q+1 < len(self.hist):
                    times = set(range(p+1, q+2))
                    assert paid.isdisjoint(times)
                    paid |= times
                    payment = sum(motion[r]/self.hist[r][x][3][1] for r in times)
                    assert payment >= EPS/(3*d0)
                    C['charged_blocks'] += 1
                missing = Counter()
                for t, _, j, k, key, bx in xhits:
                    if not p <= t <= q:
                        continue
                    a, e, left = key
                    assert d0/8 <= a <= 4*d0
                    L, ep, R, W = epoch(B, a, j)
                    assert ep == e
                    D = 2**90*L*L*W
                    obs = next((r for r, (lo, hi, _, _) in enumerate(self.steps)
                                if lo <= x < hi and hi-lo >= D), None)
                    assert obs is None or obs > t
                    for r in range(t, q+1):
                        assert abs(self.Ghist[r][x] - self.hist[r][x][3][0]) < 1
                    if obs is None or obs > q:
                        missing[a] += 1
                    else:
                        lo, hi = self.steps[obs][:2]
                        if lo <= left and hi >= left+W:
                            y = [f[0]-f[3][0] for f in self.hist[obs][left:left+W]]
                            assert y == sorted(y)
                            if y[-1]-y[0] <= Q(1, 1000):
                                assert all(8*(u-l) >= a for l, u in bounds[left:left+W])
                for a, count in missing.items():
                    assert count <= 1024*(B//a)
                    missing_all += count
                assert sum(missing.values()) <= 2**14*B/d0
                p = q+1
        assert self.long <= 4*(F1 + 512*V)
        assert marks <= F1 + self.long and self.A <= self.ext+4*marks
        assert V <= Q(3, 2)*B*self.fit.joint + self.Wtog + 8*B*vtot
        assert self.A <= 2**70*B*optval + 2**18*KAPPA*len(self.hits)
        C['missing_hits'] += missing_all
        C['audited_histories'] += 1


def grid_run(s, r, M=None, deep=False):
    g = Grid(s, max(1, *s, *r) if M is None else M, deep)
    for x in r:
        g.serve(x)
    g.audit()
    return g


def sorted_ids(s, labels):
    return sorted(labels, key=lambda j: (s[j], j))


def pool_distance(s, p, q):
    assert len(p) == len(q)
    return sum(abs(s[i]-s[j]) for i, j in zip(sorted_ids(s, p), sorted_ids(s, q)))


class Virtual:
    def __init__(self, s, b, testing=False):
        self.b, self.s = b, s
        self.n, self.M = len(s), 2*len(s)**2
        self.free = set(range(self.n))
        groups = []
        for k in sorted_ids(s, self.free):
            if not groups or s[k]-s[groups[-1][-1]] > 2*b:
                groups.append([])
            groups[-1].append(k)
        self.rules = []
        self.cost, self.requests = ZERO, []
        for group in groups:
            left, right = s[group[0]]-b, s[group[-1]]+b
            assert right-left <= 2*len(group)*b
            labels = sorted(group)
            rounded = [(s[k]-left)*self.n//b for k in labels]
            self.rules.append((left, right, labels, Grid(rounded, self.M, testing=testing)))
        C['groups'] += len(groups)

    def serve(self, r):
        chosen = [(l, ids, g) for l, h, ids, g in self.rules if l <= r <= h]
        assert len(chosen) == 1
        l, ids, g = chosen[0]
        label = ids[g.serve((r-l)*self.n//self.b)]
        self.requests.append(r)
        self.free.remove(label)
        self.cost += abs(self.s[label]-r)
        mesh = self.b/self.n
        rounded_cost = mesh*sum(rule.A for _, _, _, rule in self.rules)
        rounded_opt = mesh*sum(opt(rule.S, rule.fit.requests)[0] for _, _, _, rule in self.rules)
        assert rounded_opt <= 3*self.b
        assert abs(self.cost-rounded_cost) <= 2*self.b
        assert opt(self.s, self.requests)[0] <= self.b
        return label

    def audit(self):
        for _, _, _, rule in self.rules:
            rule.audit()


class OnlineMatcher:
    """One request per call. Labels are zero-based indices in the given tuple.

    This reference includes polynomial diagnostic checks. Only test drivers
    request additional subset enumeration, which is outside the algorithm.
    """
    def __init__(self, servers, testing=False):
        if not servers:
            raise ValueError("Supply at least one label")
        self.servers = tuple(map(Q, servers))
        self.free = set(range(len(self.servers)))
        self.requests, self.labels, self.budgets = [], [], []
        self.virtual = None
        self.optimum = self.cost = self.phi = self.book = ZERO
        self.testing = testing

    def serve(self, request):
        if not self.free:
            raise ValueError("All labels are used")
        r, s, real = Q(request), self.servers, self.free
        v = self.virtual
        value = opt(s, self.requests + [r])[0]
        assert value >= self.optimum
        self.optimum = value
        if value == 0:
            label = min(i for i in real if s[i] == r)
        else:
            if v is None or value > v.b:
                budget = value if v is None else max(2*v.b, value)
                self.budgets.append(budget)
                oldpool, oldcost = (real, ZERO) if v is None else (v.free, v.cost)
                if v is not None and self.testing:
                    v.audit()
                v = self.virtual = Virtual(s, budget, self.testing)
                for prev in self.requests:
                    v.serve(prev)
                    C['replayed'] += 1
                dist = pool_distance(s, oldpool, v.free)
                assert dist == pool_distance(s, set(range(len(s)))-oldpool,
                                              set(range(len(s)))-v.free)
                assert dist <= oldcost + v.cost
                newph = pool_distance(s, real, v.free)
                assert newph <= self.phi+dist
                self.book += oldcost+v.cost
                self.phi = newph
                C['nonzero_reset_distance'] += dist > 0
            rr, vv = sorted_ids(s, real), sorted_ids(s, v.free)
            j = v.serve(r)
            label = rr[vv.index(j)]
            newph = pool_distance(s, real-{label}, v.free)
            assert abs(s[label]-r)+newph <= abs(s[j]-r)+self.phi
            C['different_partner'] += j != label
            self.book += abs(s[j]-r)
            self.phi = newph
        assert label in real
        real.remove(label)
        self.cost += abs(s[label]-r)
        assert self.cost + self.phi <= self.book
        assert sum(self.budgets) <= 4*value
        assert self.cost <= 2**138 * scale_bound(2*len(s)**2)*value
        self.labels.append(label)
        self.requests.append(r)
        return label


def line_run(servers, requests, echo=False):
    engine = OnlineMatcher(servers, testing=True)
    ratios = []
    for r in requests:
        if callable(r):
            r = r(engine.servers, engine.labels, engine.free)
        label = engine.serve(r)
        assert engine.labels[-1] == label
        value = brute_cost(engine.servers, engine.requests)
        assert engine.optimum == value
        if not value:
            assert engine.cost == 0
        ratios.append(engine.cost/value if value else Q(1))
        C['real_brute_prefix'] += 1
    if engine.virtual is not None:
        engine.virtual.audit()
    if echo:
        print('  %-20s %2d prefixes, %d budgets, largest observed ratio %s'
              % (echo, len(engine.labels), len(engine.budgets), max(ratios)))
    return engine.labels, ratios, engine.budgets


def check_integer():
    # Exhaust the displayed ranges of cut data and all price breakpoints.
    for M in range(1, 5):
        cuts = sorted({Q(i, j) for j in range(1, M+1) for i in range(j+1)})
        prices = cuts[1:-1] + [(a+b)/2 for a, b in zip(cuts, cuts[1:])]
        for m in range(4):
            ys = list(combinations_with_replacement(range(m+1), M))
            for f in product(range(-1, 4), repeat=M):
                rows = [(sum(max(0, a-b) for a, b in zip(f, y)),
                         sum(max(0, b-a) for a, b in zip(f, y)), y) for y in ys]
                for theta in prices:
                    u, v = theta.numerator, theta.denominator
                    scores = [(u*a+(v-u)*b, y) for a, b, y in rows]
                    best = min(scores)[0]
                    minimizers = [y for z, y in scores if z == best]
                    out = integer_fit(f, [1]*M, m, theta)
                    y = tuple(a-b for a, b in zip(f, out))
                    assert y in minimizers and y == tuple(map(min, zip(*minimizers)))
                    C['integer_fits'] += 1
                    C['tied'] += len(minimizers) > 1
    assert (C['integer_fits'], C['tied']) == (31320, 2085)


def enumerate_quadratic(f, lengths, m, ell, h, g, xi, signed):
    # Independent optimizer. On every open unit interval a block has a
    # single stationary point. Include also all kinks and both bounds.
    def value(x, y):
        q = f[x]-y
        return lengths[x]*((xi+signed[x])*q+max(0, -q)
                            +g*(q-ell[x])**2/(2*h[x]))

    n = len(f)
    by_pair = {}
    for i in range(n):
        for j in range(i+1, n+1):
            def obj(y):
                return sum(value(x, y) for x in range(i, j))
            options = list(map(Q, range(m+1)))
            for a in range(m):
                left, mid, right = obj(a), obj(a+Q(1, 2)), obj(a+1)
                scale = 2*(left + right - 2*mid)
                assert scale > 0
                y = a + (left+scale-right)/(2*scale)
                if a < y < a+1:
                    options.append(y)
            y = min(options, key=obj)
            by_pair[i, j] = (obj(y), y)
    winners = []
    for mask in range(1 << (n-1)):
        pts = [0] + [j for j in range(1, n) if mask >> (j-1) & 1] + [n]
        y, cost = [], 0
        for i, j in zip(pts, pts[1:]):
            v, z = by_pair[i, j]
            y.extend([z]*(j-i))
            cost += v
        if y == sorted(y):
            winners.append((cost, y))
    y = min(winners)[1]
    return tuple(a-b for a, b in zip(f, y))


def check_quadratic():
    rng = Random(13803)
    for _ in range(420):
        n, m = rng.randrange(1, 6), rng.randrange(5)
        f = tuple(rng.randrange(-2, m+3) for _ in range(n))
        lengths = tuple(rng.randrange(1, 9) for _ in f)
        ell = tuple(rng.randrange(-3, 2) for _ in f)
        h = tuple(rng.randrange(1, 20) for _ in f)
        g, xi = Q(1, rng.randrange(2, 21)), Q(rng.randrange(1, 20), 20)
        signed = tuple(Q(rng.randrange(-3, 4), 100) for _ in f)
        args = (f, lengths, m, ell, h, g, xi, signed)
        result = quadratic_fit(*args)
        assert result == enumerate_quadratic(*args)
        ff, ll, hh, ss = [tuple(z for z, w in zip(row, lengths) for _ in range(w))
                          for row in (f, ell, h, signed)]
        expanded = quadratic_fit(ff, [1]*len(ff), m, ll, hh, g, xi, ss)
        assert expanded == tuple(z for z, w in zip(result, lengths) for _ in range(w))
        C['quadratic_independent'] += 1


def check_clip():
    axis = [Q(i, 2) for i in range(-4, 5)]
    for a, b in combinations_with_replacement(axis, 2):
        for old, q in product(axis, repeat=2):
            v, z = clip(q, a, b), clip(old, a, b)
            assert abs(q-v)+abs(v-old) == abs(q-z)+abs(z-old)
            C['clip_identity'] += 1
    # Test both directions of a changing price tolerance, including the floor.
    for j, B, h0, h1 in product(range(5), (8, 16, 256), (1, 2, 5, 32, 4097),
                                (1, 3, 11, 65, 8192)):
        f = lambda h: clip(Q(2**(2*j), h), Q(1, B), 1)
        assert h1*abs(f(h1)-f(h0)) <= abs(h1-h0)
        C['lambda_changes'] += 1
    for b in range(1, 7):
        for u, v in product(range(-2, 4), repeat=2):
            ell = min(u, v)
            assert penalty(u, ell, b) <= Q((u-ell)**2, 2*b)
            assert abs(penalty(v, ell, b)-penalty(v, ell+1, b+1)) <= Q(3, 2)
    assert stats([(Q(2), Q(1, 4)), (Q(-2), Q(3, 4))]) == (-1, Q(7, 4))


def scale_of(length):
    j, bound = 0, BETA
    while bound <= length:
        j += 1
        bound *= BETA
    return j


def check_full_observation():
    """Reach a regular, plateau, fully observed hit at the actual cutoff.
    Only cuts at original labels and past requests are needed for the fits.
    A bound on all votes proves the bits stay off until the observation.
    """
    B, d, num = 32, 2**25, 16780587
    j0 = scale_of(d)
    L, _, R, W = epoch(B, 1, j0)
    x = (2**168 // W) * W
    y = x+d
    M = y+2**168
    assert scale_bound(M) == B
    servers = [0, x, y, M]
    requests = [x+d-num, y+(M-y)*(d-num)//d, x*(d-num+8)//d, 0]
    fits = Fits(servers, M, B)
    free = set(servers)
    charges = Counter()
    xframes = []
    cost = 0
    boundary = 2**90*L*L*W
    for t, r in enumerate(requests):
        snap = fits.advance(r, deep=True, compact=True)

        def at(edge):
            return snap[bisect_right(fits.pos, edge)-1]

        xframes.append(at(x))
        if t < 3:
            left = max(s for s in free if s < r)
            right = min(s for s in free if s > r)
            u = sum(s <= r for s in free)
            j = scale_of(right-left)
            lp = at(r-1)[0] - at(r-1)[1][0] - Q(1, 8) <= u-Q(1, 2)-Q(1, 256)
            rp = at(r)[0] - at(r)[2][0] - Q(1, 8) >= u-Q(1, 2)+Q(1, 256)
            s = left if (lp if lp != rp else r-left <= right-r) else right
            assert s == (x, y, M)[t]
            if t < 2:
                assert all(1 <= row[3][1] < 2 for row in snap)
                # With all bits off, any vote here is routed to a=1.
                # Even sending every mark in the epoch to one window
                # cannot reach the threshold before the third decision.
                _, ep, _, ww = epoch(B, 1, j)
                charges[ep] += (abs(s-r)+3)//4
                assert KAPPA*charges[ep] < ww
            if t == 0:
                key, psi, ww = window(B, 1, j, x)
                assert psi == 1 and ww == W and key[2] == x-W//2
                assert s == x and s < r and r-s < boundary
                k = at(x)[0] - u + 1
                assert abs(at(x)[3][0]+Q(1, 8)-k+Q(1, 2)) <= Q(1, 64)
            elif t == 1:
                assert x < min(s, r)
            else:
                assert s-r >= boundary and r <= x-W//2 and x+W//2 <= s
                assert s-r > r-left
                # Stronger than regularity on the whole window.
                assert len({row[0]-row[3][0] for row in snap}) == 1
                assert xframes[1][5] + xframes[2][5] <= EPS
                assert abs(at(x)[3][0]-xframes[0][3][0]) < Q(1, 1000)
                assert abs(at(x)[3][1]-xframes[0][3][1]) < Q(1, 1000)
                assert abs(at(x)[0]-at(x)[3][0]-sum(z <= x for z in free-{s})) < 1
        else:
            assert free == {0} and r == 0
            s = 0
        free.remove(s)
        cost += abs(s-r)
        assert opt(servers, requests[:t+1])[0] == brute_cost(servers, requests[:t+1])
    assert max(row[-1] for row in xframes) <= Q(1, 2**16)
    ix = fits.pos.index(x)
    assert 1 <= fits.upper[ix]-fits.lower[ix] <= B
    assert cost >= opt(servers, requests)[0]
    assert xframes[0][5] > EPS
    C['full_observation'] += 1
    print('  reached full observation, window length', W, 'cutoff bits', boundary.bit_length())


def check_constants():
    # The constants in Sections 3, 5 and 8, including the last absorption.
    assert 67*2**29 < 2**40 and 21*2**40 <= 2**45
    assert Q(3, 2)*2**45+8*64 <= 2**47
    assert Q(1, 80)+3*Q(1, 2**16) < Q(1, 64)
    assert Q(1, 80)-Q(1, 128) > Q(1, 256)
    assert (2+12*ALPHA)*2**18 + 3 <= 2**20
    assert (2**20+1)*64 <= 2**28
    assert 64+20*2**28 + (20*2048+16*512)*2**47 <= 2**70
    assert 20+(20*2048+16*512)*KAPPA <= 2**18*KAPPA
    assert 3*2**45/EPS + 64 <= 2**61
    assert BETA**6 > 2
    assert 2**14*2**61+2**24+2**10 <= 2**76
    assert 2**11+(1+2*KAPPA)*2**76 <= 2**95
    coeff = Q(2**18*KAPPA*(1+2*KAPPA), 2**72)
    assert coeff < Q(1, 2)
    assert (2**70+2**18*KAPPA*2**95)/(1-coeff) <= 2**132
    assert 12*(3*2**132+2) <= 2**138


def check_spatial():
    # Endpoints, taper, epoch charging, large-segment packing.
    for B in (8, 16, 32, 64):
        for a in powers(B):
            L = B//a
            widths = []
            for e in range(B*a):
                _, ep, R, W = epoch(B, a, e*L)
                assert ep == e and W == 4096*L*R
                widths.append(W)
                if e in (0, 1, B*a-1):
                    s = W//2
                    for x in (s-1, s, s+1, s-256*R, s+256*R, -s, 0):
                        for y in (x-R, x+1, x+R):
                            k1, w1, _ = window(B, a, e*L, x)
                            k2, w2, _ = window(B, a, e*L, y)
                            assert abs(w1-w2) <= Q(1, 256)
                            if k1 != k2:
                                assert max(w1, w2) <= Q(1, 256)
                            C['taper_checks'] += 1
                    assert 512*R*L <= W
                    assert BETA**(1024*L-2) > 2**105*L**3
            acc = 0
            for w in widths:
                acc += w
                assert acc <= 18*w
                C['spatial_epochs'] += 1
    # Arbitrary batches respecting the one-good-direction property.
    for threshold in (1, 2, 3):
        W = threshold+2
        for actions in product(range(4), repeat=7):
            for desired in (0, 1):
                bit = count = good = bad = 0
                for v in actions:
                    if v == 0:
                        continue
                    ballot = min(v, W)
                    if bit == desired and v != 3:
                        good += ballot
                    else:
                        bad += ballot
                    count += ballot
                    if count >= threshold:
                        count = 0
                        bit ^= 1
                assert threshold*good <= 2*W*(threshold+bad)
                C['vote_sequences'] += 1
    assert 2**12 * 36 * 2**72 < 2**90
    assert 2 * 2**18*KAPPA*(1+2*KAPPA) < 2**72


def binary_family(depth, base):
    a = [0]
    for i in range(depth):
        a += [x + (base-1)*base**i for x in a]
    mid = []
    for step in powers(len(a)//2):
        mid.extend(Q(a[j+step-1]+a[j+step], 2) for j in range(0, len(a), 2*step))
    return a, mid+[a[0]]


def check_histories():
    for n in range(1, 4):
        for s in combinations_with_replacement(range(3), n):
            for r in product(range(3), repeat=n):
                grid_run(s, r, M=2)
                C['exhaustive_histories'] += 1
    assert C['exhaustive_histories'] == 333
    example = grid_run([0, 2, 4, 6], [1, 5, 2, 1], deep=True)
    assert example.labels[:2] == [0, 3] and example.Wtog > 0
    # At the two midpoints the same unshifted tests give opposite choices
    # after the first hit changes their common window bit.
    assert example.hits[0][:4] == (0, 0, 5, 1)
    assert epoch(8, 1, 5)[-1] == 98304
    for t, r in enumerate((1, 5)):
        left, right = example.hist[t][r-1:r+1]
        assert left[3][0] == Q(8981, 23210)
        assert Q(386, 1000) < left[1][0] < right[2][0]+1 < Q(387, 1000)
        assert all(1 <= d < 2 for row in (left, right) for _, d in row[1:4])
    # Same counter, both directions, with a real toggle on a reachable input.
    v = grid_run([0, 482, 482, 964, 964, 1454, 1454, 1877],
                 [241, 723, 1209, 1665, 482, 964, 1454, 1877])
    assert len({hit[4] for hit in v.hits}) == 1
    assert Counter(hit[-1] for hit in v.hits) == {-Q(1, 8): 184, Q(1, 8): 53}
    assert v.Wtog == 24018944
    # Concentrated capacities and repeated reversals through a single gap.
    for n in (4, 8, 12):
        grid_run([0, 17]*n, [9, 8, 1, 16]* (n//2), M=17)
    wide = grid_run([0]*24 + [129]*24, [64]*48)
    assert len(wide.hits) == 16 and all(hit[4][0] == 2 for hit in wide.hits)
    assert max(f[0][3][1] for f in wide.hist) > 3
    assert max(u-l for l, u in wide.fit.range_history()) > wide.B
    C['wider_tier_hits'] += len(wide.hits)
    rng = Random(20261231)
    for trial in range(26):
        M = rng.choice((5, 7, 12, 31))
        n = rng.randrange(3, 10)
        s = [rng.randrange(M+1) for _ in range(n)]
        r = [rng.randrange(M+1) for _ in range(n)]
        grid_run(s, r, M, deep=trial < 3)
    for base in (3, 5):
        s, r = binary_family(3, base)
        grid_run([2*x for x in s], [int(2*x) for x in r], deep=(base == 3))


def check_real():
    # The normal online entry point returns labels without a request list.
    engine = OnlineMatcher((0, 10, 20, 30, 40))
    assert [engine.serve(x) for x in (1, 1, 0, 90, 500)] == [0, 1, 2, 4, 3]
    assert engine.cost == 550
    def repeat_choice(s, labels, unused):
        return s[labels[-1]]

    for first in (0, 2):
        continuation = first
        assert 1+abs(continuation-(2-first)) == 3
        assert opt([0, 2], [1, continuation])[0] == 1
        assert Q(1+3, 2) == 2
        line_run([0, 2], [1, continuation])
    labels, ratios, _ = line_run([0, 2], [1, repeat_choice], 'two-site adversary')
    assert ratios == [1, 3] and len(set(labels)) == 2
    for base in (3, 5):
        s, r = binary_family(3, base)
        line_run(s, r, 'Cantor base '+str(base))
        line_run(s, list(reversed(r)), 'reversed base '+str(base))
    u, h = Q(1, 10**12), 10**21
    s = [-h, -h+u, 0, 0, u, 1, 1+u, h, h+9*u]
    r = [0, u/2, -h+u/2, h+4*u, 1+u/2, repeat_choice, 0, -2*h, 3*h]
    line_run(s, r, 'multiscale clusters')
    labels, ratios, budgets = line_run([0, 10, 20, 30, 40],
                                       [1, 1, 0, 90, 500], 'prefix switches')
    assert budgets == [1, 10, 28, 78, 548] and labels == [0, 1, 2, 4, 3]
    line_run([0, 1, 2, 4, 8, 16, 32, 64],
             [Q(1, 2)]+[repeat_choice]*7, 'adaptive repeats')
    line_run([0, 1, 2, 3], [Q(1, 2), Q(3, 2), Q(5, 2), 0], 'adjacent midpoints')
    line_run([0, 0, 1, 1, 2, 2], [1, 2, 1, 2, 0, 0], 'zero optimum')
    line_run([Q(1, 7)], [Q(-2, 9)])
    line_run([0]*5, [0, 1, 0, -1, 11])
    assert C['nonzero_reset_distance'] > 0 and C['different_partner'] > 0


def check_lower():
    for d in range(1, 257):
        cost = sum(min(2*x+1, 2*d-2*x-1) for x in range(d))
        assert 2*cost >= d*d
    for k in range(1, 9):
        D = 2**k
        for z in range(2*D):
            servers = z//2
            count = (z+1)//2
            mean = var = ZERO
            for j in range(1, k+1):
                length = 2**j
                whole, tail = divmod(count, length)
                p = Q(tail, length)
                mean += whole+p
                var += p*(1-p)
            assert mean == count*Q(D-1, D)
            assert abs(mean-servers) <= 1 and 4*var <= k
            C['lower_cuts'] += 1


def main():
    if not __debug__:
        raise RuntimeError("Assertions must be enabled")
    check_integer()
    check_quadratic()
    check_clip()
    print("PASS integer, quadratic and clipping checks")
    check_constants()
    check_spatial()
    check_histories()
    check_full_observation()
    print("PASS grid histories and spatial accounting")
    check_real()
    print('PASS real-coordinate prefix and replay checks')
    check_lower()
    assert C["lower_cuts"] == 1020
    print("PASS lower-bound distance and cut checks")
    for key, val in sorted(C.items()):
        print('  %-28s %d' % (key, val))
    print("PASS exact finite checks only")


if __name__ == '__main__':
    main()
