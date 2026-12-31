# Deterministic Polynomial-Time $O(\sqrt{\log n})$-Competitive Online Metric Matching on the Real Line

Qian Peng and Peiwei Wu · December 31, 2026

[Manuscript](main.pdf) · [LaTeX source](main.tex) · [Reference implementation](verify.py) · [Repository](https://github.com/zxcipo753/deterministic-polytime-optimal-online-metric-matching-line)

For $n$ labeled servers at known real coordinates, the algorithm assigns each request immediately to an unused label. On every prefix its cost is at most $C\sqrt{\log_2(2n)}$ times the minimum cost of injecting that prefix into the original labels, with no additive term. Locations may coincide, and requests may depend on earlier assignments.

The worst-case work per arrival is $O(n^5\log^{3/2}(2n))$ exact arithmetic operations and comparisons, including replay after a budget change. Rational inputs have polynomial bit complexity.

## Reproduction

Run these commands in the repository root with Tectonic and Python 3. The Python program uses only the standard library.

```sh
tectonic main.tex
python3 -I -B -W error verify.py
```

The checks compare the fit solvers with independent optimizers and small prefix costs with a subset dynamic program. They also test clipping, shared thresholds, observations, replay and the lower-bound distribution. A successful run reports `lower_cuts` equal to `1020` and ends with `PASS exact finite checks only`. The proof for arbitrary inputs is analytic. The running-time bound excludes diagnostics and exhaustive tests.

## Online interface

`OnlineMatcher` accepts a nonempty list of integer or rational server coordinates. Each call to `serve` returns the zero-based index of an unused label in the original list.

```python
from fractions import Fraction
from verify import OnlineMatcher

matcher = OnlineMatcher([0, 2])
first = matcher.serve(Fraction(1, 2))
second = matcher.serve(2)
assert (first, second) == (0, 1)
```

The checksums in [SHA256SUMS.txt](SHA256SUMS.txt) cover the distributed files listed there. Check them before rebuilding the PDF, since a new build may change its timestamp.

## Citation and license

Citation metadata are in [CITATION.cff](CITATION.cff). The release is licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
