"""Bounded diagnostic search over A0 forward constraints (standard library).

A hole has one rank, one split and one word across all its occurrences.
A literal is never re-marked. Enumerate ranks under the caller's caps,
then split only where a comparison can actually see the marker.
Run python3 -B docs/research/a0_search.py for differential checks.
"""

from collections import defaultdict
from dataclasses import dataclass
from itertools import combinations_with_replacement
from math import inf

from a0_bounded import Atom, Constraint, Row, Slot, TOP, branches, greatest, lower
from a0_coverage import arcs, bounds, holes, replay


@dataclass(frozen=True)
class SearchResult:
    status: str
    rows: dict
    dims: dict


def projections(store, rows, dims):
    """Operand reads per comparison, in store order, for a replayed witness.

    Each entry is a zero-based result axis or None for constant zero on
    a broadcast singleton. These are A0 row alignments, not kernel code.
    """
    def project(c):
        result, operand = c.result.splice(rows), c.operand.splice(rows)
        gap = len(result.flat) - len(operand.flat)
        indices = []
        for i, d in enumerate(operand.flat):
            value = dims[d] if isinstance(d, (str, Slot)) else d
            axis = i if i < len(operand.left) else i + gap
            indices.append(None if value is TOP else axis)
        return tuple(indices)

    return tuple(map(project, store))


def _tighten(edges, lo, hi):
    # Each arc states y <= x + d. Negative cycles have already been
    # excluded by bounds. After tightening, lo is itself a rank solution.
    changed = True
    while changed:
        changed = False
        for x, y, d in edges:
            if lo[y] > hi[x] + d:
                return False
            if lo[y] > lo[x] + d:
                lo[x] = lo[y] - d
                changed = True
            if hi[y] > hi[x] + d:
                hi[y] = hi[x] + d
                changed = True
    return True


def _marked(store, ranks, endpoints):
    """Try only markers observable in positive gaps, sharing scalar slots."""
    rows = {x: Row(right=tuple(Slot(x, i) for i in range(ranks[x])))
            for x in sorted(holes(store))}
    fixed = []
    varying = defaultdict(list)
    for c in store:
        x = c.operand.hole
        if (x is not None and ranks[x] and
                len(c.result.splice(rows).flat) > len(c.operand.splice(rows).flat)):
            varying[x].append(c)
        else:
            fixed.append(c)

    def visit(names, edges):
        dims = greatest(edges)
        if dims is None:
            return
        if not names:
            def ground(r):
                return Row(tuple(dims[a] for a in r.left), None, tuple(dims[a] for a in r.right))

            # Moving the split over broadcast tops changes no read. Pick
            # the leftmost equivalent split among those allowed. At an
            # endpoint the only alternative moves across the entire word.
            ground_rows = {x: ground(r) for x, r in rows.items()}
            for x in varying:
                left = ground_rows[x].left
                if left and all(d is TOP for d in (left if endpoints else left[-1:])):
                    return
            yield SearchResult("sat", ground_rows,
                               {x: d for x, d in dims.items() if isinstance(x, str)})
            return

        x, *rest = names
        axes = rows[x].flat
        for k in ((0, len(axes)) if endpoints else range(len(axes) + 1)):
            rows[x] = Row(axes[:k], None, axes[k:])
            yield from visit(rest, edges + lower(varying[x], rows))

    yield from visit(sorted(varying), lower(fixed, rows))


def _enumerate(store, caps, endpoints):
    if not set(caps) <= holes(store) or any(type(n) is not int or n < 0 for n in caps.values()):
        raise ValueError("expected nonnegative integer caps on known holes")
    for c in store:
        for r in (c.result, c.operand):
            if any(d is not TOP and not isinstance(d, (Atom, str)) for d in r.left + r.right):
                raise TypeError("expected source dimensions, not internal slots")
    try:
        lo, hi = bounds(store)
    except ValueError:  # negative rank cycle
        return "bounded-unsat"
    edges = tuple(arcs(store))
    for x, cap in caps.items():
        hi[x] = min(hi[x], cap)
    if not _tighten(edges, lo, hi):
        return "bounded-unsat"

    # An uncapped component can still contribute a witness at its least
    # ranks. Exhausting just that slice says nothing about larger ranks.
    unbounded = {x for x in hi if hi[x] == inf}
    for x in unbounded:
        hi[x] = lo[x]

    def visit(lo, hi):
        if not _tighten(edges, lo, hi):
            return
        free = {x for x in lo if lo[x] < hi[x]}
        if not free:
            for result in _marked(store, lo, endpoints):
                if not replay(store, result.rows, result.dims):
                    raise AssertionError("candidate failed forward replay")
                yield result
            return

        # Reject a partial assignment only on fully ranked comparisons.
        # A later constraint cannot repair a conflict in this substore.
        known = [c for c in store if c.result.hole not in free and c.operand.hole not in free]
        if next(_marked(known, lo, endpoints), None) is None:
            return
        # Prefer rows that already expose many axes, then narrower domains.
        x = min(free, key=lambda x: (-lo[x], hi[x] - lo[x], x))
        for n in range(lo[x], hi[x] + 1):
            yield from visit({**lo, x: n}, {**hi, x: n})

    yield from visit(lo, hi)
    return "unknown" if unbounded else "bounded-unsat"


def witnesses(store, caps, *, endpoints=False):
    """Yield replayed rank and read alternatives with greatest scalars.

    Caps bound the ranks of holes before splicing. Holes still unbounded
    after propagation are tried at their least ranks only. Each split
    supplies its greatest scalar witness. Collapse splits with identical
    flat words and reads on this store. Neither future consumers nor
    other scalar refinements are covered by this equivalence. Set
    endpoints to limit each hole to a leading or trailing marker.
    """
    yield from _enumerate(tuple(store), caps, endpoints)


def search(store, caps, *, endpoints=False):
    """Return the first witness, bounded exhaustion, or an inconclusive miss."""
    results = _enumerate(tuple(store), caps, endpoints)
    try:
        return next(results)
    except StopIteration as exhausted:
        return SearchResult(exhausted.value, {}, {})


def check():
    if not __debug__:
        raise SystemExit("differential checks require Python assertions")
    # Compare against exhaustive placements. Keep flat values and actual
    # reads, so a swapped alignment is caught even on repeated extents.
    x, y = Row(hole="x"), Row(hole="y")
    a, b = Atom(2), Atom(3)
    pin = Constraint(x, Row((a,)), True)
    repeated = [pin, Constraint(Row((a, a)), x)]
    assert {projections(repeated, r.rows, r.dims)[1]
            for r in witnesses(repeated, {})} == {(0,), (1,)}
    singleton = [Constraint(Row((a, Atom(1), b)), Row((TOP, Atom(1))))]
    assert projections(singleton, {}, {}) == ((None, 1),)

    rotation = Constraint(Row((), "x", (a, b)), Row((b, a), "x"), True)
    assert search([rotation], {}).status == "unknown"
    assert search([rotation], {"x": 0}).status == "bounded-unsat"
    assert search([rotation], {"x": 1}).status == "sat"
    pool = [
        pin, rotation, Constraint(Row((a, b)), x), Constraint(Row((b, a, b)), y),
        Constraint(Row((a, b, a)), Row((a,), "x", (b,))),
        Constraint(Row((a,)), Row(right=(b,))), Constraint(y, Row(("d",)), True),
        Constraint(Row(("d", TOP)), x), Constraint(Row((TOP, "d")), y),
        Constraint(x, y), Constraint(y, x, True), Constraint(y, Row((a,), "x")),
        Constraint(x, Row((b,), "y"), True), Constraint(x, Row((b,), "x")),
        Constraint(Row((TOP,), "y"), Row((), "x", (a,)), True),
    ]
    count = 0
    for store in combinations_with_replacement(pool, 2):
        caps = dict.fromkeys(holes(store), 2)

        def observation(rows, dims):
            flat = {k: tuple(dims.get(d, d) for d in r.flat) for k, r in rows.items()}
            values = {k: d for k, d in dims.items() if isinstance(k, str)}
            return (tuple(sorted(flat.items())), tuple(sorted(values.items())),
                    projections(store, rows, dims))

        for endpoints in (False, True):
            expected = {observation(rows, dims) for rows, _, dims in branches(store, caps)
                        if not endpoints or all(not r.left or not r.right for r in rows.values())}
            actual = [observation(r.rows, r.dims) for r in witnesses(store, caps, endpoints=endpoints)]
            assert set(actual) == expected and len(actual) == len(expected), (store, endpoints)
            count += 1
    print(f"{count} bounded searches agree with exhaustive placements on flats and reads")


if __name__ == "__main__":
    check()
