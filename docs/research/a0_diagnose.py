"""Explain an attention_inference refusal in the A0 forward model.

Pass the harness log and a maximum batch rank. See a0-evaluation.md.
No changed-source solution is read by the search. Only --check uses
the successful OCaml controls for comparison after discovery.
"""

import argparse
import re
from pathlib import Path

from a0_bounded import Constraint, Row, TOP
from a0_coverage import attention, holes, recover, replay, vector, visible_names
from a0_observed import BATCHES, SOURCES, observed, read_ports
from a0_search import projections, search


REFUSAL = re.compile(
    r"^A0_REFUSAL (raw|softmax) V batch \[([0-9,]+)\] at (context|residual|closure), replays (\d+) "
)


def load(lines, *, controls=False):
    refusals = {}

    def ports():
        for line in lines:
            match = REFUSAL.match(line)
            if match:
                variant, axes, site, retries = match.groups()
                key = variant, tuple(map(int, axes.split(",")))
                if key in refusals:
                    raise ValueError(f"duplicate refusal for {key}")
                refusals[key] = site, int(retries)
            elif line.startswith("A0_PORT\t"):
                if controls or line.startswith(("A0_PORT\traw\t2\t", "A0_PORT\tsoftmax\t2\t")):
                    yield line

    cases = read_ports(ports())
    return refusals, cases


def diagnose(log, variant, source, cap, *, preserve=False, endpoints=False, marker=None):
    refusals, cases = log
    if (variant, source) not in refusals:
        raise ValueError(f"no recorded refusal for {variant} with source {source}")
    if (variant, 2) not in cases:
        raise ValueError(f"missing rank-two {variant} baseline")
    _, baseline, _, _ = observed(variant, 2, cases[variant, 2])
    store = attention(BATCHES[2], 1, variant == "softmax", source,
                      prefix_batch=True, input_marker=marker)
    if preserve:
        store.append(Constraint(Row(hole="0.v.b"), vector(*source), True))
    # Keep the working model's feature sizes and scalar scale. No
    # intermediate batch from the failed graph or repair is supplied.
    fixed = [Constraint(Row(hole=x), row, True) for x, row in sorted(baseline.items())
             if not x.endswith(".b") or x == "0.scale.b"]
    caps = {x: cap for x in holes(store) if x.endswith((".b", ".batch"))}
    result = search(store + fixed, caps, endpoints=endpoints)
    if result.status == "sat":
        visible = {x: result.rows[x] for x in visible_names(store)}
        answer = recover(store, visible)
        if answer is None or not replay(store, *answer):
            raise AssertionError("could not reconstruct labels in the original forward model")
    return store, result


def axes(row, marked=False):
    text = ["*" if d is TOP else str(d.width) for d in row.flat]
    if marked:
        text.insert(len(row.left), "~")
    return "[" + ",".join(text) + "]"


def describe(store, result):
    if result.status != "sat":
        print(f"  {result.status} under the stated restrictions")
        return
    rows = result.rows
    weights = rows.get("0.attn.b", rows["0.scores.b"])
    print(f"  replayed {len(store)} constraints, weights {axes(weights)}, "
          f"V {axes(rows['0.v.b'])}, residual {axes(rows['0.residual.b'])}")
    for c, reads in zip(store, projections(store, rows, result.dims)):
        dst, src = c.result.hole, c.operand.hole
        if c.equal or not dst or not dst.endswith(".b"):
            continue
        operand = c.operand.splice(rows)
        if not operand.flat:
            continue
        if len(operand.flat) < len(rows[dst].flat) or dst == "0.residual.b":
            name = src.split(".")[1] if src else ("source" if dst == "0.v.b" else "x")
            indices = ",".join("0" if i is None else f"i{i}" for i in reads)
            print(f"  {dst.split('.')[1]} reads {name}{axes(operand, True)} at ({indices})")


def check(log):
    # Compare on the unmodified graph only, after folding the identity
    # views back into the successful control's producers.
    for name, source in SOURCES.items():
        cap = 6 if name == "prepend" else 4
        store, found = diagnose(log, "softmax", source, cap)
        reference, visible, answer, _ = observed(name, 2, log[1][name, 2])
        assert found.status == "sat" and store == reference
        assert all(found.rows[x].flat == r.flat for x, r in visible.items())
        assert projections(store, found.rows, found.dims) == projections(store, *answer)
        assert diagnose(log, "raw", source, cap)[1].status == "bounded-unsat"
        print(f"{name} matches OCaml control on all visible words and forward reads, raw misses at {cap}")

    def trial(cap, case="insert", **options):
        return diagnose(log, "softmax", SOURCES[case], cap, **options)[1]

    assert trial(3).status == "bounded-unsat"
    assert trial(4, preserve=True).status == "sat"
    assert trial(4, preserve=True, endpoints=True).status == "bounded-unsat"
    assert trial(6, endpoints=True).status == "bounded-unsat"
    assert len(trial(7, endpoints=True).rows["0.attn.b"].flat) == 5
    assert trial(3, preserve=True, marker=1).rows["0.residual.b"].flat == vector(2, 5, 3).flat
    assert trial(3, "extend", marker=1).rows["0.v.b"].flat == vector(2, 4, 3).flat
    assert trial(3, "extend", marker=1, preserve=True).status == "bounded-unsat"
    print("rank, endpoint, V preservation and explicit input view controls passed")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("log", type=Path)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--max-rank", type=int, help="upper bound on each batch hole")
    mode.add_argument("--check", action="store_true", help="cross-check against the full OCaml log")
    parser.add_argument("--case", choices=SOURCES, help="value source control (default insert)")
    parser.add_argument("--raw", action="store_true", help="omit softmax")
    parser.add_argument("--preserve-value", action="store_true", help="fix V's flat batch to its source")
    parser.add_argument("--endpoints", action="store_true", help="limit inferred markers to either end")
    parser.add_argument("--try-views", action="store_true", help="also change x's declared split explicitly")
    args = parser.parse_args()
    if args.check and (args.case or args.raw or args.preserve_value or args.endpoints or args.try_views):
        parser.error("--check runs its own cases and takes no search options")
    try:
        with args.log.open(encoding="utf-8", errors="replace") as stream:
            log = load(stream, controls=args.check)
        if args.check:
            if not __debug__:
                parser.error("--check requires Python assertions")
            check(log)
            return
        variant = "raw" if args.raw else "softmax"
        source = SOURCES[args.case or "insert"]
        original = diagnose(log, variant, source, args.max_rank,
                            preserve=args.preserve_value, endpoints=args.endpoints)
        site, retries = log[0][variant, source]
        print(f"OCaml refused {variant} with source {source} at {site} after {retries} closing replays")
        print(f"Forward model, baseline features, batch rank <= {args.max_rank}, "
              f"preserve V = {args.preserve_value}, inferred endpoints only = {args.endpoints}")
        print("Original input declarations")
        describe(*original)
        if args.try_views:
            for k, view in enumerate(("~bs", "b~s")):
                print(f"Changed graph with shared input view `bs|... => {view}|...`")
                describe(*diagnose(log, variant, source, args.max_rank, preserve=args.preserve_value,
                                   endpoints=args.endpoints, marker=k))
    except (OSError, ValueError, KeyError) as err:
        parser.error(str(err))


if __name__ == "__main__":
    main()
