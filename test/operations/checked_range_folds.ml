(* gh-ocannl-2800: index, range and launch arithmetic share one overflow-checked kit
   ([Indexing.Checked]), and the range of an affine form ([Indexing.affine_range]) is checked by
   default, answering [Overflow] rather than a wrapped interval. A wrapped fold returns an inverted
   or wrongly ordered range that reads as proof, so each fixture below is one the unchecked fold
   answered with a range, paired with an in-range control the checked fold still bounds.

   The last section pins the scheduler's chain extents: a loop whose extent [to_ + 1] is not
   representable is no chain loop, where the unchecked [to_ + 1] made it one of extent [min_int]. *)

open Base
module LL = Ir.Low_level
module Idx = Ir.Indexing
module Sched = Ir.Schedule
module CI = Idx.Checked.Int
module C64 = Idx.Checked.Int64
open Ll_test
open Verdict.Claims

let eq_opt = Option.equal Int.equal
let eq_opt64 = Option.equal Int64.equal

let () =
  Stdio.printf "=== Checked.Int ===\n";
  let max = Int.max_value and min = Int.min_value in
  p "add: max + 1 overflows" (Option.is_none (CI.add max 1));
  p "add: max + 0 is max" (eq_opt (CI.add max 0) (Some max));
  p "add: min + -1 overflows" (Option.is_none (CI.add min (-1)));
  p "add: max + min is -1" (eq_opt (CI.add max min) (Some (-1)));
  p "sub: min - 1 overflows" (Option.is_none (CI.sub min 1));
  p "sub: 0 - min overflows" (Option.is_none (CI.sub 0 min));
  p "sub: -1 - min is max" (eq_opt (CI.sub (-1) min) (Some max));
  p "neg: -min overflows" (Option.is_none (CI.neg min));
  p "neg: -max is min + 1" (eq_opt (CI.neg max) (Some (min + 1)));
  p "mul: min * -1 overflows" (Option.is_none (CI.mul min (-1)));
  p "mul: -1 * min overflows" (Option.is_none (CI.mul (-1) min));
  p "mul: 2^31 * 2^31 overflows (max is 2^62 - 1)" (Option.is_none (CI.mul (1 lsl 31) (1 lsl 31)));
  p "mul: 2^31 * 2^30 is 2^61" (eq_opt (CI.mul (1 lsl 31) (1 lsl 30)) (Some (1 lsl 61)));
  p "mul: 0 * min is 0" (eq_opt (CI.mul 0 min) (Some 0));
  p "mul: -2^31 * 2^31 is -2^62 = min" (eq_opt (CI.mul (-(1 lsl 31)) (1 lsl 31)) (Some min));
  p "product: empty is 1" (eq_opt (CI.product []) (Some 1));
  p "product: [2^31; 2; 2^30] overflows" (Option.is_none (CI.product [ 1 lsl 31; 2; 1 lsl 30 ]));
  p "product: [2^31; 2^30] is 2^61" (eq_opt (CI.product [ 1 lsl 31; 1 lsl 30 ]) (Some (1 lsl 61)));
  p "sum: [max; 1; -1] overflows on its partial sum" (Option.is_none (CI.sum [ max; 1; -1 ]));
  (* A tightened bound is a magnitude policy over operands as well as results. *)
  let lo = -10 and hi = 10 in
  p "bounds [-10, 10]: 6 + 5 leaves them" (Option.is_none (CI.add ~lo ~hi 6 5));
  p "bounds [-10, 10]: 11 + -5 refuses its operand" (Option.is_none (CI.add ~lo ~hi 11 (-5)));
  p "bounds [-10, 10]: 0 * 11 refuses its operand" (Option.is_none (CI.mul ~lo ~hi 0 11));
  p "bounds [-10, 10]: -2 * 5 is -10" (eq_opt (CI.mul ~lo ~hi (-2) 5) (Some (-10)));
  p "bounds [-10, 10]: -(-10) is 10" (eq_opt (CI.neg ~lo ~hi (-10)) (Some 10));
  p "bounds [-10, 0]: -(-10) leaves them" (Option.is_none (CI.neg ~lo ~hi:0 (-10)));
  p "bounds [-10, 10]: in_range 11 refuses" (Option.is_none (CI.in_range ~lo ~hi 11))

let () =
  Stdio.printf "\n=== Checked.Int64 ===\n";
  let max = Int64.max_value and min = Int64.min_value in
  p "add: max + 1 overflows" (Option.is_none (C64.add max 1L));
  p "sub: -1 - min is max" (eq_opt64 (C64.sub (-1L) min) (Some max));
  p "mul: min * -1 overflows" (Option.is_none (C64.mul min (-1L)));
  p "mul: 2^32 * 2^31 is 2^63 - overflows" (Option.is_none (C64.mul 0x1_0000_0000L 0x8000_0000L));
  p "mul: 2^32 * 2^30 is 2^62"
    (eq_opt64 (C64.mul 0x1_0000_0000L 0x4000_0000L) (Some 0x4000_0000_0000_0000L));
  let lo = Int64.of_int32 Int32.min_value and hi = Int64.of_int32 Int32.max_value in
  p "int32 bounds: 2^16 * 2^15 = 2^31 leaves them" (Option.is_none (C64.mul ~lo ~hi 65536L 32768L));
  p "int32 bounds: -2^16 * 2^15 = -2^31 is their minimum"
    (eq_opt64 (C64.mul ~lo ~hi (-65536L) 32768L) (Some lo))

let show_range = function
  | Idx.Bounded (lo, hi) -> Printf.sprintf "Bounded (%d, %d)" lo hi
  | Idx.Unbounded -> "Unbounded"
  | Idx.Overflow -> "Overflow"

let range_is name ?lo ?hi ~ranges form expected =
  let got =
    Idx.affine_range ?lo ?hi ~range:(fun s -> List.Assoc.find ranges s ~equal:String.equal) form
  in
  Stdio.printf "%-60s %s\n" name (show_range got);
  p (name ^ ": " ^ show_range expected) (Poly.equal got expected)

let () =
  Stdio.printf "\n=== affine_range ===\n";
  let max = Int.max_value in
  (* The unchecked fold answered [(1, min_int)]: inverted, and both of a containment check's
     comparisons pass on it. *)
  range_is "s + 1, s in [0, max]" ~ranges:[ ("s", (0, max)) ] ([ (1, "s") ], 1) Idx.Overflow;
  (* The unchecked fold answered the ORDERED [(-2, 0)]: a check of [lo <= hi] alone misses it. *)
  range_is "max * s, s in [0, 2]" ~ranges:[ ("s", (0, 2)) ] ([ (max, "s") ], 0) Idx.Overflow;
  range_is "control: 2s - 3t + 5, s in [0, 4], t in [1, 2]"
    ~ranges:[ ("s", (0, 4)); ("t", (1, 2)) ]
    ([ (2, "s"); (-3, "t") ], 5)
    (Idx.Bounded (-1, 10));
  range_is "control: max * s, s in [0, 1]"
    ~ranges:[ ("s", (0, 1)) ]
    ([ (max, "s") ], 0)
    (Idx.Bounded (0, max));
  range_is "unknown u: u + 1" ~ranges:[] ([ (1, "u") ], 1) Idx.Unbounded;
  (* Overflow outranks an unknown range wherever the unknown term sits: [Unbounded] leaves an access
     unguarded where [Overflow] keeps both guards. *)
  range_is "u + max * s, u unknown first"
    ~ranges:[ ("s", (0, 2)) ]
    ([ (1, "u"); (max, "s") ], 0)
    Idx.Overflow;
  range_is "max * s + u, u unknown last"
    ~ranges:[ ("s", (0, 2)) ]
    ([ (max, "s"); (1, "u") ], 0)
    Idx.Overflow;
  (* A partial SUM overflowing past an unknown term: the offset [max] plus [s = 1]. *)
  range_is "max + u + s, s in [1, 1], u unknown first"
    ~ranges:[ ("s", (1, 1)) ]
    ([ (1, "u"); (1, "s") ], max)
    Idx.Overflow;
  range_is "max + s + u, s in [1, 1], u unknown last"
    ~ranges:[ ("s", (1, 1)) ]
    ([ (1, "s"); (1, "u") ], max)
    Idx.Overflow;
  range_is "offset only: max" ~ranges:[] ([], max) (Idx.Bounded (max, max));
  range_is "bounds [-10, 10]: 3s, s in [0, 3]" ~lo:(-10) ~hi:10
    ~ranges:[ ("s", (0, 3)) ]
    ([ (3, "s") ], 0)
    (Idx.Bounded (0, 9));
  range_is "bounds [-10, 10]: 3s, s in [0, 4]" ~lo:(-10) ~hi:10
    ~ranges:[ ("s", (0, 4)) ]
    ([ (3, "s") ], 0)
    Idx.Overflow;
  range_is "bounds [-10, 10]: offset 11" ~lo:(-10) ~hi:10 ~ranges:[] ([], 11) Idx.Overflow

(* One nest [for i <= upto: a[i] := 1 + i], optimized at a small bound and then given [upto]: the
   optimizer never sees the extreme bound, the chain analysis does. *)
let node = node_factory ~first_id:280_000_000 ~dims:[| 4 |] ()

let chain_extents ~name ~upto =
  let a = node "a" and i = sym () in
  let o = optimize ~materialized:[ a ] ~name (loop_n i 4 (set a [| iter i |] (tick i))) in
  let rec widen (c : LL.t) : LL.t =
    match c with
    | For_loop r when Idx.equal_symbol r.index i -> For_loop { r with to_ = upto }
    | For_loop r -> For_loop { r with body = widen r.body }
    | Seq (x, y) -> Seq (widen x, widen y)
    | c -> c
  in
  let o = { o with LL.llc = widen o.LL.llc } in
  p
    (name ^ ": the queried routine binds i at the widened bound")
    (count_stmt
       ~f:(function
         | LL.For_loop { index; to_; _ } -> Idx.equal_symbol index i && to_ = upto | _ -> false)
       o.LL.llc
    = 1);
  Option.map (Sched.aligned_chains o) ~f:(List.map ~f:(fun (_, chain) -> List.map chain ~f:snd))

let () =
  Stdio.printf "\n=== chain extents ===\n";
  let show = function
    | None -> "declined"
    | Some chains ->
        String.concat ~sep:"; "
          (List.map chains ~f:(fun c ->
               "[" ^ String.concat ~sep:"," (List.map c ~f:Int.to_string) ^ "]"))
  in
  let at_max = chain_extents ~name:"crf_at_max" ~upto:Int.max_value in
  let below_max = chain_extents ~name:"crf_below_max" ~upto:(Int.max_value - 1) in
  Stdio.printf "%-60s %s\n" "to_ = max_int" (show at_max);
  Stdio.printf "%-60s %s\n" "to_ = max_int - 1" (show below_max);
  (* Without a chain loop the nest carries no geometry, and the analysis declines the kernel. *)
  p "to_ = max_int: no chain reports the loop (its extent is not representable)"
    (match at_max with None | Some [ [] ] -> true | Some _ -> false);
  p "control: to_ = max_int - 1: the loop chains at extent max_int"
    (Option.equal (List.equal (List.equal Int.equal)) below_max (Some [ [ Int.max_value ] ]))

(* The inliner's range guard on a unit-solved producer symbol compares against the producer loop's
   end [lo + width], shifted by the read index. A two-cell node written at [M - s] for [s] in [M-1,
   M] ([M = max_int]) and read at cell 0 solves [s = M]: its end [M + 1] is not an integer, so the
   node is not inlined rather than guarded by a wrapped bound that rejects the write. Read at cell 1
   with [s] in [M-2, M-1], the end [M] fits but the read index shifts it past [max_int]. *)
let node2 = node_factory ~first_id:280_100_000 ~dims:[| 2 |] ()

let guard_overflow ~name ~from_ ~read_at =
  let a = node2 (name ^ "_a") and out = node2 (name ^ "_out") and s = sym () and k = sym () in
  let m = Int.max_value in
  let producer =
    seq (zero a) (loop ~from_ ~upto:(from_ + 1) s (set a [| aff [ (-1, s) ] m |] (tick s)))
  in
  let consumer = loop_n k 1 (set out [| iter k |] (get a [| fixed read_at |])) in
  let o = optimize ~materialized:[ out ] ~name (seq producer consumer) in
  let code = Option.map (rejection_code o a) ~f:Ir.Tnode.provenance_to_string in
  Stdio.printf "%-60s %s\n" name (Option.value code ~default:"(no decision recorded)");
  p
    (name ^ ": the node is not inlined under a wrapped guard bound")
    (Option.exists code ~f:(String.is_substring ~substring:"166:guard-bound-overflow"))

let () =
  Stdio.printf "\n=== inliner guard bounds ===\n";
  guard_overflow ~name:"crf_guard_end" ~from_:(Int.max_value - 1) ~read_at:0;
  guard_overflow ~name:"crf_guard_shift" ~from_:(Int.max_value - 2) ~read_at:1

(* Guard narrowing reads a comparison side's integer range to decide whether its conversion to the
   comparison's precision is faithful. [c*s + t <= c*s] at single precision, [c = 2^61 - 1], [s] in
   [0, 4], [t] in [0, 1]: the side [c*s] reaches [4c], past [max_int], and the unchecked fold
   wrapped it to [-4], read both sides as faithful, and narrowed [t] to [0] — which folded the inner
   guard [t < 1] away, though at [s = 1, t = 1] both sides round to one float and the body runs. *)
let () =
  Stdio.printf "\n=== guard narrowing ===\n";
  let node52 = node_factory ~first_id:280_200_000 ~dims:[| 5; 2 |] () in
  let out = node52 "crf_narrow_out" and s = sym () and t = sym () in
  let c = (1 lsl 61) - 1 in
  let side terms = embed_idx (aff terms 0) in
  let outer = cmp_at Ir.Ops.single Ir.Ops.Cmple (side [ (c, s); (1, t) ]) (side [ (c, s) ]) in
  let inner = lt (embed t) (ic 1) in
  let o =
    optimize ~materialized:[ out ] ~name:"crf_narrow"
      (loop_n s 5
         (loop_n t 2
            (if_at Ir.Ops.single outer (if_idx inner (set out [| iter s; iter t |] (tick s))))))
  in
  Stdio.printf "%-60s %d\n" "If statements after optimization" (count_if o);
  p "guard narrowing keeps the inner guard [t < 1] under [c*s + t <= c*s]" (count_if o = 2)
