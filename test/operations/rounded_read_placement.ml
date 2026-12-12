(* gh-ocannl-2809: a virtual node read under a [Round_prec] that reaches [Low_level.optimize] -- the
   form [Prefix_scan] emits for a narrow stored operand it unfolds (gh-ocannl-2730).

   A [Round_prec] holds a read: over arithmetic its annotation would also set the precision the
   arithmetic computes at. Inlining a virtual node under one used to die in the optimizer's last
   pass with

   Operand_precision_malformed("Round_prec rounds a read: over arithmetic ...")

   The inliner leaves the node's computation as a scope, whose local holds the value at the node's
   own precision, and the rounding converts that value -- what the materialized node's store and
   rounded load do. So the contract pinned below is executed parity: the node read rounded, left
   undecided or declared virtual, stays virtual (it is inlined, not materialized) and executes
   bitwise to a twin program with the node materialized, and to the host's arithmetic.

   Two producers, each telling one misplaced rounding from the right one: - [u = v + v] with [v] a
   quarter of an f16 ulp off integers, so [u] lies off the f16 grid: an OMITTED rounding differs in
   every cell (leg 1). - [u = v - c] with [v = c + m 2^-12] exact in f32 and [c] integer: the
   difference is exact in f16, while operands narrowed to f16 FIRST lose [m 2^-12] and give 0 -- the
   producer's evaluation precision has to survive the replay (leg 2).

   And a producer reading ITSELF rounded ([u = round16(u) + w] over a short loop): inlined, its
   self-read is a read of the scope's local, under the rounding (leg 3). *)

(* cc-fp-contract: no-contraction -- each value is a sum or difference of reads, or a read times a
   constant that feeds no sum *)

open Base
module LL = Ir.Low_level
module Ops = Ir.Ops
open Verdict.Claims

let n = 8
let half = Ops.half

(* A quarter of the f16 ulp at 1: below half an ulp at every magnitude >= 1. *)
let delta = Float.ldexp 1. (-(Ops.significand_bits half + 1))
let round_read tn idcs = LL.Unop (Ops.Round_prec, (Ll_test.get tn idcs, half))

(* What [Ll_test.node_factory] returns. *)
type node = ?dims:int array -> string -> Ir.Tnode.t

(* The placement caps pinned, as in [virtual_shared_loop_replay], so that the node is inlined by the
   walk this test is about rather than materialized by a heuristic cap. *)
let with_pinned_virtualize_settings f =
  Ll_test.with_virtualize_settings
    {
      (Ll_test.virtualize_settings_snapshot ()) with
      max_visits = 2;
      max_inline_reduction = 16;
      max_inline_fanin = 8;
    }
    f

(* [build ~node] makes a program over fresh nodes and returns [(u, inputs, out, llc)]: [u] is the
   node read rounded, [inputs] the seeded inputs, [out] what is read back. The materialized twin
   runs over its own nodes, so the declared-virtual leg's [u] is never materialized. *)
let check ~label ~first_id ~(build : node:node -> _) ~want ~wrong =
  let run ~name ~first_id ~placement =
    let node = Ll_test.node_factory ~first_id ~dims:[| n |] () in
    let u, inputs, out, llc = build ~node in
    let materialized = out :: List.map inputs ~f:fst in
    let materialized =
      match placement with
      | `Materialized -> u :: materialized
      | `Undecided -> materialized
      | `Declared_virtual ->
          Ll_test.virtualize u;
          materialized
    in
    let o, got =
      with_pinned_virtualize_settings (fun () ->
          Ll_test.optimize_and_execute ~materialized ~name llc
            ~seed:(inputs @ [ (out, Ll_test.blank n) ])
            ~read:[ out ])
    in
    (Ll_test.known_virtual o u, List.hd_exn got)
  in
  let _, oracle = run ~name:(label ^ "_mat") ~first_id ~placement:`Materialized in
  p_all2
    (label ^ ": the materialized twin equals the host's arithmetic bitwise")
    oracle want ~f:Float.equal;
  p_all2 (label ^ ": a misplaced rounding would differ in every cell") wrong want ~f:(fun a b ->
      Float.(a <> b));
  List.iteri
    [ (`Undecided, "undecided"); (`Declared_virtual, "declared virtual") ]
    ~f:(fun k (placement, what) ->
      let inlined, got =
        run ~name:(label ^ "_" ^ Int.to_string k) ~first_id:(first_id + (10 * (k + 1))) ~placement
      in
      p (label ^ " (" ^ what ^ "): the node is inlined, not materialized") inlined;
      p_all2
        (label ^ " (" ^ what ^ "): the result equals the materialized twin bitwise")
        got oracle ~f:Float.equal)

(* [u = f v c], then [out[i] = reader u i]. *)
let producer ~f ~reader ~v_seed ~c_seed ~(node : node) =
  let v = node "v" and c = node "c" and u = node "u" and out = node "out" in
  let k = Ll_test.sym () and i = Ll_test.sym () in
  let at tn s = Ll_test.get tn [| Ll_test.iter s |] in
  let llc =
    Ll_test.seq
      (Ll_test.loop_n k n (Ll_test.set_at u (Ll_test.iter k) (f (at v k) (at c k))))
      (Ll_test.loop_n i n (Ll_test.set_at out (Ll_test.iter i) (reader u i)))
  in
  (u, [ (v, v_seed); (c, c_seed) ], out, llc)

let whole i = Float.of_int (i + 1) *. if i % 2 = 0 then 1. else -1.
let rounded u i = round_read u [| Ll_test.iter i |]

let () =
  (* === leg 1: [u = v + v], read rounded, times 3 === *)
  let v_seed = Array.init n ~f:(fun i -> whole i +. Float.copysign delta (whole i)) in
  let zeros = Array.create ~len:n 0. in
  check ~label:"rrp_doubled" ~first_id:9900
    ~build:
      (producer
         ~f:(fun v _ -> Ll_test.add_own v v)
         ~reader:(fun u i -> Ll_test.mul_own (rounded u i) (Ll_test.c 3.))
         ~v_seed ~c_seed:zeros)
    ~want:(Array.init n ~f:(fun i -> 3. *. 2. *. whole i))
    ~wrong:(Array.init n ~f:(fun i -> 3. *. 2. *. v_seed.(i)));
  (* === leg 2: [u = v - c], read rounded beside a plain read ===

     [v - c = m 2^-12], exact in f32 and in f16; narrowed to f16 first, [v] rounds to [c] and the
     difference to 0, so the sum would be 0 plus the plain read. The plain read is walked first. *)
  let m i = Float.of_int (1 + (i % 3)) in
  let c_seed = Array.init n ~f:whole in
  let v_seed = Array.init n ~f:(fun i -> whole i +. (m i *. Float.ldexp 1. (-12))) in
  check ~label:"rrp_difference" ~first_id:9940
    ~build:
      (producer
         ~f:(fun v c -> Ll_test.binop_own Ops.Sub v c)
         ~reader:(fun u i -> Ll_test.add_own (Ll_test.get u [| Ll_test.iter i |]) (rounded u i))
         ~v_seed ~c_seed)
    ~want:(Array.init n ~f:(fun i -> 2. *. m i *. Float.ldexp 1. (-12)))
    ~wrong:(Array.init n ~f:(fun i -> m i *. Float.ldexp 1. (-12)))

(* === leg 3: a producer reading itself rounded ===

   [u[i] = x[i]; for k < 3: u[i] = round16(u[i]) + w[i, k]], copied out. Inlined, the self-read is a
   read of the scope's local. [x] and [w] lie a quarter of an f16 ulp above positive integers, so
   each step's rounding drops the previous step's [delta] and the result is [sum + delta];
   unrounded, it keeps all four. *)
let () =
  let steps = 3 in
  let x_seed = Array.init n ~f:(fun i -> Float.of_int (i + 1) +. delta) in
  let d i k = Float.of_int (1 + ((i + k) % 3)) in
  let w_seed = Array.init (n * steps) ~f:(fun cell -> d (cell / steps) (cell % steps) +. delta) in
  let total i =
    Float.of_int (i + 1) +. List.sum (module Float) (List.init steps ~f:(d i)) ~f:Fn.id
  in
  let build ~(node : node) =
    let x = node "x" and u = node "u" and out = node "out" in
    let w = node ~dims:[| n; steps |] "w" in
    let i = Ll_test.sym () and k = Ll_test.sym () and j = Ll_test.sym () in
    let ui = [| Ll_test.iter i |] in
    let llc =
      LL.unflat_lines
        [
          Ll_test.loop_n i n
            (Ll_test.seq
               (Ll_test.set u ui (Ll_test.get x ui))
               (Ll_test.loop_n k steps
                  (Ll_test.set u ui
                     (Ll_test.add_own (round_read u ui)
                        (Ll_test.get w [| Ll_test.iter i; Ll_test.iter k |])))));
          Ll_test.loop_n j n
            (Ll_test.set_at out (Ll_test.iter j) (Ll_test.get u [| Ll_test.iter j |]));
        ]
    in
    (u, [ (x, x_seed); (w, w_seed) ], out, llc)
  in
  check ~label:"rrp_self" ~first_id:9980 ~build
    ~want:(Array.init n ~f:(fun i -> total i +. delta))
    ~wrong:(Array.init n ~f:(fun i -> total i +. (Float.of_int (steps + 1) *. delta)))
