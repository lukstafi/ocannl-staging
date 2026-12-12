(* gh-ocannl-2663, row G9 of gh-ocannl-2666: a [Stage] or [Privatize] that refuses does so in its
   plan, before it mints anything, so a refused op applied WITHOUT a hermetic copy leaves the
   caller's placements and traced store as they were and consumes no tile id.

   Every refused application below runs on the optimized record itself, through
   [Schedule.apply_classified], and is checked three ways: the refusal is the expected typed one;
   the placements table and the traced store are unchanged; and the tile minted by a successful
   [Stage] right after it carries the id following the one minted right before it (tile ids come
   from one process-wide counter, so a refused op that minted would leave a gap).

   The cases. The rotor: a cooperative, pipelined [Stage] whose anchor is a [Grid] loop. Slot
   coverage: a shared [Stage] whose anchor does not enclose an active [Workgroup] loop. Both at
   once: the slot-coverage refusal, the earlier of the two, still wins; without the second slot the
   rotor refusal shows. The splice walk: the staged read sits in an [If] condition's scope, which
   the access walk reads and the splice's rewriting walk does not enter, so that walk finds no loop
   to splice at. [Privatize] over two copies of its loop: the rewrite visits the right copy first,
   so with a valid right copy and a left copy that does not access the target, the left copy's
   refusal used to come after the right copy's mint. Schedule ops are what duplicate a binder; the
   fixture splices the copies in after optimize ([Ll_test.optimize_scoped]), as
   [schedule_op_scope_purity] does. With both copies valid, each gets its own tile, the right copy's
   minted first. *)

open Base
open Ocannl.Operation.DSL_modules
open Ll_test
open Verdict.Claims
module Sched = Ir.Schedule
module Outcome = Ir.Schedule_outcome

let node = node_factory ~first_id:2663000 ~dims:[| 2; 4 |] ()
let accumulate tn idcs v = set tn idcs (add (get tn idcs) v)
let is_tile (tn : Tn.t) = String.equal tn.Tn.namespace "tile"

(* What a refused op must leave alone. *)
let snapshot (opt : LL.optimized) =
  ( Sexp.to_string (Tn.Placements.sexp_of_t opt.LL.optimize_ctx.placements),
    Hashtbl.keys opt.LL.traced_store
    |> List.map ~f:(fun (tn : Tn.t) -> tn.Tn.namespace ^ "/" ^ Int.to_string tn.Tn.id)
    |> List.sort ~compare:String.compare )

let tiles (opt : LL.optimized) = Hashtbl.keys opt.LL.traced_store |> List.filter ~f:is_tile

let stage ?(shared = true) ?cooperative ?(pipeline_depth = 1) source tile_loops =
  Sched.Stage
    {
      source;
      tile_loops;
      shared;
      cooperative;
      hoisted = false;
      swizzle = None;
      pad_stride = None;
      pipeline_depth;
      tile_prec = None;
    }

(* A program a packing [Stage] applies to, and that stage. Optimized ahead of the refusal it
   brackets: optimizing can consume tile ids itself (the default schedule's probes mint). *)
let packing name =
  let src = node (name ^ "_src") and out = node ~dims:[| 2 |] (name ^ "_out") in
  let k = sym () and t = sym () in
  let opt =
    optimize ~materialized:[ src; out ] ~name
      (loop_n k 2 (loop_n t 4 (accumulate out [| iter k |] (get src [| iter k; iter t |]))))
  in
  (opt, stage ~shared:false src [ t ])

(* The id of the one tile the packing [Stage] mints. *)
let minted_tile_id (opt, op) =
  let before = tiles opt in
  match
    List.filter
      (tiles (Sched.apply_classified [ op ] opt))
      ~f:(fun tn -> not (List.mem before tn ~equal:Tn.equal))
  with
  | [ tile ] -> Some tile.Tn.id
  | _ -> None

let refusal_detail f =
  match f () with
  | exception Outcome.Cause_at (Outcome.Transform, Outcome.Illegal_schedule { detail; _ }) ->
      Some detail
  | _ -> None

(* [op] refuses on [opt] with a detail starting [prefix], leaving [opt] as it was and consuming no
   tile id. *)
let refuses_cleanly ~what ~prefix (opt : LL.optimized) op =
  let first = packing (what ^ "_before") and second = packing (what ^ "_after") in
  let before_id = minted_tile_id first in
  let before = snapshot opt in
  let detail = refusal_detail (fun () -> Sched.apply_classified [ op ] opt) in
  let after = snapshot opt in
  let after_id = minted_tile_id second in
  Option.iter detail ~f:(fun d -> Stdio.eprintf "%s: %s\n%!" what d);
  p
    (what ^ ": refused with the expected refusal")
    (Option.exists detail ~f:(String.is_prefix ~prefix));
  p (what ^ ": the placements table is unchanged") (String.equal (fst before) (fst after));
  p (what ^ ": the traced store is unchanged") (List.equal String.equal (snd before) (snd after));
  p
    (what ^ ": no tile id was consumed")
    (match (before_id, after_id) with Some a, Some b -> b = a + 1 | _ -> false)

(* [out[k] += x[k, t]] under a [k] loop of [anchor_axis], [t] Serial; with [~second_slot], a sibling
   nest whose two [Workgroup] loops make slots 0 and 1 active in the kernel. *)
let rotor_program ~second_slot name =
  let x = node (name ^ "_x") and out = node ~dims:[| 2 |] (name ^ "_out") in
  let sink = node ~dims:[| 2; 2 |] (name ^ "_sink") in
  let k = sym () and t = sym () and w0 = sym () and w1 = sym () in
  let staged =
    loop_n ~axis:LL.Grid k 2 (loop_n t 4 (accumulate out [| iter k |] (get x [| iter k; iter t |])))
  in
  let sibling =
    if second_slot then
      loop_n ~axis:LL.Workgroup w1 2
        (loop_n ~axis:LL.Workgroup w0 2 (set sink [| iter w1; iter w0 |] (tick w0)))
    else loop_n ~axis:LL.Workgroup w0 2 (set sink [| fixed 0; iter w0 |] (tick w0))
  in
  (optimize ~materialized:[ x; out; sink ] ~name (seq staged sibling), x, t)

let rotor_prefix = "Schedule.Stage: pipeline_depth > 1 requires the staging anchor loop"
let slot_prefix = "Schedule.Stage: workgroup slot(s) 1 are active in this kernel"

let () =
  let opt, x, t = rotor_program ~second_slot:false "g9_rotor" in
  refuses_cleanly ~what:"rotor" ~prefix:rotor_prefix opt
    (stage ~cooperative:4 ~pipeline_depth:2 x [ t ]);
  let opt, x, t = rotor_program ~second_slot:true "g9_both" in
  refuses_cleanly ~what:"slot and rotor" ~prefix:slot_prefix opt
    (stage ~cooperative:4 ~pipeline_depth:2 x [ t ])

(* [for k { for w (Workgroup) { for t { out[k, w] += x[k, t] } } }]: the anchor [k] is outside [w],
   which is active in the kernel. *)
let () =
  let x = node "g9_slot_x" and out = node ~dims:[| 2; 2 |] "g9_slot_out" in
  let k = sym () and w = sym () and t = sym () in
  let opt =
    optimize ~materialized:[ x; out ] ~name:"g9_slot"
      (loop_n k 2
         (loop_n ~axis:LL.Workgroup w 2
            (loop_n t 4 (accumulate out [| iter k; iter w |] (get x [| iter k; iter t |])))))
  in
  refuses_cleanly ~what:"slot coverage"
    ~prefix:"Schedule.Stage: workgroup slot(s) 0 are active in this kernel" opt (stage x [ t ])

(* The splice walk's own refusal: [if (scope { local = 0; for t: local += a[t] } > 2.5) flag = 1;
   for r: out[r] = a[r]] (the [scw_inventory] fixture of [schedule_condition_walkers]). The staged
   read [a[t]] sits in the condition's scope, which the access walk reads; a shared, unanchored
   [Stage] over [t] wraps the statement holding its outermost tile loop, and that walk does not
   enter conditions, so it finds no loop over [t]. *)
let () =
  let a = node ~dims:[| 2 |] "g9_splice_a" and out = node ~dims:[| 2 |] "g9_splice_out" in
  let flag = node ~dims:[| 1 |] "g9_splice_flag" and tmp = node ~dims:[| 1 |] "g9_splice_scope" in
  List.iter [ a; out ] ~f:materialize;
  List.iter [ tmp; flag ] ~f:virtualize;
  let r = sym () and t = sym () in
  let id = LL.get_scope tmp in
  let sum =
    scope_of id
      (seq
         (LL.Set_local (id, c 0.))
         (loop_n t 2 (LL.Set_local (id, add (LL.Get_local id) (get a [| iter t |])))))
  in
  let program cond =
    seq
      (if_
         (cmp_at Ir.Ops.single Ir.Ops.Cmplt (c 2.5) cond)
         (LL.Set_local (LL.get_scope flag, c 1.)))
      (loop_n r 2 (set out [| iter r |] (get a [| iter r |])))
  in
  let opt =
    optimize_scoped ~name:"g9_splice"
      ~raw:(program (add (get a [| fixed 0 |]) (get a [| fixed 1 |])))
      (program sum)
  in
  refuses_cleanly ~what:"splice walk" ~prefix:"Schedule.Stage: no For_loop with index" opt
    (stage a [ t ])

(* Two copies of [for k { ... }]; the right copy accumulates [acc], the left one [acc] too when
   [both], else another node. *)
let privatize_program ~both name =
  let x = node ~dims:[| 4 |] (name ^ "_x") in
  let acc = node ~dims:[| 1 |] (name ^ "_acc") and other = node ~dims:[| 1 |] (name ^ "_other") in
  let k = sym () in
  let cell = [| fixed 0 |] in
  let copy tn = loop_n k 4 (accumulate tn cell (get x [| iter k |])) in
  let opt =
    optimize_scoped ~materialized:[ x; acc; other ] ~name
      ~raw:(seq (copy acc) (set other cell (get x [| fixed 0 |])))
      (seq (copy (if both then acc else other)) (copy acc))
  in
  (opt, Sched.Privatize { target = acc; over = k; acc_prec = Ir.Ops.single })

let () =
  let opt, privatize = privatize_program ~both:false "g9_priv_left" in
  refuses_cleanly ~what:"privatize, refusing left copy" ~prefix:"Schedule.Privatize: no accesses of"
    opt privatize;
  let opt, privatize = privatize_program ~both:true "g9_priv_both" in
  let applied = Sched.apply_classified [ privatize ] opt in
  (* Tile ids in order of first appearance in the result: the left copy's first. *)
  let seen = ref [] in
  walk applied.LL.llc ~on_set:(fun tn ->
      if is_tile tn && not (List.mem !seen tn.Tn.id ~equal:Int.equal) then seen := tn.Tn.id :: !seen);
  p "privatize, two valid copies: each copy has its own tile, the right copy's minted first"
    (match List.rev !seen with [ left; right ] -> left = right + 1 | _ -> false)
