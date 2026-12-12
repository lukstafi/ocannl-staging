(* [Split_reduce] over a reduction loop present as two copies of different forms. A materializing
   [Unroll] of a loop holding the reduction lays out one copy of it per iteration, and once a later
   application has folded the copies' guards, one copy can keep only a static accumulation and the
   next only a scatter into the same target. [rewrite_loop] visits the copies last to first, each
   copy's form mints its own partials, and the op places one combine statement (the last visited
   copy's) and the zeroing of the last copy that has one. So with the scatter copy second, it is
   visited first, and its partials keep their zeroing although the static copy, visited last, zeroes
   nothing.

   Row G10 (gh-ocannl-2666) lifted the two forms into functions returning what they place; this pins
   that the zeroing a scatter copy needs survives a later static copy, ahead of the statement
   holding the scatter, as it did before the lift. The program is the post-unroll form itself, so no
   guard folding is involved. *)

open Base
open Ocannl.Operation.DSL_modules
module LL = Ir.Low_level
module Tn = Ir.Tnode
module Sched = Ir.Schedule
open Verdict.Claims

let () =
  let open Ll_test in
  let node = node_factory ~first_id:27410 ~dims:[| 4; 3 |] () in
  let target = node "srcf_target" in
  let x = node ~dims:[| 4; 8 |] "srcf_x" in
  let g = node ~dims:[| 8 |] "srcf_g" in
  let ids = node_factory ~prec:Ir.Ops.uint32 ~first_id:27420 ~dims:[| 8 |] () "srcf_ids" in
  List.iter [ target; x; g; ids ] ~f:materialize;
  (* The copies share their loop symbol, as a materializing [Unroll]'s copies do. [optimize] refuses
     that at its entry, and a [Set_dynamic] too (a scatter reaches it lowered), so [raw] -- the same
     nodes read by static accumulations, a symbol per loop -- builds the record, and the
     shared-symbol program replaces its code. *)
  let i = sym () and k = sym () and k' = sym () in
  let static_copy k =
    loop_n k 8
      (set target
         [| iter i; fixed 0 |]
         (add_own (get target [| iter i; fixed 0 |]) (get x [| iter i; iter k |])))
  in
  let scatter_copy k =
    let cell = [| iter i; fixed 0 |] and dyn_value = (get ids [| iter k |], Ir.Ops.uint32) in
    loop_n k 8
      (scatter ~tn:target ~idcs:cell ~dyn_axis:1 ~dyn_value
         (add_own (gather ~tn:target ~idcs:cell ~dyn_axis:1 ~dyn_value) (get g [| iter k |])))
  in
  let raw =
    loop_n i 4
      (LL.unflat_lines
         [
           static_copy k;
           loop_n k' 8
             (set target
                [| iter i; fixed 0 |]
                (add_own
                   (get target [| iter i; fixed 0 |])
                   (add_own (get g [| iter k' |]) (get ids [| iter k' |]))));
         ])
  in
  let opt =
    optimize_scoped ~name:"srcf_copies" ~raw
      (loop_n i 4 (LL.unflat_lines [ static_copy k; scatter_copy k ]))
  in
  let partials tn = List.mem tn.Tn.label "partials" ~equal:String.equal in
  p "the program holds two copies of the reduction loop" (count_loops k opt.LL.llc = 2);
  let op, _, _, _ = Sched.split_reduce ~axis:k ~target ~num_blocks:2 in
  let split = Sched.apply_classified [ op ] opt in
  (* Top-level statements with their positions: the zeroing must run before the statement whose
     scatter accumulates into the partials it zeroes. *)
  let stmts = List.mapi (LL.flat_lines [ split.LL.llc ]) ~f:(fun pos stmt -> (pos, stmt)) in
  let zeroed =
    List.filter_map stmts ~f:(function
      | pos, LL.Zero_out tn when partials tn -> Some (pos, tn)
      | _ -> None)
  in
  let scattered =
    List.concat_map stmts ~f:(fun (pos, stmt) ->
        let found = ref [] in
        walk stmt ~on_stmt:(function
          | LL.Set_dynamic { tn; _ } when partials tn -> found := (pos, tn) :: !found
          | _ -> ());
        !found)
  in
  p "the scatter copy is redirected into one partials node" (List.length scattered = 1);
  p "that partials node is zeroed at statement level, before the statement holding its scatter"
    (match (zeroed, scattered) with
    | [ (zpos, z) ], [ (spos, s) ] -> Tn.equal z s && zpos < spos
    | _ -> false)
