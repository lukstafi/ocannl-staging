(* Row F3 of gh-ocannl-2666 (audit LL-27): [Low_level.parallel_violation] returns the violation of
   the hardware-annotation rules it finds, and its two raising forms differ only in how they raise
   THAT violation. Anything else raised beneath the check is a bug and propagates: before,
   [validate_parallel_classified] turned every [Invalid_argument] from beneath the check -- a Base
   [_exn] in an analysis it calls included -- into a typed [Illegal_schedule], so the tuner declined
   the schedule and a code generator reported a schedule fault instead of the bug.

   One hand-built kernel, a [Workgroup_reduce] lane all-reduce into a declared local, judged at a
   32-lane shuffle width so the check asks the caller's [reassociable] about the local
   ([Low_level.inserted_collectives]). That callback is the seam: an honest one leaves the kernel
   legal, and one raising a Base [_exn] stands in for a failure inside the check. A twin whose
   annotated loop starts at 1 carries a real violation. Fork-join mode, the C backends', keeps the
   write of the result outside the loop legal. *)

open Base
open Ll_builders
open Verdict.Claims
module Outcome = Ir.Schedule_outcome

let node = node_factory ~first_id:2666300 ~dims:[| 64 |] ()
let v = node "pv_v"
let s = node ~dims:[| 1 |] "pv_s"
let () = List.iter [ v; s ] ~f:materialize
let acc = LL.get_scope s

let kernel ~from_ =
  let i = sym () in
  LL.Seq
    ( declare_local acc,
      seq
        (loop ~from_ ~axis:LL.Workgroup_reduce ~upto:63 i
           (LL.Set_local (acc, add (LL.Get_local acc) (get v [| iter i |]))))
        (set s [| fixed 0 |] (LL.Get_local acc)) )

let legal = kernel ~from_:0
let misannotated = kernel ~from_:1
let placements = Tn.Placements.create ()
let honest_calls = ref 0

let honest tn =
  Int.incr honest_calls;
  Tn.equal tn s

(* A failure inside the check, as LL-27 found one: Base's [List.zip_exn] on unequal lists raises
   [Invalid_argument]. *)
let broken _ = List.is_empty (List.zip_exn [ 1 ] [])

let violation ~reassociable llc =
  LL.parallel_violation ~warp_size:32 ~reassociable ~fork_join:true placements llc

let raised f = match f () with () -> None | exception e -> Some e

let validate ~reassociable llc () =
  LL.validate_parallel ~warp_size:32 ~reassociable ~fork_join:true placements llc

let classified ~reassociable llc () =
  LL.validate_parallel_classified ~warp_size:32 ~reassociable ~fork_join:true placements llc

(* What the callback raises on its own: a propagated failure is that exception, message and all, not
   some [Invalid_argument] a wrapper minted in its place. *)
let callback_failure = match broken s with _ -> None | exception Invalid_argument msg -> Some msg

let is_bug = function
  | Some (Invalid_argument msg) -> Option.equal String.equal (Some msg) callback_failure
  | _ -> false

let () =
  p "legal: no violation" (Option.is_none (violation ~reassociable:honest legal));
  p "legal: the check asked the callback about the local" (!honest_calls > 0);
  p "legal: validate_parallel accepts it"
    (Option.is_none (raised (validate ~reassociable:honest legal)));
  p "legal: the classified wrapper accepts it"
    (Option.is_none (raised (classified ~reassociable:honest legal)));
  let found = violation ~reassociable:honest misannotated in
  p "misannotated: the violation is returned, naming the loop's start"
    (Option.exists found ~f:(String.is_suffix ~suffix:"must start at 0, starts at 1"));
  let msg = Option.value found ~default:"" in
  p "misannotated: validate_parallel raises it, prefixed"
    (match raised (validate ~reassociable:honest misannotated) with
    | Some (Invalid_argument m) -> String.equal m ("Low_level.validate_parallel: " ^ msg)
    | _ -> false);
  p "misannotated: the classified wrapper raises it as an illegal schedule"
    (match raised (classified ~reassociable:honest misannotated) with
    | Some
        (Outcome.Cause_at
           ( Outcome.Backend_codegen,
             Outcome.Illegal_schedule { check = "Low_level.validate_parallel"; detail } )) ->
        String.equal detail ("Low_level.validate_parallel: " ^ msg)
    | _ -> false);
  p "broken callback: parallel_violation lets the Invalid_argument through"
    (is_bug (raised (fun () -> ignore (violation ~reassociable:broken legal : string option))));
  p "broken callback: validate_parallel lets it through"
    (is_bug (raised (validate ~reassociable:broken legal)));
  p "broken callback: the classified wrapper lets it through, unclassified"
    (is_bug (raised (classified ~reassociable:broken legal)))
