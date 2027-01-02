(* gh-ocannl-3278: the channel loop of a convolution input gradient owns disjoint slices even when
   spatial windows overlap. Count only the accumulation, since a parallel zero of the same gradient
   would mask a serial scatter. *)

open Base
open Ocannl
open Ocannl.Operation.DSL_modules
open Verdict.Claims
module LL = Ir.Low_level
module BI = Ir.Backend_intf

let channels = 16
let value weights = Ll_test.weighted ~weights ~modulus:17 ~offset:1. ~stride:1.
let weight = value [| 3; 5; 7; 11 |]
let upstream = value [| 1; 2; 3; 5 |]

let fixture n =
  let shape = [ n; n; channels ] in
  let x =
    Operation.init ~l:"cgb_x" ~prec:Ir.Ops.single ~b:[ 1 ] ~o:shape
      ~f:(value [| 1; 3; 7; 13 |])
      ~grad_spec:Tensor.Require_grad ()
  in
  let kernel =
    NTDSL.init ~l:"cgb_k" ~prec:Ir.Ops.single ~i:[ 3; 3; channels ] ~o:[ channels ] ~f:weight ()
  and dy = NTDSL.init ~l:"cgb_dy" ~prec:Ir.Ops.single ~b:[ 1 ] ~o:shape ~f:upstream () in
  let%op y = x +* "...|oh=+kh,ow=+kw,ic; |kh,kw,ic -> oc => ...|oh,ow,oc" kernel in
  let%op loss = (y *. dy) ++ "...|... => |->0" in
  let dx = (Option.value_exn x.Tensor.diff).Tensor.grad in
  (dx, Train.grad_update loss |> Ir.Assignments.with_requests [ (dx, Materialize) ])

let launches dx width segments =
  match
    List.filter segments ~f:(fun (s : LL.optimized) ->
        not (List.is_empty (LL.accumulating_writes ~tn:dx s.llc)))
  with
  | [ s ] ->
      let dims = LL.launch_dims s.llc in
      Array.equal Int.equal dims.grid [| 1; 1; 1 |]
      && Array.equal Int.equal dims.block [| width; 1; 1 |]
  | _ -> false

let () =
  Utils.with_stated_config [ ("gpu_schedule_min_parallel", "64") ] @@ fun () ->
  let n = 8 in
  let dx, comp = fixture n in
  let opt = Ll_test.captured_lowering ~name:"cgb_capture" comp in
  let schedule opt =
    Ir.Schedule.maybe_default_schedules ~facts:BI.metal_facts ~static_indices:[] opt
  in
  p "batch one maps one lane per input channel" (launches dx channels (schedule opt));
  Utils.with_stated_config
    [ ("gpu_schedule_min_parallel", "128") ]
    (fun () -> p "a raised threshold keeps the scatter serial" (launches dx 1 (schedule opt)));
  let root = Context.auto () in
  let ctx, routine = Autotune.untuned_compile ~name:"cgb_untuned" root comp Ir.Indexing.Empty in
  Verdict.gated
    ~when_:(BI.binds_hardware_grid (Context.backend_facts ctx))
    ~on:(Context.backend_name ctx) "the untuned GPU launch maps the channels"
    (launches dx channels (Ll_test.reopened routine));
  let ctx = Context.run ctx routine in
  Context.sync ctx;
  (* Gather the terms that reach each unpadded input cell. *)
  let weight = Ll_test.operand ~b:[] ~o:[ channels ] ~i:[ 3; 3; channels ] weight in
  let padded =
    Ll_test.operand ~b:[]
      ~o:[ n + 2; n + 2; channels ]
      ~i:[]
      (fun i ->
        let h = i.(0) - 1 and w = i.(1) - 1 in
        if h >= 0 && h < n && w >= 0 && w < n then upstream [| 0; h; w; i.(2) |] else 0.)
  in
  let products =
    Ll_test.reduction_cells ~out:[| n; n; channels |] ~over:[| 3; 3; channels |] (fun o r ->
        padded [| o.(0) + 2 - r.(0); o.(1) + 2 - r.(1); r.(2) |]
        *. weight [| r.(2); r.(0); r.(1); o.(2) |])
  in
  p_all "all gradient partial sums fit f32" products
    ~f:(Ll_test.exact_partials ~sig_bits:Exact_sums.sig_bits);
  Exact_sums.check_sums "all input gradients equal the host sums" products
    (Exact_sums.get_stored_values ctx dx);
  Context.release ctx;
  Context.release root;
  let small, tiny = fixture 4 in
  let opt = Ll_test.captured_lowering ~name:"cgb_tiny" tiny in
  p "the same channel count with little work stays serial" (launches small 1 (schedule opt))
