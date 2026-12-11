(* The CPU matmul family refutes every Grid shape exactly when the configuration renders Grid loops
   serially ([Sketch_families.cpu_grid_rendering_disabled]), reading the setting through the
   renderer's own parse ([Cc_backend.explicit_parallel_grid]): [cc_parallel_grid=false], which the
   renderer takes as [none], refutes them, and an explicit pool mode with several chunks leaves them
   in the tree.

   The refutation is a lazy, so each configuration runs in a fresh child of this executable, the
   setting on its command line (docs/agent-notes/build-and-test.md, process-lifetime settings). The
   child lowers the 64x64x64 f32 matmul of [sketch_family_tree], whose CPU tree has Grid leaves
   under the defaults, and prints how many leaves are Grid shapes and whether any branch carries the
   serial-rendering witness. *)

open Base
open Ocannl
open Ocannl.Operation.DSL_modules
open Verdict.Claims
module Sspace = Ir.Schedule_space

let child_flag = "--grid-refutation-child"
let witness_prefix = "cc_parallel_grid=none:"

let cpu_limits =
  {
    Ir.Backend_intf.no_hardware_limits with
    simd_vector = { Ir.Vector_file.bytes = 32; registers = 16 };
  }

let child () =
  let nn = 64 in
  let av =
    NTDSL.init ~mutable_:true ~l:"av" ~prec:Ir.Ops.single ~o:[ nn; nn ]
      ~f:(Ll_test.cycle ~dims:[| nn; nn |] ~modulus:13 ~offset:(-6.) ~stride:0.25)
      ()
  in
  let bvv =
    Array.init (nn * nn)
      ~f:(Ll_test.cycle_flat ~dims:[| nn; nn |] ~modulus:17 ~offset:(-8.) ~stride:0.125)
  in
  let bv = TDSL.ndarray bvv ~label:[ "bv" ] ~output_dims:[ nn; nn ] () in
  let%op mm = av +* "ik;kj=>ij" bv in
  let captured = ref None in
  let _ctx, _routine =
    Context.compile
      ~lowered_transform:(fun opt ->
        captured := Some opt;
        [ opt ])
      (Context.cpu ()) (Train.forward mm) Ir.Indexing.Empty
  in
  let opt = Option.value_exn ~here:[%here] !captured in
  match Autotune.matmul_sketch_tree ~is_gpu:false ~is_cpu:true ~limits:cpu_limits opt with
  | None -> Stdio.printf "no site\n"
  | Some tree ->
      let grid_leaves = List.count (Sspace.leaves tree) ~f:(fun p -> p.Autotune.sk_grid) in
      let witnessed =
        List.exists
          (Sspace.refutations tree @ Sspace.exclusions tree)
          ~f:(fun (_, w) -> String.is_prefix w ~prefix:witness_prefix)
      in
      Stdio.printf "%d %s\n" grid_leaves (if witnessed then "witnessed" else "unwitnessed")

(* The child's two readings, or [None] when it printed something else. *)
let run_child settings =
  let ((_, out, _) as result) = Fresh_process.run (child_flag :: settings) in
  match String.split (String.strip out) ~on:' ' with
  | [ leaves; (("witnessed" | "unwitnessed") as witness) ]
    when Option.is_some (Int.of_string_opt leaves) ->
      Some (Int.of_string leaves, String.equal witness "witnessed")
  | _ ->
      Fresh_process.report ~label:"cpu_grid_refutation child" result;
      None

let parent () =
  p "cc_parallel_grid=false refutes every Grid shape, with the serial-rendering witness"
    (match run_child [ "--ocannl_cc_parallel_grid=false" ] with
    | Some (leaves, witnessed) -> leaves = 0 && witnessed
    | None -> false);
  (* The pool mode this host renders under [auto]; a host with none cannot state an explicit one. *)
  let mode =
    List.Assoc.find (Context.Cc_backend.host_capabilities ()) "parallel_grid" ~equal:String.equal
  in
  let pooled = Option.value_map mode ~default:false ~f:(fun m -> not (String.equal m "none")) in
  in_leg ~leg:(Verdict.leg ~when_:pooled ~on:"a host with no parallel-Grid runtime" ())
    "an explicit pool mode with 4 chunks leaves Grid shapes in the tree, unwitnessed" (fun label ->
      p label
        (match
           run_child
             [
               "--ocannl_cc_parallel_grid=" ^ Option.value_exn ~here:[%here] mode;
               "--ocannl_cc_parallel_chunks=4";
             ]
         with
        | Some (leaves, witnessed) -> leaves > 0 && not witnessed
        | None -> false))

let () = if Array.mem (Sys.get_argv ()) child_flag ~equal:String.equal then child () else parent ()
