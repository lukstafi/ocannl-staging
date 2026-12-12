(* gh-ocannl-2660: a routine log's source line above each store names the store whether or not [.ll]
   dumps are requested.

   The log prints a store's [debug] text as its [# ...] source line. That text used to be written by
   [Low_level.to_doc] as a side effect of printing, and [optimize] printed only for a requested
   [.ll] dump, so a logged run without dumps printed a bare [# ] above every store. [optimize] now
   annotates the stores in a stage of its own under the predicate the renderer logs under, and the
   printers are pure. The rule runs this with routine logging to freshly cleaned stream files on and
   [.ll] dumps off. The claims hold the same on every backend; the backend that ran is printed on
   stderr. *)

open Base
open Verdict.Claims
module LL = Ir.Low_level
module Tn = Ir.Tnode

let backend_name = String.lowercase (Utils.get_global_arg ~arg_name:"backend" ~default:"")
let n = 4

let render doc =
  let b = Buffer.create 256 in
  PPrint.ToBuffer.pretty 0.9 100 b doc;
  Buffer.contents b

let debug_of = function
  | LL.Set { debug; _ } | LL.Set_dynamic { debug; _ } | LL.Set_from_vec { debug; _ } -> Some debug
  | _ -> None

let stores llc =
  let found = ref [] in
  Ll_test.walk llc ~on_stmt:(fun s -> if Option.is_some (debug_of s) then found := s :: !found);
  List.rev !found

(* A [Staged_compilation] counting the calls of its callback. *)
let counting_staged () =
  let calls = ref 0 in
  ( calls,
    LL.Staged_compilation
      (fun () ->
        Int.incr calls;
        PPrint.empty) )

let () =
  Stdio.eprintf "routine_log_source_lines: backend %s (not part of the golden)\n%!" backend_name;
  p "the run logs its routines to stream files and requests no .ll dumps"
    (Utils.debug_log_from_routines ()
    && Utils.get_global_flag ~default:false ~arg_name:"debug_log_to_stream_files"
    && not Utils.settings.output_debug_files_in_build_directory);
  let mk = Ll_test.node_factory ~first_id:2660000 ~dims:[| n |] () in
  let a = mk "rlsl_a" and x = mk "rlsl_x" in
  List.iter [ a; x ] ~f:Ll_test.materialize;
  let i = Ll_test.sym () in
  let at = Ll_test.iter i in
  let value = Ll_test.add (Ll_test.get a [| at |]) (Ll_test.c 1.) in
  (* Both printers once wrote the code they printed: [to_doc] overwrote a store's [debug] text
     always, [to_doc_cstyle] where it was non-empty, and both registered the code names they minted
     and called [Staged_compilation] callbacks. Two nodes sharing a label mint disambiguated names;
     registering one sets the node's [code_name], which [Tn.debug_name] then shows. *)
  let twin_in = mk "rlsl_twin" and twin_out = mk "rlsl_twin" in
  let seeded = Ll_test.set ~debug:"seeded" twin_out [| at |] (Ll_test.get twin_in [| at |]) in
  let printed_calls, printed_staged = counting_staged () in
  let printed = Ll_test.seq printed_staged (Ll_test.loop_n i n seeded) in
  ignore (render (LL.to_doc () printed) : string);
  ignore (render (LL.to_doc_cstyle () printed) : string);
  p "printing a program leaves its stores' debug text as it was"
    (Option.equal String.equal (debug_of seeded) (Some "seeded"));
  p_none "printing a program registers a code name for neither twin" [ twin_in; twin_out ]
    ~f:(fun tn -> Option.is_some tn.Tn.code_name);
  p "printing a program calls no staged callback" (!printed_calls = 0);
  (* Forcing a node's storage precision settles it, after which [Tn.update_prec] refuses a change. A
     printer leaves a fresh node's precision open: [to_doc] reads it only under
     [output_prec_in_ll_files], [to_doc_cstyle] for every store's C syntax. *)
  let open_after_printing ~id ~label print =
    let tn =
      Tn.create (Tn.Default Ir.Ops.single) ~id ~label:[ label ]
        ~unpadded_dims:(lazy [| n |])
        ~padding:(lazy None)
        ()
    in
    print (Ll_test.loop_n i n (Ll_test.set_at tn at value));
    Result.is_ok (Result.try_with (fun () -> Tn.update_prec tn Ir.Ops.half))
  in
  p "printing a program in %cd syntax leaves its nodes' precision open"
    (open_after_printing ~id:2660101 ~label:"rlsl_open_cd" (fun llc ->
         Utils.with_stated_config
           [ ("output_prec_in_ll_files", "true") ]
           (fun () -> ignore (render (LL.to_doc () llc) : string))));
  p "printing a program in C syntax leaves its nodes' precision open"
    (open_after_printing ~id:2660102 ~label:"rlsl_open_c" (fun llc ->
         ignore (render (LL.to_doc_cstyle () llc) : string)));
  (* The emitted text of a [Staged_compilation] is its callback's output, called by the renderer;
     annotating the stores must not call it an extra time. *)
  let optimized_calls, optimized_staged = counting_staged () in
  ignore
    (Ll_test.optimize ~materialized:[ a; x ] ~name:"rlsl_staged"
       (Ll_test.seq optimized_staged (Ll_test.loop_n i n (Ll_test.set_at x at value)))
      : LL.optimized);
  p "optimizing under routine logging leaves a staged callback uncalled" (!optimized_calls = 0);
  let name = "rlsl_shift" in
  let o =
    Ll_test.optimize ~materialized:[ a; x ] ~name (Ll_test.loop_n i n (Ll_test.set_at x at value))
  in
  let av = [| 3.; -1.; 4.; 1. |] in
  let ctx, values =
    let ctx, _routine = Ll_test.run_routine ~name o ~seed:[ (a, av); (x, Ll_test.blank n) ] in
    (ctx, Context.get_values ctx x)
  in
  p_all2 "the logged routine computes its values" values
    (Array.map av ~f:(fun v -> v +. 1.))
    ~f:Float.equal;
  (* The stream files are named after the stream that ran the routine: [<backend>-<ordinal>-<id>].
     The rule cleans the log directory on startup, so they hold this run's lines alone. *)
  let dir = Utils.log_files_dir () in
  let stream_lines =
    Stdlib.Sys.readdir dir |> Array.to_list
    |> List.filter ~f:(fun file ->
        String.is_prefix file ~prefix:(Context.backend_name ctx ^ "-")
        && String.is_suffix file ~suffix:".log")
    |> List.concat_map ~f:(fun file ->
        Stdio.In_channel.read_lines (Stdlib.Filename.concat dir file))
  in
  (* A store's source line is [# <debug>]; a local's is [# local ...], which the stores' check
     leaves out. *)
  let sources =
    List.filter_map stream_lines ~f:(fun line ->
        Option.bind (String.chop_prefix line ~prefix:"#") ~f:(fun rest ->
            let rest = String.strip rest in
            if String.is_prefix rest ~prefix:"local " then None else Some rest))
  in
  (* The optimized routine keeps its one store, which runs once per iteration; its source line is
     the whole statement the dump prints for it. *)
  let statements =
    List.map (stores o.LL.llc) ~f:(fun store -> String.strip (render (LL.to_doc () store)))
  in
  p "the log prints one source line per iteration of the routine's one store"
    (List.length statements = 1 && List.length sources = n);
  p_all "every store's source line is the statement the optimized code's dump prints" sources
    ~f:(fun source -> List.mem statements source ~equal:String.equal)
