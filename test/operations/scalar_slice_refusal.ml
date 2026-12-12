open Base
open Ocannl.Operation.DSL_modules
open Verdict.Claims

(* A slice fetch needs a leading axis on its source, whether the source's dims are already forced or
   still lazy (gh-ocannl-2763). The lazy cases leave the source's dims unforced up to the slice's
   construction, so they reach the check through the source's open shape. *)

let batch_idx () = fst (Ir.Indexing.get_static_symbol ~static_range:1 Ir.Indexing.Empty)

let slice_of ?batch_dims ?input_dims ?output_dims ?input_axes ?output_axes sliced =
  Tensor.term
    ~fetch_op:(Slice { sliced; batch_idx = batch_idx () })
    ?batch_dims ?input_dims ?output_dims ?input_axes ?output_axes ~grad_spec:Prohibit_grad ()

let dims_lazy t = not (Lazy.is_val t.Tensor.value.Ir.Tnode.dims)
let refused case msg = Stdio.printf "%s: Shape_error: %s\n%!" case msg

let () =
  let forced =
    Tensor.term ~label:[ "forced_source" ] ~batch_dims:[] ~input_dims:[] ~output_dims:[]
      ~grad_spec:Prohibit_grad ()
  in
  ignore (Lazy.force forced.Tensor.value.Ir.Tnode.dims : int array);
  match slice_of forced.Tensor.value with
  | _ -> Verdict.fail "slicing a forced 0-D source unexpectedly succeeded"
  | exception Row.Shape_error (msg, _) -> refused "forced" msg

(* The source's rows are closed at construction while its dims stay lazy: refused when the slice is
   built. *)
let () =
  let source =
    Tensor.term ~label:[ "lazy_source" ] ~batch_dims:[] ~input_dims:[] ~output_dims:[]
      ~grad_spec:Prohibit_grad ()
  in
  match slice_of source.Tensor.value with
  | _ -> Verdict.fail "slicing a lazy 0-D source unexpectedly succeeded"
  | exception Row.Shape_error (msg, _) ->
      p "lazy: the source's dims were still unforced at the slice" (dims_lazy source);
      refused "lazy" msg

(* A gradient node has an id of its own but reads its dims from the value's open shape. *)
let () =
  let source =
    Tensor.term ~label:[ "grad_source" ] ~batch_dims:[] ~input_dims:[] ~output_dims:[]
      ~grad_spec:Require_grad ()
  in
  let grad = (Option.value_exn source.Tensor.diff).grad in
  match slice_of grad with
  | _ -> Verdict.fail "slicing a lazy 0-D gradient unexpectedly succeeded"
  | exception Row.Shape_error (msg, _) ->
      p "grad: the gradient's dims were still unforced at the slice"
        (not (Lazy.is_val grad.Ir.Tnode.dims));
      refused "grad" msg

(* A hand-made node sharing an open scalar's id is not that scalar: its own dims [2] decide, so the
   slice stands. *)
let () =
  let scalar =
    Tensor.term ~label:[ "id_owner" ] ~batch_dims:[] ~input_dims:[] ~output_dims:[]
      ~grad_spec:Prohibit_grad ()
  in
  let node =
    Ir.Tnode.create ~namespace:"scalar_slice_refusal" (Ir.Tnode.Default Ir.Ops.single)
      ~id:scalar.Tensor.value.Ir.Tnode.id ~label:[ "same_id_node" ]
      ~unpadded_dims:(lazy [| 2 |])
      ~padding:(lazy None)
      ()
  in
  let slice = slice_of ~batch_dims:[] ~input_dims:[] ~output_dims:[] node in
  p "same id: the node's dims were still unforced at the slice" (not (Lazy.is_val node.dims));
  let dims = Lazy.force slice.Tensor.value.Ir.Tnode.dims in
  Stdio.printf "same id: slice dims [%s]\n"
    (String.concat ~sep:"; " (Array.to_list (Array.map dims ~f:Int.to_string)))

(* A lazy source with a leading axis keeps slicing: the result drops that axis. *)
let () =
  let source =
    Tensor.term ~label:[ "ranked_source" ] ~batch_dims:[ 2 ] ~input_dims:[] ~output_dims:[ 3 ]
      ~grad_spec:Prohibit_grad ()
  in
  let slice = slice_of ~batch_dims:[] ~input_dims:[] ~output_dims:[ 3 ] source.Tensor.value in
  p "ranked: the source's dims were still unforced at the slice" (dims_lazy source);
  let dims = Lazy.force slice.Tensor.value.Ir.Tnode.dims in
  Stdio.printf "ranked: slice dims [%s]\n"
    (String.concat ~sep:"; " (Array.to_list (Array.map dims ~f:Int.to_string)))

(* A source with a leading axis and a slice leaving some of its rows unstated: where the source's
   split agrees with the rows the slice states, the unstated rows take the source's rows kind by
   kind, the leading axis dropped; where it does not, the solver places the axes the stated rows
   leave (gh-ocannl-2823). Checked by value: the slice becomes a view of its source, which a host
   read does not reach, so a materialized copy of it is read back; each launch must give the block
   of the materialized source its index selects, and the source's two blocks differ, so a launch
   reading the wrong block cannot pass. *)
let unspecified ?(force = false) ?stated_batch_dims ?stated_output_dims ?stated_input_dims case
    ~batch_dims ~output_dims ~input_dims =
  let source =
    Ocannl.Operation.range_of_shape
      ~label:[ case ^ "_source" ]
      ~batch_dims ~output_dims ~input_dims ()
  in
  if force then ignore (Lazy.force source.Tensor.value.Ir.Tnode.dims : int array);
  let idx, bindings = Ir.Indexing.get_static_symbol ~static_range:2 Ir.Indexing.Empty in
  let slice =
    Tensor.term
      ~label:[ case ^ "_slice" ]
      ~fetch_op:(Slice { sliced = source.Tensor.value; batch_idx = idx })
      ?batch_dims:stated_batch_dims ?output_dims:stated_output_dims ?input_dims:stated_input_dims
      ~grad_spec:Prohibit_grad ()
  in
  p
    (case ^ ": the source's dims were "
    ^ (if force then "forced" else "still unforced")
    ^ " at the slice")
    (Bool.equal force (not (dims_lazy source)));
  let dims = Lazy.force slice.Tensor.value.Ir.Tnode.dims in
  Stdio.printf "%s: slice dims [%s], shape %s\n" case
    (String.concat ~sep:"; " (Array.to_list (Array.map dims ~f:Int.to_string)))
    (Shape.to_string_hum slice.Tensor.shape);
  let ctx = Ocannl.Train.forward_once (Context.auto ()) source in
  let materialized = Context.get_values ctx source.Tensor.value in
  let len = Array.length materialized / 2 in
  let block k = Array.sub materialized ~pos:(k * len) ~len in
  p (case ^ ": the source's blocks differ") (not (Array.equal Float.equal (block 0) (block 1)));
  let copy = NTDSL.cast ~label:[ case ^ "_copy" ] slice () in
  let ctx, routine = Ocannl.Train.to_routine ctx bindings (Ocannl.Train.forward copy) in
  let bound = Ir.Indexing.find_exn routine.Context.bindings idx in
  List.iter [ 0; 1 ] ~f:(fun k ->
      bound := k;
      let ctx = Context.run ctx routine in
      p
        (Printf.sprintf "%s: the slice at %d is the source's block %d" case k k)
        (Array.equal Float.equal (Context.get_values ctx copy.Tensor.value) (block k)))

let () =
  unspecified "unspecified" ~batch_dims:[ 2 ] ~output_dims:[ 3 ] ~input_dims:[];
  unspecified "rank3" ~batch_dims:[ 2 ] ~output_dims:[ 3; 4 ] ~input_dims:[];
  unspecified "input_kept" ~batch_dims:[] ~output_dims:[ 2 ] ~input_dims:[ 3 ];
  unspecified "rank3_input_stated" ~stated_input_dims:[] ~batch_dims:[ 2 ] ~output_dims:[ 3; 4 ]
    ~input_dims:[];
  (* Stated rows splitting the tail differently from the source: the solver places what they
     leave. *)
  unspecified "rank3_split_differently" ~force:true ~stated_batch_dims:[] ~stated_output_dims:[ 3 ]
    ~batch_dims:[ 2 ] ~output_dims:[ 3; 4 ] ~input_dims:[];
  unspecified "input_kept_input_stated" ~stated_input_dims:[] ~batch_dims:[] ~output_dims:[ 2 ]
    ~input_dims:[ 3 ];
  (* The source's own split disagrees with the stated size; one placement of the tail agrees. *)
  unspecified "unique_placement" ~stated_output_dims:[ 4 ] ~batch_dims:[ 2 ] ~output_dims:[ 3 ]
    ~input_dims:[ 4 ]

(* A slice stating its shape is held to its source's sizes alone, whether the source's dims were
   forced before the slice or not: a default-basis axis slices a named one, and so does an axis
   naming the same basis. *)
let () =
  List.iter
    [ ("default", None); ("rgb", Some [ ("rgb", 3) ]) ]
    ~f:(fun (slice_basis, output_axes) ->
      List.iter
        [ ("lazy", false); ("forced", true) ]
        ~f:(fun (state, force) ->
          let source =
            Tensor.term ~label:[ "named_source" ] ~batch_dims:[ 2 ] ~input_dims:[]
              ~output_axes:[ ("rgb", 3) ]
              ~grad_spec:Prohibit_grad ()
          in
          if force then ignore (Lazy.force source.Tensor.value.Ir.Tnode.dims : int array);
          let output_dims = Option.some_if (Option.is_none output_axes) [ 3 ] in
          let slice =
            slice_of ~batch_dims:[] ~input_dims:[] ?output_dims ?output_axes source.Tensor.value
          in
          let dims = Lazy.force slice.Tensor.value.Ir.Tnode.dims in
          Stdio.printf "named, %s slice, %s source: slice dims [%s]\n" slice_basis state
            (String.concat ~sep:"; " (Array.to_list (Array.map dims ~f:Int.to_string)))))

(* A source whose tail is a symbolic extent of maximum 6, its dims forced: a slice stating [6] is
   judged by the extent's materialized size. *)
let () =
  let t_ref = Shape.get_variable_ref "t" and s_ref = Shape.get_variable_ref "s" in
  let operand =
    Tensor.term ~label:[ "sym_operand" ] ~batch_dims:[] ~input_dims:[] ~grad_spec:Prohibit_grad ()
  in
  let source =
    NTDSL.O.einsum1 ~label:[ "sym_source" ] ~capture_dims:[ t_ref; s_ref ] "ts => |->ts" operand
  in
  let sym, _ = Ir.Indexing.get_static_symbol ~static_range:6 Ir.Indexing.Empty in
  Shape.set_dim t_ref 2;
  Shape.set_sym_dim s_ref sym;
  let source_dims = Lazy.force source.Tensor.value.Ir.Tnode.dims in
  let slice = slice_of ~batch_dims:[] ~input_dims:[] ~output_dims:[ 6 ] source.Tensor.value in
  let dims = Lazy.force slice.Tensor.value.Ir.Tnode.dims in
  Stdio.printf "symbolic: source dims [%s], slice dims [%s]\n"
    (String.concat ~sep:"; " (Array.to_list (Array.map source_dims ~f:Int.to_string)))
    (String.concat ~sep:"; " (Array.to_list (Array.map dims ~f:Int.to_string)))

(* A source with closed rows whose tail axis is still unresolved, which a later einsum names [rgb]:
   a default-basis slice stating [3] binds no basis onto that axis, so the order of the slice and
   the naming does not decide the verdict; with no naming at all, the slice's [3] alone sizes it. *)
let () =
  List.iter [ "slice first"; "naming first"; "no naming" ] ~f:(fun order ->
      let t_ref = Shape.get_variable_ref "t" and s_ref = Shape.get_variable_ref "s" in
      let operand =
        Tensor.term ~label:[ "late_basis_operand" ] ~batch_dims:[] ~input_dims:[]
          ~grad_spec:Prohibit_grad ()
      in
      let source =
        NTDSL.O.einsum1 ~label:[ "late_basis_source" ] ~capture_dims:[ t_ref; s_ref ] "ts => |->ts"
          operand
      in
      Shape.set_dim t_ref 2;
      let partner =
        Tensor.term ~label:[ "rgb_partner" ] ~batch_dims:[] ~input_dims:[]
          ~output_axes:[ ("rows", 2); ("rgb", 3) ]
          ~grad_spec:Prohibit_grad ()
      in
      let name () = ignore (NTDSL.O.einsum "|->ts; |->ts => |->ts" source partner : Tensor.t) in
      let slice () =
        slice_of ~batch_dims:[] ~input_dims:[] ~output_dims:[ 3 ] source.Tensor.value
      in
      let slice =
        match order with
        | "slice first" ->
            let slice = slice () in
            name ();
            slice
        | "naming first" ->
            name ();
            slice ()
        | _ -> slice ()
      in
      let dims = Lazy.force slice.Tensor.value.Ir.Tnode.dims in
      let source_dims = Lazy.force source.Tensor.value.Ir.Tnode.dims in
      Stdio.printf "late basis, %s: source dims [%s], slice dims [%s]\n" order
        (String.concat ~sep:"; " (Array.to_list (Array.map source_dims ~f:Int.to_string)))
        (String.concat ~sep:"; " (Array.to_list (Array.map dims ~f:Int.to_string))))

(* A zero extent in a tail the stated rows split differently still reaches the row they leave open,
   and an axis stating it under its own basis keeps that basis. *)
let () =
  List.iter
    [ ("open input", None); ("rgb input", Some [ ("rgb", 0) ]) ]
    ~f:(fun (case, input_axes) ->
      let source =
        Tensor.term ~label:[ "zero_source" ] ~batch_dims:[ 2 ] ~output_dims:[ 0 ] ~input_dims:[]
          ~grad_spec:Prohibit_grad ()
      in
      ignore (Lazy.force source.Tensor.value.Ir.Tnode.dims : int array);
      let slice = slice_of ~batch_dims:[] ~output_dims:[] ?input_axes source.Tensor.value in
      let dims = Lazy.force slice.Tensor.value.Ir.Tnode.dims in
      Stdio.printf "zero extent, %s: slice dims [%s], shape %s\n" case
        (String.concat ~sep:"; " (Array.to_list (Array.map dims ~f:Int.to_string)))
        (Shape.to_string_hum slice.Tensor.shape))

(* A stated axis disagreeing with a size its source already knows is refused when the slice is
   built, however the stated rows split the tail and whichever rows they leave open: no placement of
   the tail agrees with them. A disagreement construction cannot see is refused at closure ([late]
   above). Both refusals taint the session. *)
let () =
  let mismatch ?batch_dims ?input_dims case ~output_dims =
    let source =
      Ocannl.Operation.range_of_shape ~label:[ "mismatch_source" ] ~batch_dims:[ 2 ]
        ~output_dims:[ 3; 4 ] ()
    in
    match slice_of ?batch_dims ?input_dims ~output_dims source.Tensor.value with
    | _ -> Verdict.fail (case ^ ": a mismatched slice was unexpectedly built")
    | exception Row.Shape_error (msg, _) ->
        refused (case ^ ", at construction") msg;
        Tensor.rewind_to_last_closure ()
  in
  mismatch "split differently" ~batch_dims:[] ~output_dims:[ 9 ] ~input_dims:[ 4 ];
  mismatch "split as the source's" ~batch_dims:[] ~output_dims:[ 9; 4 ] ~input_dims:[];
  mismatch "two rows open" ~output_dims:[ 9 ]

(* A source tail axis still unresolved when the slice is built: the one placement of the tail on the
   slice's stated rows relates it either way -- the source's later size reaches the slice, and a
   stated size reaches the source. A symbol supplied later is a known limit (ahrefs/ocannl#2847): no
   held size accepts one, so the setter refuses it. *)
let () =
  let late_source () =
    let t_ref = Shape.get_variable_ref "t" and s_ref = Shape.get_variable_ref "s" in
    let operand =
      Tensor.term ~label:[ "late_extent_operand" ] ~batch_dims:[] ~input_dims:[]
        ~grad_spec:Prohibit_grad ()
    in
    let source =
      NTDSL.O.einsum1 ~label:[ "late_extent_source" ] ~capture_dims:[ t_ref; s_ref ] "ts => |->ts"
        operand
    in
    Shape.set_dim t_ref 2;
    (source, s_ref)
  in
  let late_extent case f =
    match f () with
    | dims ->
        Stdio.printf "late extent, %s: slice dims [%s]\n" case
          (String.concat ~sep:"; " (Array.to_list (Array.map dims ~f:Int.to_string)))
    | exception Row.Shape_error (msg, _) ->
        refused ("late extent, " ^ case) msg;
        Tensor.rewind_to_last_closure ()
  in
  late_extent "source sized after the slice" (fun () ->
      let source, s_ref = late_source () in
      let slice = slice_of ~batch_dims:[] ~output_dims:[] source.Tensor.value in
      Shape.set_dim s_ref 4;
      Lazy.force slice.Tensor.value.Ir.Tnode.dims);
  late_extent "slice sizing an open-placed source axis" (fun () ->
      let source, _ = late_source () in
      let slice = slice_of ~input_dims:[ 3 ] source.Tensor.value in
      Lazy.force slice.Tensor.value.Ir.Tnode.dims);
  late_extent "symbol supplied after the slice (known limit)" (fun () ->
      let source, s_ref = late_source () in
      let slice = slice_of ~batch_dims:[] ~input_dims:[] ~output_dims:[ 6 ] source.Tensor.value in
      let sym, _ = Ir.Indexing.get_static_symbol ~static_range:6 Ir.Indexing.Empty in
      Shape.set_sym_dim s_ref sym;
      Lazy.force slice.Tensor.value.Ir.Tnode.dims)

(* A source tail axis that is an expression over an unresolved extent -- affine, or a concatenation
   -- takes a stated slice size as a held size, which settles the extent: the operand closes to [2;
   3]. *)
let () =
  List.iter
    [ ("affine", "s, i => |->s, 2*i"); ("concatenated", "s, i => |->s, 2^i^1") ]
    ~f:(fun (case, spec) ->
      let s_ref = Shape.get_variable_ref "s" in
      let operand =
        Tensor.term ~label:[ "composite_operand" ] ~batch_dims:[] ~input_dims:[]
          ~grad_spec:Prohibit_grad ()
      in
      let source =
        NTDSL.O.einsum1 ~label:[ "composite_source" ] ~capture_dims:[ s_ref ] spec operand
      in
      Shape.set_dim s_ref 2;
      let slice = slice_of ~batch_dims:[] ~input_dims:[] ~output_dims:[ 6 ] source.Tensor.value in
      let dims = Lazy.force slice.Tensor.value.Ir.Tnode.dims in
      let operand_dims = Lazy.force operand.Tensor.value.Ir.Tnode.dims in
      Stdio.printf "composite tail, %s: operand dims [%s], slice dims [%s]\n" case
        (String.concat ~sep:"; " (Array.to_list (Array.map operand_dims ~f:Int.to_string)))
        (String.concat ~sep:"; " (Array.to_list (Array.map dims ~f:Int.to_string))))

(* Known limit (ahrefs/ocannl#2847): a held size on a composite source axis with a named-basis
   component sizes the open component under the default basis, which conflicts with the named one,
   so these are refused rather than inferred. *)
let () =
  let composite_limit case f =
    match f () with
    | (dims : int array) ->
        Stdio.printf "composite basis limit, %s: slice dims [%s]\n" case
          (String.concat ~sep:"; " (Array.to_list (Array.map dims ~f:Int.to_string)))
    | exception Row.Shape_error (msg, _) ->
        refused ("composite basis limit, " ^ case) msg;
        Tensor.rewind_to_last_closure ()
  in
  let operand ?output_axes label =
    Tensor.term ~label:[ label ] ~batch_dims:[] ~input_dims:[] ?output_axes ~grad_spec:Prohibit_grad
      ()
  in
  composite_limit "concatenation" (fun () ->
      let s_ref = Shape.get_variable_ref "s" in
      let named = operand ~output_axes:[ ("s", 2); ("rgb", 2) ] "named_part" in
      let open_part = operand "open_part" in
      let source =
        NTDSL.O.concat ~label:[ "concat_source" ] ~capture_dims:[ s_ref ] "s, a; s, i => |->s, a^i"
          [| named; open_part |]
      in
      let slice = slice_of ~batch_dims:[] ~input_dims:[] ~output_dims:[ 6 ] source.Tensor.value in
      Lazy.force slice.Tensor.value.Ir.Tnode.dims);
  composite_limit "valid window" (fun () ->
      let s_ref = Shape.get_variable_ref "s" in
      let input = operand "window_input" in
      let kernel = operand ~output_axes:[ ("rgb", 3) ] "window_kernel" in
      let source =
        NTDSL.O.einsum ~label:[ "window_source" ] ~capture_dims:[ s_ref ] "s, i; k => |->s, i<+k"
          input kernel
      in
      Shape.set_dim s_ref 2;
      let slice = slice_of ~batch_dims:[] ~input_dims:[] ~output_dims:[ 6 ] source.Tensor.value in
      Lazy.force slice.Tensor.value.Ir.Tnode.dims)

(* A padded hand-made node no frontend shape describes, its dims forced only after the slice is
   built: the closure judges the slice by the node's sizes without the padding, [2; 3], not by its
   padded dims [2; 5]. *)
let () =
  let node =
    Ir.Tnode.create ~namespace:"scalar_slice_refusal" (Ir.Tnode.Default Ir.Ops.single) ~id:900_001
      ~label:[ "padded_node" ]
      ~unpadded_dims:(lazy [| 2; 3 |])
      ~padding:(lazy (Some ([| { left = 0; right = 0 }; { left = 1; right = 1 } |], 0.)))
      ()
  in
  let slice = slice_of ~batch_dims:[] ~input_dims:[] ~output_dims:[ 3 ] node in
  let padded = Lazy.force node.Ir.Tnode.dims in
  let dims = Lazy.force slice.Tensor.value.Ir.Tnode.dims in
  Stdio.printf "padded: node dims [%s], slice dims [%s]\n"
    (String.concat ~sep:"; " (Array.to_list (Array.map padded ~f:Int.to_string)))
    (String.concat ~sep:"; " (Array.to_list (Array.map dims ~f:Int.to_string)))

(* The source's rank is still open when the slice is built, so only the closure relates them: a
   slice stating axes its source does not have past the leading one is refused there
   (gh-ocannl-2823). The rewind clears the failed closure's taint for the cases below. *)
let () =
  let source = Tensor.term ~label:[ "late_source" ] ~batch_dims:[ 2 ] ~grad_spec:Prohibit_grad () in
  let slice = slice_of ~batch_dims:[] ~input_dims:[] ~output_dims:[ 3 ] source.Tensor.value in
  p "late: the source's dims were still unforced at the slice" (dims_lazy source);
  match Lazy.force slice.Tensor.value.Ir.Tnode.dims with
  | _ -> Verdict.fail "a slice stating axes its closed source lacks unexpectedly closed"
  | exception Row.Shape_error (msg, _) ->
      refused "late" msg;
      Tensor.rewind_to_last_closure ()

(* A closure commits the source's shape without forcing its node's dims: the committed rows
   decide. *)
let () =
  let source =
    Tensor.term ~label:[ "closed_source" ] ~batch_dims:[] ~input_dims:[] ~output_dims:[]
      ~grad_spec:Prohibit_grad ()
  in
  ignore (Shape.to_dims source.Tensor.shape : int array);
  match slice_of source.Tensor.value with
  | _ -> Verdict.fail "slicing a closed 0-D source with lazy dims unexpectedly succeeded"
  | exception Row.Shape_error (msg, _) ->
      p "closed: the source's dims were still unforced at the slice" (dims_lazy source);
      refused "closed" msg

(* The source's rank is still open when the slice is built and closes to 0-D: refused by the closure
   that settles it. Last, since a failed closure taints the session. *)
let () =
  let source = Tensor.term ~label:[ "open_source" ] ~grad_spec:Prohibit_grad () in
  let slice = slice_of source.Tensor.value in
  p "closure: the source's dims were still unforced at the slice" (dims_lazy source);
  match Lazy.force slice.Tensor.value.Ir.Tnode.dims with
  | _ -> Verdict.fail "a slice over a source closing to 0-D unexpectedly closed"
  | exception Row.Shape_error (msg, _) -> refused "closure" msg
