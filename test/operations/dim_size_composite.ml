open Base
open Ocannl.Operation.DSL_modules
open Verdict.Claims

let origin : Row.constraint_origin list = []
let plain d = Row.get_default_dim ~d ()
let rgb d = Row.get_dim ~d ~basis:"rgb" ()
let xyz d = Row.get_dim ~d ~basis:"xyz" ()
let top_1 () = Row.get_dim ~d:1 ~basis:"bcast_if_1" ()
let empty_top () = Row.get_dim ~d:0 ~basis:"bcast_if_1" ()
let eq d1 d2 = Row.Dim_eq { d1; d2; origin }
let bound res_dim v = Row.Dim_ineq { res = res_dim; opnd = Row.Var v; from_ = Sexp.List []; origin }
let dim_size dim size = Row.Dim_size { dim; size; fallback = Row.Fallback_default; origin }
let stride_dim stride over = Row.Affine { stride; over; conv = None; stride_offset = 0 }

let valid_window ?(stride = 1) ?(dilation = 1) ~kernel over =
  Row.Affine
    { stride; over; conv = Some { dilation; kernel; use_padding = false }; stride_offset = 0 }

let run_stages ineqs =
  let stages = [ Row.Stage1; Stage2; Stage3; Stage4; Stage5; Stage6a; Stage6b; Stage7 ] in
  List.fold stages ~init:(ineqs, Row.empty_env) ~f:(fun (ineqs, env) stage ->
      Row.solve_inequalities ~stage ineqs env)

let run_incremental batches =
  let pending, env =
    List.fold batches ~init:([], Row.empty_env) ~f:(fun (pending, env) batch ->
        Row.solve_inequalities ~stage:Row.Stage1 (pending @ batch) env)
  in
  List.fold [ Row.Stage2; Stage3; Stage4; Stage5; Stage6a; Stage6b; Stage7 ] ~init:(pending, env)
    ~f:(fun (ineqs, env) stage -> Row.solve_inequalities ~stage ineqs env)

let dim_str env v =
  match Row.get_dim_from_env env v with
  | Some (Row.Dim { d; basis; _ }) -> Printf.sprintf "%d_%s" d basis
  | Some other -> Row.dim_to_string Row.Axis_size other
  | None -> "<unsolved>"

let has_dim env v expected = String.equal (dim_str env v) expected
let no_pending = function [] -> true | _ :: _ -> false

let has_axis env axis expected =
  let tot = Row.get_var ~name:"tot" () in
  let pending, env' = Row.solve_inequalities ~stage:Row.Stage2 [ eq (Row.Var tot) axis ] env in
  no_pending pending && has_dim env' tot expected

let check_refused label ~substring ~op1 ~op2 f =
  let ok =
    try
      f ();
      false
    with Row.Shape_error (msg, trace) ->
      let full = Shape.error_to_string_hum msg trace in
      let has_sub = String.is_substring msg ~substring && String.is_substring full ~substring in
      let has_operands =
        List.exists trace ~f:(function
          | Row.Dim_mismatch dims ->
              let rendered = List.map dims ~f:(Row.dim_to_string Row.Axis_size) in
              let rec distinct_pair = function
                | [] -> false
                | x :: xs ->
                    let x1 = String.is_substring x ~substring:op1
                    and x2 = String.is_substring x ~substring:op2 in
                    List.exists xs ~f:(fun y ->
                        (x1 && String.is_substring y ~substring:op2)
                        || (x2 && String.is_substring y ~substring:op1))
                    || distinct_pair xs
              in
              distinct_pair rendered
          | _ -> false)
      in
      if not (has_sub && has_operands) then
        Stdio.eprintf "(not part of the golden) unexpected refusal for %s: %s\n%!" label full;
      has_sub && has_operands
  in
  p label ok

(* --- 1. Master-solved regression pins (must match origin/master identically) --- *)
let () =
  Verdict.case "Master-solved regression pins" (fun () ->
      (* Size-1 window/stride settling with a 4_default bound -> 1_(bcast_if_1). *)
      let check_size1_top label mk =
        let i = Row.get_var ~name:"i" () in
        let pending, env = run_stages [ bound (plain 4) i; mk (Row.Var i) ] in
        p
          (label ^ " with 4_default ⊑ i settles to 1_(bcast_if_1)")
          (no_pending pending && has_dim env i "1_bcast_if_1")
      in
      check_size1_top "2*i = 2" (fun v -> dim_size (stride_dim 2 v) 2);
      check_size1_top "2*Concat[i] = 2" (fun v -> dim_size (stride_dim 2 (Row.Concat [ v ])) 2);
      check_size1_top "2*(0_default^i) = 2" (fun v ->
          dim_size (stride_dim 2 (Row.Concat [ plain 0; v ])) 2);
      check_size1_top "2*(0_(bcast_if_1)^i) = 2" (fun v ->
          dim_size (stride_dim 2 (Row.Concat [ empty_top (); v ])) 2);
      check_size1_top "i<+3_default = 3" (fun v -> dim_size (valid_window ~kernel:(plain 3) v) 3);
      check_size1_top "4_default<+k = 4" (fun v -> dim_size (valid_window ~kernel:v (plain 4)) 4);
      check_size1_top "2*4_default<+k = 7" (fun v ->
          dim_size (valid_window ~stride:2 ~kernel:v (plain 4)) 7);

      (* Confirm-3 master counterexample 1: competing size-one bounds under a stride. *)
      let x = Row.get_var ~name:"x" ()
      and k = Row.get_var ~name:"k" ()
      and j = Row.get_var ~name:"j" () in
      let pending, env =
        run_stages
          [
            eq (Row.Var x) (valid_window ~kernel:(Row.Var k) (plain 4));
            eq (Row.Var x) (valid_window ~kernel:(Row.Var j) (plain 4));
            bound (rgb 1) k;
            bound (xyz 1) j;
            dim_size (stride_dim 2 (Row.Var x)) 8;
          ]
      in
      p "competing bounds x=4<+k, x=4<+j, 1_rgb⊑k, 1_xyz⊑j, 2*x=8: x=4_default, k=j=1_bcast_if_1"
        (no_pending pending && has_dim env x "4_default" && has_dim env k "1_bcast_if_1"
       && has_dim env j "1_bcast_if_1");

      (* Confirm-3 master counterexample 2: 2*Concat[x] = 2 with x = 1_(bcast_if_1)<+k keeps
         origin/master's refusal. *)
      check_refused "2*Concat[x] = 2 with x = 1_(bcast_if_1)<+k keeps master refusal"
        ~substring:"convolution: conflicting dimension bases" ~op1:"1" ~op2:"k" (fun () ->
          let x = Row.get_var ~name:"x" () and k = Row.get_var ~name:"k" () in
          ignore
            (run_stages
               [
                 eq (Row.Var x) (valid_window ~kernel:(Row.Var k) (top_1 ()));
                 dim_size (stride_dim 2 (Row.Concat [ Row.Var x ])) 2;
               ]
              : _ * _));

      (* Confirm-3 master counterexample 3: indirect closing behind a default valid window. *)
      let row_of_v v =
        {
          Row.dims = [ Row.Var v ];
          bcast = Row.Broadcastable;
          beg_dims = [];
          prov = Row.empty_provenance;
        }
      in
      let x = Row.get_var ~name:"x" ()
      and i = Row.get_var ~name:"i" ()
      and k = Row.get_var ~name:"k" () in
      let pending, env =
        run_stages
          [
            eq (Row.Var x) (valid_window ~kernel:(Row.Var k) (Row.Var i));
            dim_size (valid_window ~kernel:(plain 3) (Row.Var x)) 8;
            Row.Shape_row (row_of_v k, origin);
            Row.Shape_row (row_of_v i, origin);
          ]
      in
      p "indirect closing x=i<+k, x<+3_default=8: x=6_default, i=1_bcast_if_1, k=6_default"
        (no_pending pending && has_dim env x "6_default" && has_dim env i "1_bcast_if_1"
       && has_dim env k "6_default");

      (* Empty valid-window refusals (origin/master rejects both). *)
      check_refused "empty valid window 0_default<+3_default = 2 refused"
        ~substring:"incompatible stride" ~op1:"conv(0+3)" ~op2:"2" (fun () ->
          ignore (run_stages [ dim_size (valid_window ~kernel:(plain 3) (plain 0)) 2 ] : _ * _));
      check_refused "empty identity valid window 0_default<+1_default = 0 refused"
        ~substring:"incompatible stride" ~op1:"conv(0+1)" ~op2:"0" (fun () ->
          ignore (run_stages [ dim_size (valid_window ~kernel:(plain 1) (plain 0)) 0 ] : _ * _));

      (* Cyclic pending windows terminate without stack overflow or divergence. *)
      let x = Row.get_var ~name:"x" () in
      let pending, env =
        run_stages
          [
            eq (Row.Var x) (valid_window ~kernel:(Row.Concat [ Row.Var x; plain 0 ]) (plain 1));
            dim_size (Row.Var x) 6;
          ]
      in
      p "cyclic x = 1_default<+(x^0_default), Dim_size x 6: x = 6_default"
        (no_pending pending && has_dim env x "6_default");

      let x = Row.get_var ~name:"x" () in
      let pending, env =
        run_stages
          [
            eq (Row.Var x) (valid_window ~kernel:(Row.Concat [ Row.Var x ]) (plain 1));
            dim_size (Row.Var x) 6;
          ]
      in
      p "cyclic x = 1_default<+Concat[x], Dim_size x 6: x = 6_default"
        (no_pending pending && has_dim env x "6_default");

      check_refused
        "inconsistent cyclic x = 1_default<+(1_default^x), Dim_size (1_default^x) 100000"
        ~substring:"mismatch" ~op1:"99999" ~op2:"100000" (fun () ->
          let x = Row.get_var ~name:"x" () in
          ignore
            (run_stages
               [
                 eq (Row.Var x) (valid_window ~kernel:(Row.Concat [ plain 1; Row.Var x ]) (plain 1));
                 dim_size (Row.Concat [ plain 1; Row.Var x ]) 100000;
               ]
              : _ * _));

      let x = Row.get_var ~name:"x" () and y = Row.get_var ~name:"y" () in
      let pending, env =
        run_stages
          [
            eq (Row.Var x) (valid_window ~kernel:(Row.Concat [ Row.Var y; plain 0 ]) (plain 1));
            eq (Row.Var y) (valid_window ~kernel:(Row.Concat [ Row.Var x; plain 0 ]) (plain 1));
            dim_size (Row.Var x) 6;
            dim_size (Row.Var y) 6;
          ]
      in
      p "mutual cyclic x, y with Dim_size 6: x = 6_default, y = 6_default"
        (no_pending pending && has_dim env x "6_default" && has_dim env y "6_default"))

(* --- 2. Additive in-scope pins: single-open named-basis Concat and valid-window Affine --- *)
let () =
  Verdict.case "Additive single-open named-basis Concat and valid-window Affine" (fun () ->
      (* Concat: 2_rgb^i = 6 (both component orders, batched and two-batch Stage1 incremental in
         both arrival orders). *)
      List.iter
        [ ("2_rgb^i", fun a v -> Row.Concat [ a; v ]); ("i^2_rgb", fun a v -> Row.Concat [ v; a ]) ]
        ~f:(fun (name, mk) ->
          let i = Row.get_var ~name:"i" () in
          let axis = mk (rgb 2) (Row.Var i) in
          let pending_b, env_b = run_stages [ dim_size axis 6 ] in
          let a1 = Row.get_var ~name:"a" () and i1 = Row.get_var ~name:"i" () in
          let ax1 = mk (Row.Var a1) (Row.Var i1) in
          let pending_i1, env_i1 =
            run_incremental [ [ dim_size ax1 6 ]; [ eq (Row.Var a1) (rgb 2) ] ]
          in
          let a2 = Row.get_var ~name:"a" () and i2 = Row.get_var ~name:"i" () in
          let ax2 = mk (Row.Var a2) (Row.Var i2) in
          let pending_i2, env_i2 =
            run_incremental [ [ eq (Row.Var a2) (rgb 2) ]; [ dim_size ax2 6 ] ]
          in
          p
            (name ^ " = 6: i = 4_default, axis = 6_rgb (batched + incremental both orders)")
            (no_pending pending_b && has_dim env_b i "4_default" && has_axis env_b axis "6_rgb"
           && no_pending pending_i1 && has_dim env_i1 i1 "4_default" && has_axis env_i1 ax1 "6_rgb"
           && no_pending pending_i2 && has_dim env_i2 i2 "4_default" && has_axis env_i2 ax2 "6_rgb"
            ));

      (* Mixed solved components: 2_rgb^1_default^i = 6 -> i = 3_default, axis = 6_rgb. *)
      let i = Row.get_var ~name:"i" () in
      let axis = Row.Concat [ rgb 2; plain 1; Row.Var i ] in
      let pending, env = run_stages [ dim_size axis 6 ] in
      p "2_rgb^1_default^i = 6: i = 3_default, axis = 6_rgb"
        (no_pending pending && has_dim env i "3_default" && has_axis env axis "6_rgb");

      (* Size-1 residual: 5_rgb^i = 6 -> i = 1_default, axis = 6_rgb. *)
      let i = Row.get_var ~name:"i" () in
      let axis = Row.Concat [ rgb 5; Row.Var i ] in
      let pending, env = run_stages [ dim_size axis 6 ] in
      p "5_rgb^i = 6: i = 1_default, axis = 6_rgb"
        (no_pending pending && has_dim env i "1_default" && has_axis env axis "6_rgb");

      (* Valid window with named kernel: i<+3_rgb = 6 -> i = 4_default, axis = 6_rgb. *)
      let i = Row.get_var ~name:"i" () in
      let axis = valid_window ~kernel:(rgb 3) (Row.Var i) in
      let pending_b, env_b = run_stages [ dim_size axis 6 ] in
      let k1 = Row.get_var ~name:"k" () and i1 = Row.get_var ~name:"i" () in
      let ax1 = valid_window ~kernel:(Row.Var k1) (Row.Var i1) in
      let pending_i1, env_i1 =
        run_incremental [ [ dim_size ax1 6 ]; [ eq (Row.Var k1) (rgb 3) ] ]
      in
      let k2 = Row.get_var ~name:"k" () and i2 = Row.get_var ~name:"i" () in
      let ax2 = valid_window ~kernel:(Row.Var k2) (Row.Var i2) in
      let pending_i2, env_i2 =
        run_incremental [ [ eq (Row.Var k2) (rgb 3) ]; [ dim_size ax2 6 ] ]
      in
      p "i<+3_rgb = 6: i = 4_default, axis = 6_rgb (batched + incremental both orders)"
        (no_pending pending_b && has_dim env_b i "4_default" && has_axis env_b axis "6_rgb"
       && no_pending pending_i1 && has_dim env_i1 i1 "4_default" && has_axis env_i1 ax1 "6_rgb"
       && no_pending pending_i2 && has_dim env_i2 i2 "4_default" && has_axis env_i2 ax2 "6_rgb");

      (* Strided + dilated valid window with named kernel: 2*i<+2*3_rgb = 9 -> i = 3_default. *)
      let i = Row.get_var ~name:"i" () in
      let axis = valid_window ~stride:2 ~dilation:2 ~kernel:(rgb 3) (Row.Var i) in
      let pending, env = run_stages [ dim_size axis 9 ] in
      p "2*i<+2*3_rgb = 9: i = 3_default, axis = 9_rgb"
        (no_pending pending && has_dim env i "3_default" && has_axis env axis "9_rgb");

      (* Size-1 output under named kernel: i<+3_rgb = 3 -> i = 1_default, axis = 3_rgb. *)
      let i = Row.get_var ~name:"i" () in
      let axis = valid_window ~kernel:(rgb 3) (Row.Var i) in
      let pending, env = run_stages [ dim_size axis 3 ] in
      p "i<+3_rgb = 3: i = 1_default, axis = 3_rgb"
        (no_pending pending && has_dim env i "1_default" && has_axis env axis "3_rgb");

      (* Valid window with named output and open kernel: 4_rgb<+k = 6 -> k = 3_default, axis =
         6_rgb. *)
      let k = Row.get_var ~name:"k" () in
      let axis = valid_window ~kernel:(Row.Var k) (rgb 4) in
      let pending_b, env_b = run_stages [ dim_size axis 6 ] in
      let s1 = Row.get_var ~name:"s" () and k1 = Row.get_var ~name:"k" () in
      let ax1 = valid_window ~kernel:(Row.Var k1) (Row.Var s1) in
      let pending_i1, env_i1 =
        run_incremental [ [ dim_size ax1 6 ]; [ eq (Row.Var s1) (rgb 4) ] ]
      in
      let s2 = Row.get_var ~name:"s" () and k2 = Row.get_var ~name:"k" () in
      let ax2 = valid_window ~kernel:(Row.Var k2) (Row.Var s2) in
      let pending_i2, env_i2 =
        run_incremental [ [ eq (Row.Var s2) (rgb 4) ]; [ dim_size ax2 6 ] ]
      in
      p "4_rgb<+k = 6: k = 3_default, axis = 6_rgb (batched + incremental both orders)"
        (no_pending pending_b && has_dim env_b k "3_default" && has_axis env_b axis "6_rgb"
       && no_pending pending_i1 && has_dim env_i1 k1 "3_default" && has_axis env_i1 ax1 "6_rgb"
       && no_pending pending_i2 && has_dim env_i2 k2 "3_default" && has_axis env_i2 ax2 "6_rgb");

      (* Strided + dilated valid window with named output: 2*3_rgb<+2*k = 9 -> k = 3_default. *)
      let k = Row.get_var ~name:"k" () in
      let axis = valid_window ~stride:2 ~dilation:2 ~kernel:(Row.Var k) (rgb 3) in
      let pending, env = run_stages [ dim_size axis 9 ] in
      p "2*3_rgb<+2*k = 9: k = 3_default, axis = 9_rgb"
        (no_pending pending && has_dim env k "3_default" && has_axis env axis "9_rgb");

      (* Size-1 kernel under named output: 4_rgb<+k = 4 -> k = 1_default, axis = 4_rgb. *)
      let k = Row.get_var ~name:"k" () in
      let axis = valid_window ~kernel:(Row.Var k) (rgb 4) in
      let pending, env = run_stages [ dim_size axis 4 ] in
      p "4_rgb<+k = 4: k = 1_default, axis = 4_rgb"
        (no_pending pending && has_dim env k "1_default" && has_axis env axis "4_rgb");

      (* Independent compatible equations in either order. *)
      List.iter
        [ ("size first", true); ("eq first", false) ]
        ~f:(fun (ord, size_first) ->
          let check_pair label mk_axis target expected_v =
            let v = Row.get_var ~name:"v" () in
            let axis = mk_axis (Row.Var v) in
            let cs =
              if size_first then [ dim_size axis 6; eq (Row.Var v) target ]
              else [ eq (Row.Var v) target; dim_size axis 6 ]
            in
            let pending, env = run_stages cs in
            p
              (label ^ " (" ^ ord ^ "): v = " ^ expected_v ^ ", axis = 6_rgb")
              (no_pending pending && has_dim env v expected_v && has_axis env axis "6_rgb")
          in
          check_pair "2_rgb^i = 6 with i = 4_default"
            (fun v -> Row.Concat [ rgb 2; v ])
            (plain 4) "4_default";
          check_pair "2_rgb^i = 6 with i = 4_rgb" (fun v -> Row.Concat [ rgb 2; v ]) (rgb 4) "4_rgb";
          check_pair "i<+3_rgb = 6 with i = 4_default"
            (fun v -> valid_window ~kernel:(rgb 3) v)
            (plain 4) "4_default";
          check_pair "i<+3_rgb = 6 with i = 4_rgb"
            (fun v -> valid_window ~kernel:(rgb 3) v)
            (rgb 4) "4_rgb";
          check_pair "4_rgb<+k = 6 with k = 3_default"
            (fun v -> valid_window ~kernel:v (rgb 4))
            (plain 3) "3_default";
          check_pair "4_rgb<+k = 6 with k = 3_rgb"
            (fun v -> valid_window ~kernel:v (rgb 4))
            (rgb 3) "3_rgb"))

(* --- 3. Negative controls and out-of-boundary refusals --- *)
let () =
  Verdict.case "Negative controls and out-of-boundary refusals" (fun () ->
      (* Nonpositive inferred kernels rejected locally in named_composite_size (leaving master's
         strict refusal on named axes without altering kernel_size_of_span). *)
      check_refused "nonpositive kernel 4_rgb<+k = 3 (span=0) refused"
        ~substring:"convolution: conflicting dimension bases" ~op1:"rgb=4" ~op2:"3" (fun () ->
          let k = Row.get_var ~name:"k" () in
          ignore (run_stages [ dim_size (valid_window ~kernel:(Row.Var k) (rgb 4)) 3 ] : _ * _));
      check_refused "negative kernel 4_rgb<+k = 2 (span=-1) refused"
        ~substring:"numerically inconsistent" ~op1:"rgb=4" ~op2:"2" (fun () ->
          let k = Row.get_var ~name:"k" () in
          ignore (run_stages [ dim_size (valid_window ~kernel:(Row.Var k) (rgb 4)) 2 ] : _ * _));

      (* Confirm-5 controls: when the candidate variable also appears in another held Dim_size (such
         as an open-kernel window x<+k = 3 or 4), the fallback stays off and keeps origin/master's
         refusal in both arrival orders. *)
      List.iter [ 3; 4 ] ~f:(fun target ->
          List.iter
            [ ("named first", true); ("window first", false) ]
            ~f:(fun (ord, named_first) ->
              check_refused
                (Printf.sprintf "shared held size 2_rgb^x = 7 and x<+k = %d (%s) refused" target ord)
                ~substring:"concat: conflicting dimension bases" ~op1:"rgb=2" ~op2:"7" (fun () ->
                  let x = Row.get_var ~name:"x" () and k = Row.get_var ~name:"k" () in
                  let c_named = dim_size (Row.Concat [ rgb 2; Row.Var x ]) 7
                  and c_win = dim_size (valid_window ~kernel:(Row.Var k) (Row.Var x)) target in
                  let cs = if named_first then [ c_named; c_win ] else [ c_win; c_named ] in
                  ignore (run_stages cs : _ * _));
              check_refused
                (Printf.sprintf "shared held size 4_rgb<+x = 8 and x<+k = %d (%s) refused" target
                   ord) ~substring:"convolution: conflicting dimension bases" ~op1:"rgb=4" ~op2:"8"
                (fun () ->
                  let x = Row.get_var ~name:"x" () and k = Row.get_var ~name:"k" () in
                  let c_named = dim_size (valid_window ~kernel:(Row.Var x) (rgb 4)) 8
                  and c_win = dim_size (valid_window ~kernel:(Row.Var k) (Row.Var x)) target in
                  let cs = if named_first then [ c_named; c_win ] else [ c_win; c_named ] in
                  ignore (run_stages cs : _ * _))));

      (* Confirm-6 controls (1): deferred row equality and row inequality with shifted flanks
         mentioning the candidate variable stay on origin/master's refusal path through closing. *)
      List.iter [ 3; 4 ] ~f:(fun target ->
          List.iter
            [
              ("row_eq", fun r1 r2 -> Row.Row_eq { r1; r2; origin });
              ("row_ineq", fun r1 r2 -> Row.Row_ineq { res = r1; opnd = r2; origin });
            ]
            ~f:(fun (kind, mk_rel) ->
              let mk_rows () =
                let r = Row.get_row_var ()
                and x = Row.get_var ~name:"x" ()
                and k = Row.get_var ~name:"k" () in
                let left =
                  {
                    Row.beg_dims = [ plain target ];
                    dims = [];
                    bcast = Row.Row_var r;
                    prov = Row.empty_provenance;
                  }
                and right =
                  {
                    Row.beg_dims = [];
                    dims = [ valid_window ~kernel:(Row.Var k) (Row.Var x) ];
                    bcast = Row.Row_var r;
                    prov = Row.empty_provenance;
                  }
                and closer =
                  Row.Shape_row
                    ( {
                        Row.beg_dims = [];
                        dims = [];
                        bcast = Row.Row_var r;
                        prov = Row.empty_provenance;
                      },
                      origin )
                in
                (x, mk_rel left right, closer)
              in
              check_refused
                (Printf.sprintf "deferred %s [target=%d].<r> ~ <r>.[x<+k] with 2_rgb^x = 7 refused"
                   kind target)
                ~substring:"concat: conflicting dimension bases" ~op1:"rgb=2" ~op2:"7" (fun () ->
                  let x, rel, closer = mk_rows () in
                  ignore
                    (run_stages [ rel; dim_size (Row.Concat [ rgb 2; Row.Var x ]) 7; closer ]
                      : _ * _));
              check_refused
                (Printf.sprintf "deferred %s [target=%d].<r> ~ <r>.[x<+k] with 4_rgb<+x = 8 refused"
                   kind target)
                ~substring:"convolution: conflicting dimension bases" ~op1:"rgb=4" ~op2:"8"
                (fun () ->
                  let x, rel, closer = mk_rows () in
                  ignore
                    (run_stages
                       [ rel; dim_size (valid_window ~kernel:(Row.Var x) (rgb 4)) 8; closer ]
                      : _ * _))));

      (* Confirm-7 controls: live stored bounds in pre-batch env (dims_mentioning and
         rows_mentioning_dim) exclude the candidate variable in every size order. *)
      List.iter [ 4; 5 ] ~f:(fun target ->
          check_refused
            (Printf.sprintf "stored dim bound (1^x)⊑y, y<+k=%d, 2_rgb^x=7 refused" target)
            ~substring:"concat: conflicting dimension bases" ~op1:"rgb=2" ~op2:"7" (fun () ->
              let x = Row.get_var ~name:"x" ()
              and y = Row.get_var ~name:"y" ()
              and k = Row.get_var ~name:"k" () in
              ignore
                (run_stages
                   [
                     bound (Row.Concat [ plain 1; Row.Var x ]) y;
                     Row.Terminal_dim (false, Row.Var y, origin);
                     eq (valid_window ~kernel:(Row.Var k) (Row.Var y)) (plain target);
                     dim_size (Row.Concat [ rgb 2; Row.Var x ]) 7;
                   ]
                  : _ * _));
          List.iter
            [ ("y size first", true); ("named size first", false) ]
            ~f:(fun (ord, y_first) ->
              check_refused
                (Printf.sprintf "stored dim bound (1^(x<+k))⊑y, y=%d, 2_rgb^x=7 (%s) refused" target
                   ord) ~substring:"concat: conflicting dimension bases" ~op1:"rgb=2" ~op2:"7"
                (fun () ->
                  let x = Row.get_var ~name:"x" ()
                  and y = Row.get_var ~name:"y" ()
                  and k = Row.get_var ~name:"k" () in
                  let c_y = dim_size (Row.Var y) target
                  and c_named = dim_size (Row.Concat [ rgb 2; Row.Var x ]) 7 in
                  let sizes_ord = if y_first then [ c_y; c_named ] else [ c_named; c_y ] in
                  ignore
                    (run_stages
                       (bound
                          (Row.Concat [ plain 1; valid_window ~kernel:(Row.Var k) (Row.Var x) ])
                          y
                       :: sizes_ord)
                      : _ * _))));

      List.iter [ 3; 4 ] ~f:(fun target ->
          check_refused
            (Printf.sprintf "stored row bound [x<+k]⊑<r>, Exact[%d], 2_rgb^x=7 refused" target)
            ~substring:"concat: conflicting dimension bases" ~op1:"rgb=2" ~op2:"7" (fun () ->
              let r = Row.get_row_var ()
              and x = Row.get_var ~name:"x" ()
              and k = Row.get_var ~name:"k" () in
              let r_var =
                { Row.beg_dims = []; dims = []; bcast = Row.Row_var r; prov = Row.empty_provenance }
              and win_row =
                {
                  Row.beg_dims = [];
                  dims = [ valid_window ~kernel:(Row.Var k) (Row.Var x) ];
                  bcast = Row.Broadcastable;
                  prov = Row.empty_provenance;
                }
              in
              ignore
                (run_stages
                   [
                     Row.Row_ineq { res = win_row; opnd = r_var; origin };
                     Row.Rows_constr
                       { r = Row.One_row r_var; constr = Row.Exact [ plain target ]; origin };
                     Row.Terminal_row (false, r_var, origin);
                     dim_size (Row.Concat [ rgb 2; Row.Var x ]) 7;
                   ]
                  : _ * _)));

      (* Confirm-6 controls (2): scanning pending constraints never evaluates them, so a conflict in
         an unrelated pending Dim_size/Dim_eq/Dim_ineq blames that constraint rather than an earlier
         satisfiable 2_rgb^i claim. *)
      let check_trace_head label expected_head cs =
        let ok =
          try
            ignore (run_stages cs : _ * _);
            false
          with
          | Row.Shape_error (_, Row.Constraint_failed got :: _) -> Poly.equal expected_head got
          | Row.Shape_error _ -> false
        in
        p label ok
      in
      let x = Row.get_var ~name:"x" () and i = Row.get_var ~name:"i" () in
      let bad_size = dim_size (Row.Concat [ rgb 3; Row.Var x ]) 7 in
      check_trace_head "unrelated failing Dim_size blames itself, not 2_rgb^i" bad_size
        [
          bound (xyz 4) x;
          dim_size (Row.Var x) 4;
          dim_size (Row.Concat [ rgb 2; Row.Var i ]) 6;
          bad_size;
        ];

      let x = Row.get_var ~name:"x" ()
      and i = Row.get_var ~name:"i" ()
      and u = Row.get_var ~name:"u" ()
      and v = Row.get_var ~name:"v" () in
      let bad_eq = eq (Row.Concat [ Row.Var x; rgb 3 ]) (Row.Concat [ Row.Var u; Row.Var v ]) in
      check_trace_head "unrelated failing Dim_eq blames itself, not 2_rgb^i" bad_eq
        [
          bound (xyz 4) x;
          dim_size (Row.Var x) 4;
          dim_size (Row.Concat [ rgb 2; Row.Var i ]) 6;
          bad_eq;
        ];

      let x = Row.get_var ~name:"x" ()
      and i = Row.get_var ~name:"i" ()
      and u = Row.get_var ~name:"u" ()
      and v = Row.get_var ~name:"v" () in
      let good_size = dim_size (Row.Concat [ rgb 2; Row.Var i ]) 6
      and bad_eq_rev = eq (Row.Concat [ rgb 3; Row.Var x ]) (Row.Concat [ Row.Var u; Row.Var v ]) in
      let rev_ok =
        try
          ignore
            (run_stages [ bound (xyz 4) x; dim_size (Row.Var x) 4; good_size; bad_eq_rev ] : _ * _);
          false
        with
        | Row.Shape_error (_, Row.Constraint_failed (Row.Dim_eq _ as got) :: _) ->
            not (Poly.equal good_size got)
        | Row.Shape_error _ -> false
      in
      p "unrelated failing Dim_eq (3_rgb^x = u^v) blames the Dim_eq, not 2_rgb^i" rev_ok;

      let x = Row.get_var ~name:"x" ()
      and i = Row.get_var ~name:"i" ()
      and j = Row.get_var ~name:"j" () in
      let bad_ineq =
        Row.Dim_ineq
          {
            res = Row.Concat [ rgb 3; Row.Var x ];
            opnd = Row.Concat [ Row.Var j ];
            from_ = Sexp.List [];
            origin;
          }
      in
      check_trace_head "unrelated failing Dim_ineq blames itself, not 2_rgb^i" bad_ineq
        [
          bound (xyz 4) x;
          dim_size (Row.Var x) 4;
          dim_size (Row.Concat [ rgb 2; Row.Var i ]) 6;
          bad_ineq;
        ];

      (* Conflicting bases refused. *)
      check_refused "2_rgb^3_xyz^i = 7 refused" ~substring:"concat: conflicting dimension bases"
        ~op1:"rgb=2^xyz=3" ~op2:"7" (fun () ->
          let i = Row.get_var ~name:"i" () in
          ignore (run_stages [ dim_size (Row.Concat [ rgb 2; xyz 3; Row.Var i ]) 7 ] : _ * _));
      check_refused "2_rgb^i = 6 with i = 4_xyz refused"
        ~substring:"concat: conflicting dimension bases" ~op1:"rgb=2" ~op2:"xyz=4" (fun () ->
          let i = Row.get_var ~name:"i" () in
          ignore
            (run_stages [ dim_size (Row.Concat [ rgb 2; Row.Var i ]) 6; eq (Row.Var i) (xyz 4) ]
              : _ * _));
      check_refused "i<+3_rgb = 6 with i = 4_xyz refused"
        ~substring:"convolution: conflicting dimension bases" ~op1:"xyz=4" ~op2:"rgb=3" (fun () ->
          let i = Row.get_var ~name:"i" () in
          ignore
            (run_stages
               [ dim_size (valid_window ~kernel:(rgb 3) (Row.Var i)) 6; eq (Row.Var i) (xyz 4) ]
              : _ * _));
      check_refused "4_rgb<+k = 6 with k = 3_xyz refused"
        ~substring:"convolution: conflicting dimension bases" ~op1:"rgb=4" ~op2:"xyz=3" (fun () ->
          let k = Row.get_var ~name:"k" () in
          ignore
            (run_stages
               [ dim_size (valid_window ~kernel:(Row.Var k) (rgb 4)) 6; eq (Row.Var k) (xyz 3) ]
              : _ * _));

      (* Size and arithmetic disagreements refused. *)
      check_refused "5_rgb^i = 3 excess refused" ~substring:"exceed" ~op1:"rgb=5" ~op2:"3"
        (fun () ->
          let i = Row.get_var ~name:"i" () in
          ignore (run_stages [ dim_size (Row.Concat [ rgb 5; Row.Var i ]) 3 ] : _ * _));
      check_refused "2_rgb^i = 6 with i = 5 refused" ~substring:"numerically inconsistent"
        ~op1:"rgb=2" ~op2:"6" (fun () ->
          let i = Row.get_var ~name:"i" () in
          ignore
            (run_stages [ dim_size (Row.Concat [ rgb 2; Row.Var i ]) 6; eq (Row.Var i) (plain 5) ]
              : _ * _));
      check_refused "i<+3_rgb = 6 with i = 5 refused" ~substring:"numerically inconsistent"
        ~op1:"rgb=3" ~op2:"6" (fun () ->
          let i = Row.get_var ~name:"i" () in
          ignore
            (run_stages
               [ dim_size (valid_window ~kernel:(rgb 3) (Row.Var i)) 6; eq (Row.Var i) (plain 5) ]
              : _ * _));
      check_refused "4_rgb<+k = 6 with k = 4 refused" ~substring:"numerically inconsistent"
        ~op1:"rgb=4" ~op2:"6" (fun () ->
          let k = Row.get_var ~name:"k" () in
          ignore
            (run_stages
               [ dim_size (valid_window ~kernel:(Row.Var k) (rgb 4)) 6; eq (Row.Var k) (plain 4) ]
              : _ * _));
      check_refused "2*i<+3_rgb = 6 incompatible stride refused" ~substring:"incompatible stride"
        ~op1:"rgb=3" ~op2:"6" (fun () ->
          let i = Row.get_var ~name:"i" () in
          ignore
            (run_stages [ dim_size (valid_window ~stride:2 ~kernel:(rgb 3) (Row.Var i)) 6 ] : _ * _));
      check_refused "4_rgb<+2*k = 5 indivisible dilation refused"
        ~substring:"cannot infer kernel dimension" ~op1:"rgb=4" ~op2:"5" (fun () ->
          let k = Row.get_var ~name:"k" () in
          ignore
            (run_stages [ dim_size (valid_window ~dilation:2 ~kernel:(Row.Var k) (rgb 4)) 5 ]
              : _ * _));

      (* Out-of-scope forms keep origin/master's refusal (no inconsistent acceptance). *)
      check_refused "out-of-scope: 2_rgb^i = 6 with 4_xyz ⊑ i refused"
        ~substring:"concat: conflicting dimension bases" ~op1:"rgb=2" ~op2:"6" (fun () ->
          let i = Row.get_var ~name:"i" () in
          ignore
            (run_stages [ dim_size (Row.Concat [ rgb 2; Row.Var i ]) 6; bound (xyz 4) i ] : _ * _));
      check_refused "out-of-scope: 2_rgb^i = 6 with 4_rgb ⊑ i keeps master refusal"
        ~substring:"concat: conflicting dimension bases" ~op1:"rgb=2" ~op2:"6" (fun () ->
          let i = Row.get_var ~name:"i" () in
          ignore
            (run_stages [ dim_size (Row.Concat [ rgb 2; Row.Var i ]) 6; bound (rgb 4) i ] : _ * _));
      check_refused "out-of-scope: i<+3_rgb = 6 with 4_xyz ⊑ i refused"
        ~substring:"convolution: conflicting dimension bases" ~op1:"rgb=3" ~op2:"6" (fun () ->
          let i = Row.get_var ~name:"i" () in
          ignore
            (run_stages [ dim_size (valid_window ~kernel:(rgb 3) (Row.Var i)) 6; bound (xyz 4) i ]
              : _ * _));
      check_refused "out-of-scope: 4_rgb<+k = 6 with 3_xyz ⊑ k refused"
        ~substring:"convolution: conflicting dimension bases" ~op1:"rgb=4" ~op2:"6" (fun () ->
          let k = Row.get_var ~name:"k" () in
          ignore
            (run_stages [ dim_size (valid_window ~kernel:(Row.Var k) (rgb 4)) 6; bound (xyz 3) k ]
              : _ * _));
      check_refused "out-of-scope: 2_rgb^i = 6 with deferred window i = a<+b refused"
        ~substring:"concat: conflicting dimension bases" ~op1:"rgb=2" ~op2:"6" (fun () ->
          let i = Row.get_var ~name:"i" ()
          and a = Row.get_var ~name:"a" ()
          and b = Row.get_var ~name:"b" () in
          ignore
            (run_stages
               [
                 eq (Row.Var i) (valid_window ~kernel:(Row.Var b) (Row.Var a));
                 dim_size (Row.Concat [ rgb 2; Row.Var i ]) 6;
               ]
              : _ * _));
      check_refused "out-of-scope: zero residual 2_rgb^i = 2 refused"
        ~substring:"concat: conflicting dimension bases" ~op1:"rgb=2" ~op2:"2" (fun () ->
          let i = Row.get_var ~name:"i" () in
          ignore (run_stages [ dim_size (Row.Concat [ rgb 2; Row.Var i ]) 2 ] : _ * _));
      check_refused "out-of-scope: multi-open 2_rgb^i^j = 9 refused"
        ~substring:"concat: conflicting dimension bases" ~op1:"rgb=2" ~op2:"9" (fun () ->
          let i = Row.get_var ~name:"i" () and j = Row.get_var ~name:"j" () in
          ignore (run_stages [ dim_size (Row.Concat [ rgb 2; Row.Var i; Row.Var j ]) 9 ] : _ * _));
      check_refused "out-of-scope: x = 4_default<+(2_rgb^k), 2_default ⊑ k, Dim_size x 7 refused"
        ~substring:"concat: conflicting dimension bases" ~op1:"rgb=2" ~op2:"4" (fun () ->
          let x = Row.get_var ~name:"x" () and k = Row.get_var ~name:"k" () in
          ignore
            (run_stages
               [
                 eq (Row.Var x) (valid_window ~kernel:(Row.Concat [ rgb 2; Row.Var k ]) (plain 4));
                 bound (plain 2) k;
                 dim_size (Row.Var x) 7;
               ]
              : _ * _));
      check_refused "out-of-scope: chained x = 4_default<+(2_default^k), k = 2_rgb<+j, Dim_size x 8"
        ~substring:"convolution: conflicting dimension bases" ~op1:"rgb=2" ~op2:"3" (fun () ->
          let x = Row.get_var ~name:"x" ()
          and k = Row.get_var ~name:"k" ()
          and j = Row.get_var ~name:"j" () in
          ignore
            (run_stages
               [
                 eq (Row.Var x) (valid_window ~kernel:(Row.Concat [ plain 2; Row.Var k ]) (plain 4));
                 eq (Row.Var k) (valid_window ~kernel:(Row.Var j) (rgb 2));
                 dim_size (Row.Var x) 8;
               ]
              : _ * _)))

(* --- 4. End-to-end Shape.set_dim on captured composite axes --- *)
let () =
  let open Ocannl.Nn_blocks.DSL_modules in
  let leaf label = NTDSL.term ~label:[ label ] ~fetch_op:(Constant 1.) () in
  let named label basis n =
    NTDSL.term ~label:[ label ] ~batch_dims:[] ~input_dims:[]
      ~output_axes:[ (basis, n) ]
      ~fetch_op:(Constant 1.) ()
  in
  let dims t = Array.to_list (Lazy.force t.Tensor.value.dims) in
  let bases t = Array.to_list (Shape.to_bases t.Tensor.shape) in
  let reset () = Tensor.unsafe_reinitialize () in
  Verdict.case "Shape.set_dim on captured composite axes" (fun () ->
      List.iter
        [ ("set_dim before capture", true); ("set_dim after capture", false) ]
        ~f:(fun (ord, set_before) ->
          (* Concatenation a^i with a : rgb=2. *)
          reset ();
          let tot = Shape.get_variable_ref "t" in
          if set_before then Shape.set_dim tot 6;
          let a = named "a" "rgb" 2 and open_part = leaf "open_part" in
          let cat = NTDSL.concat "a; i => a^i" [| a; open_part |] () in
          let y = NTDSL.einsum1 ~capture_dims:[ tot ] "t => t" cat () in
          if not set_before then Shape.set_dim tot 6;
          p
            ("set_dim on a^i (" ^ ord ^ "): infers open_part [4] and result [6] with basis rgb")
            (List.equal Int.equal (dims open_part) [ 4 ]
            && List.equal Int.equal (dims y) [ 6 ]
            && List.equal String.equal (bases y) [ "rgb" ]);

          (* Valid window i<+k with k : rgb=3. *)
          reset ();
          let tot = Shape.get_variable_ref "t" in
          if set_before then Shape.set_dim tot 6;
          let input = leaf "win_input" and kernel = named "k" "rgb" 3 in
          let conv = NTDSL.einsum "i; k => i<+k" input kernel () in
          let y = NTDSL.einsum1 ~capture_dims:[ tot ] "t => t" conv () in
          if not set_before then Shape.set_dim tot 6;
          p
            ("set_dim on i<+k (" ^ ord ^ "): infers input [4] and result [6] with basis rgb")
            (List.equal Int.equal (dims input) [ 4 ]
            && List.equal Int.equal (dims y) [ 6 ]
            && List.equal String.equal (bases y) [ "rgb" ]));

      (* End-to-end negative controls: conflicting basis and size disagreement still refuse. *)
      reset ();
      check_refused "set_dim on a^i with conflicting xyz partner stated elsewhere"
        ~substring:"concat: conflicting dimension bases" ~op1:"rgb=2" ~op2:"6" (fun () ->
          let tot = Shape.get_variable_ref "t" in
          let a = named "a" "rgb" 2 and open_part = leaf "open_part" in
          let cat = NTDSL.concat "a; i => a^i" [| a; open_part |] () in
          let y = NTDSL.einsum1 ~capture_dims:[ tot ] "t => t" cat () in
          Shape.set_dim tot 6;
          let bad = named "bad" "xyz" 4 in
          let _use = NTDSL.add open_part bad () in
          ignore (dims y : int list));
      Tensor.rewind_to_last_closure ();

      reset ();
      check_refused "set_dim on a^i with conflicting xyz component equated directly"
        ~substring:"concat: conflicting dimension bases" ~op1:"rgb=2" ~op2:"xyz=4" (fun () ->
          let tot = Shape.get_variable_ref "t" in
          let a = named "a" "rgb" 2 and bad = named "bad" "xyz" 4 in
          let cat = NTDSL.concat "a; i => a^i" [| a; bad |] () in
          let y = NTDSL.einsum1 ~capture_dims:[ tot ] "t => t" cat () in
          Shape.set_dim tot 6;
          ignore (dims y : int list));
      Tensor.rewind_to_last_closure ();

      reset ();
      check_refused "set_dim on a^i with disagreeing size 2+5 vs 6"
        ~substring:"numerically inconsistent" ~op1:":t" ~op2:"6" (fun () ->
          let tot = Shape.get_variable_ref "t" in
          Shape.set_dim tot 6;
          let a = named "a" "rgb" 2 and other = named "other" "rgb" 5 in
          let cat = NTDSL.concat "a; i => a^i" [| a; other |] () in
          let y = NTDSL.einsum1 ~capture_dims:[ tot ] "t => t" cat () in
          ignore (dims y : int list));
      Tensor.rewind_to_last_closure ();

      (* Ordinary row equality regression pins: literal zero-extent kernel axes in both axis orders
         stay identical to origin/master (kernel_size_of_span untouched). *)
      List.iter
        [
          ("zero span i, i<+k, k => i on [4;3;0]", "i, i<+k, k => i", [ 4; 3; 0 ]);
          ("zero span i, k, i<+k => i on [4;0;3]", "i, k, i<+k => i", [ 4; 0; 3 ]);
          ("negative dilated span i, i<+2*k, k => i on [4;2;0]", "i, i<+2*k, k => i", [ 4; 2; 0 ]);
          ("negative dilated span i, k, i<+2*k => i on [4;0;2]", "i, k, i<+2*k => i", [ 4; 0; 2 ]);
        ]
        ~f:(fun (label, spec, output_dims) ->
          reset ();
          let t =
            NTDSL.term ~label:[ "x" ] ~batch_dims:[] ~input_dims:[] ~output_dims
              ~fetch_op:(Constant 1.) ()
          in
          let y = NTDSL.einsum1 spec t () in
          p
            ("ordinary row equality (" ^ label ^ "): infers [4]")
            (List.equal Int.equal (dims y) [ 4 ])))
