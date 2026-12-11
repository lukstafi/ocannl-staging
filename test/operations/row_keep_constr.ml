open Base
open Ocannl.Operation.DSL_modules
open Verdict.Claims

(* gh-ocannl-2627: from Stage3 on, the solver eliminates a stored rows constraint through
   [eliminate_rows_constraint] instead of [apply_rows_constraint]. Over a closed row that reaches
   [eliminate_row_constraint]'s [keep_constr], which folds over every constraint
   [apply_row_constraint] derives. Such a row derives one equation per axis, here one per variable,
   and every one of them must survive the fold: each variable takes its own size, so a dropped
   equation leaves its variable unsolved. Stage1 goes through [apply_rows_constraint] and is the
   control; there a unit total's 1 per variable is a size claim held while Stage1's constraints
   arrive (gh-ocannl-2677), so the check carries the worklist to Stage2. These are solver tests,
   with no backend. *)
let origin : Row.constraint_origin list = []
let dim d = Row.get_default_dim ~d ()

let closed dims : Row.t =
  { beg_dims = []; dims; bcast = Broadcastable; prov = Row.empty_provenance }

let stage_name stage = Sexp.to_string (Row.sexp_of_stage stage)

(* Each variable gets a distinct size, so a variable solved from another's equation, or left at a
   default, cannot pass. *)
let sizes = [ 2; 3; 5 ]

let check label ~stage ~constr ~want =
  let label = label ^ " at " ^ stage_name stage in
  let vars = List.map want ~f:(fun _ -> Row.get_var ()) in
  let row = closed (List.map vars ~f:(fun v -> Row.Var v)) in
  let pending, env =
    Row.solve_inequalities ~stage
      [ Row.Rows_constr { r = One_row row; constr; origin } ]
      Row.empty_env
  in
  let label, pending, env =
    match (stage, constr) with
    | Row.Stage1, Total_elems _ ->
        p_all (label ^ ": every variable's size claim is held") vars ~f:(fun v ->
            List.exists pending ~f:(function
              | Row.Dim_size { dim = Var x; size = 1; _ } -> Row.equal_dim_var x v
              | _ -> false));
        let pending, env = Row.solve_inequalities ~stage:Stage2 pending env in
        (label ^ ", carried to Stage2", pending, env)
    | _ -> (label, pending, env)
  in
  p_all2
    (label ^ ": every variable takes its own size")
    (Array.of_list_map vars ~f:(Row.get_dim_val env))
    (Array.of_list_map want ~f:Option.some)
    ~f:[%equal: int option];
  p_empty (label ^ ": the constraint leaves no residual") ~over:vars pending

let () =
  List.iter [ Row.Stage1; Stage3; Stage5 ] ~f:(fun stage ->
      Verdict.case
        ("exact " ^ stage_name stage)
        (fun () ->
          (* The issue's own case: one [Dim_eq] per axis of an [Exact]. *)
          check "exact" ~stage ~constr:(Row.Exact (List.map sizes ~f:dim)) ~want:sizes);
      Verdict.case
        ("unit total " ^ stage_name stage)
        (fun () ->
          (* A total of 1 over a row of variables: one [Dim_eq] to 1 per variable. *)
          check "unit total" ~stage
            ~constr:
              (Row.Total_elems { numerator = Num_elems 1; divided_by = []; keep_axis = false })
            ~want:(List.map sizes ~f:(fun _ -> 1))))
