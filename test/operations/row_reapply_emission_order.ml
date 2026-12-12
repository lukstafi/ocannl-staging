open Base
open Ocannl.Operation.DSL_modules
open Verdict.Claims

(* gh-ocannl-2842: a dimension solution re-emits a stored row constraint whose substitution asks for
   reapplication, and [unify_dim] puts that re-emission ahead of everything else the solution emits:
   the entry's own bounds and the dimension entries' visit. Here [rv] stores [Total_elems 12]
   divided by [x], and [x] bounds [y]; solving [x = 3] through [unify_row] both turns the stored
   total into [4] over no divisor and releases [x]'s bound as a [Dim_ineq]. The returned list shows
   both before the solver consumes them: the re-emission must lead, and the bound must follow it.
   Solver tests, with no backend. *)
let origin : Row.constraint_origin list = []
let dim d = Row.get_default_dim ~d ()

let closed dims : Row.t =
  { beg_dims = []; dims; bcast = Broadcastable; prov = Row.empty_provenance }

let () =
  let x = Row.get_var () and y = Row.get_var () and rv = Row.get_row_var () in
  let total = Row.Total_elems { numerator = Num_elems 12; divided_by = [ x ]; keep_axis = false } in
  let _, env =
    Row.solve_inequalities ~stage:Stage1
      [
        Row.Rows_constr
          { r = One_row (Row.get_row_for_var Row.empty_provenance rv); constr = total; origin };
        Row.Dim_ineq { res = Var y; opnd = Var x; from_ = Sexp.List []; origin };
      ]
      Row.empty_env
  in
  p "the total is stored on the open row"
    (match Row.find_row_entry env rv with
    | Some (Bounds_row { constr; _ }) -> Row.equal_row_constraint constr total
    | _ -> false);
  let emitted, _ = Row.unify_row ~stage:Stage1 origin (closed [ Var x ], closed [ dim 3 ]) env in
  let reemission = function
    | Row.Rows_constr
        {
          r = One_row { bcast = Row_var v; _ };
          constr = Total_elems { numerator = Num_elems 4; divided_by = []; _ };
          _;
        } ->
        Row.equal_row_var v rv
    | _ -> false
  in
  let bound = function
    | Row.Dim_ineq { res = Var v; opnd = Dim { d = 3; _ }; _ } -> Row.equal_dim_var v y
    | _ -> false
  in
  p "the stored total's re-emission leads the solution's emissions"
    (match emitted with first :: _ -> reemission first | [] -> false);
  p_exists "x's bound on y follows the re-emission"
    (match emitted with _ :: rest -> rest | [] -> [])
    ~f:bound
