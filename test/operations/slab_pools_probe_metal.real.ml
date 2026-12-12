open Base
module Impl = Metal_backend.Impl

let available = true
let device () = Impl.get_device ~ordinal:0
let alloc_pool ~pool_id ~size_in_bytes = Impl.alloc_pool (device ()) ~pool_id ~size_in_bytes

let free_pool ~pool_id =
  Option.value_exn Impl.free_pool ~message:"Metal drops its slab entries explicitly" (device ())
    ~pool_id

let has_pool ~pool_id = Impl.has_pool (device ()) ~pool_id

(* One source context for every domain: [to_host] reads only its device. A race to create it makes a
   spare, never a wrong one. *)
let context = Atomic.make None

let source () =
  match Atomic.get context with
  | Some ctx -> ctx
  | None ->
      let ctx = Impl.make_context (device ()) in
      if Atomic.compare_and_set context None (Some ctx) then ctx
      else Option.value_exn (Atomic.get context)

let resolve ~pool_id =
  let hosted =
    Ir.Ndarray.create_array ~debug:"slab probe" Ir.Ops.byte ~dims:[| 1 |] ~padding:None
  in
  Impl.to_host ~src:(source ()) ~src_loc:{ Ir.Backend_intf.pool_id; offset = 0 } hosted

let live_pools () =
  match Impl.get_global_debug_info () with
  | Sexp.List (_ :: fields) ->
      List.find_map_exn fields ~f:(function
        | Sexp.List [ Sexp.Atom "live_pools"; count ] -> Some (Int.t_of_sexp count)
        | _ -> None)
  | sexp -> failwith ("unexpected Metal debug info: " ^ Sexp.to_string sexp)
