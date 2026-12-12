(* gh-ocannl-2793: a Ctrl-C delivered at each sampled allocation of a call, in turn.

   A Ctrl-C reaches OCaml code as [Sys.Break] when the runtime runs its pending actions: at an
   allocation, and at the raise of an exception from C (which runs them first). [Gc.Memprof] at
   sampling rate 1 calls back at every allocation, C ones included -- a C allocation's callback runs
   at the next such point, the raise of the C call's own exception among them -- and a callback that
   raises lands its exception there. So [run f] raises [Sys.Break] at the k-th sampled allocation of
   [f], for every k until a run of [f] makes fewer than k: a Ctrl-C at each of those points in turn.
   These are the sampled allocations, not every point a signal is handled at (function entries and
   loop back-edges poll too); a handler whose scope allocates nothing, and raises nothing from C, is
   not reached by the sweep.

   [~within] narrows the count to the allocations whose call stack satisfies it (innermost frame
   first, as [Printexc.Slot.name] spells them: [Unix.open_process_out]), so one function inside a
   large call can be swept without re-running the call once per allocation of the rest. *)

open Base

type 'a t = {
  points : int;  (** How many allocations were swept: the runs that fired. *)
  swallowed : int;  (** Of those runs, how many ended other than by the [Break] escaping. *)
  unclean : int;  (** Of those runs, how many [~after] judged left something behind. *)
  uninterrupted : ('a, exn) Result.t;  (** The one run that made no k-th allocation. *)
}

let frame_names callstack =
  match Stdlib.Printexc.backtrace_slots callstack with
  | None -> []
  | Some slots -> Array.to_list slots |> List.filter_map ~f:Stdlib.Printexc.Slot.name

(* Whether some frame of the stack is the function [name]. *)
let in_function name frames = List.exists frames ~f:(String.equal name)

let run ?within ?(after = fun ~fired_at:_ -> true) f =
  let rec go k ~swallowed ~unclean =
    let seen = ref 0 and fired = ref false and armed = ref false and fired_at = ref [] in
    (* Armed only while [f] runs: the sweep's own allocations around it are not the call's. *)
    let callback (allocation : Stdlib.Gc.Memprof.allocation) =
      if
        !armed
        && Option.value_map within ~default:true ~f:(fun within ->
            within (frame_names allocation.callstack))
      then (
        Int.incr seen;
        if !seen = k then (
          fired := true;
          if Option.is_some within then fired_at := frame_names allocation.callstack;
          raise Stdlib.Sys.Break));
      None
    in
    let tracker =
      { Stdlib.Gc.Memprof.null_tracker with alloc_minor = callback; alloc_major = callback }
    in
    let callstack_size = if Option.is_some within then 64 else 0 in
    let outcome =
      let (_ : Stdlib.Gc.Memprof.t) =
        Stdlib.Gc.Memprof.start ~sampling_rate:1.0 ~callstack_size tracker
      in
      armed := true;
      let outcome =
        match f () with
        | v ->
            armed := false;
            Ok v
        | exception exn ->
            armed := false;
            Error exn
      in
      Stdlib.Gc.Memprof.stop ();
      outcome
    in
    if not !fired then { points = k - 1; swallowed; unclean; uninterrupted = outcome }
    else
      let escaped = match outcome with Error Stdlib.Sys.Break -> true | _ -> false in
      go (k + 1)
        ~swallowed:(if escaped then swallowed else swallowed + 1)
        ~unclean:(if after ~fired_at:!fired_at then unclean else unclean + 1)
  in
  go 1 ~swallowed:0 ~unclean:0

(* At least one allocation was swept, and at every one the [Break] escaped. *)
let escapes { points; swallowed; _ } = points > 0 && swallowed = 0

let report site r =
  Stdio.eprintf "%s: %d swept allocations, %d swallowed, %d unclean (not part of the golden)\n%!"
    site r.points r.swallowed r.unclean
