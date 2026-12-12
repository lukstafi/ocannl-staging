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
   large call can be swept without re-running the call once per allocation of the rest.

   A sweep ends at the first run that makes no k-th allocation, so an interrupt that breaks the next
   run's state would read as the end of the call. Where a [Break] can leave such state (a device
   stream still capturing), [count] the points in a clean, uninterrupted run first and pass them as
   [~points]: exactly those are then swept, and a run that does not reach its point is counted
   [unreached]. *)

open Base

type 'a t = {
  points : int;  (** How many allocations were swept. *)
  swallowed : int;
      (** Of the runs that fired, how many ended other than by the [Break] escaping. *)
  unclean : int;  (** Of the runs that fired, how many [~after] judged left something behind. *)
  unreached : int;  (** Under [~points]: the runs that made no k-th allocation. *)
  uninterrupted : ('a, exn) Result.t;
      (** The run that made no k-th allocation; under [~points], the last run. *)
}

let frame_names callstack =
  match Stdlib.Printexc.backtrace_slots callstack with
  | None -> []
  | Some slots -> Array.to_list slots |> List.filter_map ~f:Stdlib.Printexc.Slot.name

(* Whether some frame of the stack is the function [name]. *)
let in_function name frames = List.exists frames ~f:(String.equal name)

(* Starts sampling every allocation, handing [callback] whether [~within] selects it. *)
let track within callback =
  let callstack_size = if Option.is_some within then 64 else 0 in
  let selected (allocation : Stdlib.Gc.Memprof.allocation) =
    Option.value_map within ~default:true ~f:(fun within ->
        within (frame_names allocation.callstack))
  in
  let on_allocation allocation = callback ~selected allocation in
  let tracker =
    { Stdlib.Gc.Memprof.null_tracker with alloc_minor = on_allocation; alloc_major = on_allocation }
  in
  ignore (Stdlib.Gc.Memprof.start ~sampling_rate:1.0 ~callstack_size tracker : Stdlib.Gc.Memprof.t)

(* [f ()] with [armed] set exactly while it runs: the sweep's own allocations around it are not the
   call's. *)
let armed_call armed f =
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

(* How many allocations of [f] [~within] selects in one uninterrupted run, and that run's
   outcome. *)
let count ?within f =
  let seen = ref 0 and armed = ref false in
  track within (fun ~selected allocation ->
      if !armed && selected allocation then Int.incr seen;
      None);
  let outcome = armed_call armed f in
  (!seen, outcome)

let run ?within ?points ?(after = fun ~fired_at:_ -> true) f =
  let rec go k ~swallowed ~unclean ~unreached =
    let seen = ref 0 and fired = ref false and armed = ref false and fired_at = ref [] in
    track within (fun ~selected allocation ->
        if !armed && selected allocation then (
          Int.incr seen;
          if !seen = k then (
            fired := true;
            if Option.is_some within then fired_at := frame_names allocation.callstack;
            raise Stdlib.Sys.Break));
        None);
    let outcome = armed_call armed f in
    let escaped = match outcome with Error Stdlib.Sys.Break -> true | _ -> false in
    let swallowed = if !fired && not escaped then swallowed + 1 else swallowed in
    let unclean = if !fired && not (after ~fired_at:!fired_at) then unclean + 1 else unclean in
    match points with
    | None when not !fired ->
        { points = k - 1; swallowed; unclean; unreached; uninterrupted = outcome }
    | None -> go (k + 1) ~swallowed ~unclean ~unreached
    | Some n ->
        let unreached = if !fired then unreached else unreached + 1 in
        if k >= n then { points = n; swallowed; unclean; unreached; uninterrupted = outcome }
        else go (k + 1) ~swallowed ~unclean ~unreached
  in
  match points with
  | Some n when n < 1 ->
      { points = 0; swallowed = 0; unclean = 0; unreached = 0; uninterrupted = Result.try_with f }
  | _ -> go 1 ~swallowed:0 ~unclean:0 ~unreached:0

(* At least one allocation was swept, every one was reached, and at every one the [Break]
   escaped. *)
let escapes { points; swallowed; unreached; _ } = points > 0 && swallowed = 0 && unreached = 0

let report site r =
  Stdio.eprintf
    "%s: %d swept allocations, %d swallowed, %d unclean, %d unreached (not part of the golden)\n%!"
    site r.points r.swallowed r.unclean r.unreached
