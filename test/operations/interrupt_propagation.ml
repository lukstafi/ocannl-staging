(* gh-ocannl-2793: a handler around a parse or a best-effort file step names the exception it means,
   so an interrupt delivered inside it propagates instead of reading as that step's failure.

   A Ctrl-C reaches OCaml code as [Sys.Break] at a poll point: an allocation, or the raise of an
   exception from C, which runs pending actions first. [Gc.Memprof] at sampling rate 1 calls back at
   every allocation, C ones included, and a callback that raises lands its exception at that point.
   So raising [Sys.Break] at the k-th allocation of a call, for every k until a run allocates fewer
   than k times, places a Ctrl-C at each of the call's poll points in turn. The claim, per site: at
   every one of them the [Break] escapes the call. A catch-all around the parse or the file step
   turns the [Break] raised inside it into the step's own answer (a [User_error] refusal, [None],
   [false]), which fails the claim; each site below is driven through its failing branch, where the
   failure's own allocations put poll points inside the handler's scope.

   The point counts depend on the compiler and the platform, so they go to stderr. *)

open Base
open Verdict.Claims

type 'a sweep = { points : int; swallowed : int; uninterrupted : ('a, exn) Result.t }

let sweep f =
  let rec go k ~swallowed =
    let seen = ref 0 and fired = ref false and armed = ref false in
    (* Armed only while [f] runs: the sweep's own allocations around it are not the call's. *)
    let callback _ =
      if !armed then (
        Int.incr seen;
        if !seen = k then (
          fired := true;
          raise Stdlib.Sys.Break));
      None
    in
    let tracker =
      { Stdlib.Gc.Memprof.null_tracker with alloc_minor = callback; alloc_major = callback }
    in
    let outcome =
      let (_ : Stdlib.Gc.Memprof.t) =
        Stdlib.Gc.Memprof.start ~sampling_rate:1.0 ~callstack_size:0 tracker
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
    if not !fired then { points = k - 1; swallowed; uninterrupted = outcome }
    else
      let escaped = match outcome with Error Stdlib.Sys.Break -> true | _ -> false in
      go (k + 1) ~swallowed:(if escaped then swallowed else swallowed + 1)
  in
  go 1 ~swallowed:0

(* Forced by the first claim that reads it, so a closed leg runs no sweep. *)
let sweep_result site f =
  lazy
    (let result = sweep f in
     Stdio.eprintf "%s: %d poll points, %d swallowed (not part of the golden)\n" site result.points
       result.swallowed;
     result)

let branch_claim site = site ^ ": uninterrupted, the call takes its expected branch"
let escape_claim site = site ^ ": a Break at each of its poll points escapes the call"
let escapes { points; swallowed; _ } = points > 0 && swallowed = 0

let claim_sweep site f ~uninterrupted =
  let result = sweep_result site f in
  p (branch_claim site) (uninterrupted (Lazy.force result).uninterrupted);
  p (escape_claim site) (escapes (Lazy.force result))

let refuses = function Error (Utils.User_error _) -> true | _ -> false

(* --- the autotune config parses --- *)

let () =
  claim_sweep "flip margin, malformed"
    (fun () -> Autotune.flip_profit_margin_of_string "fast")
    ~uninterrupted:refuses;
  claim_sweep "rate override, malformed"
    (fun () -> Autotune.parse_rate ~key:"model_issue_rate" ~what:"rate" "fast")
    ~uninterrupted:refuses;
  claim_sweep "cache capacity, malformed"
    (fun () -> Autotune.cache_capacity_of_string "fast")
    ~uninterrupted:refuses

(* --- the cc backend's executable lookup: [stat] and [access] refusals --- *)

(* Windows has no execute bit for [access] to refuse: the lookup accepts any regular file there. *)
let execute_bit_leg =
  Verdict.leg ~aggregation:`Environment ~when_:(not Stdlib.Sys.win32) ~on:"windows (no execute bit)"
    ()

let () =
  let unresolved = function
    | Ok identity -> String.is_prefix identity ~prefix:"unresolved:"
    | Error _ -> false
  in
  (* Quoted, as one command token: the lookup splits a command at unquoted whitespace, which a
     temporary directory can contain. *)
  let missing =
    Stdlib.Filename.concat (Stdlib.Filename.get_temp_dir_name ()) "ocannl_interrupt_absent/cc"
  in
  claim_sweep "executable lookup, missing file"
    (fun () -> Context.Cc_backend.compiler_executable_identity (Stdlib.Filename.quote missing))
    ~uninterrupted:unresolved;
  (* A regular file without the execute bit: [stat] succeeds and [access] refuses. *)
  let plain = Stdlib.Filename.temp_file "ocannl_interrupt_" ".notexec" in
  Unix.chmod plain 0o600;
  let site = "executable lookup, non-executable file" in
  let result =
    sweep_result site (fun () ->
        Context.Cc_backend.compiler_executable_identity (Stdlib.Filename.quote plain))
  in
  in_leg ~leg:execute_bit_leg (branch_claim site) (fun label ->
      p label (unresolved (Lazy.force result).uninterrupted));
  in_leg ~leg:execute_bit_leg (escape_claim site) (fun label ->
      p label (escapes (Lazy.force result)));
  Stdlib.Sys.remove plain
