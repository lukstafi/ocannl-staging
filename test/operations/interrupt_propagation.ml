(* gh-ocannl-2793: a handler around a parse or a best-effort file step names the exception it means,
   so an interrupt delivered inside it propagates instead of reading as that step's failure.

   [Interrupt_sweep.run] raises [Sys.Break] at each sampled allocation of a call in turn. The claim,
   per site: wherever the [Break] lands, it escapes the call. A catch-all around the parse or the
   file step turns a [Break] raised inside it into the step's own answer (a [User_error] refusal,
   [None], [()], [false]), which fails the claim. Each site is driven through its failing branch,
   where the failure's own allocations, and the raise of its exception from C, fall inside the
   handler's scope.

   The sweep counts depend on the compiler and the platform, so they go to stderr. *)

open Base
open Verdict.Claims
module Sweep = Interrupt_sweep

(* Forced by the first claim that reads it, so a closed leg runs no sweep. *)
let sweep_result site f =
  lazy
    (let result = Sweep.run f in
     Sweep.report site result;
     result)

let branch_claim site = site ^ ": uninterrupted, the call takes its expected branch"
let escape_claim site = site ^ ": a Break at each of its sampled allocations escapes the call"

let claim_sweep site f ~uninterrupted =
  let result = sweep_result site f in
  p (branch_claim site) (uninterrupted (Lazy.force result).Sweep.uninterrupted);
  p (escape_claim site) (Sweep.escapes (Lazy.force result))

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

(* Windows has no execute bit for [access] to refuse, and creating a symbolic link there takes a
   privilege a test cannot assume. *)
let posix_leg =
  Verdict.leg ~aggregation:`Environment ~when_:(not Stdlib.Sys.win32)
    ~on:"windows (no execute bit, no unprivileged symbolic link)" ()

let in_posix_leg site f ~uninterrupted =
  let result = sweep_result site f in
  in_leg ~leg:posix_leg (branch_claim site) (fun label ->
      p label (uninterrupted (Lazy.force result).Sweep.uninterrupted));
  in_leg ~leg:posix_leg (escape_claim site) (fun label ->
      p label (Sweep.escapes (Lazy.force result)))

let scratch_dir prefix =
  let dir = Stdlib.Filename.temp_file prefix "" in
  Stdlib.Sys.remove dir;
  Unix.mkdir dir 0o700;
  dir

(* --- the cc backend's executable lookup: [stat] and [access] refusals --- *)

let () =
  let unresolved = function
    | Ok identity -> String.is_prefix identity ~prefix:"unresolved:"
    | Error _ -> false
  in
  let dir = scratch_dir "ocannl_interrupt_lookup_" in
  (* Quoted, as one command token: the lookup splits a command at unquoted whitespace, which a
     temporary directory can contain. *)
  let missing = Stdlib.Filename.concat dir "absent_cc" in
  claim_sweep "executable lookup, missing file"
    (fun () -> Context.Cc_backend.compiler_executable_identity (Stdlib.Filename.quote missing))
    ~uninterrupted:unresolved;
  (* A regular file without the execute bit: [stat] succeeds and [access] refuses. *)
  let plain = Stdlib.Filename.concat dir "plain_cc" in
  Stdio.Out_channel.write_all plain ~data:"";
  Unix.chmod plain 0o600;
  in_posix_leg "executable lookup, non-executable file"
    (fun () -> Context.Cc_backend.compiler_executable_identity (Stdlib.Filename.quote plain))
    ~uninterrupted:unresolved;
  Stdlib.Sys.remove plain;
  Unix.rmdir dir

(* --- the stale-staging sweep behind every atomic publication ([Atomic_file.cleanup_stale]) --- *)

(* A name the sweep owns: [<stem>.ocannl-stage.<pid>.<counter>.<nonce>], fixed-width hex. *)
let staging_name stem =
  stem ^ Utils.Atomic_file.staging_infix ^ "00000001.00000002.0000000000000003"

let () =
  let swept = function Ok () -> true | Error _ -> false in
  let dir = scratch_dir "ocannl_interrupt_sweep_" in
  (* [readdir] refuses a directory that is not there. *)
  claim_sweep "staging sweep, missing directory"
    (fun () -> Utils.Atomic_file.cleanup_stale (Stdlib.Filename.concat dir "absent"))
    ~uninterrupted:swept;
  p "the staging-name fixture is one the sweep owns"
    (Utils.Atomic_file.is_staging_file (staging_name "fixture"));
  (* A staging-named entry [stat] cannot follow: a dangling symbolic link. *)
  let dangling_dir = Stdlib.Filename.concat dir "dangling" in
  Unix.mkdir dangling_dir 0o700;
  let link = Stdlib.Filename.concat dangling_dir (staging_name "link") in
  if not Stdlib.Sys.win32 then Unix.symlink (Stdlib.Filename.concat dir "nowhere") link;
  in_posix_leg "staging sweep, entry it cannot stat"
    (fun () -> Utils.Atomic_file.cleanup_stale dangling_dir)
    ~uninterrupted:swept;
  (* A stale staging-named entry [remove] refuses: a directory, last changed at the epoch. *)
  let stale_dir = Stdlib.Filename.concat dir "stale" in
  Unix.mkdir stale_dir 0o700;
  let entry = Stdlib.Filename.concat stale_dir (staging_name "entry") in
  Unix.mkdir entry 0o700;
  Unix.utimes entry 1. 1.;
  claim_sweep "staging sweep, stale entry it cannot remove"
    (fun () -> Utils.Atomic_file.cleanup_stale stale_dir)
    ~uninterrupted:(fun outcome -> swept outcome && Stdlib.Sys.file_exists entry);
  Unix.rmdir entry;
  Unix.rmdir stale_dir;
  if not Stdlib.Sys.win32 then Stdlib.Sys.remove link;
  Unix.rmdir dangling_dir;
  Unix.rmdir dir

(* --- the cc probes' temporaries ([Cc_backend.with_temporaries]) --- *)

(* Three entries: two files, and between them a directory, which the cleanup's [remove] refuses --
   the raise of that refusal from C is a point inside the cleanup itself. Swept: the allocations the
   cc backend's own code makes, acquiring the slots and cleaning up. After every interrupted run
   both files must be gone. *)
let () =
  let dir = scratch_dir "ocannl_interrupt_temps_" in
  let path name = Stdlib.Filename.concat dir name in
  Unix.mkdir (path "refused") 0o700;
  let acquire temp =
    ignore
      (temp (fun () ->
           Stdio.Out_channel.write_all (path "first") ~data:"";
           path "first")
        : string);
    ignore (temp (fun () -> path "refused") : string);
    ignore
      (temp (fun () ->
           Stdio.Out_channel.write_all (path "last") ~data:"";
           path "last")
        : string)
  in
  let files_gone ~fired_at:_ =
    let gone =
      (not (Stdlib.Sys.file_exists (path "first"))) && not (Stdlib.Sys.file_exists (path "last"))
    in
    List.iter [ "first"; "last" ] ~f:(fun name ->
        if Stdlib.Sys.file_exists (path name) then Stdlib.Sys.remove (path name));
    gone
  in
  let backend_code = function
    | frame :: _ -> String.is_substring frame ~substring:"Cc_backend."
    | [] -> false
  in
  let result =
    Sweep.run ~within:backend_code ~after:files_gone (fun () ->
        Context.Cc_backend.with_temporaries acquire)
  in
  Sweep.report "cc temporaries" result;
  let site = "cc temporaries, cleaned up through a refused removal" in
  p (branch_claim site)
    (Result.is_ok result.Sweep.uninterrupted
    && files_gone ~fired_at:[]
    && Stdlib.Sys.is_directory (path "refused"));
  p (escape_claim site) (Sweep.escapes result);
  p (site ^ ": every interrupted run left neither file behind") (result.Sweep.unclean = 0);
  Unix.rmdir (path "refused");
  Unix.rmdir dir
