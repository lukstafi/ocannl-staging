(* gh-ocannl-2748: the configuration getters keep two process-global tables, the default each key
   was first read under ([read_defaults]) and the keys read so far ([Utils.accessed_global_args]),
   and any domain may read configuration -- concurrent device opens of distinct ordinals did, which
   is why the CUDA and HIP opens used to serialize their read under their own device lock. Domains
   started together read fresh keys through [Utils.get_global_arg]:

   1. Each domain reads its own disjoint set of keys under one default, so the domains insert
   distinct new keys at the same time and each key is read exactly once. No read may fail, and every
   key must end up marked as read: an insert lost to a concurrent table resize drops a key, and no
   later read of it can put it back.

   2. The domains read every key of a second set in the same order, half under one default and half
   under another, so the first reads of a key race. Exactly one default may be accepted per key and
   every read under the other refused (gh-ocannl-1861): a check-and-set split by another domain's
   read accepts both.

   3. Each domain states, reads back and withdraws its own disjoint share of the registered keys
   [Utils.state_config] accepts, round after round, half through [Utils.state_config] and
   [Utils.unstate_config] and half through [Utils.with_stated_config], while the other domains do
   the same with theirs (gh-ocannl-2817). Every read of a stated key must resolve to the statement,
   and every withdrawn or unscoped key must be stated no more: a table update racing another
   domain's update or lookup loses a statement or brings a withdrawn one back.

   4. A statement is the process's, not a domain's: one domain holds a key stated inside
   [Utils.with_stated_config] while another reads it, then leaves the scope, and the other finds the
   key unstated. Race 3 alone would pass over a per-domain statement table.

   The probe keys of 1 and 2 are unregistered and unset, so each read resolves to its default; the
   keys of 3 are read only while stated. Nothing here needs a backend. *)

open Base
open Verdict.Claims

let num_domains = 8
let keys_per_set = 4096

let fresh_keys =
  Array.init num_domains ~f:(fun d ->
      Array.init keys_per_set ~f:(Printf.sprintf "gh2748_probe_fresh_%d_%d" d))

let contested_keys = Array.init keys_per_set ~f:(Printf.sprintf "gh2748_probe_contested_%d")
let defaults = [| "left"; "right" |]

(* Every domain spins here until all have arrived, so the reads overlap rather than run one domain
   after another. The main domain is one of them, so the spawns stay within a runtime cap of
   [num_domains]; a spawn that fails anyway releases the barrier and joins the workers already
   started before its exception propagates. *)
let run_together (work : int -> 'a) : 'a list =
  let arrived = Atomic.make 0 in
  let participate d =
    Atomic.incr arrived;
    while Atomic.get arrived < num_domains do
      Stdlib.Domain.cpu_relax ()
    done;
    work d
  in
  let started = ref [] in
  (try
     for d = 1 to num_domains - 1 do
       started := Stdlib.Domain.spawn (fun () -> participate d) :: !started
     done
   with e ->
     let backtrace = Stdlib.Printexc.get_raw_backtrace () in
     Atomic.set arrived num_domains;
     List.iter !started ~f:(fun worker -> ignore (Stdlib.Domain.join worker : 'a));
     Stdlib.Printexc.raise_with_backtrace e backtrace);
  let own = participate 0 in
  own :: List.rev_map !started ~f:Stdlib.Domain.join

type outcome = Read of string | Refused | Failed of string

(* A refusal is the gh-ocannl-1861 one, an [Invalid_argument] naming the key; any other exception is
   a table broken under the reads. *)
let read ~default key =
  match Utils.get_global_arg ~default ~arg_name:key with
  | value -> Read value
  | exception Invalid_argument msg when String.is_substring msg ~substring:("ocannl_" ^ key ^ " ")
    ->
      Refused
  | exception e -> Failed (Exn.to_string e)

let () =
  let fresh_reads = run_together (fun d -> Array.map fresh_keys.(d) ~f:(read ~default:"fresh")) in
  p_all ~min:(num_domains * keys_per_set)
    "every concurrent read of a key under its one default returns that default"
    (List.concat_map fresh_reads ~f:Array.to_list) ~f:(function
    | Read value -> String.equal value "fresh"
    | Refused | Failed _ -> false);
  p_all ~min:(num_domains * keys_per_set) "every key read concurrently is marked as read"
    (Array.to_list (Array.concat (Array.to_list fresh_keys)))
    ~f:(Hash_set.mem Utils.accessed_global_args);
  let contested_reads =
    run_together (fun d -> Array.map contested_keys ~f:(read ~default:defaults.(d % 2)))
    |> List.mapi ~f:(fun d reads -> (defaults.(d % 2), reads))
  in
  p_all ~min:keys_per_set
    "every key first read concurrently under two defaults accepts exactly one of them and refuses \
     every read under the other"
    (List.init keys_per_set ~f:Fn.id) ~f:(fun i ->
      let accepted, refused, failed =
        List.partition3_map contested_reads ~f:(fun (default, reads) ->
            match reads.(i) with
            | Read value -> `Fst (default, value)
            | Refused -> `Snd default
            | Failed msg -> `Trd msg)
      in
      match List.dedup_and_sort ~compare:String.compare (List.map accepted ~f:fst) with
      | [ winner ] ->
          List.is_empty failed
          && List.for_all accepted ~f:(fun (_, value) -> String.equal value winner)
          && List.for_all refused ~f:(fun loser -> not (String.equal loser winner))
      | _ -> false)

(* The registered keys a program may state and read through [Utils.get_global_arg]: no typed getter
   owns their default, nothing has read them yet, and [Utils.state_config] does not refuse them. *)
let stateable_keys =
  Set.to_list Utils.known_config_keys
  |> List.filter ~f:(fun key ->
      Option.is_none (Utils.registered_config_default key)
      && (not (Hash_set.mem Utils.accessed_global_args key))
      &&
      match Utils.state_config ~key ~data:"probe" with
      | () ->
          Utils.unstate_config key;
          true
      | exception Invalid_argument _ -> false)
  |> Array.of_list

let statement_rounds = 2000

(* One domain's rounds over its own keys; the mismatches it saw, by key and round. *)
let state_and_read d =
  let own = Array.filteri stateable_keys ~f:(fun i _ -> i % num_domains = d) in
  let mismatches = ref [] in
  let note round key what =
    mismatches := Printf.sprintf "%s (round %d): %s" key round what :: !mismatches
  in
  let read_back round key data =
    match Utils.get_global_arg_with_source ~default:"" ~arg_name:key with
    | value, Utils.From_in_process when String.equal value data -> ()
    | value, _ -> note round key (Printf.sprintf "read %S, stated %S" value data)
    | exception e -> note round key (Exn.to_string e)
  in
  let withdrawn round key =
    Option.iter (Utils.stated_config key) ~f:(fun data ->
        note round key (Printf.sprintf "still stated as %S" data))
  in
  for round = 1 to statement_rounds do
    let settings =
      Array.to_list (Array.map own ~f:(fun key -> (key, Printf.sprintf "d%d_r%d" d round)))
    in
    if d % 2 = 0 then (
      List.iter settings ~f:(fun (key, data) -> Utils.state_config ~key ~data);
      List.iter settings ~f:(fun (key, data) -> read_back round key data);
      List.iter settings ~f:(fun (key, _) -> Utils.unstate_config key))
    else
      Utils.with_stated_config settings (fun () ->
          List.iter settings ~f:(fun (key, data) -> read_back round key data));
    Array.iter own ~f:(withdrawn round)
  done;
  (Array.length own, List.rev !mismatches)

let () =
  let outcomes = run_together state_and_read in
  List.iteri outcomes ~f:(fun d (_, mismatches) ->
      Option.iter (List.hd mismatches) ~f:(fun first ->
          Stdlib.Printf.eprintf "domain %d: %d mismatches, first: %s (not part of the golden)\n%!" d
            (List.length mismatches) first));
  p_all ~min:num_domains
    "every domain stating, scoping and withdrawing its own keys while the others do reads back \
     each statement and finds each withdrawn key unstated"
    outcomes ~f:(fun (owned, mismatches) -> owned >= 2 && List.is_empty mismatches)

let () =
  let key = stateable_keys.(0) in
  let stated = Atomic.make false
  and read_done = Atomic.make false
  and scope_left = Atomic.make false in
  let await flag =
    while not (Atomic.get flag) do
      Stdlib.Domain.cpu_relax ()
    done
  in
  let reader =
    Stdlib.Domain.spawn (fun () ->
        await stated;
        let inside = Utils.get_global_arg_with_source ~default:"" ~arg_name:key in
        Atomic.set read_done true;
        await scope_left;
        (inside, Utils.stated_config key))
  in
  Utils.with_stated_config
    [ (key, "handoff") ]
    (fun () ->
      Atomic.set stated true;
      await read_done);
  Atomic.set scope_left true;
  let inside, after = Stdlib.Domain.join reader in
  p "a key stated inside one domain's scope reads as that statement from another domain"
    (match inside with value, Utils.From_in_process -> String.equal value "handoff" | _ -> false);
  p "a key whose scope one domain has left is unstated for another domain" (Option.is_none after)
