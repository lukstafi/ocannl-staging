(* gh-ocannl-2806: with HIP_PATH naming a tree and ROCM_PATH unset or empty, comgr searches its own
   ROCm root's include directory ahead of HIP_PATH's, so hiprtc reads another tree's headers than
   HIP_PATH names, and the backend says so once on stderr. The shadowed tree is the issue's original
   shape: its [include/hip] links to the SDK's headers, so only a tree's position in the search
   order, not a header's realpath, tells the two apart. Each case re-runs this executable as a fresh
   child, since comgr reads ROCM_PATH once per process and the backend checks once per process.

   Every child starts from an environment with the include-path overrides cleared and gets only its
   case's. The SDK root is discovered by such a child, so a parent shell carrying the remedy
   ([HIP_PATH] and [ROCM_PATH] naming another tree) does not leak into the controls. The SDK-root
   control assumes the SDK [hip_include_options] finds there is comgr's own root, as on a distro or
   a vendor-only ROCm install; on a box mixing the two the warning there is truthful. *)

open Base

let backend_name = String.lowercase (Utils.get_global_arg ~arg_name:"backend" ~default:"")

let child_compiles () =
  List.iter [ "hip_path_shadow_a"; "hip_path_shadow_b" ] ~f:(fun name ->
      let (_ : Hiprtc.compile_to_code_result) =
        Hip_backend.Impl.hip_to_code ~name
          (Printf.sprintf {|extern "C" __global__ void %s() {}|} name)
      in
      ());
  Stdio.printf "compiled\n%!"

(* The first compile runs under the SDK root, the second after [HIP_PATH] switches to the tree named
   in [HIP_PATH_SHADOW_TEST_SWITCH_TO], in one process sharing the backend's and comgr's caches. *)
let child_switch () =
  let compile name =
    let (_ : Hiprtc.compile_to_code_result) =
      Hip_backend.Impl.hip_to_code ~name
        (Printf.sprintf {|extern "C" __global__ void %s() {}|} name)
    in
    ()
  in
  compile "hip_path_switch_a";
  Unix.putenv "HIP_PATH" (Stdlib.Sys.getenv "HIP_PATH_SHADOW_TEST_SWITCH_TO");
  compile "hip_path_switch_b";
  Stdio.printf "compiled\n%!"

let child_discover () =
  Stdio.printf "sdk-include=%s\n%!"
    (Option.value ~default:""
       (List.find_map (Hip_backend.hip_include_options ()) ~f:(String.chop_prefix ~prefix:"-I")))

let child_timing_identity () =
  let ctx = Context.hip () in
  match Context.timing_identity ctx with
  | Some _ -> Stdio.printf "compiled\n%!"
  | None -> Stdio.printf "no timing identity\n%!"

let rec copy_tree ~src ~dst =
  if Stdlib.Sys.is_directory src then (
    Stdlib.Sys.mkdir dst 0o755;
    Array.iter (Stdlib.Sys.readdir src) ~f:(fun entry ->
        copy_tree ~src:(Stdlib.Filename.concat src entry) ~dst:(Stdlib.Filename.concat dst entry)))
  else Stdio.Out_channel.write_all dst ~data:(Stdio.In_channel.read_all src)

let rec remove_tree path =
  match Unix.lstat path with
  | { Unix.st_kind = Unix.S_DIR; _ } ->
      Array.iter (Stdlib.Sys.readdir path) ~f:(fun entry ->
          remove_tree (Stdlib.Filename.concat path entry));
      Stdlib.Sys.rmdir path
  | _ -> Stdlib.Sys.remove path

let read_lines path =
  Exn.protect
    ~f:(fun () -> Stdio.In_channel.read_lines path)
    ~finally:(fun () -> Stdlib.Sys.remove path)

(* The overrides that select an include tree or the comgr cache, cleared for every child. *)
let cleared =
  [
    "HIP_PATH=";
    "ROCM_PATH=";
    "LOCALAPPDATA=";
    "OCANNL_HIP_EXTRA_COMPILE_OPTIONS=";
    "AMD_COMGR_CACHE=";
    "AMD_COMGR_CACHE_DIR=";
  ]

let run_child ~label ~mode ~extra_env =
  let exe = Stdlib.Sys.executable_name in
  let out = Stdlib.Filename.temp_file "ocannl-hip-path-shadow-" ".out" in
  let err = Stdlib.Filename.temp_file "ocannl-hip-path-shadow-" ".err" in
  let open_w path = Unix.openfile path [ Unix.O_WRONLY; Unix.O_TRUNC ] 0o600 in
  let fd_out = open_w out and fd_err = open_w err in
  let inherited =
    Array.filter (Unix.environment ()) ~f:(fun binding ->
        not (List.exists cleared ~f:(fun prefix -> String.is_prefix binding ~prefix)))
  in
  let env = Array.append (Array.of_list extra_env) inherited in
  let pid = Unix.create_process_env exe [| exe; "child"; mode |] env Unix.stdin fd_out fd_err in
  Unix.close fd_out;
  Unix.close fd_err;
  let _, status = Unix.waitpid [] pid in
  let out = read_lines out and err = read_lines err in
  List.iter (out @ err) ~f:(Stdio.eprintf "child[%s]: %s (not part of the golden)\n%!" label);
  let compiled =
    (match status with Unix.WEXITED 0 -> true | _ -> false)
    && List.mem out "compiled" ~equal:String.equal
  in
  (out, compiled, List.filter err ~f:(String.is_prefix ~prefix:Hip_backend.hip_path_shadowed_tag))

(* The SDK include directory a child with the overrides cleared finds. *)
let sdk_include_dir =
  lazy
    (let out, _, _ = run_child ~label:"discover" ~mode:"discover" ~extra_env:[] in
     List.find_map out ~f:(String.chop_prefix ~prefix:"sdk-include=")
     |> Option.filter ~f:(fun dir -> not (String.is_empty dir)))

(* [linked/include/hip] links to the SDK's headers (the shadowed tree), [copied/include/hip] copies
   them (a separate tree for -I overrides), [cache/] is a fresh comgr cache directory. *)
let scratch =
  lazy
    (Option.map (Lazy.force sdk_include_dir) ~f:(fun include_dir ->
         let root = Stdlib.Filename.temp_dir "ocannl-hip-path-shadow-" "" in
         Stdlib.at_exit (fun () -> remove_tree root);
         List.iter [ "/linked"; "/linked/include"; "/copied"; "/copied/include"; "/cache" ]
           ~f:(fun d -> Stdlib.Sys.mkdir (root ^ d) 0o755);
         Unix.symlink (include_dir ^ "/hip") (root ^ "/linked/include/hip");
         copy_tree ~src:(include_dir ^ "/hip") ~dst:(root ^ "/copied/include/hip");
         root))

let has_sdk_tree () = Option.is_some (Lazy.force scratch)
let root () = Option.value_exn (Lazy.force scratch)
let sdk_root () = Stdlib.Filename.dirname (Option.value_exn (Lazy.force sdk_include_dir))
let cache_off = "AMD_COMGR_CACHE=0"

(* Exactly one warning, and it names the linked tree as the one searched behind another. *)
let one_warning_naming_the_tree (_, compiled, warnings) =
  compiled
  &&
  match warnings with
  | [ warning ] ->
      String.is_substring warning ~substring:(Printf.sprintf "ahead of %s/linked/include" (root ()))
  | _ -> false

let warns_once case =
  let linked = "HIP_PATH=" ^ root () ^ "/linked" in
  match case with
  | `Compiles_rocm_path_unset ->
      one_warning_naming_the_tree
        (run_child ~label:"unset" ~mode:"compiles" ~extra_env:[ cache_off; linked ])
  | `Compiles_rocm_path_empty ->
      one_warning_naming_the_tree
        (run_child ~label:"empty" ~mode:"compiles" ~extra_env:[ cache_off; linked; "ROCM_PATH=" ])
  | `Timing_identity_only ->
      one_warning_naming_the_tree
        (run_child ~label:"identity" ~mode:"identity" ~extra_env:[ cache_off; linked ])
  | `Environment_switched_in_process ->
      one_warning_naming_the_tree
        (run_child ~label:"switch" ~mode:"switch"
           ~extra_env:
             [
               cache_off;
               "HIP_PATH=" ^ sdk_root ();
               "HIP_PATH_SHADOW_TEST_SWITCH_TO=" ^ root () ^ "/linked";
             ])
  | `Hip_only_include_override ->
      one_warning_naming_the_tree
        (run_child ~label:"hip-only-override" ~mode:"compiles"
           ~extra_env:
             [
               cache_off;
               linked;
               "OCANNL_HIP_EXTRA_COMPILE_OPTIONS=-I" ^ root () ^ "/copied/include";
             ])
  | `Cache_enabled ->
      let cached label =
        run_child ~label ~mode:"compiles"
          ~extra_env:[ "AMD_COMGR_CACHE=1"; "AMD_COMGR_CACHE_DIR=" ^ root () ^ "/cache"; linked ]
      in
      (* A cache that hides the dependency list turns the warning conditional: either variant names
         HIP_PATH. *)
      let one_warning (_, compiled, warnings) =
        compiled
        &&
        match warnings with
        | [ warning ] -> String.is_substring warning ~substring:linked
        | _ -> false
      in
      let first = cached "cache-first" in
      let populated = not (Array.is_empty (Stdlib.Sys.readdir (root () ^ "/cache"))) in
      let second = cached "cache-second" in
      one_warning first && populated && one_warning second

let silent case =
  let _, compiled, warnings =
    match case with
    | `Rocm_path_names_the_tree ->
        let tree = root () ^ "/linked" in
        run_child ~label:"rocm-path-set" ~mode:"compiles"
          ~extra_env:[ cache_off; "HIP_PATH=" ^ tree; "ROCM_PATH=" ^ tree ]
    | `Hip_path_is_the_sdk_root ->
        run_child ~label:"sdk-root" ~mode:"compiles"
          ~extra_env:[ cache_off; "HIP_PATH=" ^ sdk_root () ]
    | `Explicit_include_override ->
        run_child ~label:"override" ~mode:"compiles"
          ~extra_env:
            [
              cache_off;
              "HIP_PATH=" ^ sdk_root ();
              "OCANNL_HIP_EXTRA_COMPILE_OPTIONS=-I" ^ root () ^ "/copied/include";
            ]
  in
  compiled && List.is_empty warnings

let () =
  match List.tl_exn (Array.to_list Stdlib.Sys.argv) with
  | [ "child"; "compiles" ] -> child_compiles ()
  | [ "child"; "identity" ] -> child_timing_identity ()
  | [ "child"; "switch" ] -> child_switch ()
  | [ "child"; "discover" ] -> child_discover ()
  | _ ->
      Stdio.eprintf "backend: %s (not part of the golden)\n%!" backend_name;
      let leg = Verdict.leg ~when_:(String.equal backend_name "hip") ~on:backend_name () in
      Hip_path_shadow_warning_claims.run ~leg ~has_sdk_tree ~warns_once ~silent
