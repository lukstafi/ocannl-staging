(* gh-ocannl-2806: with HIP_PATH naming an SDK tree and ROCM_PATH unset or empty, comgr searches its
   own ROCm root's include directory ahead of HIP_PATH's, so hiprtc compiles another tree's headers
   than the one HIP_PATH names, and the backend says so once on stderr. The tree is a COPY of the
   SDK's [hip/] headers, so the file hiprtc reads differs from the tree's by path and by realpath.
   Each case re-runs this executable as a fresh child, since comgr reads ROCM_PATH once per process
   and the backend checks once per process. *)

open Base

let backend_name = String.lowercase (Utils.get_global_arg ~arg_name:"backend" ~default:"")

let child () =
  List.iter [ "hip_path_shadow_a"; "hip_path_shadow_b" ] ~f:(fun name ->
      let (_ : Hiprtc.compile_to_code_result) =
        Hip_backend.Impl.hip_to_code ~name
          (Printf.sprintf {|extern "C" __global__ void %s() {}|} name)
      in
      ());
  Stdio.printf "compiled\n%!"

let rec copy_tree ~src ~dst =
  if Stdlib.Sys.is_directory src then (
    Stdlib.Sys.mkdir dst 0o755;
    Array.iter (Stdlib.Sys.readdir src) ~f:(fun entry ->
        copy_tree ~src:(Stdlib.Filename.concat src entry) ~dst:(Stdlib.Filename.concat dst entry)))
  else Stdio.Out_channel.write_all dst ~data:(Stdio.In_channel.read_all src)

let rec remove_tree path =
  if Stdlib.Sys.is_directory path then (
    Array.iter (Stdlib.Sys.readdir path) ~f:(fun entry ->
        remove_tree (Stdlib.Filename.concat path entry));
    Stdlib.Sys.rmdir path)
  else Stdlib.Sys.remove path

(* The SDK root whose [include/] holds a copy of the HIP SDK's [hip/] headers. *)
let tree =
  lazy
    (Option.map
       (List.find_map (Hip_backend.hip_include_options ()) ~f:(String.chop_prefix ~prefix:"-I"))
       ~f:(fun include_dir ->
         let root = Stdlib.Filename.temp_dir "ocannl-hip-path-shadow-" "" in
         Stdlib.at_exit (fun () -> remove_tree root);
         Stdlib.Sys.mkdir (root ^ "/include") 0o755;
         copy_tree ~src:(include_dir ^ "/hip") ~dst:(root ^ "/include/hip");
         root))

let read_lines path =
  Exn.protect
    ~f:(fun () -> Stdio.In_channel.read_lines path)
    ~finally:(fun () -> Stdlib.Sys.remove path)

let run_child ~mode ~extra_env =
  let exe = Stdlib.Sys.executable_name in
  let out = Stdlib.Filename.temp_file "ocannl-hip-path-shadow-" ".out" in
  let err = Stdlib.Filename.temp_file "ocannl-hip-path-shadow-" ".err" in
  let open_w path = Unix.openfile path [ Unix.O_WRONLY; Unix.O_TRUNC ] 0o600 in
  let fd_out = open_w out and fd_err = open_w err in
  (* comgr's compilation cache (default from ROCm 7.2) hides the dependency list the backend's check
     reads, and the check then stays silent, so the children turn it off. *)
  let inherited =
    Array.filter (Unix.environment ()) ~f:(fun binding ->
        not
          (List.exists [ "HIP_PATH="; "ROCM_PATH="; "AMD_COMGR_CACHE=" ] ~f:(fun prefix ->
               String.is_prefix binding ~prefix)))
  in
  let env = Array.append (Array.of_list ("AMD_COMGR_CACHE=0" :: extra_env)) inherited in
  let pid = Unix.create_process_env exe [| exe; "child" |] env Unix.stdin fd_out fd_err in
  Unix.close fd_out;
  Unix.close fd_err;
  let _, status = Unix.waitpid [] pid in
  let out = read_lines out and err = read_lines err in
  List.iter (out @ err) ~f:(Stdio.eprintf "child[%s]: %s (not part of the golden)\n%!" mode);
  let compiled =
    (match status with Unix.WEXITED 0 -> true | _ -> false)
    && List.mem out "compiled" ~equal:String.equal
  in
  let warnings = List.filter err ~f:(String.is_prefix ~prefix:Hip_backend.hip_path_shadowed_tag) in
  (compiled, warnings)

let has_sdk_tree () = Option.is_some (Lazy.force tree)

let warns_once ~rocm_path =
  let root = Option.value_exn (Lazy.force tree) in
  let mode, extra_env =
    match rocm_path with
    | `Unset -> ("rocm-path-unset", [ "HIP_PATH=" ^ root ])
    | `Empty -> ("rocm-path-empty", [ "HIP_PATH=" ^ root; "ROCM_PATH=" ])
  in
  let compiled, warnings = run_child ~mode ~extra_env in
  compiled
  &&
  match warnings with
  | [ warning ] -> String.is_substring warning ~substring:(root ^ "/include/hip/hip_fp16.h")
  | _ -> false

let silent () =
  let root = Option.value_exn (Lazy.force tree) in
  let compiled, warnings =
    run_child ~mode:"rocm-path-set" ~extra_env:[ "HIP_PATH=" ^ root; "ROCM_PATH=" ^ root ]
  in
  compiled && List.is_empty warnings

let () =
  match List.tl_exn (Array.to_list Stdlib.Sys.argv) with
  | [ "child" ] -> child ()
  | _ ->
      Stdio.eprintf "backend: %s (not part of the golden)\n%!" backend_name;
      let leg = Verdict.leg ~when_:(String.equal backend_name "hip") ~on:backend_name () in
      Hip_path_shadow_warning_claims.run ~leg ~has_sdk_tree ~warns_once ~silent
