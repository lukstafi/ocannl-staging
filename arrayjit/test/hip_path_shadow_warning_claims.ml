(* gh-ocannl-2806: the HIP backend's one-time warning that comgr may read its own ROCm root's
   headers ahead of [HIP_PATH]'s, spelled once for both alternatives of the hipjit [select]
   (gh-ocannl-1703). [test_hip_path_shadow_warning.real.ml] runs them on [Hip_backend]'s pure
   predicate wherever hipjit is installed (no device or SDK needed);
   [test_hip_path_shadow_warning.missing.ml] in a leg closed for an environment reason. The
   [ROCM_PATH]-set and [HIP_PATH]-unset claims are the negative controls of the warning ones. *)

open Verdict.Claims

(* [check] is [Hip_backend.hip_path_warning_once] with a fresh flag per [run]; [tag] its prefix. The
   default root is /usr throughout, as on the distro stack. *)
let run ~leg ~tag ~fresh_check =
  let claim label holds = in_leg ~leg label (fun label -> p label (holds ())) in
  let warns hip_path = function
    | Some warning ->
        Base.String.is_prefix warning ~prefix:tag
        && Base.String.is_substring warning ~substring:("HIP_PATH=" ^ hip_path ^ " ")
    | None -> false
  in
  let usr = Some "/usr" in
  claim
    "with HIP_PATH naming a tree other than the default root and ROCM_PATH unset, the first check \
     returns the warning naming HIP_PATH and a second check returns nothing" (fun () ->
      let check = fresh_check () in
      let first = check ~hip_path:(Some "/sdk") ~rocm_path:None ~default_root:usr in
      let second = check ~hip_path:(Some "/sdk") ~rocm_path:None ~default_root:usr in
      warns "/sdk" first && Option.is_none second);
  claim
    "with ROCM_PATH empty, or no default root at all, a HIP_PATH tree still warns at the first \
     check" (fun () ->
      warns "/sdk" ((fresh_check ()) ~hip_path:(Some "/sdk") ~rocm_path:(Some "") ~default_root:usr)
      && warns "/sdk" ((fresh_check ()) ~hip_path:(Some "/sdk") ~rocm_path:None ~default_root:None));
  claim "with HIP_PATH naming the default root and ROCM_PATH unset, the first check is silent"
    (fun () -> Option.is_none ((fresh_check ()) ~hip_path:usr ~rocm_path:None ~default_root:usr));
  claim "with ROCM_PATH set beside a HIP_PATH tree, the first check is silent" (fun () ->
      Option.is_none
        ((fresh_check ()) ~hip_path:(Some "/sdk") ~rocm_path:(Some "/sdk") ~default_root:usr));
  claim "with HIP_PATH unset or empty, the first check is silent" (fun () ->
      Option.is_none ((fresh_check ()) ~hip_path:None ~rocm_path:None ~default_root:usr)
      && Option.is_none ((fresh_check ()) ~hip_path:(Some "") ~rocm_path:None ~default_root:usr));
  claim
    "the flag records an emitted warning: a silent check with HIP_PATH naming the default root \
     leaves it, the next check with HIP_PATH switched to another tree warns, and a third check is \
     silent" (fun () ->
      let check = fresh_check () in
      let silent_first = check ~hip_path:usr ~rocm_path:None ~default_root:usr in
      let switched = check ~hip_path:(Some "/sdk") ~rocm_path:None ~default_root:usr in
      let third = check ~hip_path:(Some "/sdk") ~rocm_path:None ~default_root:usr in
      Option.is_none silent_first && warns "/sdk" switched && Option.is_none third)
