(* gh-ocannl-2806: the HIP backend's one-time warning that comgr searches its own ROCm root's
   include directory ahead of [HIP_PATH]'s, spelled once for both alternatives of the hipjit
   [select] (gh-ocannl-1703). [test_hip_path_shadow_warning.real.ml] runs them in a leg open on the
   hip backend; [test_hip_path_shadow_warning.missing.ml] in a leg closed for an environment reason.
   The silent claims are the negative controls of the warning ones. *)

open Verdict.Claims

let run ~leg ~has_sdk_tree ~warns_once ~silent =
  let leg =
    Verdict.sub_leg ~aggregation:`Environment leg
      ~when_:(lazy (has_sdk_tree ()))
      ~on:"no HIP SDK include tree to redirect to"
  in
  let claim label holds = in_leg ~leg label (fun label -> p label (holds ())) in
  claim
    "with HIP_PATH naming a tree whose include/hip links to the SDK's and ROCM_PATH unset, two HIP \
     compiles warn exactly once that comgr's root is searched ahead of that tree" (fun () ->
      warns_once `Compiles_rocm_path_unset);
  claim "with HIP_PATH naming that tree and ROCM_PATH empty, two HIP compiles warn exactly once"
    (fun () -> warns_once `Compiles_rocm_path_empty);
  claim
    "with HIP_PATH naming that tree and ROCM_PATH unset, a process that only completes a HIP \
     timing identity warns exactly once" (fun () -> warns_once `Timing_identity_only);
  claim
    "a process whose first compile runs with HIP_PATH naming the SDK root and whose second runs \
     after HIP_PATH is switched to that tree warns exactly once, naming that tree" (fun () ->
      warns_once `Environment_switched_in_process);
  claim
    "with HIP_PATH naming that tree and hip_extra_compile_options naming a separate hip-only tree \
     with -I, two HIP compiles still warn exactly once" (fun () ->
      warns_once `Hip_only_include_override);
  claim
    "with comgr's compilation cache on, a first process that populates it and a second each warn \
     exactly once" (fun () -> warns_once `Cache_enabled);
  claim "with ROCM_PATH naming the same tree as HIP_PATH, two HIP compiles succeed and warn nothing"
    (fun () -> silent `Rocm_path_names_the_tree);
  claim
    "with HIP_PATH naming the SDK root comgr itself uses and ROCM_PATH unset, two HIP compiles \
     warn nothing" (fun () -> silent `Hip_path_is_the_sdk_root);
  claim
    "with HIP_PATH naming the SDK root and hip_extra_compile_options naming a separate tree with \
     -I, two HIP compiles warn nothing" (fun () -> silent `Explicit_include_override)
