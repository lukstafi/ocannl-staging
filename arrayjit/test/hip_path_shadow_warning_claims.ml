(* gh-ocannl-2806: the HIP backend's one-time warning that hiprtc reads another tree's headers than
   [HIP_PATH]'s, spelled once for both alternatives of the hipjit [select] (gh-ocannl-1703).
   [test_hip_path_shadow_warning.real.ml] runs them in a leg open on the hip backend;
   [test_hip_path_shadow_warning.missing.ml] in a leg closed for an environment reason. The
   [ROCM_PATH]-set claim is the negative control of the other two. *)

open Verdict.Claims

let run ~leg ~has_sdk_tree ~warns_once ~silent =
  let on = "no HIP SDK include tree to copy" in
  let claim label holds =
    in_leg ~leg label (fun label ->
        gated ~when_:(has_sdk_tree ()) ~on ~aggregation:`Environment label (holds ()))
  in
  claim
    "with HIP_PATH naming a copied SDK tree and ROCM_PATH unset, two HIP compiles print the \
     shadowing warning exactly once, naming that tree's header" (fun () ->
      warns_once ~rocm_path:`Unset);
  claim
    "with HIP_PATH naming a copied SDK tree and ROCM_PATH empty, two HIP compiles print the \
     shadowing warning exactly once, naming that tree's header" (fun () ->
      warns_once ~rocm_path:`Empty);
  claim
    "with ROCM_PATH naming the same tree as HIP_PATH, two HIP compiles succeed and print no \
     shadowing warning"
    silent
