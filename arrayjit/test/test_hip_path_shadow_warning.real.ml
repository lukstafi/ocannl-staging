(* gh-ocannl-2806: the claims on [Hip_backend.hip_path_warning_once], each with a flag of its own.
   The predicate reads no environment and opens no device, so the leg is open wherever hipjit is
   installed, whichever runtime backend the run selects. *)

let () =
  Hip_path_shadow_warning_claims.run ~leg:(Verdict.leg ~when_:true ~on:"hipjit installed" ())
    ~tag:Hip_backend.hip_path_shadowed_tag ~fresh_check:(fun () ->
      let checked = Stdlib.Atomic.make false in
      fun ~hip_path ~rocm_path ~default_root ->
        Hip_backend.hip_path_warning_once ~checked ~hip_path ~rocm_path ~default_root)
