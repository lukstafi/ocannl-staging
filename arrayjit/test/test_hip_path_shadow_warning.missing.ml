(* Selected where hipjit is unavailable. The test's subject is then absent for an environment
   reason, not a verdict about whichever runtime backend was requested. *)

let () =
  Hip_path_shadow_warning_claims.run
    ~leg:(Verdict.leg ~aggregation:`Environment ~when_:false ~on:"hipjit unavailable" ()) ~tag:""
    ~fresh_check:(fun () ->
      failwith "hip_path_shadow_warning: the hipjit-unavailable leg is closed")
