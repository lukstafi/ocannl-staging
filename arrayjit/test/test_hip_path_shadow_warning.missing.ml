(* Selected where hipjit is unavailable. The test's subject is then absent for an environment
   reason, not a verdict about whichever runtime backend was requested. *)

let unreachable _ = failwith "hip_path_shadow_warning: the hipjit-unavailable leg is closed"

let () =
  Hip_path_shadow_warning_claims.run
    ~leg:(Verdict.leg ~aggregation:`Environment ~when_:false ~on:"hipjit unavailable" ())
    ~has_sdk_tree:unreachable
    ~warns_once:(fun ~rocm_path:_ -> unreachable ())
    ~silent:unreachable
