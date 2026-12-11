(* The calibration tools' refusal of their arguments. It exits 64 (EX_USAGE), never 2: OCaml exits 2
   on an uncaught exception, and a driver such as benchmarks/gh1253_cells.sh must tell arguments it
   passed wrongly (no requested fit can exist, so it stops) from a run that crashed under valid
   ones. *)

let refuse message =
  Stdio.eprintf "%s\n%!" message;
  Stdlib.exit 64
