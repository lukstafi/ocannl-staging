open Base

type t = {
  seeds : (string, Sketch_families.sketch_params option) Hashtbl.t;
  sinks : (string, int option) Hashtbl.t;
}

let create () = { seeds = Hashtbl.create (module String); sinks = Hashtbl.create (module String) }
let seeds m = m.seeds
let sinks m = m.sinks
