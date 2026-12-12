(* gh-ocannl-1579, narrowed by gh-ocannl-2846: the open-node reader's rules, put to synthesized
   sources -- each form it must refuse beside the nearest legitimate code it must accept. The
   shipping scanner's own negative control is open_node_scan_control, over a committed fixture
   tree. *)
open Base
open Verdict.Claims
module Scan = Test_scan.Open_node_scan

(* A stand-in tnode.ml: [create] mints a uid, [create_pair] returns a node with its host buffer
   through [create], [find] mints none. *)
let tnode =
  "let fresh_uid =\n\
  \  let next = ref 0 in\n\
  \  fun () ->\n\
  \    Int.incr next;\n\
  \    !next\n\
   let create () = { uid = fresh_uid () }\n\
   let create_pair () = (create (), lazy ())\n\
   let find () = { uid = -1 }\n"

let derive source =
  Test_scan.Scan_attempt.attempted ~what:"open-node cases" ~name:(String.prefix source 60)
    ~default:{ Scan.names = []; derivation_findings = [ "<the scan failed>" ] } (fun () ->
      Scan.derive_creators ~file:"arrayjit/lib/tnode.ml" source)

let creators = derive tnode

(* A stand-in tnode.mli over the stand-in tnode.ml: [decls] are its declarations. *)
let exports decls =
  Test_scan.Scan_attempt.attempted ~what:"open-node cases" ~name:(String.prefix decls 60)
    ~default:{ Scan.exported = []; internal = []; findings = [ "<the scan failed>" ] } (fun () ->
      Scan.check_exports ~file:"arrayjit/lib/tnode.mli" ~creators decls)

let alerted name = Printf.sprintf "val %s : unit -> int [@@alert frontend_unrecorded \"m\"]\n" name
let bare name = Printf.sprintf "val %s : unit -> int\n" name

let refused decls name =
  List.exists (exports decls).findings
    ~f:(String.is_substring ~substring:("Tnode." ^ name ^ " creates a node"))

let () =
  (* The derivation. *)
  p "the creators are the values reaching fresh_uid, transitively"
    (List.equal String.equal creators.names [ "create"; "create_pair" ]);
  p_empty "the derivation of the stand-in refuses nothing" ~over:creators.names
    creators.derivation_findings;
  p "a tnode.ml with no top-level fresh_uid is refused"
    (List.exists (derive "let create () = { uid = 0 }").derivation_findings ~f:(fun f ->
         String.is_substring f ~substring:"no top-level fresh_uid"));
  p "a local fresh_uid shadowing the top-level one mints nothing"
    (List.equal String.equal
       (derive (tnode ^ "let fake () = let fresh_uid () = 0 in fresh_uid ()\n")).names
       [ "create"; "create_pair" ]);
  p "a uid minted inside a nested module is refused, not ignored"
    (List.exists
       (derive (tnode ^ "module M = struct let mk () = { uid = fresh_uid () } end\n"))
         .derivation_findings ~f:(fun f -> String.is_substring f ~substring:"cannot name"));
  (* The exports. *)
  (let e = exports (alerted "create" ^ alerted "create_pair" ^ bare "find") in
   p_empty "every exported creator alerted, a non-creator bare: nothing is refused" ~over:e.exported
     e.findings);
  let reads_create ~alerted:expected label decls =
    p_exists label (exports decls).exported ~f:(fun { Scan.creator; alerted } ->
        String.equal creator "create" && Bool.equal alerted expected)
  in
  p "a wrapper is a creator: exporting it bare is refused even with create alerted"
    (refused (alerted "create" ^ bare "create_pair") "create_pair");
  reads_create ~alerted:true "and create itself, alerted, is read as alerted"
    (alerted "create" ^ bare "create_pair");
  reads_create ~alerted:true "the alert spelled ocaml.alert counts"
    (alerted "create_pair" ^ "val create : unit -> int [@@ocaml.alert frontend_unrecorded \"m\"]\n");
  reads_create ~alerted:true "the alert's bare name, with no message, counts"
    (alerted "create_pair" ^ "val create : unit -> int [@@alert frontend_unrecorded]\n");
  reads_create ~alerted:false "an alert of another name does not count"
    (alerted "create_pair" ^ "val create : unit -> int [@@alert deprecated \"m\"]\n");
  p "and is refused"
    (refused
       (alerted "create_pair" ^ "val create : unit -> int [@@alert deprecated \"m\"]\n")
       "create");
  (let e = exports (alerted "create") in
   p_exists "a creator the interface does not declare is internal" e.internal
     ~f:(String.equal "create_pair");
   p_empty "and is not refused" ~over:e.exported e.findings);
  p "a declaration nested in a module is not read as the export"
    (refused
       (alerted "create_pair" ^ "module M : sig " ^ alerted "create" ^ "end\n" ^ bare "create")
       "create");
  reads_create ~alerted:false "an alert payload the compiler ignores does not count"
    (alerted "create_pair" ^ "val create : unit -> int [@@alert frontend_unrecorded 0]\n");
  p "a creator exported bare through include sig is refused"
    (refused (alerted "create" ^ "include sig " ^ bare "create_pair" ^ "end\n") "create_pair");
  reads_create ~alerted:true "a creator declared with its alert inside include sig is read"
    ("include sig " ^ alerted "create" ^ "end\n" ^ alerted "create_pair");
  p "an alerted declaration in include sig shadowed by a later bare one is refused"
    (refused
       ("include sig " ^ alerted "create_pair" ^ "end\n" ^ alerted "create" ^ bare "create_pair")
       "create_pair");
  reads_create ~alerted:true
    "a bare declaration in include sig shadowed by a later alerted one is read as alerted"
    ("include sig " ^ bare "create" ^ "end\n" ^ alerted "create" ^ alerted "create_pair");
  p "an undeclared creator beside an include of a named module type is refused, fail-closed"
    (List.exists (exports (alerted "create" ^ "include Comparator.S with type t := t\n")).findings
       ~f:(String.is_substring ~substring:"Tnode.create_pair creates a node"));
  (* Failure routing. *)
  p "an interface that does not parse is the input's fault, not the scanner's"
    (match
       Test_scan.Scan_attempt.run (fun () -> Scan.check_exports ~file:"x.mli" ~creators "val = (")
     with
    | Unparsed _ -> true
    | Scanned _ | Raised _ -> false)
