(* tools/comment-only-check.sh's engine (gh-ocannl-2798): whether two versions of one OCaml source
   differ only in comments and whitespace. Each version is parsed by the compiler's own parser, so
   nested comments, string, quoted-string and character literals are read exactly as the compiler
   reads them. Two versions are code-identical when their parse trees are equal once every location
   is erased and every documentation attribute ([(** ... *)], i.e. [ocaml.doc] / [ocaml.text]) is
   dropped. Parentheses the parser does not keep in the tree compare equal too.

   Usage: comment_only_check.ml (PATH BASE-FILE HEAD-FILE)...

   PATH ends in [.ml] (an implementation) or [.mli] (an interface); BASE-FILE and HEAD-FILE hold its
   two versions. One tab-separated line per PATH on stdout, in argument order: - [SAME PATH] the
   trees are equal, and so is every position (line and column) in them; - [MOVED PATH READERS] the
   trees are equal, the positions are not. READERS counts what in the head version can see a
   position: [__LOC__]-family identifiers, [assert], and every extension node by name (a ppx such as
   [%here] or [%op] may embed its location), as [name xN] items joined by [", "], or [-] for none; -
   [CODE PATH BASE-LINE HEAD-LINE] the trees differ; the lines are where the first differing
   top-level item starts on each side ([-] past the end of that side); - [UNPARSED PATH SIDE
   MESSAGE] a version does not parse.

   Exit status: 0 every PATH was classified, 2 a usage error or an unreadable file.

   It runs as a script under the toplevel ([ocaml -noinit -I +compiler-libs ocamlcommon.cma]), so it
   needs no build; tools/dune also compiles it, so [dune build @check] keeps it in step with the
   compiler libraries. *)

let is_doc (a : Parsetree.attribute) =
  match a.attr_name.txt with "ocaml.doc" | "ocaml.text" -> true | _ -> false

(* [keep_positions]: positions are reduced to (line, column), so a comment edit that changes the
   character offset of what follows without moving it compares equal; otherwise every location is
   erased. Either way the mapper drops each node's parenthesis location stack. *)
let normalizer ~keep_positions =
  let open Ast_mapper in
  let position (p : Lexing.position) = { p with pos_cnum = p.pos_cnum - p.pos_bol; pos_bol = 0 } in
  let location _ (l : Location.t) =
    if keep_positions then { l with loc_start = position l.loc_start; loc_end = position l.loc_end }
    else Location.none
  in
  let attributes m attrs =
    default_mapper.attributes m (List.filter (fun a -> not (is_doc a)) attrs)
  in
  let structure m items =
    default_mapper.structure m
      (List.filter
         (function { Parsetree.pstr_desc = Pstr_attribute a; _ } -> not (is_doc a) | _ -> true)
         items)
  in
  let signature m items =
    default_mapper.signature m
      (List.filter
         (function { Parsetree.psig_desc = Psig_attribute a; _ } -> not (is_doc a) | _ -> true)
         items)
  in
  let class_structure m (c : Parsetree.class_structure) =
    default_mapper.class_structure m
      {
        c with
        pcstr_fields =
          List.filter
            (function { Parsetree.pcf_desc = Pcf_attribute a; _ } -> not (is_doc a) | _ -> true)
            c.pcstr_fields;
      }
  in
  let class_signature m (c : Parsetree.class_signature) =
    default_mapper.class_signature m
      {
        c with
        pcsig_fields =
          List.filter
            (function { Parsetree.pctf_desc = Pctf_attribute a; _ } -> not (is_doc a) | _ -> true)
            c.pcsig_fields;
      }
  in
  {
    default_mapper with
    location;
    attributes;
    structure;
    signature;
    class_structure;
    class_signature;
  }

let position_idents =
  [ "__LOC__"; "__FILE__"; "__LINE__"; "__POS__"; "__LOC_OF__"; "__LINE_OF__"; "__POS_OF__" ]

(* What can see a position, by name, sorted, as "name xN" items. *)
let readers iterate =
  let counts = Hashtbl.create 8 in
  let bump k = Hashtbl.replace counts k (1 + Option.value ~default:0 (Hashtbl.find_opt counts k)) in
  let open Ast_iterator in
  let extension it ((name, _) as e : Parsetree.extension) =
    bump ("%" ^ name.txt);
    default_iterator.extension it e
  in
  let expr it (e : Parsetree.expression) =
    (match e.pexp_desc with
    | Pexp_ident { txt = Lident id; _ } when List.mem id position_idents -> bump id
    | Pexp_assert _ -> bump "assert"
    | _ -> ());
    default_iterator.expr it e
  in
  iterate { default_iterator with extension; expr };
  match List.sort compare (Hashtbl.fold (fun k n acc -> (k, n) :: acc) counts []) with
  | [] -> "-"
  | l -> String.concat ", " (List.map (fun (k, n) -> Printf.sprintf "%s x%d" k n) l)

type 'a source = {
  parse : Lexing.lexbuf -> 'a list;
  normalize : Ast_mapper.mapper -> 'a list -> 'a list;
  line : 'a -> int;
  iterate : 'a list -> Ast_iterator.iterator -> unit;
}

let implementation =
  {
    parse = Parse.implementation;
    normalize = (fun m s -> m.Ast_mapper.structure m s);
    line = (fun (i : Parsetree.structure_item) -> i.pstr_loc.loc_start.pos_lnum);
    iterate = (fun s it -> it.Ast_iterator.structure it s);
  }

let interface =
  {
    parse = Parse.interface;
    normalize = (fun m s -> m.Ast_mapper.signature m s);
    line = (fun (i : Parsetree.signature_item) -> i.psig_loc.loc_start.pos_lnum);
    iterate = (fun s it -> it.Ast_iterator.signature it s);
  }

let read_file path =
  try In_channel.with_open_bin path In_channel.input_all
  with Sys_error msg ->
    prerr_endline ("comment_only_check: " ^ msg);
    exit 2

let one_line s =
  String.split_on_char '\n' s |> List.map String.trim
  |> List.filter (fun l -> l <> "")
  |> String.concat " "

let parse_error exn =
  match Location.error_of_exn exn with
  | Some (`Ok report) -> one_line (Format.asprintf "%a" Location.print_report report)
  | _ -> one_line (Printexc.to_string exn)

let classify src path base_file head_file =
  let parse side file =
    let lexbuf = Lexing.from_string (read_file file) in
    Location.init lexbuf path;
    match src.parse lexbuf with t -> Ok t | exception exn -> Error (side, parse_error exn)
  in
  match (parse "base" base_file, parse "head" head_file) with
  | Error (side, msg), _ | _, Error (side, msg) ->
      Printf.printf "UNPARSED\t%s\t%s\t%s\n" path side msg
  | Ok base, Ok head ->
      let erased = normalizer ~keep_positions:false in
      let b = src.normalize erased base and h = src.normalize erased head in
      if b = h then
        let kept = normalizer ~keep_positions:true in
        if src.normalize kept base = src.normalize kept head then Printf.printf "SAME\t%s\n" path
        else Printf.printf "MOVED\t%s\t%s\n" path (readers (src.iterate head))
      else
        (* Doc attributes are dropped item by item, so the normalized lists and the parsed ones need
           not align: the first differing item is located on the normalized lists, through a
           location-keeping normalization of the same items. *)
        let kept = normalizer ~keep_positions:true in
        let bl = src.normalize kept base and hl = src.normalize kept head in
        let rec first bs hs bls hls =
          match (bs, hs, bls, hls) with
          | x :: bs, y :: hs, _ :: bls, _ :: hls when x = y -> first bs hs bls hls
          | _ ->
              let at = function [] -> "-" | i :: _ -> string_of_int (src.line i) in
              (at bls, at hls)
        in
        let bline, hline = first b h bl hl in
        Printf.printf "CODE\t%s\t%s\t%s\n" path bline hline

let () =
  ignore (Warnings.parse_options false "-a");
  let args = List.tl (Array.to_list Sys.argv) in
  let usage () =
    prerr_endline "comment_only_check: usage: comment_only_check.ml (PATH BASE-FILE HEAD-FILE)...";
    exit 2
  in
  let rec go = function
    | [] -> ()
    | path :: base_file :: head_file :: rest ->
        if Filename.check_suffix path ".mli" then classify interface path base_file head_file
        else if Filename.check_suffix path ".ml" then
          classify implementation path base_file head_file
        else (
          prerr_endline ("comment_only_check: not an .ml or .mli path: " ^ path);
          exit 2);
        go rest
    | _ -> usage ()
  in
  if args = [] then usage ();
  go args
