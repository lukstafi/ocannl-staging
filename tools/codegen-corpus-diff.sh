#!/usr/bin/env bash
# Compare the code the backends emit at two revisions (gh-ocannl-2798): the evidence a
# behaviour-preserving codegen refactor owes that emitted text did not move, beyond the sample the
# goldens pin.
# Usage: tools/codegen-corpus-diff.sh [-C REPO] [-j N] [--out DIR] [--targets FILE] [--logged]
#                                     BASE [HEAD]
#        tools/codegen-corpus-diff.sh [-C REPO] [--targets FILE] --list BASE [HEAD]
#
# Each revision is checked out in a throwaway `git worktree add --detach` (no checkout of REPO
# moves, no hook runs), both at the SAME path one after the other, so a path the emitters embed
# reads the same on both sides. There each alias is built by its own `dune build`, with
# `output_debug_files_in_build_directory=true` and `autotune_search=false` in the environment, and
# the files it leaves under a `build_files/` directory are moved out before the next alias runs:
# variants running one executable write one `build_files/<exe>/` directory, and harvested together
# the last writer would hide the others. The aliases are the inventory's codegen list: the lines
# of `test/operations/codegen_text_inventory.expected`'s section `== the aliases a codegen change
# runs ==`, read at BASE and at HEAD each on its own (a revision without the file, the section or
# an alias in it refuses the run) and then united. --targets FILE replaces the inventory with its
# `@ALIAS` lines (blank and `#` lines skipped). Every alias is built as dune builds it (recursive
# aliases, aliases of directories dune creates and aliases enabled only under a mode's settings
# included). Every alias's exit status is compared on every row, so an alias one side does not
# define, or a build killed on one side, is a STATUS; an alias the inventory lists at one revision
# only is an INVENTORY difference. A build that did not run to its end (exit 126 or more: not
# executable, not found, a signal) refuses the run.
# Equal statuses are no difference; an alias failing alike on both sides with no file contributes
# no corpus (the boundary: why it failed is in its log, which is not read) and is named NO CORPUS
# on stderr and counted in the verdict line, or, named by --targets, refuses the run. --logged repeats every alias in a second
# build directory with routine logging on
# (`debug_log_from_routines=true`, `log_level=2`, `debug_log_to_stream_files=true`), the emitters'
# logging paths. HEAD defaults to the commit checked out in REPO; REPO to the repository holding
# this script. OCANNL_BACKEND and any other OCANNL_* setting in the caller's environment reach both
# sides alike; unset, the backend is the one test/config/ocannl_config names. --list prints the
# aliases, one per line, and builds nothing.
#
# The search is off because a tuned schedule is the winner of a timed search, so the code a search
# emits moves from run to run; with it off every `Autotune.tune` compiles the untuned default,
# deterministically. What only a search emits (its candidates, its winner) is outside the corpus.
#
# The corpus is every emitted source an alias leaves under `build_files/`: `.c`, `.h`, `.cu`,
# `.hip`, `.metal` (kernels), `.ll` and `.cd` (the lowered and assignment IR). Any other file there
# is counted by extension on stderr and not compared. A file a process names after itself
# (Utils.owned_artifact_name: `<kernel>_pid<N>_n<nonce>_run<K>.<ext>`) is harvested with the pid
# and the nonce, which no two runs share, written `_pidX_nX_`. Two files of one alias left with one
# name (two processes compiling one kernel at one run id) are all renamed by their content's
# object id (`git hash-object`), `.<hash>`, so they pair by content whatever order they were found
# in; equal hashes are confirmed byte for byte.
#
# The verdict is byte identity: exit 0 says every corpus file has a byte-identical counterpart on
# the other side (paired by alias, mode and path), every alias's build status agrees, and the
# number of files compared is the number each side harvested. Every file that is not identical is
# a difference, and stderr labels it to help the reader:
#   RENUMBERED  equal to the other side's once the counters the lowering mints are renamed by first
#               appearance in each file -- loop symbols `i<N>` (also inside the Grid rendering's
#               `i<N>_chunk`, `i<N>_lo`, `i<N>_hi`) and scope-local ids `v<N>_`, each a counter the
#               code outside string literals and comments names, spelled without a leading zero.
#               The renaming is textual: a label printed verbatim that happens to spell a counter
#               (an `Embed_dim` label, a tensor label) is renamed with it, so RENUMBERED is a hint
#               for reading the diff, never a pass;
#   DIFFERS     every other difference;
#   ADDED / REMOVED  a file one side alone emits;
#   STATUS      an alias whose `dune build` exit status differs between the sides (a test
#               failing on one side only, an alias one side does not define);
#   INVENTORY   an alias the inventory lists at one revision only;
# then a closing `codegen-corpus-diff:` verdict line with the counts. stdout is `diff -u` of every
# file that is not identical (its raw text, labelled base/PATH and head/PATH) and an `Only in
# base|head: PATH` line for each file one side lacks. PATH is `MODE/ALIAS/PATH-UNDER-_build/default`
# (MODE `plain` or `logged`). A test's own verdict is otherwise not read: the environment above can
# fail a golden on both sides alike. A rule two aliases share (a target both depend on) runs once,
# under the first alias in sorted order, so its files are that alias's on both sides; a change to
# the dune rules themselves that moves them shows as REMOVED and ADDED, never as silence. A tensor
# node's id (`n<N>`) is the model's, not a counter the lowering mints, and is never renamed.
# --out DIR keeps both trees (DIR/base, DIR/head), each side's per-alias statuses
# (DIR/base.status, DIR/head.status: `MODE ALIAS EXIT FILES`), its dune logs (DIR/logs) and the diff (DIR/corpus.diff); DIR must not
# exist yet.
#
# Each alias is a dune invocation of its own, so the run costs the aliases' tests plus a dune start
# per alias, on each side, twice with --logged; it takes no fleet slot itself: on a fleet box run
# it under `fleet-worker.sh execution slot` (with `--cpu` when the backend holds no GPU). -j N is
# passed to dune. It drives dune directly, without tools/test-run.sh's device-health probe or
# per-test and width caps: the corpus the rows owe is cc's, and a GPU backend's run in a GPU slot
# stalls on a hung device as a bare dune would. Library builds are shared through the dune cache;
# `--cache=enabled-except-user-rules` keeps a rule running a test from being restored from it
# instead of run.
#
# Exit status: 0 the corpora are byte-identical, as above; 1 some file is RENUMBERED, DIFFERS, is
# ADDED or REMOVED, some STATUS differs, or the inventories differ; 2 a usage error, an unresolvable revision, a failed
# worktree, an inventory that cannot be read or lists no alias at either revision, a --targets
# alias built at neither revision (a nonzero exit and no file on both sides, whatever the two
# statuses), a build that did not run to its end (exit 126 or more), a mode whose
# corpus is empty on a side (a corpus that went blind is no verdict), or a step of the comparison
# that failed (cmp, cksum, comm, sort, find included) or accounted for fewer files than were
# harvested.
set -u
# Name a locale before any subshell forks (gh-ocannl-2002, gh-ocannl-2462, gh-ocannl-2484).
[ -n "${LANG:-}" ] || [ -n "${LC_ALL:-}" ] || export LANG=C
me=codegen-corpus-diff
die() { echo "$me: $*" >&2; exit 2; }
repo=$(CDPATH= cd -- "$(dirname -- "$0")/.." && pwd) || exit 2
jobs= out= targets= logged=0 list=0 revs=()
while [ $# -gt 0 ]; do
  case $1 in
    -C) [ $# -ge 2 ] && [ -n "$2" ] || die "-C needs a repository"; repo=$2; shift ;;
    -j) [ $# -ge 2 ] || die "-j needs a count"
        case $2 in '' | *[!0-9]* | 0) die "-j needs a positive count, not '$2'" ;; esac
        jobs=$2; shift ;;
    --out) [ $# -ge 2 ] && [ -n "$2" ] || die "--out needs a directory"; out=$2; shift ;;
    --targets) [ $# -ge 2 ] && [ -n "$2" ] || die "--targets needs a file"; targets=$2; shift ;;
    --logged) logged=1 ;;
    --list) list=1 ;;
    -h|--help) sed -n '2,${/^#/!q;p;}' "$0" | sed 's/^# \{0,1\}//'; exit 0 ;;
    -*) die "unknown option '$1'" ;;
    *) revs+=("$1") ;;
  esac
  shift
done
[ "${#revs[@]}" -ge 1 ] && [ "${#revs[@]}" -le 2 ] ||
  die "usage: tools/codegen-corpus-diff.sh [-C REPO] [-j N] [--out DIR] [--targets FILE] [--logged | --list] BASE [HEAD]"
[ "${#revs[@]}" = 2 ] || revs+=(HEAD)
here=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd) || exit 2
command -v dune >/dev/null 2>&1 || . "$here/opam-env.sh" 2>/dev/null
for tool in git dune diff perl; do
  command -v "$tool" >/dev/null 2>&1 || die "no $tool on PATH"
done
# Credentials never reach dune, which records every spawned process's environment in
# `_build/trace.csexp` (gh-ocannl-1280): the deny-list tools/test-run.sh applies, after the opam
# environment above, whose updates could set one.
# shellcheck source=credential-env.sh
. "$here/credential-env.sh" || die "cannot read $here/credential-env.sh"
eval "$(credential_env_scrub_text)" || die "cannot remove credential variables:$credential_env_left"
# Every build goes to the throwaway worktree's own build directories, which is where the corpus is
# read: an exported DUNE_BUILD_DIR would send it elsewhere.
unset DUNE_BUILD_DIR
repo=$(git -C "$repo" rev-parse --show-toplevel 2>/dev/null) || die "not a git repository: $repo"
base=$(git -C "$repo" rev-parse --verify --quiet "${revs[0]}^{commit}") || die "BASE does not resolve to a commit: ${revs[0]}"
head=$(git -C "$repo" rev-parse --verify --quiet "${revs[1]}^{commit}") || die "HEAD does not resolve to a commit: ${revs[1]}"
if [ -n "$targets" ]; then
  [ -f "$targets" ] || die "--targets $targets is not a file"
fi
if [ -n "$out" ]; then
  [ "$list" = 0 ] || die "--list builds nothing: --out has nothing to keep"
  [ ! -e "$out" ] || die "--out $out already exists"
fi

tmp=$(mktemp -d "${TMPDIR:-/tmp}/$me.XXXXXX") || die "cannot create a temporary directory"
wt=$tmp/tree
wt_added=0 wt_admin=
git_common=$(cd "$repo" && cd "$(git rev-parse --git-common-dir)" && pwd -P) || die "cannot find $repo's git directory"
remove_tree() {
  [ "$wt_added" = 1 ] || return 0
  wt_added=0
  # Only this invocation's registration goes: never a repository-wide `worktree prune`, which
  # could unregister another worktree whose path is unavailable for the moment.
  git -C "$repo" worktree remove --force "$wt" >/dev/null 2>&1 && return 0
  rm -rf "${wt:?}"
  case $wt_admin in
    "$git_common"/worktrees/?*) rm -rf "${wt_admin:?}" ;;
  esac
}
cleanup() {
  remove_tree
  rm -rf "${tmp:?}"
}
trap 'exit 130' INT
trap 'exit 143' TERM
trap cleanup EXIT

nl='
'
inventory=test/operations/codegen_text_inventory.expected
section='== the aliases a codegen change runs =='
# inventory_aliases SHA: the section's alias lines at SHA. Read fail-closed, each revision on its
# own before the union: the section runs to its first empty line, prose first, then nothing but
# aliases. A revision without the file, without the section, with a section listing no alias or of
# any other shape refuses the run -- one side's list never stands in for the other's.
inventory_aliases() {
  git -C "$repo" cat-file -e "$1:$inventory" 2>/dev/null || die "no $inventory at ${1:0:12}"
  git -C "$repo" show "$1:$inventory" >"$tmp/inventory" 2>"$tmp/err" || {
    cat "$tmp/err" >&2; die "cannot read $inventory at $1"; }
  awk -v section="$section" '
    $0 == section { found = 1; inside = 1; next }
    inside && $0 == "" { inside = 0; next }
    inside && /^@/ { seen = 1; print; next }
    inside && seen { bad = $0; exit }
    END {
      if (bad != "") { print "BAD " bad; exit 1 }
      if (!found) { print "NO SECTION"; exit 1 }
      if (!seen) { print "NO ALIAS"; exit 1 }
    }
  ' "$tmp/inventory" >"$tmp/section" || die "cannot read the alias section of $inventory at ${1:0:12}: $(tail -n 1 "$tmp/section")"
  cat "$tmp/section"
}
if [ -n "$targets" ]; then
  awk '/^[[:space:]]*(#|$)/ { next } { print }' "$targets" >"$tmp/aliases.raw" || die "cannot read $targets"
  source_desc="--targets $targets"
else
  inventory_aliases "$base" >"$tmp/inventory.base" || exit 2
  inventory_aliases "$head" >"$tmp/inventory.head" || exit 2
  cat "$tmp/inventory.base" "$tmp/inventory.head" >"$tmp/aliases.raw" || die "cannot unite the inventories"
  source_desc="$inventory at both revisions"
fi
env LC_ALL=C sort -u "$tmp/aliases.raw" >"$tmp/aliases" || die "cannot sort the aliases"
while IFS= read -r alias; do
  case $alias in
    @[A-Za-z0-9_]*) case ${alias#@} in *[!A-Za-z0-9_./-]* | *..* | /*) die "not an alias: '$alias' ($source_desc)" ;; esac ;;
    *) die "not an alias: '$alias' ($source_desc)" ;;
  esac
done <"$tmp/aliases"
n_aliases=$(wc -l <"$tmp/aliases" | tr -d ' ')
[ "$n_aliases" -gt 0 ] || die "no alias to build ($source_desc)"
if [ "$list" = 1 ]; then
  cat "$tmp/aliases"
  exit 0
fi
[ -n "$out" ] || out=$tmp/out
mkdir -p "$out/logs" || die "cannot create $out"
modes=plain
[ "$logged" = 0 ] || modes="plain logged"

# canon FILE: FILE with the minted counters renamed canonically, by first appearance.
canon() {
  perl -0777 -ne 'my (%i, %v, $n);
    (my $code = $_) =~ s{"(?:\\.|[^"\\\n])*"|/\*.*?\*/|//[^\n]*}{ }gs;
    $n = 0; $i{$1} //= $n++ while $code =~ /\bi(0|[1-9]\d*)(?=\b|_(?:chunk|lo|hi)\b)/g;
    $n = 0; $v{$1} //= $n++ while $code =~ /\bv(0|[1-9]\d*)_/g;
    s/\bi(0|[1-9]\d*)(?=\b|_(?:chunk|lo|hi)\b)/exists $i{$1} ? "\0i$i{$1}" : "i$1"/ge;
    s/\bv(0|[1-9]\d*)_/exists $v{$1} ? "\0v$v{$1}_" : "v$1_"/ge;
    print' "$1"
}

# harvest BUILD-DEFAULT DEST: move every file under a build_files directory of BUILD-DEFAULT into
# DEST (path-preserving) when its extension is in the corpus, delete the others after counting
# them in $tmp/other; print how many moved.
harvest() {
  local src=$1 dest=$2 f rel to n=0
  : >"$tmp/found"
  if [ -d "$src" ]; then
    find "$src" -path '*/build_files/*' -type f -print0 >"$tmp/found" 2>"$tmp/find.err" || {
      cat "$tmp/find.err" >&2; die "cannot list the files under $src"; }
  fi
  : >"$tmp/clashes"
  while IFS= read -r -d '' f; do
    rel=${f#"$src"/}
    case $rel in *"$nl"*) die "a harvested path holds a newline: $rel" ;; esac
    case $f in
      *.c | *.h | *.cu | *.hip | *.metal | *.ll | *.cd)
        case $rel in
          *_pid[0-9]*_n*_run[0-9]*)
            rel=$(printf '%s\n' "$rel" | sed -E 's/_pid[0-9]+_n[0-9a-f]+_run([0-9]+)/_pidX_nX_run\1/g') ||
              die "cannot rename $f" ;;
        esac
        to=$rel
        if [ -e "$dest/$rel" ] || [ -e "$dest/$rel.clash" ]; then
          # Two processes left one name: every file of the name is renamed below by its content.
          [ -e "$dest/$rel.clash" ] || { mv "$dest/$rel" "$dest/$rel.clash.0" && : >"$dest/$rel.clash" &&
            printf '%s\n' "$rel" >>"$tmp/clashes"; } || die "cannot set $rel aside"
          to=$rel.clash.$n
        fi
        mkdir -p "$dest/$(dirname -- "$to")" && mv "$f" "$dest/$to" || die "cannot move $f"
        n=$((n + 1)) ;;
      *) case ${f##*/} in *.*) echo "${f##*.}" ;; *) echo "(none)" ;; esac >>"$tmp/other" ;;
    esac
  done <"$tmp/found"
  # A name several processes left: each of its files is named by its content's object id (git's
  # hash of its bytes), so the same multiset of contents gets the same names whatever order the
  # files were found in. Files sharing an id are compared byte for byte: equal, they are one
  # content several times, numbered `+` whichever is which; unequal (a hash collision) refuses.
  local sum st
  while IFS= read -r rel; do
    rm -f "$dest/$rel.clash" || die "cannot clear $rel"
    for f in "$dest/$rel".clash.*; do
      git hash-object --no-filters -- "$f" >"$tmp/clash.sum" 2>"$tmp/clash.err" || {
        cat "$tmp/clash.err" >&2; die "cannot hash $f"; }
      read -r sum <"$tmp/clash.sum" || die "cannot hash $f"
      case $sum in *[!0-9a-f]* | '') die "cannot read the hash of $f: '$sum'" ;; esac
      to=$rel.$sum
      while [ -e "$dest/$to" ]; do
        st=0
        cmp -s "$f" "$dest/$to" || st=$?
        [ "$st" -le 1 ] || die "cmp failed (exit $st) on $f and $dest/$to"
        [ "$st" = 0 ] || die "$f and $dest/$to share the hash $sum but differ"
        to=$to+
      done
      mv "$f" "$dest/$to" || die "cannot rename $f"
    done
  done <"$tmp/clashes"
  if [ -d "$src" ]; then
    find "$src" -type d -name build_files -prune -exec rm -rf {} + || die "cannot clear the build_files/ under $src"
  fi
  echo "$n"
}

# build ROLE SHA: build every alias of every mode at SHA, harvesting each into $out/ROLE/MODE/ALIAS.
build() {
  local role=$1 sha=$2 mode alias bdir rc n total=0 k=0 per_mode
  git -C "$repo" -c core.hooksPath=/dev/null worktree add --detach --quiet "$wt" "$sha" \
    >"$tmp/log" 2>&1 || { cat "$tmp/log" >&2; die "$role: cannot check $sha out in a worktree"; }
  wt_added=1
  wt_admin=$(cd "$(git -C "$wt" rev-parse --absolute-git-dir)" && pwd -P) 2>/dev/null || wt_admin=
  : >"$out/$role.status"
  for mode in $modes; do
    bdir=$wt/_build_$mode
    per_mode=0
    while IFS= read -r alias; do
      k=$((k + 1))
      rc=0
      if [ "$mode" = logged ]; then
        env OCANNL_OUTPUT_DEBUG_FILES_IN_BUILD_DIRECTORY=true OCANNL_AUTOTUNE_SEARCH=false \
          OCANNL_DEBUG_LOG_FROM_ROUTINES=true OCANNL_LOG_LEVEL=2 OCANNL_DEBUG_LOG_TO_STREAM_FILES=true \
          dune build --root "$wt" --build-dir "$bdir" --cache=enabled-except-user-rules \
          ${jobs:+-j "$jobs"} "$alias" >"$out/logs/$role.$k.log" 2>&1 || rc=$?
      else
        env OCANNL_OUTPUT_DEBUG_FILES_IN_BUILD_DIRECTORY=true OCANNL_AUTOTUNE_SEARCH=false \
          dune build --root "$wt" --build-dir "$bdir" --cache=enabled-except-user-rules \
          ${jobs:+-j "$jobs"} "$alias" >"$out/logs/$role.$k.log" 2>&1 || rc=$?
      fi
      n=$(harvest "$bdir/default" "$out/$role/$mode/${alias#@}") || exit 2
      printf '%s %s %s %s\n' "$mode" "$alias" "$rc" "$n" >>"$out/$role.status" || die "cannot write $out/$role.status"
      per_mode=$((per_mode + n))
    done <"$tmp/aliases"
    # Each mode asked for is a corpus of its own: one that went blind is no verdict, whatever the
    # other mode found.
    [ "$per_mode" -gt 0 ] || {
      tail -n 30 "$out/logs/$role.$k.log" >&2
      die "$role ($sha): no emitted source under any build_files/ of $n_aliases alias(es) in the $mode build: nothing to compare"; }
    total=$((total + per_mode))
  done
  echo "$me: $role ${sha:0:12}: $total file(s) from $n_aliases alias(es), modes: $modes" >&2
  remove_tree
}

: >"$tmp/other"
build base "$base"
build head "$head"

# Every alias of every mode has one status line per side, and every row's exit status is
# compared, whatever it is: a difference is a STATUS. Nothing is read from a build's log, where an
# action can print anything. A build whose exit status the shell reserves for one that did not
# run to its end -- 126 (not executable), 127 (not found), 128 or more (a signal) -- on either side
# refuses the run: it says nothing of what that alias would have emitted.
expected_rows=$((n_aliases * $(printf '%s\n' $modes | wc -l | tr -d ' ')))
for role in base head; do
  rows=$(wc -l <"$out/$role.status" | tr -d ' ') || die "cannot read $out/$role.status"
  [ "$rows" = "$expected_rows" ] || die "$out/$role.status has $rows row(s), not $expected_rows"
  awk '$3 >= 126 { print $1, $2, $3 }' "$out/$role.status" >"$tmp/$role.killed" || die "cannot read $out/$role.status"
  [ ! -s "$tmp/$role.killed" ] ||
    die "$role: a build did not run to its end (exit 126 or more: not executable, not found, a signal): $(awk '{ printf "%s%s %s exit %s", (NR > 1 ? ", " : ""), $1, $2, $3 }' "$tmp/$role.killed")"
done
statuses=0
awk 'FNR == NR { b[$1 " " $2] = $3; next } { k = $1 " " $2; if (b[k] != $3) print k, b[k], $3 }' \
  "$out/base.status" "$out/head.status" >"$tmp/statuses" || die "cannot compare the statuses"
while read -r mode alias bs hs; do
  echo "$me: STATUS     $mode $alias: base exit $bs, head exit $hs" >&2
  statuses=$((statuses + 1))
done <"$tmp/statuses"
# An alias one revision's inventory lists and the other's does not is a difference of its own,
# whatever its builds did: the union builds it on both sides, and two failures alike would say
# nothing about the alias the change added or dropped.
inventory=0
if [ -z "$targets" ]; then
  env LC_ALL=C sort -u "$tmp/inventory.base" >"$tmp/inventory.base.sorted" &&
    env LC_ALL=C sort -u "$tmp/inventory.head" >"$tmp/inventory.head.sorted" ||
    die "cannot sort the inventories"
  env LC_ALL=C comm -3 "$tmp/inventory.base.sorted" "$tmp/inventory.head.sorted" >"$tmp/inventory.diff" ||
    die "comm failed"
  while IFS= read -r line; do
    case $line in
      "$(printf '\t')"*) echo "$me: INVENTORY  ${line#?}: listed at head only" >&2 ;;
      *) echo "$me: INVENTORY  $line: listed at base only" >&2 ;;
    esac
    inventory=$((inventory + 1))
  done <"$tmp/inventory.diff"
fi
# An alias whose build fails alike on both sides and leaves no file contributes no corpus: the
# corpus is what was emitted under build_files/, and why the build failed (a golden mismatch, an
# alias this host disables, a test the change disabled here) lives in its log, which is not read.
# Named by --targets, it refuses the run (misspelt, or not this host's); listed by the inventory,
# each is named on stderr as NO CORPUS and counted in the verdict, never passed over in silence.
# --targets: a nonzero exit and no file on both sides, whatever the two statuses.
if [ -n "$targets" ]; then
  awk 'FNR == NR { b[$1 " " $2] = $3 " " $4; next }
    { k = $1 " " $2; split(b[k], o, " "); if (o[1] != 0 && o[2] == 0 && $3 != 0 && $4 == 0) print k }' \
    "$out/base.status" "$out/head.status" >"$tmp/nowhere" || die "cannot compare the statuses"
  [ ! -s "$tmp/nowhere" ] ||
    die "built at neither revision (a nonzero exit and no file on both sides): $(awk '{ printf "%s%s %s", (NR > 1 ? ", " : ""), $1, $2 }' "$tmp/nowhere")"
fi
# The inventory: the same nonzero status and no file on both sides (a differing status is a STATUS).
awk 'FNR == NR { b[$1 " " $2] = $3 " " $4; next }
  { k = $1 " " $2; split(b[k], o, " "); if (o[1] != 0 && o[2] == 0 && $3 == o[1] && $4 == 0) print k, $3 }' \
  "$out/base.status" "$out/head.status" >"$tmp/nowhere" || die "cannot compare the statuses"
nocorpus=0
if [ -s "$tmp/nowhere" ]; then
  while read -r mode alias st; do
    echo "$me: NO CORPUS  $mode $alias: exit $st on both sides, no file (its log, not read, says why)" >&2
    nocorpus=$((nocorpus + 1))
  done <"$tmp/nowhere"
fi

# list ROLE: the harvested files of a side, sorted; every producer's status is checked, and the
# count must be what the harvests reported.
list() {
  local role=$1 want
  (cd "$out/$role" && find . -type f) >"$tmp/$role.found" || die "cannot list $out/$role"
  sed 's|^\./||' "$tmp/$role.found" >"$tmp/$role.rel" || die "cannot list $out/$role"
  env LC_ALL=C sort "$tmp/$role.rel" >"$tmp/$role.files" || die "cannot sort the files of $out/$role"
  want=$(awk '{ n += $4 } END { print n + 0 }' "$out/$role.status") || die "cannot read $out/$role.status"
  [ "$(wc -l <"$tmp/$role.files" | tr -d ' ')" = "$want" ] ||
    die "$role: $(wc -l <"$tmp/$role.files" | tr -d ' ') file(s) listed, $want harvested"
}
list base
list head
env LC_ALL=C comm -23 "$tmp/base.files" "$tmp/head.files" >"$tmp/removed" || die "comm failed"
env LC_ALL=C comm -13 "$tmp/base.files" "$tmp/head.files" >"$tmp/added" || die "comm failed"
env LC_ALL=C comm -12 "$tmp/base.files" "$tmp/head.files" >"$tmp/both" || die "comm failed"
nbase=$(wc -l <"$tmp/base.files" | tr -d ' ') nhead=$(wc -l <"$tmp/head.files" | tr -d ' ')
nboth=$(wc -l <"$tmp/both" | tr -d ' ')
removed=$(wc -l <"$tmp/removed" | tr -d ' ') added=$(wc -l <"$tmp/added" | tr -d ' ')
[ $((nboth + removed)) = "$nbase" ] && [ $((nboth + added)) = "$nhead" ] ||
  die "the file lists do not add up: $nboth common, $removed base-only of $nbase, $added head-only of $nhead"
same=0 renumbered=0 differs=0
: >"$out/corpus.diff"
# same FILE FILE: 0 equal bytes, 1 different, and any other status of cmp (a file it could not
# read) refuses the run rather than reading as either.
same_bytes() {
  local st=0
  cmp -s "$1" "$2" || st=$?
  [ "$st" -le 1 ] || die "cmp failed (exit $st) on $1 and $2"
  return "$st"
}
while IFS= read -r p; do
  if same_bytes "$out/base/$p" "$out/head/$p"; then same=$((same + 1)); continue; fi
  canon "$out/base/$p" >"$tmp/cb" && canon "$out/head/$p" >"$tmp/ch" || die "cannot canonicalize $p"
  if same_bytes "$tmp/cb" "$tmp/ch"; then
    echo "$me: RENUMBERED $p" >&2
    renumbered=$((renumbered + 1))
  else
    echo "$me: DIFFERS    $p" >&2
    differs=$((differs + 1))
  fi
  diff -u --label "base/$p" --label "head/$p" "$out/base/$p" "$out/head/$p" >>"$out/corpus.diff"
  [ $? -le 1 ] || die "diff failed on $p"
done <"$tmp/both"
[ $((same + renumbered + differs)) = "$nboth" ] ||
  die "compared $((same + renumbered + differs)) of $nboth common file(s)"
while IFS= read -r p; do
  echo "$me: REMOVED    $p" >&2
  echo "Only in base: $p" >>"$out/corpus.diff"
done <"$tmp/removed"
while IFS= read -r p; do
  echo "$me: ADDED      $p" >&2
  echo "Only in head: $p" >>"$out/corpus.diff"
done <"$tmp/added"
cat "$out/corpus.diff"
if [ -s "$tmp/other" ]; then
  echo "$me: not compared (outside the corpus's extensions): $(env LC_ALL=C sort "$tmp/other" | uniq -c | awk '{ printf "%s%s .%s", (NR > 1 ? ", " : ""), $1, $2 }')" >&2
fi
counts="$same identical, $renumbered RENUMBERED, $differs DIFFERS, $added ADDED, $removed REMOVED, $statuses STATUS"
[ "$inventory" = 0 ] || counts="$counts, $inventory INVENTORY"
[ "$nocorpus" = 0 ] || counts="$counts; $nocorpus alias build(s) with NO CORPUS"
if [ $((renumbered + differs + added + removed + statuses + inventory)) = 0 ]; then
  echo "$me: no difference between ${base:0:12} and ${head:0:12} over $same file(s) from $n_aliases alias(es) ($source_desc), modes: $modes: $counts" >&2
  exit 0
fi
echo "$me: emitted code differs between ${base:0:12} and ${head:0:12} over $n_aliases alias(es) ($source_desc), modes: $modes: $counts" >&2
exit 1
