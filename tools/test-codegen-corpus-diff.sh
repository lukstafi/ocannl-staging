#!/usr/bin/env bash
# Controls for tools/codegen-corpus-diff.sh, the base-vs-head emitted-code comparison
# (gh-ocannl-2798), over a planted repository: a dune project whose two aliases stand in for tests
# that emit code. Each is a rule writing a `build_files/emit/k.c` of the same name from its own
# input, and the settings it sees, and the inventory golden lists both.
#
#   tools/test-codegen-corpus-diff.sh          # run every leg
#   tools/test-codegen-corpus-diff.sh --keep   # keep the scratch directory
#
# Its history: `base`; `renumbered`, where only the minted counters (`i<N>`, `i<N>_lo`, `v<N>_`) are
# renumbered; `changed`, where the variant's output changes; `merged`, where two loop symbols
# become one; `node`, where a tensor node id changes; `literal` and `in_comment`, where only a
# counter-like spelling inside a string or a comment changes; `padded`, where a loop symbol is
# spelled with a leading zero; `added`, where a new alias joins the inventory; `broken`, where the
# dune file no longer parses; `unlisted`, `noinventory` and `emptysection`, where the inventory
# loses its alias section, its file or every alias of the section; `logblind`, where nothing is
# emitted under routine logging. Leg 1: a renumbering is labelled RENUMBERED and still exits 1 --
# the verdict is byte identity. Leg 2 is the point of the tool: a changed emission exits 1,
# DIFFERS and diffed, and the two aliases writing one file are harvested apart, the settings (debug
# files on, search off) reaching both. Leg 3 holds the label's negative controls: a merged symbol,
# a node id, a literal, a comment and a zero-padded spelling are DIFFERS, not RENUMBERED. Leg 4:
# an alias one side does not define is a STATUS and its files ADDED. Leg 5 compares a revision
# with itself under an exported DUNE_BUILD_DIR: exit 0 over a counted corpus, the file outside it
# counted apart. Leg 6 is --logged and --targets. Leg 7 refuses what is no verdict, exit 2: a
# corpus that went blind in either mode, an inventory a revision cannot supply, an alias neither
# revision defines, the usage errors. Leg 8 is --list, over the planted inventory and over this
# repository's own, whose alias section the subject must still be able to read. Leg 9 interrupts
# the comparison's enumeration (a `comm` that fails, one that stops after a line): exit 2, never a
# verdict over part of the corpus. Every leg checks the planted repository is left as it was --
# HEAD, status and worktree list -- and the subject's scratch directory removed.
#
# It needs git, dune and perl; without them every leg is a counted skip.

set -u

script_dir=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
subject="$script_dir/codegen-corpus-diff.sh"
. "$script_dir/../scripts/harness-support.sh"
harness_args "$@"
harness_scratch test-codegen-corpus-diff
# A CI step does not carry setup-ocaml's switch on its PATH: load it as the other toolchain
# harnesses do, leaving a host with no opam to the counted skips below.
command -v dune >/dev/null 2>&1 || . "$script_dir/opam-env.sh" 2>/dev/null
harness_require git dune perl

# The fixture's own git: no ambient configuration, identity or repository selection.
unset GIT_DIR GIT_WORK_TREE GIT_INDEX_FILE GIT_OBJECT_DIRECTORY GIT_ALTERNATE_OBJECT_DIRECTORIES \
  GIT_COMMON_DIR GIT_CEILING_DIRECTORIES
export GIT_CONFIG_GLOBAL=/dev/null GIT_CONFIG_NOSYSTEM=1 \
  GIT_AUTHOR_NAME=fixture GIT_AUTHOR_EMAIL=fixture@example.invalid \
  GIT_COMMITTER_NAME=fixture GIT_COMMITTER_EMAIL=fixture@example.invalid
# The settings the subject must set itself, never inherited from the caller.
unset OCANNL_OUTPUT_DEBUG_FILES_IN_BUILD_DIRECTORY OCANNL_AUTOTUNE_SEARCH OCANNL_DEBUG_LOG_FROM_ROUTINES

R=$TMP/repo
mkdir -p "$R/emit" "$R/test/operations" "$TMP/subject-tmp"
printf '(lang dune 3.0)\n' >"$R/dune-project"
printf '_build/\n_build_*/\n' >"$R/.gitignore"
inventory() { # ALIAS...: the planted inventory golden listing these aliases
  {
    printf 'What in this tree pins the TEXT of generated code.\n\n'
    printf '== the aliases a codegen change runs ==\nEvery alias named above, once.\n'
    printf '%s\n' "$@"
    printf '\n== of those, the aliases re-running a golden only on one backend ==\ncc:\n  @emit/runtest-other\n'
  } >"$R/test/operations/codegen_text_inventory.expected"
}
inventory @emit/runtest-emit @emit/runtest-emit-variant
# Each rule writes the same file name, as two variants of one test executable do; a copy named
# after its process as Utils.owned_artifact_name names a kept artifact (pid and nonce change from
# run to run), and another process's artifact of that name; and a file outside the corpus's
# extensions. It records the settings it ran under. PREFIX, shell text, runs first.
emit_rule() { # ALIAS INPUT [PREFIX]
  printf '(rule\n (alias %s)\n (deps %s)\n (action\n  (system\n   "%smkdir -p build_files/emit && { cat %s; echo debug=$OCANNL_OUTPUT_DEBUG_FILES_IN_BUILD_DIRECTORY search=$OCANNL_AUTOTUNE_SEARCH log=$OCANNL_DEBUG_LOG_FROM_ROUTINES; } > build_files/emit/k.c && cp build_files/emit/k.c build_files/emit/k_pid$$_n$(printf %%08x $$)_run3.c && sed s/i3/i9/g build_files/emit/k.c > build_files/emit/k_pid1_n00000001_run3.c && echo binary > build_files/emit/k.so")))\n' \
    "$1" "$2" "${3:-}" "$2"
}
{ emit_rule runtest-emit kernel.txt; emit_rule runtest-emit-variant variant.txt
  # An alias whose action prints dune's own unknown-alias diagnostic, naming itself, and fails, as
  # a nested dune's failure inside an action would: it is defined all the same.
  printf '(rule\n (alias runtest-nested)\n (action\n  (system\n   "echo %s >&2; mkdir -p build_files/nested && echo nested > build_files/nested/n.c; exit 1")))\n' \
    "'Error: Alias \\\"runtest-nested\\\" specified on the command line is empty.'"
} >"$R/emit/dune"
cat >"$R/emit/kernel.txt" <<'EOF'
for (int i3 = 0; i3 < 4; ++i3) { int i3_lo = i3; float v7_acc = n12[i3]; log("i3 = %d", i3); }
for (int i4 = 0; i4 < 4; ++i4) { v7_acc += n12[i4]; log("lane i7"); /* i8 */ }
EOF
printf 'variant of i1\n' >"$R/emit/variant.txt"
commit() { # TAG MESSAGE
  git -C "$R" add -A && git -C "$R" commit -q -m "$2" && git -C "$R" tag "$1"
}
kernel() { # TAG MESSAGE TEXT: on top of base, the kernel input replaced by TEXT
  git -C "$R" checkout -q base && printf '%s\n' "$3" >"$R/emit/kernel.txt" && commit "$1" "$2"
}
fixture_ok=1
{ git -C "$R" init -q && commit base 'base'; } || fixture_ok=0
kernel renumbered 'the minted counters renumbered' \
  'for (int i5 = 0; i5 < 4; ++i5) { int i5_lo = i5; float v2_acc = n12[i5]; log("i5 = %d", i5); }
for (int i9 = 0; i9 < 4; ++i9) { v2_acc += n12[i9]; log("lane i7"); /* i8 */ }' || fixture_ok=0
kernel merged 'two loop symbols merged' \
  'for (int i5 = 0; i5 < 4; ++i5) { int i5_lo = i5; float v2_acc = n12[i5]; log("i5 = %d", i5); }
for (int i5 = 0; i5 < 4; ++i5) { v2_acc += n12[i5]; log("lane i7"); /* i8 */ }' || fixture_ok=0
kernel node 'a tensor node id changed' \
  'for (int i3 = 0; i3 < 4; ++i3) { int i3_lo = i3; float v7_acc = n13[i3]; log("i3 = %d", i3); }
for (int i4 = 0; i4 < 4; ++i4) { v7_acc += n13[i4]; log("lane i7"); /* i8 */ }' || fixture_ok=0
kernel literal 'a counter named only in a literal changed' \
  'for (int i3 = 0; i3 < 4; ++i3) { int i3_lo = i3; float v7_acc = n12[i3]; log("i3 = %d", i3); }
for (int i4 = 0; i4 < 4; ++i4) { v7_acc += n12[i4]; log("lane i6"); /* i8 */ }' || fixture_ok=0
kernel in_comment 'a counter named only in a comment changed' \
  'for (int i3 = 0; i3 < 4; ++i3) { int i3_lo = i3; float v7_acc = n12[i3]; log("i3 = %d", i3); }
for (int i4 = 0; i4 < 4; ++i4) { v7_acc += n12[i4]; log("lane i7"); /* i9 */ }' || fixture_ok=0
{ git -C "$R" checkout -q base &&
  printf '(test\n (name elsewhere)\n (enabled_if false))\n' >>"$R/emit/dune" &&
  printf 'let () = ()\n' >"$R/emit/elsewhere.ml" &&
  inventory @emit/runtest-emit @emit/runtest-emit-variant @emit/runtest-elsewhere &&
  commit hostonly 'the inventory lists an alias this host does not enable'; } || fixture_ok=0
kernel padded 'a loop symbol spelled with a leading zero' \
  'for (int i3 = 0; i3 < 4; ++i3) { int i3_lo = i3; float v7_acc = n12[i3]; log("i3 = %d", i3); }
for (int i04 = 0; i04 < 4; ++i04) { v7_acc += n12[i04]; log("lane i7"); /* i8 */ }' || fixture_ok=0
{ git -C "$R" checkout -q base && git -C "$R" rm -q test/operations/codegen_text_inventory.expected &&
  commit noinventory 'the inventory is deleted'; } || fixture_ok=0
{ git -C "$R" checkout -q base && inventory && commit emptysection 'the alias section lists no alias'; } ||
  fixture_ok=0
{ git -C "$R" checkout -q base &&
  { emit_rule runtest-emit kernel.txt 'case $OCANNL_DEBUG_LOG_FROM_ROUTINES in true) exit 0 ;; esac; ' &&
    emit_rule runtest-emit-variant variant.txt 'case $OCANNL_DEBUG_LOG_FROM_ROUTINES in true) exit 0 ;; esac; '
  } >"$R/emit/dune" && commit logblind 'nothing is emitted under routine logging'; } || fixture_ok=0
{ git -C "$R" checkout -q base && printf 'variant of i1, changed\n' >"$R/emit/variant.txt" &&
  commit changed 'the variant emits other code'; } || fixture_ok=0
{ git -C "$R" checkout -q base && printf 'new kernel\n' >"$R/emit/new.txt" &&
  emit_rule runtest-new new.txt >>"$R/emit/dune" &&
  inventory @emit/runtest-emit @emit/runtest-emit-variant @emit/runtest-new &&
  commit added 'a new alias in the inventory'; } || fixture_ok=0
{ git -C "$R" checkout -q base && printf '(rule\n' >>"$R/emit/dune" && commit broken 'the dune file is broken'; } ||
  fixture_ok=0
{ git -C "$R" checkout -q base && printf 'no section\n' >"$R/test/operations/codegen_text_inventory.expected" &&
  commit unlisted 'the inventory loses its alias section'; } || fixture_ok=0
git -C "$R" checkout -q base || fixture_ok=0
snapshot() {
  git -C "$R" rev-parse HEAD
  git -C "$R" status --porcelain --untracked-files=all
  git -C "$R" worktree list --porcelain
}
snapshot >"$TMP/before" 2>&1 || fixture_ok=0

out="$TMP/out" err="$TMP/err"
run() { # run the subject on the planted repository; status in $rc, stdout in $out, stderr in $err
  rc=0
  TMPDIR="$TMP/subject-tmp" harness_dune_colour "$subject" -C "$R" "$@" >"$out" 2>"$err" || rc=$?
}
expect_rc() { # LABEL WANT [STDERR-REASON]; exit 2 always needs its reason
  if [ "$rc" = "$2" ] &&
    { [ "$2" != 2 ] || { [ -n "${3:-}" ] && grep -qF -- "$3" "$err"; }; }; then
    report 0 "$1 exits $2${3:+: $3}"
  else report 1 "$1 exits $2${3:+: $3}" "exited $rc; stdout: $(head -n 12 "$out" | tr '\n' '|') stderr: $(tail -n 12 "$err" | tr '\n' '|')"
  fi
}
has() { # LABEL FILE FIXED-LINE: FILE carries exactly this line
  if grep -qxF -- "$3" "$2"; then report 0 "$1"
  else report 1 "$1" "no line '$3' in: $(head -n 16 "$2" | tr '\n' '|')"
  fi
}
lacks() { # LABEL FILE FIXED-TEXT: no line of FILE contains the text
  if grep -qF -- "$3" "$2"; then report 1 "$1" "a line carries '$3' in: $(head -n 16 "$2" | tr '\n' '|')"
  else report 0 "$1"
  fi
}
untouched() { # the planted repository as the fixture left it, the subject's scratch removed
  snapshot >"$TMP/after" 2>&1
  if cmp -s "$TMP/before" "$TMP/after"; then report 0 "the planted repository is left as it was"
  else report 1 "the planted repository is left as it was" "$(diff "$TMP/before" "$TMP/after" | tr '\n' '|')"
  fi
  if [ -z "$(ls -A "$TMP/subject-tmp")" ]; then report 0 "the subject's scratch directory is removed"
  else report 1 "the subject's scratch directory is removed" "left: $(ls -A "$TMP/subject-tmp" | tr '\n' ' ')"
  fi
}
fixture() { # abandon the leg when the shared fixture is not what its checks assume
  [ "$fixture_ok" = 1 ] || { harness_abandon "the planted repository could not be built"; return 1; }
}
short() { git -C "$R" rev-parse --short=12 "$1"; }
kfile=plain/emit/runtest-emit/emit/build_files/emit/k.c
vfile=plain/emit/runtest-emit-variant/emit/build_files/emit/k.c
src=test/operations/codegen_text_inventory.expected

leg1() {
  fixture || return
  run base renumbered
  expect_rc "counters renumbered by a bijection, a difference all the same" 1
  has "the file is labelled RENUMBERED" "$err" "codegen-corpus-diff: RENUMBERED $kfile"
  has "and its raw diff is printed" "$out" "+++ head/$kfile"
  has "the verdict counts it" "$err" \
    "codegen-corpus-diff: emitted code differs between $(short base) and $(short renumbered) over 2 alias(es) ($src at both revisions), modes: plain: 3 identical, 1 RENUMBERED, 0 DIFFERS, 2 ADDED, 2 REMOVED, 0 STATUS"
  untouched
}
harness_leg_run '1: a renumbering is labelled RENUMBERED and exits 1: the verdict is byte identity' leg1

leg2() {
  fixture || return
  run --out "$TMP/kept2" base changed
  expect_rc "a changed emission" 1
  has "the variant's file DIFFERS" "$err" "codegen-corpus-diff: DIFFERS    $vfile"
  lacks "the other alias's file of the same name does not" "$err" "$kfile"
  has "the diff is labelled by side" "$out" "+++ head/$vfile"
  has "with the old text" "$out" '-variant of i1'
  has "and the new" "$out" '+variant of i1, changed'
  if cmp -s "$TMP/kept2/corpus.diff" "$out"; then report 0 "the kept diff is the one printed"
  else report 1 "the kept diff is the one printed" "$(diff "$TMP/kept2/corpus.diff" "$out" | head -n 8 | tr '\n' '|')"
  fi
  has "each alias's file is harvested apart: the kernel's" "$TMP/kept2/base/$kfile" \
    'for (int i4 = 0; i4 < 4; ++i4) { v7_acc += n12[i4]; log("lane i7"); /* i8 */ }'
  has "and the variant's" "$TMP/kept2/base/$vfile" 'variant of i1'
  local named
  named=$(cd "$TMP/kept2/base/${kfile%/k.c}" && ls k_pidX_nX_run3.c.* 2>/dev/null | wc -l | tr -d ' ')
  local f sum good=0
  for f in "$TMP/kept2/base/${kfile%/k.c}"/k_pidX_nX_run3.c.*; do
    set -- $(cksum <"$f")
    [ "${f##*/}" = "k_pidX_nX_run3.c.$1-$2" ] && good=$((good + 1))
  done
  if [ "$good" = 2 ]; then
    report 0 "each is named by the checksum of its own bytes, never by the order found"
  else report 1 "each is named by the checksum of its own bytes, never by the order found" \
    "$(ls "$TMP/kept2/base/${kfile%/k.c}" | tr '\n' ' ')"
  fi
  if [ "$named" = 2 ] && [ ! -e "$TMP/kept2/base/${kfile%/k.c}/k_pidX_nX_run3.c" ]; then
    report 0 "two processes' files of one name are kept without pid and nonce, named by content"
  else report 1 "two processes' files of one name are kept without pid and nonce, named by content" \
    "$(ls "$TMP/kept2/base/${kfile%/k.c}" | tr '\n' ' ')"
  fi
  has "the rule saw debug files on, the search off and no routine logging" "$TMP/kept2/base/$kfile" \
    'debug=true search=false log='
  has "each side's statuses are kept" "$TMP/kept2/head.status" 'plain @emit/runtest-emit-variant 0 3'
  untouched
}
harness_leg_run '2: a changed emission exits 1, DIFFERS and diffed, each alias harvested apart' leg2

leg3() {
  fixture || return
  run base merged
  expect_rc "negative control: two loop symbols merged into one" 1
  has "is DIFFERS: the renaming must be a bijection" "$err" "codegen-corpus-diff: DIFFERS    $kfile"
  run base node
  expect_rc "negative control: a tensor node id changed" 1
  has "is DIFFERS: node ids are not renamed" "$err" "codegen-corpus-diff: DIFFERS    $kfile"
  run base literal
  expect_rc "negative control: a counter the code does not name, changed inside a string" 1
  has "is DIFFERS: a literal keeps the digits of a counter no code names" "$err" \
    "codegen-corpus-diff: DIFFERS    $kfile"
  run base in_comment
  expect_rc "negative control: a counter the code does not name, changed inside a comment" 1
  has "is DIFFERS: so does a comment" "$err" "codegen-corpus-diff: DIFFERS    $kfile"
  run base padded
  expect_rc "negative control: a loop symbol spelled with a leading zero" 1
  has "is DIFFERS: a zero-padded spelling is no minted counter" "$err" "codegen-corpus-diff: DIFFERS    $kfile"
  untouched
}
harness_leg_run '3: negative controls: a merged symbol, a node id, a literal, a comment, a padding DIFFER' leg3

leg4() {
  fixture || return
  run base added
  expect_rc "an alias the base lacks" 1
  has "is a STATUS" "$err" "codegen-corpus-diff: STATUS     plain @emit/runtest-new: base exit missing, head exit 0"
  has "and its file ADDED" "$err" "codegen-corpus-diff: ADDED      plain/emit/runtest-new/emit/build_files/emit/k.c"
  has "named on stdout" "$out" "Only in head: plain/emit/runtest-new/emit/build_files/emit/k.c"
  lacks "an alias of another section is not built" "$err" 'runtest-other'
  untouched
}
harness_leg_run '4: an alias one side lacks is a STATUS, its files ADDED' leg4

leg5() {
  fixture || return
  mkdir -p "$TMP/elsewhere"
  DUNE_BUILD_DIR="$TMP/elsewhere" run base base
  expect_rc "a revision against itself, under an exported DUNE_BUILD_DIR" 0
  if [ -z "$(ls -A "$TMP/elsewhere")" ]; then report 0 "the builds stay in the throwaway worktree"
  else report 1 "the builds stay in the throwaway worktree" "DUNE_BUILD_DIR got: $(ls -A "$TMP/elsewhere" | tr '\n' ' ')"
  fi
  lacks "a file named after its process pairs with its other run's" "$err" '_pid'
  has "the corpus was counted, not vacuously equal" "$err" \
    "codegen-corpus-diff: no difference between $(short base) and $(short base) over 6 file(s) from 2 alias(es) ($src at both revisions), modes: plain: 6 identical, 0 RENUMBERED, 0 DIFFERS, 0 ADDED, 0 REMOVED, 0 STATUS"
  has "a file outside the corpus's extensions is counted apart" "$err" \
    'codegen-corpus-diff: not compared (outside the corpus'"'"'s extensions): 4 .so'
  untouched
}
harness_leg_run '5: a revision against itself exits 0 over a counted corpus, whatever DUNE_BUILD_DIR says' leg5

leg6() {
  fixture || return
  run --logged --out "$TMP/kept6" base base
  expect_rc "--logged, a revision against itself" 0
  has "the logged build ran with routine logging on" "$TMP/kept6/head/logged/emit/runtest-emit/emit/build_files/emit/k.c" \
    'debug=true search=false log=true'
  has "both modes are counted" "$err" \
    "codegen-corpus-diff: no difference between $(short base) and $(short base) over 12 file(s) from 2 alias(es) ($src at both revisions), modes: plain logged: 12 identical, 0 RENUMBERED, 0 DIFFERS, 0 ADDED, 0 REMOVED, 0 STATUS"
  printf '# the kernel alone\n\n@emit/runtest-emit\n' >"$TMP/targets"
  run --targets "$TMP/targets" base changed
  expect_rc "--targets leaving the changed variant out" 0
  has "builds only what it names" "$err" \
    "codegen-corpus-diff: no difference between $(short base) and $(short changed) over 3 file(s) from 1 alias(es) (--targets $TMP/targets), modes: plain: 3 identical, 0 RENUMBERED, 0 DIFFERS, 0 ADDED, 0 REMOVED, 0 STATUS"
  untouched
}
harness_leg_run '6: --logged adds a routine-logging build, --targets replaces the inventory' leg6

leg7() {
  fixture || return
  run base broken
  expect_rc "a revision whose dune files dune cannot read" 2 \
    "codegen-corpus-diff: head: cannot read dune's alias listing of emit"
  if [ -s "$out" ]; then report 1 "and prints no diff" "$(head -n 8 "$out" | tr '\n' '|')"
  else report 0 "and prints no diff"
  fi
  run --logged logblind logblind
  expect_rc "a --logged run whose logged builds emit nothing" 2 \
    "codegen-corpus-diff: base ($(git -C "$R" rev-parse logblind)): no emitted source under any build_files/ of 2 alias(es) in the logged build: nothing to compare"
  run base unlisted
  expect_rc "an inventory without its alias section" 2 \
    "codegen-corpus-diff: cannot read the alias section of test/operations/codegen_text_inventory.expected at $(short unlisted): NO SECTION"
  run base noinventory
  expect_rc "a head without the inventory" 2 \
    "codegen-corpus-diff: no test/operations/codegen_text_inventory.expected at $(short noinventory)"
  run --list base emptysection
  expect_rc "a head whose section lists no alias, the base's list notwithstanding" 2 \
    "codegen-corpus-diff: cannot read the alias section of test/operations/codegen_text_inventory.expected at $(short emptysection): NO ALIAS"
  printf '@emit/runtest-emit\n@emit/runtest-misspelt\n' >"$TMP/misspelt"
  run --targets "$TMP/misspelt" base base
  expect_rc "a target neither revision defines, beside one that both do" 2 \
    "codegen-corpus-diff: defined at neither revision: @emit/runtest-misspelt"
  printf '@emit/runtest-emit\nemit/runtest-emit-variant\n' >"$TMP/badtargets"
  run --targets "$TMP/badtargets" base base
  expect_rc "a targets line that is not an alias" 2 \
    "codegen-corpus-diff: not an alias: 'emit/runtest-emit-variant' (--targets $TMP/badtargets)"
  run --targets "$TMP/none" base base
  expect_rc "a targets file that does not exist" 2 "codegen-corpus-diff: --targets $TMP/none is not a file"
  mkdir -p "$TMP/exists"
  run --out "$TMP/exists" base base
  expect_rc "an --out directory that exists" 2 "codegen-corpus-diff: --out $TMP/exists already exists"
  run
  expect_rc "no revision" 2 "codegen-corpus-diff: usage: tools/codegen-corpus-diff.sh"
  run base renumbered changed
  expect_rc "three revisions" 2 "codegen-corpus-diff: usage: tools/codegen-corpus-diff.sh"
  run base no-such-revision
  expect_rc "an unresolvable revision" 2 'codegen-corpus-diff: HEAD does not resolve to a commit: no-such-revision'
  run -j 0 base renumbered
  expect_rc "a zero job count" 2 "codegen-corpus-diff: -j needs a positive count, not '0'"
  untouched
}
harness_leg_run '7: a blind corpus, a missing inventory or alias and usage errors exit 2' leg7

leg8() {
  fixture || return
  run --list base added
  expect_rc "--list over two revisions' inventories" 0
  printf '@emit/runtest-emit\n@emit/runtest-emit-variant\n@emit/runtest-new\n' >"$TMP/want"
  if cmp -s "$TMP/want" "$out"; then report 0 "prints their union, sorted, one alias per line"
  else report 1 "prints their union, sorted, one alias per line" "$(tr '\n' '|' <"$out")"
  fi
  untouched
  run --list --out "$TMP/never" base
  expect_rc "--list with --out" 2 "codegen-corpus-diff: --list builds nothing: --out has nothing to keep"
  # This repository's own inventory, committed at HEAD: the section the subject reads by default.
  rc=0
  TMPDIR="$TMP/subject-tmp" "$subject" --list HEAD >"$out" 2>"$err" || rc=$?
  expect_rc "--list over this repository's inventory at HEAD" 0
  if [ -s "$out" ] && ! grep -qv '^@' "$out"; then
    report 0 "lists its aliases ($(wc -l <"$out" | tr -d ' '))"
  else report 1 "lists its aliases" "$(head -n 8 "$out" | tr '\n' '|')"
  fi
}
harness_leg_run '8: --list prints the aliases, here and over the inventory of this repository' leg8

leg9() {
  fixture || return
  local real_comm stub
  real_comm=$(command -v comm)
  stub="$TMP/stub-fails"
  mkdir -p "$stub"
  printf '#!/bin/sh\n"%s" "$@" | head -n 1\nexit 1\n' "$real_comm" >"$stub/comm"
  chmod +x "$stub/comm"
  PATH="$stub:$PATH" run base base
  expect_rc "a comm that fails after one line" 2 "codegen-corpus-diff: comm failed"
  stub="$TMP/stub-short"
  mkdir -p "$stub"
  printf '#!/bin/sh\n"%s" "$@" | head -n 1\n' "$real_comm" >"$stub/comm"
  chmod +x "$stub/comm"
  PATH="$stub:$PATH" run base base
  expect_rc "a comm that stops after one line and succeeds" 2 "codegen-corpus-diff: the file lists do not add up"
  stub="$TMP/stub-cksum"
  mkdir -p "$stub"
  printf '#!/bin/sh\nexit 1\n' >"$stub/cksum"
  chmod +x "$stub/cksum"
  PATH="$stub:$PATH" run base base
  expect_rc "a cksum that fails while naming two processes' files" 2 "codegen-corpus-diff: cannot checksum"
  stub="$TMP/stub-cmp"
  mkdir -p "$stub"
  printf '#!/bin/sh\nexit 2\n' >"$stub/cmp"
  chmod +x "$stub/cmp"
  PATH="$stub:$PATH" run base base
  expect_rc "a cmp that cannot compare" 2 "codegen-corpus-diff: cmp failed (exit 2)"
  untouched
}
harness_leg_run '9: an interrupted enumeration exits 2, never a verdict over part of the corpus' leg9

leg10() {
  fixture || return
  printf '@emit/runtest-nested\n' >"$TMP/nested"
  run --targets "$TMP/nested" base base
  expect_rc "an alias whose action prints the unknown-alias diagnostic naming it" 0
  lacks "it is not read as missing" "$err" 'missing'
  run hostonly hostonly
  expect_rc "an inventory alias this host enables at neither revision" 0
  has "is UNAVAILABLE, named, not a difference" "$err" \
    'codegen-corpus-diff: UNAVAILABLE plain @emit/runtest-elsewhere: defined at neither revision on this host'
  untouched
}
harness_leg_run '10: whether an alias is defined is asked of dune, never read from a build log' leg10

finish
