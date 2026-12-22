import Shape.AttentionReplay

/-!
# Preserving the value batch separates satisfiability

For the one-block family of input rank k + 2, ask the value projection
to preserve its source's flat batch. This leaves both its marker and the
residual rank free. We add one flat equation to the existing replay store.
-/

namespace Shape.Attention

open Binding Generation Port

/-- The extra equation refers to the same two ports as the original graph. -/
def valueBatchStore (k : Nat) : Code Atom Empty Hole :=
  .flat ((layout k value batch).sub external) ((layout k source batch).sub external) :: store k

theorem valueBatchCount (k : Nat) : (valueBatchStore k).length = 84 := by rfl

def ValueBatchReplayed (k : Nat) (t : Assignment) : Prop :=
  ∃ g, visible k g = t ∧ Decision.replay g (valueBatchStore k) = true

theorem valueBatchReplayed_iff (k : Nat) (t : Assignment) :
    ValueBatchReplayed k t ↔ Replayed k t ∧ PreservesValueBatch t := by
  have check (g : Closing) : Decision.replay g (valueBatchStore k) = true ↔
      PreservesValueBatch (visible k g) ∧ Decision.replay g (store k) = true := by
    simp only [Decision.replay_iff, valueBatchStore, models_cons, Constraint.holds,
      eval_sub, PreservesValueBatch, visible, Generation.read]
  constructor
  · rintro ⟨g, rfl, ok⟩
    obtain ⟨keep, base⟩ := (check g).mp ok
    exact ⟨⟨g, rfl, base⟩, keep⟩
  · rintro ⟨⟨g, rfl, base⟩, keep⟩
    exact ⟨g, rfl, (check g).mpr ⟨keep, base⟩⟩

/-- The same 84 constraints have a solution with arbitrary markers
and none if every tensor row must use an endpoint. -/
theorem valueBatchSeparation (k : Nat) :
    (∃ t, ValueBatchReplayed k t) ∧
    ¬ (∃ t, ValueBatchReplayed k t ∧ Endpoints t) := by
  constructor
  · obtain ⟨ok, minimal⟩ := interiorWitness k
    exact ⟨withInterior k, (valueBatchReplayed_iff ..).mpr
      ⟨(replayed_iff ..).mpr ok, (preservesValueBatch_iff ok).mpr minimal⟩⟩
  · rintro ⟨t, replay, ends⟩
    obtain ⟨base, keep⟩ := (valueBatchReplayed_iff ..).mp replay
    have ok := (replayed_iff ..).mp base
    have bound := endpointLower ok ends
    have minimal := (preservesValueBatch_iff ok).mp keep
    omega

#print axioms valueBatchReplayed_iff
#print axioms valueBatchSeparation

end Shape.Attention
