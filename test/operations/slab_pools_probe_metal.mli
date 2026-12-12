(** The Metal backend's slab-pool table on device ordinal 0, for [slab_pools_race]'s stress claim.
    Metal frees a slab by dropping its table entry (ARC and a finalizer reclaim the buffer), so
    there is no native free to hook, and its byte count falls only at GC finalization: the probe
    counts table entries instead. *)

val available : bool
val alloc_pool : pool_id:int -> size_in_bytes:int -> unit
val free_pool : pool_id:int -> unit
val has_pool : pool_id:int -> bool

val resolve : pool_id:int -> unit
(** Resolves the slab ([Slab.resolve_pool]) through [to_host] of its first bytes, a direct memcpy
    out of the shared buffer that submits nothing to the device's runner. Raises where the table has
    no entry for the slab. *)

val live_pools : unit -> int
(** The table's entry count, as [get_global_debug_info] reports it. *)
