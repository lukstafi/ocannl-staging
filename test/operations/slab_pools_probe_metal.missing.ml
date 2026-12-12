let available = false
let unavailable () = failwith "Metal slab-pool probe requires the Metal backend"
let alloc_pool ~pool_id:_ ~size_in_bytes:_ = unavailable ()
let free_pool ~pool_id:_ = unavailable ()
let has_pool ~pool_id:_ = unavailable ()
let resolve ~pool_id:_ = unavailable ()
let live_pools = unavailable
