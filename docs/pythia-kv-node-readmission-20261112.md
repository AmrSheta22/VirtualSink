# Recheck of historical GPU-node exclusions

12 November 2026, 07:08 Cairo. The user's observation of idle nodes exposed
stale exclusions copied from older launchers. comp012-016 were idle; comp013
remains excluded under the current Bibalex runbook. comp012/014/015/016 were
rechecked rather than treating historical startup stalls/reboots as permanent.

Bounded five-minute, two-GPU health jobs273998/273999/274000/274001 completed
successfully. Each task saw one GPU; driver UUIDs verified two distinct physical
GPUs per node. All eight workers passed finite matrix arithmetic and an actual
1153-token forward using the frozen410M eight-slot model. Evidence and exact
per-node runtime accounting are under
artifacts/pythia-kv-slots-20261112-v3/idle-node-health/.
These operational GPU probes fit within the existing6GPUh gate allowance.

Only queued slot-study jobs273982/273984/273985/273987 had their exclusion lists
updated via scontrol. Existing job IDs, source manifests, science settings,
training endpoints, evaluation concurrency and allocation ceilings are unchanged.
Remote allocation/idle-node-health-20261112/admission-*.json preserves each
before/after job record. Local launcher defaults now permit these four freshly
verified nodes; the running frozen release was not edited.

All six training workers are now advancing: slot1 seeds on comp010 at1151/1135
updates, slot4 seeds on comp012 at5/5, and slot8 seeds on comp014 at5/4, out of
2048 each. Paired workers have distinct physical GPUs. No stderr errors at
this observation. Previous active runs and unrelated jobs were not changed.

Updated estimate: new training pairs finish approximately14:00-15:00 Cairo on
12November; full verified streaming results approximately03:00-07:00 on
13November, conditional on four evaluation GPUs and no recovery interruptions.
