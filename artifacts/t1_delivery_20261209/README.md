# T1 audited v3.1 delivery

Start with [the completion/system-cost report](../../docs/T1_FINAL_DELIVERY.md) and [reproduction commands](../../docs/T1_REPRODUCTION.md).

- `manifest.json`: frozen source identities, data locations and nine release-asset hashes/inventories.
- `inventory.json`: hashes of this lightweight delivery's files.
- `checkpoints.zip` + `indexes/`: 45 initial/best/final policy checkpoints, three passing stage indexes; no LLM weight shards.
- `costs/`: all 114 task/role/schedule cost rows, a compact fixed-448/reference table and PNG/PDF figures.
- `evidence/`: fresh 15-run audit, byte-identical full final re-score, final preflight/coverage/binding, recovery history, cost protocol, fresh reference and completed-queue resume receipts.
- `drivers/`: the exact executed orchestration/profile code, the figure generator and an explicit derivation note for the portable profile entry point.
- `inventories/`: hashes and sizes of all 2,079 uncompressed release entries.

The nine raw assets total about 266 MiB compressed and are hosted in the [GitHub release](https://github.com/hennyi-yin/r1-kv-retention/releases/tag/t1-v31-delivery-20261209), keeping large raw data out of Git history. For T3, `final-scored.zip` is the small direct handoff of scored rows and all 12 run configurations; `final-raw.zip` adds original predictions. Full training verification also requires the five per-stage/seed training archives and `training-records.zip`.

No statistical conclusion is included. The delivered costs are instrumented validation observations without guaranteed GPU exclusivity. Repetitions, pilot rows and closed-book input variants are not extra independent training seeds or final cases.
