# Failure examples (final)

Every (declared contrast, case, schedule) is classified in `failure_examples.jsonl`; the counts below cover all of them. Policies count as correct when at least half of their seeds are. The examples are a deterministic hash sample per contrast, category and stratum (articles for SQuAD), not chosen by outcome size.

Annotate each example's `error_type` with one of: `evidence_evicted`, `evidence_kept_wrong_answer`, `format_or_truncation`, `label_or_scorer_issue`, `other`.

| Contrast | a_only_correct | b_only_correct | both_wrong_full_cache_right | both_wrong_full_cache_wrong | both_correct |
|---|---:|---:|---:|---:|---:|
| primary: Task P shock policy vs validation-selected baseline | 102 | 12 | 24 | 0 | 54 |
| learning: shock policy vs its untrained initialization | 75 | 3 | 33 | 0 | 81 |
| content features: shock policy vs content-ablated shock policy | 23 | 31 | 5 | 0 | 133 |
| fixed-regime policy vs baseline | 108 | 5 | 17 | 1 | 61 |
| episode_random policy vs baseline | 108 | 7 | 17 | 1 | 59 |
| Task U: Task U control policy vs Task U validation-selected sink_recent | 14 | 30 | 55 | 0 | 93 |

### a_only_correct · syn-v1-53012 · late_drop

- Contrast: Task U: Task U control policy vs Task U validation-selected sink_recent (`rl:control:fixed` vs `sink_recent`), task `synthetic_code`, group `first`, target record 9, evidence in protected tail None
- Gold: ["6214"]
- Full cache: " 6214" (EM 1)
- `rl:control:fixed` seed 15511: " 6214" (EM 1, evidence retained True, deleted 640)
- `rl:control:fixed` seed 29009: " 6214" (EM 1, evidence retained True, deleted 640)
- `rl:control:fixed` seed 7917: " 6214" (EM 1, evidence retained True, deleted 640)
- `sink_recent`: " 3489" (EM 0, evidence retained False, deleted 640)
- error_type: 
- notes: 

### a_only_correct · syn-v1-53039 · early_drop

- Contrast: Task U: Task U control policy vs Task U validation-selected sink_recent (`rl:control:fixed` vs `sink_recent`), task `synthetic_code`, group `first`, target record 3, evidence in protected tail None
- Gold: ["2042"]
- Full cache: " 2042" (EM 1)
- `rl:control:fixed` seed 15511: " 2559" (EM 0, evidence retained False, deleted 512)
- `rl:control:fixed` seed 29009: " 2042" (EM 1, evidence retained True, deleted 512)
- `rl:control:fixed` seed 7917: " 2042" (EM 1, evidence retained True, deleted 512)
- `sink_recent`: " 5883" (EM 0, evidence retained False, deleted 512)
- error_type: 
- notes: 

### a_only_correct · syn-v1-53031 · late_drop

- Contrast: Task U: Task U control policy vs Task U validation-selected sink_recent (`rl:control:fixed` vs `sink_recent`), task `synthetic_code`, group `middle`, target record 14, evidence in protected tail None
- Gold: ["2148"]
- Full cache: " 2148" (EM 1)
- `rl:control:fixed` seed 15511: " 3821" (EM 0, evidence retained True, deleted 640)
- `rl:control:fixed` seed 29009: " 2148" (EM 1, evidence retained True, deleted 640)
- `rl:control:fixed` seed 7917: " 2148" (EM 1, evidence retained True, deleted 640)
- `sink_recent`: " 3821" (EM 0, evidence retained True, deleted 640)
- error_type: 
- notes: 

### a_only_correct · syn-v1-53094 · late_drop

- Contrast: Task U: Task U control policy vs Task U validation-selected sink_recent (`rl:control:fixed` vs `sink_recent`), task `synthetic_code`, group `middle`, target record 14, evidence in protected tail None
- Gold: ["4549"]
- Full cache: " 4549" (EM 1)
- `rl:control:fixed` seed 15511: " 4346" (EM 0, evidence retained True, deleted 640)
- `rl:control:fixed` seed 29009: " 4549" (EM 1, evidence retained True, deleted 640)
- `rl:control:fixed` seed 7917: " 4549" (EM 1, evidence retained True, deleted 640)
- `sink_recent`: " 538\n\nThe stored code for Record 5" (EM 0, evidence retained True, deleted 640)
- error_type: 
- notes: 

### b_only_correct · syn-v1-53060 · early_drop

- Contrast: Task U: Task U control policy vs Task U validation-selected sink_recent (`rl:control:fixed` vs `sink_recent`), task `synthetic_code`, group `first`, target record 10, evidence in protected tail None
- Gold: ["4924"]
- Full cache: " 4924" (EM 1)
- `rl:control:fixed` seed 15511: " 4973" (EM 0, evidence retained False, deleted 512)
- `rl:control:fixed` seed 29009: " 7619" (EM 0, evidence retained False, deleted 512)
- `rl:control:fixed` seed 7917: " 4973" (EM 0, evidence retained False, deleted 512)
- `sink_recent`: " 4924" (EM 1, evidence retained True, deleted 512)
- error_type: 
- notes: 

### b_only_correct · syn-v1-53054 · early_drop

- Contrast: Task U: Task U control policy vs Task U validation-selected sink_recent (`rl:control:fixed` vs `sink_recent`), task `synthetic_code`, group `first`, target record 10, evidence in protected tail None
- Gold: ["6395"]
- Full cache: " 6395" (EM 1)
- `rl:control:fixed` seed 15511: " 6356" (EM 0, evidence retained False, deleted 512)
- `rl:control:fixed` seed 29009: " 6356" (EM 0, evidence retained False, deleted 512)
- `rl:control:fixed` seed 7917: " 9856" (EM 0, evidence retained False, deleted 512)
- `sink_recent`: " 6395" (EM 1, evidence retained True, deleted 512)
- error_type: 
- notes: 

### b_only_correct · syn-v1-53059 · late_drop

- Contrast: Task U: Task U control policy vs Task U validation-selected sink_recent (`rl:control:fixed` vs `sink_recent`), task `synthetic_code`, group `last`, target record 21, evidence in protected tail None
- Gold: ["6583"]
- Full cache: " 6583" (EM 1)
- `rl:control:fixed` seed 15511: " 3277" (EM 0, evidence retained False, deleted 640)
- `rl:control:fixed` seed 29009: " 3207" (EM 0, evidence retained False, deleted 640)
- `rl:control:fixed` seed 7917: " 6583" (EM 1, evidence retained True, deleted 640)
- `sink_recent`: " 6583" (EM 1, evidence retained True, deleted 640)
- error_type: 
- notes: 

### b_only_correct · syn-v1-53017 · late_drop

- Contrast: Task U: Task U control policy vs Task U validation-selected sink_recent (`rl:control:fixed` vs `sink_recent`), task `synthetic_code`, group `last`, target record 23, evidence in protected tail None
- Gold: ["5338"]
- Full cache: " 5338" (EM 1)
- `rl:control:fixed` seed 15511: " 211 is not in the provided list. Therefore" (EM 0, evidence retained False, deleted 640)
- `rl:control:fixed` seed 29009: " 211 is not in the list of records provided" (EM 0, evidence retained False, deleted 640)
- `rl:control:fixed` seed 7917: " 211 is not in the list of records provided" (EM 0, evidence retained False, deleted 640)
- `sink_recent`: " 5338" (EM 1, evidence retained True, deleted 640)
- error_type: 
- notes: 

### b_only_correct · syn-v1-53025 · late_drop

- Contrast: Task U: Task U control policy vs Task U validation-selected sink_recent (`rl:control:fixed` vs `sink_recent`), task `synthetic_code`, group `middle`, target record 20, evidence in protected tail None
- Gold: ["8938"]
- Full cache: " 8938" (EM 1)
- `rl:control:fixed` seed 15511: " 2756" (EM 0, evidence retained False, deleted 640)
- `rl:control:fixed` seed 29009: " 2756" (EM 0, evidence retained False, deleted 640)
- `rl:control:fixed` seed 7917: " 1742" (EM 0, evidence retained False, deleted 640)
- `sink_recent`: " 8938" (EM 1, evidence retained True, deleted 640)
- error_type: 
- notes: 

### b_only_correct · syn-v1-53031 · early_drop

- Contrast: Task U: Task U control policy vs Task U validation-selected sink_recent (`rl:control:fixed` vs `sink_recent`), task `synthetic_code`, group `middle`, target record 14, evidence in protected tail None
- Gold: ["2148"]
- Full cache: " 2148" (EM 1)
- `rl:control:fixed` seed 15511: " 2148" (EM 1, evidence retained True, deleted 512)
- `rl:control:fixed` seed 29009: " 0000" (EM 0, evidence retained True, deleted 512)
- `rl:control:fixed` seed 7917: " 1457" (EM 0, evidence retained True, deleted 512)
- `sink_recent`: " 2148" (EM 1, evidence retained True, deleted 512)
- error_type: 
- notes: 

### both_wrong_full_cache_right · syn-v1-53087 · late_drop

- Contrast: Task U: Task U control policy vs Task U validation-selected sink_recent (`rl:control:fixed` vs `sink_recent`), task `synthetic_code`, group `first`, target record 0, evidence in protected tail None
- Gold: ["5975"]
- Full cache: " 5975" (EM 1)
- `rl:control:fixed` seed 15511: " 4273" (EM 0, evidence retained False, deleted 640)
- `rl:control:fixed` seed 29009: " 4273" (EM 0, evidence retained False, deleted 640)
- `rl:control:fixed` seed 7917: " 4273" (EM 0, evidence retained False, deleted 640)
- `sink_recent`: " 4273" (EM 0, evidence retained False, deleted 640)
- error_type: 
- notes: 

### both_wrong_full_cache_right · syn-v1-53039 · late_drop

- Contrast: Task U: Task U control policy vs Task U validation-selected sink_recent (`rl:control:fixed` vs `sink_recent`), task `synthetic_code`, group `first`, target record 3, evidence in protected tail None
- Gold: ["2042"]
- Full cache: " 2042" (EM 1)
- `rl:control:fixed` seed 15511: " 4898" (EM 0, evidence retained False, deleted 640)
- `rl:control:fixed` seed 29009: " 2559" (EM 0, evidence retained False, deleted 640)
- `rl:control:fixed` seed 7917: " 4898" (EM 0, evidence retained False, deleted 640)
- `sink_recent`: " 4898" (EM 0, evidence retained False, deleted 640)
- error_type: 
- notes: 

### both_wrong_full_cache_right · syn-v1-53028 · late_drop

- Contrast: Task U: Task U control policy vs Task U validation-selected sink_recent (`rl:control:fixed` vs `sink_recent`), task `synthetic_code`, group `middle`, target record 12, evidence in protected tail None
- Gold: ["3392"]
- Full cache: " 3392" (EM 1)
- `rl:control:fixed` seed 15511: " 7530" (EM 0, evidence retained False, deleted 640)
- `rl:control:fixed` seed 29009: " 0000" (EM 0, evidence retained False, deleted 640)
- `rl:control:fixed` seed 7917: " 7530" (EM 0, evidence retained False, deleted 640)
- `sink_recent`: " 3328" (EM 0, evidence retained False, deleted 640)
- error_type: 
- notes: 

### both_wrong_full_cache_right · syn-v1-53001 · late_drop

- Contrast: Task U: Task U control policy vs Task U validation-selected sink_recent (`rl:control:fixed` vs `sink_recent`), task `synthetic_code`, group `middle`, target record 12, evidence in protected tail None
- Gold: ["3057"]
- Full cache: " 3057" (EM 1)
- `rl:control:fixed` seed 15511: " 5593" (EM 0, evidence retained False, deleted 640)
- `rl:control:fixed` seed 29009: " 6123" (EM 0, evidence retained False, deleted 640)
- `rl:control:fixed` seed 7917: " 5679" (EM 0, evidence retained False, deleted 640)
- `sink_recent`: " 5679" (EM 0, evidence retained False, deleted 640)
- error_type: 
- notes: 

### a_only_correct · synp-v3-53087 · early_drop

- Contrast: content features: shock policy vs content-ablated shock policy (`rl:main:shock` vs `rl:ablation:shock`), task `synthetic_priority`, group `first`, target record 9, evidence in protected tail False
- Gold: ["8901"]
- Full cache: " 8901" (EM 1)
- `rl:main:shock` seed 15511: " 8901" (EM 1, evidence retained True, deleted 512)
- `rl:main:shock` seed 29009: " 8901" (EM 1, evidence retained True, deleted 512)
- `rl:main:shock` seed 7917: " 8901" (EM 1, evidence retained True, deleted 512)
- `rl:ablation:shock` seed 15511: " 7162" (EM 0, evidence retained False, deleted 512)
- `rl:ablation:shock` seed 29009: " 7162" (EM 0, evidence retained False, deleted 512)
- `rl:ablation:shock` seed 7917: " 7162" (EM 0, evidence retained False, deleted 512)
- error_type: 
- notes: 

### a_only_correct · synp-v3-53081 · late_drop

- Contrast: content features: shock policy vs content-ablated shock policy (`rl:main:shock` vs `rl:ablation:shock`), task `synthetic_priority`, group `first`, target record 8, evidence in protected tail False
- Gold: ["6991"]
- Full cache: " 6991" (EM 1)
- `rl:main:shock` seed 15511: " 3376" (EM 0, evidence retained False, deleted 640)
- `rl:main:shock` seed 29009: " 6991" (EM 1, evidence retained True, deleted 640)
- `rl:main:shock` seed 7917: " 6991" (EM 1, evidence retained True, deleted 640)
- `rl:ablation:shock` seed 15511: " 6991" (EM 1, evidence retained True, deleted 640)
- `rl:ablation:shock` seed 29009: " 0000" (EM 0, evidence retained False, deleted 640)
- `rl:ablation:shock` seed 7917: " 0000" (EM 0, evidence retained False, deleted 640)
- error_type: 
- notes: 

### a_only_correct · synp-v3-53025 · late_drop

- Contrast: content features: shock policy vs content-ablated shock policy (`rl:main:shock` vs `rl:ablation:shock`), task `synthetic_priority`, group `middle`, target record 11, evidence in protected tail False
- Gold: ["8953"]
- Full cache: " 8953" (EM 1)
- `rl:main:shock` seed 15511: " 213 is not present in the provided log entries" (EM 0, evidence retained False, deleted 640)
- `rl:main:shock` seed 29009: " 8953" (EM 1, evidence retained True, deleted 640)
- `rl:main:shock` seed 7917: " 8953" (EM 1, evidence retained True, deleted 640)
- `rl:ablation:shock` seed 15511: " 0000" (EM 0, evidence retained False, deleted 640)
- `rl:ablation:shock` seed 29009: " 0000" (EM 0, evidence retained False, deleted 640)
- `rl:ablation:shock` seed 7917: " 0000" (EM 0, evidence retained False, deleted 640)
- error_type: 
- notes: 

### a_only_correct · synp-v3-53022 · late_drop

- Contrast: content features: shock policy vs content-ablated shock policy (`rl:main:shock` vs `rl:ablation:shock`), task `synthetic_priority`, group `middle`, target record 17, evidence in protected tail False
- Gold: ["6411"]
- Full cache: " 6411" (EM 1)
- `rl:main:shock` seed 15511: " 6411" (EM 1, evidence retained True, deleted 640)
- `rl:main:shock` seed 29009: " 6411" (EM 1, evidence retained True, deleted 640)
- `rl:main:shock` seed 7917: " 6411" (EM 1, evidence retained True, deleted 640)
- `rl:ablation:shock` seed 15511: " 8457" (EM 0, evidence retained False, deleted 640)
- `rl:ablation:shock` seed 29009: " 8457" (EM 0, evidence retained False, deleted 640)
- `rl:ablation:shock` seed 7917: " 8457" (EM 0, evidence retained False, deleted 640)
- error_type: 
- notes: 

### b_only_correct · synp-v3-53015 · early_drop

- Contrast: content features: shock policy vs content-ablated shock policy (`rl:main:shock` vs `rl:ablation:shock`), task `synthetic_priority`, group `first`, target record 3, evidence in protected tail False
- Gold: ["1201"]
- Full cache: " 1201" (EM 1)
- `rl:main:shock` seed 15511: " 1201" (EM 1, evidence retained True, deleted 512)
- `rl:main:shock` seed 29009: " 4041" (EM 0, evidence retained False, deleted 512)
- `rl:main:shock` seed 7917: " 4660" (EM 0, evidence retained False, deleted 512)
- `rl:ablation:shock` seed 15511: " 1201" (EM 1, evidence retained True, deleted 512)
- `rl:ablation:shock` seed 29009: " 1201" (EM 1, evidence retained True, deleted 512)
- `rl:ablation:shock` seed 7917: " 1201" (EM 1, evidence retained True, deleted 512)
- error_type: 
- notes: 

### b_only_correct · synp-v3-53015 · late_drop

- Contrast: content features: shock policy vs content-ablated shock policy (`rl:main:shock` vs `rl:ablation:shock`), task `synthetic_priority`, group `first`, target record 3, evidence in protected tail False
- Gold: ["1201"]
- Full cache: " 1201" (EM 1)
- `rl:main:shock` seed 15511: " 1201" (EM 1, evidence retained True, deleted 640)
- `rl:main:shock` seed 29009: " 4660" (EM 0, evidence retained False, deleted 640)
- `rl:main:shock` seed 7917: " 466" (EM 0, evidence retained False, deleted 640)
- `rl:ablation:shock` seed 15511: " 1201" (EM 1, evidence retained True, deleted 640)
- `rl:ablation:shock` seed 29009: " 1201" (EM 1, evidence retained True, deleted 640)
- `rl:ablation:shock` seed 7917: " 1201" (EM 1, evidence retained True, deleted 640)
- error_type: 
- notes: 

### b_only_correct · synp-v3-53026 · early_drop

- Contrast: content features: shock policy vs content-ablated shock policy (`rl:main:shock` vs `rl:ablation:shock`), task `synthetic_priority`, group `last`, target record 25, evidence in protected tail False
- Gold: ["4531"]
- Full cache: " 4531" (EM 1)
- `rl:main:shock` seed 15511: " 4531" (EM 1, evidence retained True, deleted 512)
- `rl:main:shock` seed 29009: " 0000" (EM 0, evidence retained False, deleted 512)
- `rl:main:shock` seed 7917: " 0000" (EM 0, evidence retained False, deleted 512)
- `rl:ablation:shock` seed 15511: " 4531" (EM 1, evidence retained True, deleted 512)
- `rl:ablation:shock` seed 29009: " 4531" (EM 1, evidence retained True, deleted 512)
- `rl:ablation:shock` seed 7917: " 4531" (EM 1, evidence retained True, deleted 512)
- error_type: 
- notes: 

### b_only_correct · synp-v3-53023 · late_drop

- Contrast: content features: shock policy vs content-ablated shock policy (`rl:main:shock` vs `rl:ablation:shock`), task `synthetic_priority`, group `last`, target record 26, evidence in protected tail False
- Gold: ["1249"]
- Full cache: " 1249" (EM 1)
- `rl:main:shock` seed 15511: " 1249" (EM 1, evidence retained True, deleted 640)
- `rl:main:shock` seed 29009: " 4190" (EM 0, evidence retained False, deleted 640)
- `rl:main:shock` seed 7917: " 4190" (EM 0, evidence retained False, deleted 640)
- `rl:ablation:shock` seed 15511: " 1249" (EM 1, evidence retained True, deleted 640)
- `rl:ablation:shock` seed 29009: " 1249" (EM 1, evidence retained True, deleted 640)
- `rl:ablation:shock` seed 7917: " 1249" (EM 1, evidence retained True, deleted 640)
- error_type: 
- notes: 

### b_only_correct · synp-v3-53049 · early_drop

- Contrast: content features: shock policy vs content-ablated shock policy (`rl:main:shock` vs `rl:ablation:shock`), task `synthetic_priority`, group `middle`, target record 18, evidence in protected tail False
- Gold: ["4327"]
- Full cache: " 4327" (EM 1)
- `rl:main:shock` seed 15511: " 4327" (EM 1, evidence retained True, deleted 512)
- `rl:main:shock` seed 29009: " 0000" (EM 0, evidence retained False, deleted 512)
- `rl:main:shock` seed 7917: " 3365" (EM 0, evidence retained False, deleted 512)
- `rl:ablation:shock` seed 15511: " 4327" (EM 1, evidence retained True, deleted 512)
- `rl:ablation:shock` seed 29009: " 4327" (EM 1, evidence retained True, deleted 512)
- `rl:ablation:shock` seed 7917: " 4327" (EM 1, evidence retained True, deleted 512)
- error_type: 
- notes: 

### b_only_correct · synp-v3-53004 · early_drop

- Contrast: content features: shock policy vs content-ablated shock policy (`rl:main:shock` vs `rl:ablation:shock`), task `synthetic_priority`, group `middle`, target record 17, evidence in protected tail False
- Gold: ["3505"]
- Full cache: " 3505" (EM 1)
- `rl:main:shock` seed 15511: " 3505" (EM 1, evidence retained True, deleted 512)
- `rl:main:shock` seed 29009: " 2961" (EM 0, evidence retained False, deleted 512)
- `rl:main:shock` seed 7917: " 929" (EM 0, evidence retained False, deleted 512)
- `rl:ablation:shock` seed 15511: " 3505" (EM 1, evidence retained True, deleted 512)
- `rl:ablation:shock` seed 29009: " 3505" (EM 1, evidence retained True, deleted 512)
- `rl:ablation:shock` seed 7917: " 3505" (EM 1, evidence retained True, deleted 512)
- error_type: 
- notes: 

### both_wrong_full_cache_right · synp-v3-53028 · late_drop

- Contrast: content features: shock policy vs content-ablated shock policy (`rl:main:shock` vs `rl:ablation:shock`), task `synthetic_priority`, group `middle`, target record 16, evidence in protected tail False
- Gold: ["5672"]
- Full cache: " 5672" (EM 1)
- `rl:main:shock` seed 15511: " 5672" (EM 1, evidence retained True, deleted 640)
- `rl:main:shock` seed 29009: " 0000" (EM 0, evidence retained False, deleted 640)
- `rl:main:shock` seed 7917: " 3967" (EM 0, evidence retained False, deleted 640)
- `rl:ablation:shock` seed 15511: " 195" (EM 0, evidence retained False, deleted 640)
- `rl:ablation:shock` seed 29009: " 3967" (EM 0, evidence retained False, deleted 640)
- `rl:ablation:shock` seed 7917: " 1903" (EM 0, evidence retained False, deleted 640)
- error_type: 
- notes: 

### both_wrong_full_cache_right · synp-v3-53010 · late_drop

- Contrast: content features: shock policy vs content-ablated shock policy (`rl:main:shock` vs `rl:ablation:shock`), task `synthetic_priority`, group `middle`, target record 12, evidence in protected tail False
- Gold: ["1071"]
- Full cache: " 1071" (EM 1)
- `rl:main:shock` seed 15511: " 303" (EM 0, evidence retained False, deleted 640)
- `rl:main:shock` seed 29009: " 1071" (EM 1, evidence retained True, deleted 640)
- `rl:main:shock` seed 7917: " 303 is not present in the provided records." (EM 0, evidence retained False, deleted 640)
- `rl:ablation:shock` seed 15511: " 303" (EM 0, evidence retained False, deleted 640)
- `rl:ablation:shock` seed 29009: " 303" (EM 0, evidence retained False, deleted 640)
- `rl:ablation:shock` seed 7917: " 0000" (EM 0, evidence retained False, deleted 640)
- error_type: 
- notes: 

### a_only_correct · synp-v3-53024 · early_drop

- Contrast: episode_random policy vs baseline (`rl:main:episode_random` vs `random`), task `synthetic_priority`, group `first`, target record 4, evidence in protected tail False
- Gold: ["1071"]
- Full cache: " 1071" (EM 1)
- `rl:main:episode_random` seed 15511: " 1071" (EM 1, evidence retained True, deleted 512)
- `rl:main:episode_random` seed 29009: " 1071" (EM 1, evidence retained True, deleted 512)
- `rl:main:episode_random` seed 7917: " 1071" (EM 1, evidence retained True, deleted 512)
- `random`: " 248 (assuming it is a placeholder or missing" (EM 0, evidence retained False, deleted 512)
- error_type: 
- notes: 

### a_only_correct · synp-v3-53003 · early_drop

- Contrast: episode_random policy vs baseline (`rl:main:episode_random` vs `random`), task `synthetic_priority`, group `first`, target record 6, evidence in protected tail False
- Gold: ["6721"]
- Full cache: " 6721" (EM 1)
- `rl:main:episode_random` seed 15511: " 6721" (EM 1, evidence retained True, deleted 512)
- `rl:main:episode_random` seed 29009: " 6721" (EM 1, evidence retained True, deleted 512)
- `rl:main:episode_random` seed 7917: " 6721" (EM 1, evidence retained True, deleted 512)
- `random`: " 147 is not present in the provided records." (EM 0, evidence retained False, deleted 512)
- error_type: 
- notes: 

### a_only_correct · synp-v3-53017 · early_drop

- Contrast: episode_random policy vs baseline (`rl:main:episode_random` vs `random`), task `synthetic_priority`, group `last`, target record 31, evidence in protected tail False
- Gold: ["8490"]
- Full cache: " 8490" (EM 1)
- `rl:main:episode_random` seed 15511: " 8490" (EM 1, evidence retained True, deleted 512)
- `rl:main:episode_random` seed 29009: " 8490" (EM 1, evidence retained True, deleted 512)
- `rl:main:episode_random` seed 7917: " 8490" (EM 1, evidence retained True, deleted 512)
- `random`: " 3509" (EM 0, evidence retained False, deleted 512)
- error_type: 
- notes: 

### a_only_correct · synp-v3-53044 · late_drop

- Contrast: episode_random policy vs baseline (`rl:main:episode_random` vs `random`), task `synthetic_priority`, group `last`, target record 25, evidence in protected tail False
- Gold: ["2383"]
- Full cache: " 2383" (EM 1)
- `rl:main:episode_random` seed 15511: " 2383" (EM 1, evidence retained True, deleted 640)
- `rl:main:episode_random` seed 29009: " 2383" (EM 1, evidence retained True, deleted 640)
- `rl:main:episode_random` seed 7917: " 2383" (EM 1, evidence retained True, deleted 640)
- `random`: " 5595" (EM 0, evidence retained False, deleted 640)
- error_type: 
- notes: 

### a_only_correct · synp-v3-53064 · early_drop

- Contrast: episode_random policy vs baseline (`rl:main:episode_random` vs `random`), task `synthetic_priority`, group `middle`, target record 11, evidence in protected tail False
- Gold: ["3911"]
- Full cache: " 3911" (EM 1)
- `rl:main:episode_random` seed 15511: " 3911" (EM 1, evidence retained True, deleted 512)
- `rl:main:episode_random` seed 29009: " 3911" (EM 1, evidence retained True, deleted 512)
- `rl:main:episode_random` seed 7917: " 3911" (EM 1, evidence retained True, deleted 512)
- `random`: " 488 is not present in the provided log entries" (EM 0, evidence retained False, deleted 512)
- error_type: 
- notes: 

### a_only_correct · synp-v3-53025 · late_drop

- Contrast: episode_random policy vs baseline (`rl:main:episode_random` vs `random`), task `synthetic_priority`, group `middle`, target record 11, evidence in protected tail False
- Gold: ["8953"]
- Full cache: " 8953" (EM 1)
- `rl:main:episode_random` seed 15511: " 8953" (EM 1, evidence retained True, deleted 640)
- `rl:main:episode_random` seed 29009: " 8953" (EM 1, evidence retained True, deleted 640)
- `rl:main:episode_random` seed 7917: " 8953" (EM 1, evidence retained True, deleted 640)
- `random`: " 213" (EM 0, evidence retained False, deleted 640)
- error_type: 
- notes: 

### b_only_correct · synp-v3-53023 · late_drop

- Contrast: episode_random policy vs baseline (`rl:main:episode_random` vs `random`), task `synthetic_priority`, group `last`, target record 26, evidence in protected tail False
- Gold: ["1249"]
- Full cache: " 1249" (EM 1)
- `rl:main:episode_random` seed 15511: " 5709" (EM 0, evidence retained False, deleted 640)
- `rl:main:episode_random` seed 29009: " 4190" (EM 0, evidence retained False, deleted 640)
- `rl:main:episode_random` seed 7917: " 4190" (EM 0, evidence retained False, deleted 640)
- `random`: " 1249" (EM 1, evidence retained True, deleted 640)
- error_type: 
- notes: 

### b_only_correct · synp-v3-53026 · late_drop

- Contrast: episode_random policy vs baseline (`rl:main:episode_random` vs `random`), task `synthetic_priority`, group `last`, target record 25, evidence in protected tail False
- Gold: ["4531"]
- Full cache: " 4531" (EM 1)
- `rl:main:episode_random` seed 15511: " 4531" (EM 1, evidence retained True, deleted 640)
- `rl:main:episode_random` seed 29009: " 0000" (EM 0, evidence retained False, deleted 640)
- `rl:main:episode_random` seed 7917: " 4431" (EM 0, evidence retained False, deleted 640)
- `random`: " 4531" (EM 1, evidence retained True, deleted 640)
- error_type: 
- notes: 

### b_only_correct · synp-v3-53049 · early_drop

- Contrast: episode_random policy vs baseline (`rl:main:episode_random` vs `random`), task `synthetic_priority`, group `middle`, target record 18, evidence in protected tail False
- Gold: ["4327"]
- Full cache: " 4327" (EM 1)
- `rl:main:episode_random` seed 15511: " 0000" (EM 0, evidence retained False, deleted 512)
- `rl:main:episode_random` seed 29009: " 0000" (EM 0, evidence retained False, deleted 512)
- `rl:main:episode_random` seed 7917: " 2432" (EM 0, evidence retained False, deleted 512)
- `random`: " 4327" (EM 1, evidence retained True, deleted 512)
- error_type: 
- notes: 

### b_only_correct · synp-v3-53031 · early_drop

- Contrast: episode_random policy vs baseline (`rl:main:episode_random` vs `random`), task `synthetic_priority`, group `middle`, target record 20, evidence in protected tail False
- Gold: ["7779"]
- Full cache: " 7779" (EM 1)
- `rl:main:episode_random` seed 15511: " 7779" (EM 1, evidence retained True, deleted 512)
- `rl:main:episode_random` seed 29009: " 859" (EM 0, evidence retained False, deleted 512)
- `rl:main:episode_random` seed 7917: " 6445" (EM 0, evidence retained False, deleted 512)
- `random`: " 7779" (EM 1, evidence retained True, deleted 512)
- error_type: 
- notes: 

### both_wrong_full_cache_right · synp-v3-53015 · late_drop

- Contrast: episode_random policy vs baseline (`rl:main:episode_random` vs `random`), task `synthetic_priority`, group `first`, target record 3, evidence in protected tail False
- Gold: ["1201"]
- Full cache: " 1201" (EM 1)
- `rl:main:episode_random` seed 15511: " 1201" (EM 1, evidence retained True, deleted 640)
- `rl:main:episode_random` seed 29009: " 4041" (EM 0, evidence retained False, deleted 640)
- `rl:main:episode_random` seed 7917: " 4041" (EM 0, evidence retained False, deleted 640)
- `random`: " 5626" (EM 0, evidence retained False, deleted 640)
- error_type: 
- notes: 

### both_wrong_full_cache_right · synp-v3-53018 · late_drop

- Contrast: episode_random policy vs baseline (`rl:main:episode_random` vs `random`), task `synthetic_priority`, group `first`, target record 1, evidence in protected tail False
- Gold: ["2910"]
- Full cache: " 2910" (EM 1)
- `rl:main:episode_random` seed 15511: " 2910" (EM 1, evidence retained True, deleted 640)
- `rl:main:episode_random` seed 29009: " 0000" (EM 0, evidence retained False, deleted 640)
- `rl:main:episode_random` seed 7917: " 4865" (EM 0, evidence retained False, deleted 640)
- `random`: " 5522" (EM 0, evidence retained False, deleted 640)
- error_type: 
- notes: 

### both_wrong_full_cache_right · synp-v3-53056 · late_drop

- Contrast: episode_random policy vs baseline (`rl:main:episode_random` vs `random`), task `synthetic_priority`, group `last`, target record 27, evidence in protected tail False
- Gold: ["2377"]
- Full cache: " 2377" (EM 1)
- `rl:main:episode_random` seed 15511: " 5349" (EM 0, evidence retained False, deleted 640)
- `rl:main:episode_random` seed 29009: " 2377" (EM 1, evidence retained True, deleted 640)
- `rl:main:episode_random` seed 7917: " 5349" (EM 0, evidence retained False, deleted 640)
- `random`: " 5349" (EM 0, evidence retained False, deleted 640)
- error_type: 
- notes: 

### both_wrong_full_cache_right · synp-v3-53038 · late_drop

- Contrast: episode_random policy vs baseline (`rl:main:episode_random` vs `random`), task `synthetic_priority`, group `last`, target record 27, evidence in protected tail False
- Gold: ["1422"]
- Full cache: " 1422" (EM 1)
- `rl:main:episode_random` seed 15511: " 2899" (EM 0, evidence retained False, deleted 640)
- `rl:main:episode_random` seed 29009: " 437 is not mentioned in the provided log." (EM 0, evidence retained False, deleted 640)
- `rl:main:episode_random` seed 7917: " 437" (EM 0, evidence retained False, deleted 640)
- `random`: " 437" (EM 0, evidence retained False, deleted 640)
- error_type: 
- notes: 

### both_wrong_full_cache_right · synp-v3-53043 · early_drop

- Contrast: episode_random policy vs baseline (`rl:main:episode_random` vs `random`), task `synthetic_priority`, group `middle`, target record 10, evidence in protected tail False
- Gold: ["1291"]
- Full cache: " 1291" (EM 1)
- `rl:main:episode_random` seed 15511: " 9509" (EM 0, evidence retained True, deleted 512)
- `rl:main:episode_random` seed 29009: " 9509" (EM 0, evidence retained False, deleted 512)
- `rl:main:episode_random` seed 7917: " 4150" (EM 0, evidence retained False, deleted 512)
- `random`: " 950 is not present in the provided log." (EM 0, evidence retained False, deleted 512)
- error_type: 
- notes: 

### both_wrong_full_cache_right · synp-v3-53019 · late_drop

- Contrast: episode_random policy vs baseline (`rl:main:episode_random` vs `random`), task `synthetic_priority`, group `middle`, target record 15, evidence in protected tail False
- Gold: ["8545"]
- Full cache: " 8545" (EM 1)
- `rl:main:episode_random` seed 15511: " 8545" (EM 1, evidence retained True, deleted 640)
- `rl:main:episode_random` seed 29009: " 0000" (EM 0, evidence retained False, deleted 640)
- `rl:main:episode_random` seed 7917: " 4490" (EM 0, evidence retained False, deleted 640)
- `random`: " 1159" (EM 0, evidence retained False, deleted 640)
- error_type: 
- notes: 

### both_wrong_full_cache_wrong · synp-v3-53052 · late_drop

- Contrast: episode_random policy vs baseline (`rl:main:episode_random` vs `random`), task `synthetic_priority`, group `middle`, target record 20, evidence in protected tail False
- Gold: ["3823"]
- Full cache: " 7277" (EM 0)
- `rl:main:episode_random` seed 15511: " 1294" (EM 0, evidence retained False, deleted 640)
- `rl:main:episode_random` seed 29009: " 1294" (EM 0, evidence retained False, deleted 640)
- `rl:main:episode_random` seed 7917: " 1294" (EM 0, evidence retained False, deleted 640)
- `random`: " 1294" (EM 0, evidence retained False, deleted 640)
- error_type: 
- notes: 

### a_only_correct · synp-v3-53024 · early_drop

- Contrast: fixed-regime policy vs baseline (`rl:main:fixed` vs `random`), task `synthetic_priority`, group `first`, target record 4, evidence in protected tail False
- Gold: ["1071"]
- Full cache: " 1071" (EM 1)
- `rl:main:fixed` seed 15511: " 1071" (EM 1, evidence retained True, deleted 512)
- `rl:main:fixed` seed 29009: " 9327" (EM 0, evidence retained True, deleted 512)
- `rl:main:fixed` seed 7917: " 1071" (EM 1, evidence retained True, deleted 512)
- `random`: " 248 (assuming it is a placeholder or missing" (EM 0, evidence retained False, deleted 512)
- error_type: 
- notes: 

### a_only_correct · synp-v3-53003 · early_drop

- Contrast: fixed-regime policy vs baseline (`rl:main:fixed` vs `random`), task `synthetic_priority`, group `first`, target record 6, evidence in protected tail False
- Gold: ["6721"]
- Full cache: " 6721" (EM 1)
- `rl:main:fixed` seed 15511: " 6721" (EM 1, evidence retained True, deleted 512)
- `rl:main:fixed` seed 29009: " 6721" (EM 1, evidence retained True, deleted 512)
- `rl:main:fixed` seed 7917: " 6721" (EM 1, evidence retained True, deleted 512)
- `random`: " 147 is not present in the provided records." (EM 0, evidence retained False, deleted 512)
- error_type: 
- notes: 

### a_only_correct · synp-v3-53017 · early_drop

- Contrast: fixed-regime policy vs baseline (`rl:main:fixed` vs `random`), task `synthetic_priority`, group `last`, target record 31, evidence in protected tail False
- Gold: ["8490"]
- Full cache: " 8490" (EM 1)
- `rl:main:fixed` seed 15511: " 8490" (EM 1, evidence retained True, deleted 512)
- `rl:main:fixed` seed 29009: " 8490" (EM 1, evidence retained True, deleted 512)
- `rl:main:fixed` seed 7917: " 8490" (EM 1, evidence retained True, deleted 512)
- `random`: " 3509" (EM 0, evidence retained False, deleted 512)
- error_type: 
- notes: 

### a_only_correct · synp-v3-53044 · late_drop

- Contrast: fixed-regime policy vs baseline (`rl:main:fixed` vs `random`), task `synthetic_priority`, group `last`, target record 25, evidence in protected tail False
- Gold: ["2383"]
- Full cache: " 2383" (EM 1)
- `rl:main:fixed` seed 15511: " 2383" (EM 1, evidence retained True, deleted 640)
- `rl:main:fixed` seed 29009: " 2383" (EM 1, evidence retained True, deleted 640)
- `rl:main:fixed` seed 7917: " 2383" (EM 1, evidence retained True, deleted 640)
- `random`: " 5595" (EM 0, evidence retained False, deleted 640)
- error_type: 
- notes: 

### a_only_correct · synp-v3-53064 · early_drop

- Contrast: fixed-regime policy vs baseline (`rl:main:fixed` vs `random`), task `synthetic_priority`, group `middle`, target record 11, evidence in protected tail False
- Gold: ["3911"]
- Full cache: " 3911" (EM 1)
- `rl:main:fixed` seed 15511: " 3911" (EM 1, evidence retained True, deleted 512)
- `rl:main:fixed` seed 29009: " 3911" (EM 1, evidence retained True, deleted 512)
- `rl:main:fixed` seed 7917: " 3911" (EM 1, evidence retained True, deleted 512)
- `random`: " 488 is not present in the provided log entries" (EM 0, evidence retained False, deleted 512)
- error_type: 
- notes: 

### a_only_correct · synp-v3-53025 · late_drop

- Contrast: fixed-regime policy vs baseline (`rl:main:fixed` vs `random`), task `synthetic_priority`, group `middle`, target record 11, evidence in protected tail False
- Gold: ["8953"]
- Full cache: " 8953" (EM 1)
- `rl:main:fixed` seed 15511: " 8953" (EM 1, evidence retained True, deleted 640)
- `rl:main:fixed` seed 29009: " 8953" (EM 1, evidence retained True, deleted 640)
- `rl:main:fixed` seed 7917: " 8953" (EM 1, evidence retained True, deleted 640)
- `random`: " 213" (EM 0, evidence retained False, deleted 640)
- error_type: 
- notes: 

### b_only_correct · synp-v3-53023 · late_drop

- Contrast: fixed-regime policy vs baseline (`rl:main:fixed` vs `random`), task `synthetic_priority`, group `last`, target record 26, evidence in protected tail False
- Gold: ["1249"]
- Full cache: " 1249" (EM 1)
- `rl:main:fixed` seed 15511: " 1249" (EM 1, evidence retained True, deleted 640)
- `rl:main:fixed` seed 29009: " 4190" (EM 0, evidence retained False, deleted 640)
- `rl:main:fixed` seed 7917: " 4110" (EM 0, evidence retained False, deleted 640)
- `random`: " 1249" (EM 1, evidence retained True, deleted 640)
- error_type: 
- notes: 

### b_only_correct · synp-v3-53026 · late_drop

- Contrast: fixed-regime policy vs baseline (`rl:main:fixed` vs `random`), task `synthetic_priority`, group `last`, target record 25, evidence in protected tail False
- Gold: ["4531"]
- Full cache: " 4531" (EM 1)
- `rl:main:fixed` seed 15511: " 4531" (EM 1, evidence retained True, deleted 640)
- `rl:main:fixed` seed 29009: " 0000" (EM 0, evidence retained False, deleted 640)
- `rl:main:fixed` seed 7917: " 4431" (EM 0, evidence retained False, deleted 640)
- `random`: " 4531" (EM 1, evidence retained True, deleted 640)
- error_type: 
- notes: 

### b_only_correct · synp-v3-53031 · early_drop

- Contrast: fixed-regime policy vs baseline (`rl:main:fixed` vs `random`), task `synthetic_priority`, group `middle`, target record 20, evidence in protected tail False
- Gold: ["7779"]
- Full cache: " 7779" (EM 1)
- `rl:main:fixed` seed 15511: " 7779" (EM 1, evidence retained True, deleted 512)
- `rl:main:fixed` seed 29009: " 4079" (EM 0, evidence retained False, deleted 512)
- `rl:main:fixed` seed 7917: " 6445" (EM 0, evidence retained False, deleted 512)
- `random`: " 7779" (EM 1, evidence retained True, deleted 512)
- error_type: 
- notes: 

### both_wrong_full_cache_right · synp-v3-53018 · late_drop

- Contrast: fixed-regime policy vs baseline (`rl:main:fixed` vs `random`), task `synthetic_priority`, group `first`, target record 1, evidence in protected tail False
- Gold: ["2910"]
- Full cache: " 2910" (EM 1)
- `rl:main:fixed` seed 15511: " 2910" (EM 1, evidence retained True, deleted 640)
- `rl:main:fixed` seed 29009: " 0923" (EM 0, evidence retained False, deleted 640)
- `rl:main:fixed` seed 7917: " 3847" (EM 0, evidence retained False, deleted 640)
- `random`: " 5522" (EM 0, evidence retained False, deleted 640)
- error_type: 
- notes: 

### both_wrong_full_cache_right · synp-v3-53012 · late_drop

- Contrast: fixed-regime policy vs baseline (`rl:main:fixed` vs `random`), task `synthetic_priority`, group `first`, target record 6, evidence in protected tail False
- Gold: ["1761"]
- Full cache: " 1761" (EM 1)
- `rl:main:fixed` seed 15511: " 4022" (EM 0, evidence retained False, deleted 640)
- `rl:main:fixed` seed 29009: " 4274" (EM 0, evidence retained False, deleted 640)
- `rl:main:fixed` seed 7917: " 4606" (EM 0, evidence retained False, deleted 640)
- `random`: " 4606" (EM 0, evidence retained False, deleted 640)
- error_type: 
- notes: 

### both_wrong_full_cache_right · synp-v3-53038 · late_drop

- Contrast: fixed-regime policy vs baseline (`rl:main:fixed` vs `random`), task `synthetic_priority`, group `last`, target record 27, evidence in protected tail False
- Gold: ["1422"]
- Full cache: " 1422" (EM 1)
- `rl:main:fixed` seed 15511: " 2899" (EM 0, evidence retained False, deleted 640)
- `rl:main:fixed` seed 29009: " 437 is not mentioned in the provided log." (EM 0, evidence retained False, deleted 640)
- `rl:main:fixed` seed 7917: " 437 is not present in the provided records." (EM 0, evidence retained False, deleted 640)
- `random`: " 437" (EM 0, evidence retained False, deleted 640)
- error_type: 
- notes: 

### both_wrong_full_cache_right · synp-v3-53058 · late_drop

- Contrast: fixed-regime policy vs baseline (`rl:main:fixed` vs `random`), task `synthetic_priority`, group `middle`, target record 15, evidence in protected tail False
- Gold: ["5955"]
- Full cache: " 5955" (EM 1)
- `rl:main:fixed` seed 15511: " 6405" (EM 0, evidence retained False, deleted 640)
- `rl:main:fixed` seed 29009: " 5955" (EM 1, evidence retained True, deleted 640)
- `rl:main:fixed` seed 7917: " 6405" (EM 0, evidence retained False, deleted 640)
- `random`: " 6405" (EM 0, evidence retained False, deleted 640)
- error_type: 
- notes: 

### both_wrong_full_cache_right · synp-v3-53070 · late_drop

- Contrast: fixed-regime policy vs baseline (`rl:main:fixed` vs `random`), task `synthetic_priority`, group `middle`, target record 12, evidence in protected tail False
- Gold: ["6531"]
- Full cache: " 6531" (EM 1)
- `rl:main:fixed` seed 15511: " 7853" (EM 0, evidence retained False, deleted 640)
- `rl:main:fixed` seed 29009: " 6531" (EM 1, evidence retained True, deleted 640)
- `rl:main:fixed` seed 7917: " 7853" (EM 0, evidence retained False, deleted 640)
- `random`: " 847 is not present in the provided records." (EM 0, evidence retained False, deleted 640)
- error_type: 
- notes: 

### both_wrong_full_cache_wrong · synp-v3-53052 · late_drop

- Contrast: fixed-regime policy vs baseline (`rl:main:fixed` vs `random`), task `synthetic_priority`, group `middle`, target record 20, evidence in protected tail False
- Gold: ["3823"]
- Full cache: " 7277" (EM 0)
- `rl:main:fixed` seed 15511: " 3823" (EM 1, evidence retained True, deleted 640)
- `rl:main:fixed` seed 29009: " 6020" (EM 0, evidence retained False, deleted 640)
- `rl:main:fixed` seed 7917: " 6020" (EM 0, evidence retained False, deleted 640)
- `random`: " 1294" (EM 0, evidence retained False, deleted 640)
- error_type: 
- notes: 

### a_only_correct · synp-v3-53003 · early_drop

- Contrast: learning: shock policy vs its untrained initialization (`rl:main:shock` vs `untrained:main:shock`), task `synthetic_priority`, group `first`, target record 6, evidence in protected tail False
- Gold: ["6721"]
- Full cache: " 6721" (EM 1)
- `rl:main:shock` seed 15511: " 6721" (EM 1, evidence retained True, deleted 512)
- `rl:main:shock` seed 29009: " 6721" (EM 1, evidence retained True, deleted 512)
- `rl:main:shock` seed 7917: " 6721" (EM 1, evidence retained True, deleted 512)
- `untrained:main:shock` seed 15511: " 6721" (EM 1, evidence retained True, deleted 512)
- `untrained:main:shock` seed 29009: " 0000" (EM 0, evidence retained False, deleted 512)
- `untrained:main:shock` seed 7917: " 147 is not present in the provided records." (EM 0, evidence retained False, deleted 512)
- error_type: 
- notes: 

### a_only_correct · synp-v3-53063 · late_drop

- Contrast: learning: shock policy vs its untrained initialization (`rl:main:shock` vs `untrained:main:shock`), task `synthetic_priority`, group `first`, target record 6, evidence in protected tail False
- Gold: ["4205"]
- Full cache: " 4205" (EM 1)
- `rl:main:shock` seed 15511: " 4205" (EM 1, evidence retained True, deleted 640)
- `rl:main:shock` seed 29009: " 4205" (EM 1, evidence retained True, deleted 640)
- `rl:main:shock` seed 7917: " 4205" (EM 1, evidence retained True, deleted 640)
- `untrained:main:shock` seed 15511: " 342 is recorded as **342**" (EM 0, evidence retained True, deleted 640)
- `untrained:main:shock` seed 29009: " 3420" (EM 0, evidence retained False, deleted 640)
- `untrained:main:shock` seed 7917: " 1467" (EM 0, evidence retained False, deleted 640)
- error_type: 
- notes: 

### a_only_correct · synp-v3-53017 · early_drop

- Contrast: learning: shock policy vs its untrained initialization (`rl:main:shock` vs `untrained:main:shock`), task `synthetic_priority`, group `last`, target record 31, evidence in protected tail False
- Gold: ["8490"]
- Full cache: " 8490" (EM 1)
- `rl:main:shock` seed 15511: " 8490" (EM 1, evidence retained True, deleted 512)
- `rl:main:shock` seed 29009: " 8490" (EM 1, evidence retained True, deleted 512)
- `rl:main:shock` seed 7917: " 8490" (EM 1, evidence retained True, deleted 512)
- `untrained:main:shock` seed 15511: " 8490" (EM 1, evidence retained True, deleted 512)
- `untrained:main:shock` seed 29009: " 3509" (EM 0, evidence retained False, deleted 512)
- `untrained:main:shock` seed 7917: " 4129" (EM 0, evidence retained False, deleted 512)
- error_type: 
- notes: 

### a_only_correct · synp-v3-53092 · early_drop

- Contrast: learning: shock policy vs its untrained initialization (`rl:main:shock` vs `untrained:main:shock`), task `synthetic_priority`, group `last`, target record 31, evidence in protected tail False
- Gold: ["7515"]
- Full cache: " 7515" (EM 1)
- `rl:main:shock` seed 15511: " 7515" (EM 1, evidence retained True, deleted 512)
- `rl:main:shock` seed 29009: " 2584" (EM 0, evidence retained False, deleted 512)
- `rl:main:shock` seed 7917: " 7515" (EM 1, evidence retained True, deleted 512)
- `untrained:main:shock` seed 15511: " 7515" (EM 1, evidence retained True, deleted 512)
- `untrained:main:shock` seed 29009: " 0000" (EM 0, evidence retained False, deleted 512)
- `untrained:main:shock` seed 7917: " 168" (EM 0, evidence retained False, deleted 512)
- error_type: 
- notes: 

### a_only_correct · synp-v3-53064 · early_drop

- Contrast: learning: shock policy vs its untrained initialization (`rl:main:shock` vs `untrained:main:shock`), task `synthetic_priority`, group `middle`, target record 11, evidence in protected tail False
- Gold: ["3911"]
- Full cache: " 3911" (EM 1)
- `rl:main:shock` seed 15511: " 3911" (EM 1, evidence retained True, deleted 512)
- `rl:main:shock` seed 29009: " 3911" (EM 1, evidence retained True, deleted 512)
- `rl:main:shock` seed 7917: " 3911" (EM 1, evidence retained True, deleted 512)
- `untrained:main:shock` seed 15511: " 3911" (EM 1, evidence retained True, deleted 512)
- `untrained:main:shock` seed 29009: " 488 is not present in the provided records." (EM 0, evidence retained False, deleted 512)
- `untrained:main:shock` seed 7917: " 488" (EM 0, evidence retained False, deleted 512)
- error_type: 
- notes: 

### a_only_correct · synp-v3-53025 · late_drop

- Contrast: learning: shock policy vs its untrained initialization (`rl:main:shock` vs `untrained:main:shock`), task `synthetic_priority`, group `middle`, target record 11, evidence in protected tail False
- Gold: ["8953"]
- Full cache: " 8953" (EM 1)
- `rl:main:shock` seed 15511: " 213 is not present in the provided log entries" (EM 0, evidence retained False, deleted 640)
- `rl:main:shock` seed 29009: " 8953" (EM 1, evidence retained True, deleted 640)
- `rl:main:shock` seed 7917: " 8953" (EM 1, evidence retained True, deleted 640)
- `untrained:main:shock` seed 15511: " 213 is not present in the provided records." (EM 0, evidence retained False, deleted 640)
- `untrained:main:shock` seed 29009: " 8953" (EM 1, evidence retained True, deleted 640)
- `untrained:main:shock` seed 7917: " 213" (EM 0, evidence retained False, deleted 640)
- error_type: 
- notes: 

### b_only_correct · synp-v3-53023 · late_drop

- Contrast: learning: shock policy vs its untrained initialization (`rl:main:shock` vs `untrained:main:shock`), task `synthetic_priority`, group `last`, target record 26, evidence in protected tail False
- Gold: ["1249"]
- Full cache: " 1249" (EM 1)
- `rl:main:shock` seed 15511: " 1249" (EM 1, evidence retained True, deleted 640)
- `rl:main:shock` seed 29009: " 4190" (EM 0, evidence retained False, deleted 640)
- `rl:main:shock` seed 7917: " 4190" (EM 0, evidence retained False, deleted 640)
- `untrained:main:shock` seed 15511: " 419 is not mentioned in the provided records." (EM 0, evidence retained False, deleted 640)
- `untrained:main:shock` seed 29009: " 1249" (EM 1, evidence retained True, deleted 640)
- `untrained:main:shock` seed 7917: " 1249" (EM 1, evidence retained True, deleted 640)
- error_type: 
- notes: 

### b_only_correct · synp-v3-53004 · early_drop

- Contrast: learning: shock policy vs its untrained initialization (`rl:main:shock` vs `untrained:main:shock`), task `synthetic_priority`, group `middle`, target record 17, evidence in protected tail False
- Gold: ["3505"]
- Full cache: " 3505" (EM 1)
- `rl:main:shock` seed 15511: " 3505" (EM 1, evidence retained True, deleted 512)
- `rl:main:shock` seed 29009: " 2961" (EM 0, evidence retained False, deleted 512)
- `rl:main:shock` seed 7917: " 929" (EM 0, evidence retained False, deleted 512)
- `untrained:main:shock` seed 15511: " 3505" (EM 1, evidence retained True, deleted 512)
- `untrained:main:shock` seed 29009: " 929" (EM 0, evidence retained False, deleted 512)
- `untrained:main:shock` seed 7917: " 3505" (EM 1, evidence retained True, deleted 512)
- error_type: 
- notes: 

### b_only_correct · synp-v3-53052 · early_drop

- Contrast: learning: shock policy vs its untrained initialization (`rl:main:shock` vs `untrained:main:shock`), task `synthetic_priority`, group `middle`, target record 20, evidence in protected tail False
- Gold: ["3823"]
- Full cache: " 7277" (EM 0)
- `rl:main:shock` seed 15511: " 3823" (EM 1, evidence retained True, deleted 512)
- `rl:main:shock` seed 29009: " 7277" (EM 0, evidence retained True, deleted 512)
- `rl:main:shock` seed 7917: " 7277" (EM 0, evidence retained True, deleted 512)
- `untrained:main:shock` seed 15511: " 3823" (EM 1, evidence retained True, deleted 512)
- `untrained:main:shock` seed 29009: " 3823" (EM 1, evidence retained True, deleted 512)
- `untrained:main:shock` seed 7917: " 1294" (EM 0, evidence retained False, deleted 512)
- error_type: 
- notes: 

### both_wrong_full_cache_right · synp-v3-53015 · early_drop

- Contrast: learning: shock policy vs its untrained initialization (`rl:main:shock` vs `untrained:main:shock`), task `synthetic_priority`, group `first`, target record 3, evidence in protected tail False
- Gold: ["1201"]
- Full cache: " 1201" (EM 1)
- `rl:main:shock` seed 15511: " 1201" (EM 1, evidence retained True, deleted 512)
- `rl:main:shock` seed 29009: " 4041" (EM 0, evidence retained False, deleted 512)
- `rl:main:shock` seed 7917: " 4660" (EM 0, evidence retained False, deleted 512)
- `untrained:main:shock` seed 15511: " 4041" (EM 0, evidence retained False, deleted 512)
- `untrained:main:shock` seed 29009: " 4660" (EM 0, evidence retained False, deleted 512)
- `untrained:main:shock` seed 7917: " 1201" (EM 1, evidence retained True, deleted 512)
- error_type: 
- notes: 

### both_wrong_full_cache_right · synp-v3-53015 · late_drop

- Contrast: learning: shock policy vs its untrained initialization (`rl:main:shock` vs `untrained:main:shock`), task `synthetic_priority`, group `first`, target record 3, evidence in protected tail False
- Gold: ["1201"]
- Full cache: " 1201" (EM 1)
- `rl:main:shock` seed 15511: " 1201" (EM 1, evidence retained True, deleted 640)
- `rl:main:shock` seed 29009: " 4660" (EM 0, evidence retained False, deleted 640)
- `rl:main:shock` seed 7917: " 466" (EM 0, evidence retained False, deleted 640)
- `untrained:main:shock` seed 15511: " 466" (EM 0, evidence retained False, deleted 640)
- `untrained:main:shock` seed 29009: " 5626" (EM 0, evidence retained False, deleted 640)
- `untrained:main:shock` seed 7917: " 1201" (EM 1, evidence retained True, deleted 640)
- error_type: 
- notes: 

### both_wrong_full_cache_right · synp-v3-53026 · early_drop

- Contrast: learning: shock policy vs its untrained initialization (`rl:main:shock` vs `untrained:main:shock`), task `synthetic_priority`, group `last`, target record 25, evidence in protected tail False
- Gold: ["4531"]
- Full cache: " 4531" (EM 1)
- `rl:main:shock` seed 15511: " 4531" (EM 1, evidence retained True, deleted 512)
- `rl:main:shock` seed 29009: " 0000" (EM 0, evidence retained False, deleted 512)
- `rl:main:shock` seed 7917: " 0000" (EM 0, evidence retained False, deleted 512)
- `untrained:main:shock` seed 15511: " 0000" (EM 0, evidence retained False, deleted 512)
- `untrained:main:shock` seed 29009: " 4431" (EM 0, evidence retained False, deleted 512)
- `untrained:main:shock` seed 7917: " 4531" (EM 1, evidence retained True, deleted 512)
- error_type: 
- notes: 

### both_wrong_full_cache_right · synp-v3-53023 · early_drop

- Contrast: learning: shock policy vs its untrained initialization (`rl:main:shock` vs `untrained:main:shock`), task `synthetic_priority`, group `last`, target record 26, evidence in protected tail False
- Gold: ["1249"]
- Full cache: " 1249" (EM 1)
- `rl:main:shock` seed 15511: " 1249" (EM 1, evidence retained True, deleted 512)
- `rl:main:shock` seed 29009: " 3919" (EM 0, evidence retained False, deleted 512)
- `rl:main:shock` seed 7917: " 4190" (EM 0, evidence retained False, deleted 512)
- `untrained:main:shock` seed 15511: " 4190" (EM 0, evidence retained False, deleted 512)
- `untrained:main:shock` seed 29009: " 4190" (EM 0, evidence retained False, deleted 512)
- `untrained:main:shock` seed 7917: " 1249" (EM 1, evidence retained True, deleted 512)
- error_type: 
- notes: 

### both_wrong_full_cache_right · synp-v3-53049 · early_drop

- Contrast: learning: shock policy vs its untrained initialization (`rl:main:shock` vs `untrained:main:shock`), task `synthetic_priority`, group `middle`, target record 18, evidence in protected tail False
- Gold: ["4327"]
- Full cache: " 4327" (EM 1)
- `rl:main:shock` seed 15511: " 4327" (EM 1, evidence retained True, deleted 512)
- `rl:main:shock` seed 29009: " 0000" (EM 0, evidence retained False, deleted 512)
- `rl:main:shock` seed 7917: " 3365" (EM 0, evidence retained False, deleted 512)
- `untrained:main:shock` seed 15511: " 0000" (EM 0, evidence retained False, deleted 512)
- `untrained:main:shock` seed 29009: " 0000" (EM 0, evidence retained False, deleted 512)
- `untrained:main:shock` seed 7917: " 2315" (EM 0, evidence retained False, deleted 512)
- error_type: 
- notes: 

### both_wrong_full_cache_right · synp-v3-53028 · late_drop

- Contrast: learning: shock policy vs its untrained initialization (`rl:main:shock` vs `untrained:main:shock`), task `synthetic_priority`, group `middle`, target record 16, evidence in protected tail False
- Gold: ["5672"]
- Full cache: " 5672" (EM 1)
- `rl:main:shock` seed 15511: " 5672" (EM 1, evidence retained True, deleted 640)
- `rl:main:shock` seed 29009: " 0000" (EM 0, evidence retained False, deleted 640)
- `rl:main:shock` seed 7917: " 3967" (EM 0, evidence retained False, deleted 640)
- `untrained:main:shock` seed 15511: " 3967" (EM 0, evidence retained False, deleted 640)
- `untrained:main:shock` seed 29009: " 1903" (EM 0, evidence retained False, deleted 640)
- `untrained:main:shock` seed 7917: " 5672" (EM 1, evidence retained True, deleted 640)
- error_type: 
- notes: 

### a_only_correct · synp-v3-53024 · early_drop

- Contrast: primary: Task P shock policy vs validation-selected baseline (`rl:main:shock` vs `random`), task `synthetic_priority`, group `first`, target record 4, evidence in protected tail False
- Gold: ["1071"]
- Full cache: " 1071" (EM 1)
- `rl:main:shock` seed 15511: " 1071" (EM 1, evidence retained True, deleted 512)
- `rl:main:shock` seed 29009: " 1071" (EM 1, evidence retained True, deleted 512)
- `rl:main:shock` seed 7917: " 1071" (EM 1, evidence retained True, deleted 512)
- `random`: " 248 (assuming it is a placeholder or missing" (EM 0, evidence retained False, deleted 512)
- error_type: 
- notes: 

### a_only_correct · synp-v3-53003 · early_drop

- Contrast: primary: Task P shock policy vs validation-selected baseline (`rl:main:shock` vs `random`), task `synthetic_priority`, group `first`, target record 6, evidence in protected tail False
- Gold: ["6721"]
- Full cache: " 6721" (EM 1)
- `rl:main:shock` seed 15511: " 6721" (EM 1, evidence retained True, deleted 512)
- `rl:main:shock` seed 29009: " 6721" (EM 1, evidence retained True, deleted 512)
- `rl:main:shock` seed 7917: " 6721" (EM 1, evidence retained True, deleted 512)
- `random`: " 147 is not present in the provided records." (EM 0, evidence retained False, deleted 512)
- error_type: 
- notes: 

### a_only_correct · synp-v3-53017 · early_drop

- Contrast: primary: Task P shock policy vs validation-selected baseline (`rl:main:shock` vs `random`), task `synthetic_priority`, group `last`, target record 31, evidence in protected tail False
- Gold: ["8490"]
- Full cache: " 8490" (EM 1)
- `rl:main:shock` seed 15511: " 8490" (EM 1, evidence retained True, deleted 512)
- `rl:main:shock` seed 29009: " 8490" (EM 1, evidence retained True, deleted 512)
- `rl:main:shock` seed 7917: " 8490" (EM 1, evidence retained True, deleted 512)
- `random`: " 3509" (EM 0, evidence retained False, deleted 512)
- error_type: 
- notes: 

### a_only_correct · synp-v3-53044 · late_drop

- Contrast: primary: Task P shock policy vs validation-selected baseline (`rl:main:shock` vs `random`), task `synthetic_priority`, group `last`, target record 25, evidence in protected tail False
- Gold: ["2383"]
- Full cache: " 2383" (EM 1)
- `rl:main:shock` seed 15511: " 2383" (EM 1, evidence retained True, deleted 640)
- `rl:main:shock` seed 29009: " 2383" (EM 1, evidence retained True, deleted 640)
- `rl:main:shock` seed 7917: " 2383" (EM 1, evidence retained True, deleted 640)
- `random`: " 5595" (EM 0, evidence retained False, deleted 640)
- error_type: 
- notes: 

### a_only_correct · synp-v3-53064 · early_drop

- Contrast: primary: Task P shock policy vs validation-selected baseline (`rl:main:shock` vs `random`), task `synthetic_priority`, group `middle`, target record 11, evidence in protected tail False
- Gold: ["3911"]
- Full cache: " 3911" (EM 1)
- `rl:main:shock` seed 15511: " 3911" (EM 1, evidence retained True, deleted 512)
- `rl:main:shock` seed 29009: " 3911" (EM 1, evidence retained True, deleted 512)
- `rl:main:shock` seed 7917: " 3911" (EM 1, evidence retained True, deleted 512)
- `random`: " 488 is not present in the provided log entries" (EM 0, evidence retained False, deleted 512)
- error_type: 
- notes: 

### a_only_correct · synp-v3-53025 · late_drop

- Contrast: primary: Task P shock policy vs validation-selected baseline (`rl:main:shock` vs `random`), task `synthetic_priority`, group `middle`, target record 11, evidence in protected tail False
- Gold: ["8953"]
- Full cache: " 8953" (EM 1)
- `rl:main:shock` seed 15511: " 213 is not present in the provided log entries" (EM 0, evidence retained False, deleted 640)
- `rl:main:shock` seed 29009: " 8953" (EM 1, evidence retained True, deleted 640)
- `rl:main:shock` seed 7917: " 8953" (EM 1, evidence retained True, deleted 640)
- `random`: " 213" (EM 0, evidence retained False, deleted 640)
- error_type: 
- notes: 

### b_only_correct · synp-v3-53026 · early_drop

- Contrast: primary: Task P shock policy vs validation-selected baseline (`rl:main:shock` vs `random`), task `synthetic_priority`, group `last`, target record 25, evidence in protected tail False
- Gold: ["4531"]
- Full cache: " 4531" (EM 1)
- `rl:main:shock` seed 15511: " 4531" (EM 1, evidence retained True, deleted 512)
- `rl:main:shock` seed 29009: " 0000" (EM 0, evidence retained False, deleted 512)
- `rl:main:shock` seed 7917: " 0000" (EM 0, evidence retained False, deleted 512)
- `random`: " 4531" (EM 1, evidence retained True, deleted 512)
- error_type: 
- notes: 

### b_only_correct · synp-v3-53023 · late_drop

- Contrast: primary: Task P shock policy vs validation-selected baseline (`rl:main:shock` vs `random`), task `synthetic_priority`, group `last`, target record 26, evidence in protected tail False
- Gold: ["1249"]
- Full cache: " 1249" (EM 1)
- `rl:main:shock` seed 15511: " 1249" (EM 1, evidence retained True, deleted 640)
- `rl:main:shock` seed 29009: " 4190" (EM 0, evidence retained False, deleted 640)
- `rl:main:shock` seed 7917: " 4190" (EM 0, evidence retained False, deleted 640)
- `random`: " 1249" (EM 1, evidence retained True, deleted 640)
- error_type: 
- notes: 

### b_only_correct · synp-v3-53049 · early_drop

- Contrast: primary: Task P shock policy vs validation-selected baseline (`rl:main:shock` vs `random`), task `synthetic_priority`, group `middle`, target record 18, evidence in protected tail False
- Gold: ["4327"]
- Full cache: " 4327" (EM 1)
- `rl:main:shock` seed 15511: " 4327" (EM 1, evidence retained True, deleted 512)
- `rl:main:shock` seed 29009: " 0000" (EM 0, evidence retained False, deleted 512)
- `rl:main:shock` seed 7917: " 3365" (EM 0, evidence retained False, deleted 512)
- `random`: " 4327" (EM 1, evidence retained True, deleted 512)
- error_type: 
- notes: 

### b_only_correct · synp-v3-53031 · early_drop

- Contrast: primary: Task P shock policy vs validation-selected baseline (`rl:main:shock` vs `random`), task `synthetic_priority`, group `middle`, target record 20, evidence in protected tail False
- Gold: ["7779"]
- Full cache: " 7779" (EM 1)
- `rl:main:shock` seed 15511: " 7779" (EM 1, evidence retained True, deleted 512)
- `rl:main:shock` seed 29009: " 4079" (EM 0, evidence retained False, deleted 512)
- `rl:main:shock` seed 7917: " 859" (EM 0, evidence retained False, deleted 512)
- `random`: " 7779" (EM 1, evidence retained True, deleted 512)
- error_type: 
- notes: 

### both_wrong_full_cache_right · synp-v3-53015 · early_drop

- Contrast: primary: Task P shock policy vs validation-selected baseline (`rl:main:shock` vs `random`), task `synthetic_priority`, group `first`, target record 3, evidence in protected tail False
- Gold: ["1201"]
- Full cache: " 1201" (EM 1)
- `rl:main:shock` seed 15511: " 1201" (EM 1, evidence retained True, deleted 512)
- `rl:main:shock` seed 29009: " 4041" (EM 0, evidence retained False, deleted 512)
- `rl:main:shock` seed 7917: " 4660" (EM 0, evidence retained False, deleted 512)
- `random`: " 4041" (EM 0, evidence retained False, deleted 512)
- error_type: 
- notes: 

### both_wrong_full_cache_right · synp-v3-53015 · late_drop

- Contrast: primary: Task P shock policy vs validation-selected baseline (`rl:main:shock` vs `random`), task `synthetic_priority`, group `first`, target record 3, evidence in protected tail False
- Gold: ["1201"]
- Full cache: " 1201" (EM 1)
- `rl:main:shock` seed 15511: " 1201" (EM 1, evidence retained True, deleted 640)
- `rl:main:shock` seed 29009: " 4660" (EM 0, evidence retained False, deleted 640)
- `rl:main:shock` seed 7917: " 466" (EM 0, evidence retained False, deleted 640)
- `random`: " 5626" (EM 0, evidence retained False, deleted 640)
- error_type: 
- notes: 

### both_wrong_full_cache_right · synp-v3-53056 · late_drop

- Contrast: primary: Task P shock policy vs validation-selected baseline (`rl:main:shock` vs `random`), task `synthetic_priority`, group `last`, target record 27, evidence in protected tail False
- Gold: ["2377"]
- Full cache: " 2377" (EM 1)
- `rl:main:shock` seed 15511: " 2377" (EM 1, evidence retained True, deleted 640)
- `rl:main:shock` seed 29009: " 257" (EM 0, evidence retained False, deleted 640)
- `rl:main:shock` seed 7917: " 5349" (EM 0, evidence retained False, deleted 640)
- `random`: " 5349" (EM 0, evidence retained False, deleted 640)
- error_type: 
- notes: 

### both_wrong_full_cache_right · synp-v3-53017 · late_drop

- Contrast: primary: Task P shock policy vs validation-selected baseline (`rl:main:shock` vs `random`), task `synthetic_priority`, group `last`, target record 31, evidence in protected tail False
- Gold: ["8490"]
- Full cache: " 8490" (EM 1)
- `rl:main:shock` seed 15511: " 8490" (EM 1, evidence retained True, deleted 640)
- `rl:main:shock` seed 29009: " 2064" (EM 0, evidence retained False, deleted 640)
- `rl:main:shock` seed 7917: " 4237" (EM 0, evidence retained False, deleted 640)
- `random`: " 2064" (EM 0, evidence retained False, deleted 640)
- error_type: 
- notes: 

### both_wrong_full_cache_right · synp-v3-53028 · late_drop

- Contrast: primary: Task P shock policy vs validation-selected baseline (`rl:main:shock` vs `random`), task `synthetic_priority`, group `middle`, target record 16, evidence in protected tail False
- Gold: ["5672"]
- Full cache: " 5672" (EM 1)
- `rl:main:shock` seed 15511: " 5672" (EM 1, evidence retained True, deleted 640)
- `rl:main:shock` seed 29009: " 0000" (EM 0, evidence retained False, deleted 640)
- `rl:main:shock` seed 7917: " 3967" (EM 0, evidence retained False, deleted 640)
- `random`: " 0000" (EM 0, evidence retained False, deleted 640)
- error_type: 
- notes: 

### both_wrong_full_cache_right · synp-v3-53004 · early_drop

- Contrast: primary: Task P shock policy vs validation-selected baseline (`rl:main:shock` vs `random`), task `synthetic_priority`, group `middle`, target record 17, evidence in protected tail False
- Gold: ["3505"]
- Full cache: " 3505" (EM 1)
- `rl:main:shock` seed 15511: " 3505" (EM 1, evidence retained True, deleted 512)
- `rl:main:shock` seed 29009: " 2961" (EM 0, evidence retained False, deleted 512)
- `rl:main:shock` seed 7917: " 929" (EM 0, evidence retained False, deleted 512)
- `random`: " 929" (EM 0, evidence retained False, deleted 512)
- error_type: 
- notes: 
