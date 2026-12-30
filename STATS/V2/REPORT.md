# StableWrong V2 — CPU analysis

- Input generations: 223,200
- Primary scope: direct@0.7
- Mock: False
- Labels: exact-match errors unless explicitly identified as F1 proxies or adjudicated human labels.
- Macro metrics use equal-weight dataset/model/condition cells; finite-cell counts are reported.
- Bootstrap: paired, group-cluster resampling within datasets; no significance claim from missing/invalid replicates.
- Human annotation is NOT complete until independent labels are supplied.
- LLM token/call cost is a proxy, not equal-FLOP or wall-clock inference cost.

## Primary / stable-only detection

| subset | method | cells | n_total | auroc | ap | aurc |
| --- | --- | --- | --- | --- | --- | --- |
| all_valid | fusion_cross | 18 | 4282 | 0.8418 | 0.8160 | 0.3449 |
| all_valid | cross_disagree | 18 | 4282 | 0.8029 | 0.7490 | 0.3619 |
| all_valid | target_token_entropy | 18 | 4282 | 0.7695 | 0.7391 | 0.3814 |
| all_valid | target_nll | 18 | 4282 | 0.7684 | 0.7346 | 0.3808 |
| all_valid | discrete_entropy | 18 | 4282 | 0.6815 | 0.6620 | 0.4587 |
| all_valid | exact_disagree | 18 | 4282 | 0.6810 | 0.6618 | 0.4586 |
| stable_exact_08 | fusion_cross | 18 | 3241 | 0.8223 | 0.7686 | 0.2756 |
| stable_exact_08 | cross_disagree | 18 | 3241 | 0.7777 | 0.6835 | 0.2941 |
| stable_exact_08 | target_nll | 18 | 3241 | 0.7360 | 0.6439 | 0.3115 |
| stable_exact_08 | target_token_entropy | 18 | 3241 | 0.7347 | 0.6528 | 0.3128 |
| stable_exact_08 | discrete_entropy | 18 | 3241 | 0.5845 | 0.5166 | 0.4203 |
| stable_exact_08 | exact_disagree | 18 | 3241 | 0.5845 | 0.5166 | 0.4203 |

## Paired bootstrap vs strongest baseline

| subset | reference | delta | lo | hi | bootstrap_n | cells |
| --- | --- | --- | --- | --- | --- | --- |
| all_valid | cross_disagree | 0.0389 | 0.0252 | 0.0539 | 1000 | 18 |
| stable_exact_08 | cross_disagree | 0.0445 | 0.0313 | 0.0587 | 1000 | 18 |
| stable_exact_10 | cross_disagree | 0.0390 | 0.0268 | 0.0516 | 1000 | 18 |
| stable_nli_08 | cross_disagree | 0.0471 | 0.0341 | 0.0604 | 1000 | 18 |

## Transfer

| protocol | method | auroc | ap | aurc | n_total |
| --- | --- | --- | --- | --- | --- |
| in_dataset | cross_disagree | 0.8029 | 0.7490 | 0.3619 | 4282 |
| in_dataset | exact_disagree | 0.6810 | 0.6618 | 0.4586 | 4282 |
| in_dataset | fusion_cross | 0.8418 | 0.8160 | 0.3449 | 4282 |
| in_dataset | fusion_local | 0.7525 | 0.7412 | 0.4078 | 4282 |
| in_dataset | target_nll | 0.7131 | 0.7079 | 0.4073 | 4282 |
| leave_dataset_out | cross_disagree | 0.8029 | 0.7490 | 0.3619 | 4282 |
| leave_dataset_out | exact_disagree | 0.6810 | 0.6618 | 0.4586 | 4282 |
| leave_dataset_out | fusion_cross | 0.8370 | 0.8041 | 0.3512 | 4282 |
| leave_dataset_out | fusion_local | 0.7592 | 0.7423 | 0.3981 | 4282 |
| leave_dataset_out | target_nll | 0.7319 | 0.7079 | 0.4056 | 4282 |

## Evidence

| dataset | model | n_pairs | closed_error | evidence_error | closed_sw | evidence_sw |
| --- | --- | --- | --- | --- | --- | --- |
| ALL | ALL | 1190 | 0.8361 | 0.3840 | 0.3588 | 0.2513 |
| hotpotqa | gemma3_12b | 255 | 0.7529 | 0.3451 | 0.5098 | 0.3216 |
| hotpotqa | mistral_7b | 269 | 0.8550 | 0.6097 | 0.2230 | 0.3123 |
| hotpotqa | qwen3_8b | 87 | 0.7241 | 0.3103 | 0.4368 | 0.2989 |
| squad | gemma3_12b | 227 | 0.8414 | 0.1850 | 0.5771 | 0.1586 |
| squad | mistral_7b | 244 | 0.9426 | 0.4385 | 0.1189 | 0.2049 |
| squad | qwen3_8b | 108 | 0.8241 | 0.2685 | 0.3611 | 0.1944 |

