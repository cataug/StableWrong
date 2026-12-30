# StableWrong V3 — frozen confirmation

Original V2 selection is exploratory. Confirmation uses new within-benchmark question groups, not a new domain or a human-validated corpus.
Lite uses target NLL, target token entropy and cross-model exact disagreement. Reference stability uses five extra stochastic direct responses; these are evaluation-only, not Lite inputs.
Primary endpoint: matched-cell macro AUROC Lite minus cross disagreement among valid stable targets. Error labels in detection tables are EM proxies.
Cost is per-target prompt+output tokens/calls, not FLOPs; sharing the three models' answers across targets may change amortized deployment costs.

## original

~~~
         subset               method  n_total    auroc  auroc_cells       ap     aurc
      all_valid       cross_disagree     4282 0.802889           18 0.748984 0.361929
      all_valid     discrete_entropy     4282 0.681537           18 0.661987 0.458668
      all_valid       exact_disagree     4282 0.680994           18 0.661849 0.458566
      all_valid          fusion_full     4282 0.841764           18 0.816042 0.344931
      all_valid          fusion_lite     4282 0.847482           18 0.816663 0.342476
      all_valid           target_nll     4282 0.768386           18 0.734607 0.380813
      all_valid target_token_entropy     4282 0.769468           18 0.739076 0.381425
stable_exact_08       cross_disagree     3241 0.777746           18 0.683522 0.294081
stable_exact_08     discrete_entropy     3241 0.584507           18 0.516576 0.420308
stable_exact_08       exact_disagree     3241 0.584507           18 0.516576 0.420308
stable_exact_08          fusion_full     3241 0.822271           18 0.768594 0.275555
stable_exact_08          fusion_lite     3241 0.825504           18 0.771429 0.272577
stable_exact_08           target_nll     3241 0.735994           18 0.643935 0.311533
stable_exact_08 target_token_entropy     3241 0.734664           18 0.652849 0.312796
stable_exact_10       cross_disagree     2832 0.763805           18 0.636779 0.262349
stable_exact_10     discrete_entropy     2832 0.500000           18 0.413806 0.413806
stable_exact_10       exact_disagree     2832 0.500000           18 0.413806 0.413806
stable_exact_10          fusion_full     2832 0.802843           18 0.730055 0.247696
stable_exact_10          fusion_lite     2832 0.808092           18 0.737301 0.244047
stable_exact_10           target_nll     2832 0.713161           18 0.594524 0.283426
stable_exact_10 target_token_entropy     2832 0.713830           18 0.602505 0.283885
~~~

~~~
     reference    delta        lo       hi  cells  bootstrap_n
cross_disagree 0.047758  0.036200 0.060464     18         1000
   fusion_full 0.003233 -0.002678 0.009905     18         1000
    target_nll 0.089510  0.067391 0.112061     18         1000
exact_disagree 0.240997  0.216411 0.264945     18         1000
~~~

## confirm

~~~
         subset               method  n_total    auroc  auroc_cells       ap     aurc
      all_valid       cross_disagree     2381 0.813689           18 0.770939 0.370894
      all_valid     discrete_entropy     2381 0.693938           18 0.684538 0.458185
      all_valid       exact_disagree     2381 0.696397           18 0.690820 0.456950
      all_valid          fusion_full     2381 0.849112           18 0.844235 0.355089
      all_valid          fusion_lite     2381 0.844733           18 0.830923 0.353530
      all_valid           target_nll     2381 0.762289           18 0.740797 0.388145
      all_valid target_token_entropy     2381 0.767948           18 0.747952 0.385448
stable_exact_08       cross_disagree     1806 0.778897           18 0.702297 0.317740
stable_exact_08     discrete_entropy     1806 0.591095           18 0.537194 0.426594
stable_exact_08       exact_disagree     1806 0.591095           18 0.537194 0.426594
stable_exact_08          fusion_full     1806 0.818412           18 0.796968 0.294444
stable_exact_08          fusion_lite     1806 0.812054           18 0.786826 0.296598
stable_exact_08           target_nll     1806 0.717885           18 0.649479 0.333258
stable_exact_08 target_token_entropy     1806 0.728376           18 0.663390 0.328333
stable_exact_10       cross_disagree     1570 0.765219           18 0.655956 0.290714
stable_exact_10     discrete_entropy     1570 0.500000           18 0.419882 0.419882
stable_exact_10       exact_disagree     1570 0.500000           18 0.419882 0.419882
stable_exact_10          fusion_full     1570 0.793854           18 0.745887 0.270188
stable_exact_10          fusion_lite     1570 0.791746           18 0.748842 0.272460
stable_exact_10           target_nll     1570 0.698315           18 0.604182 0.302636
stable_exact_10 target_token_entropy     1570 0.708890           18 0.619915 0.297416
~~~

~~~
     reference     delta        lo       hi  cells  bootstrap_n
cross_disagree  0.033158  0.018827 0.048271     18         1000
   fusion_full -0.006358 -0.015506 0.002759     18          999
    target_nll  0.094169  0.063591 0.124780     18          999
exact_disagree  0.220959  0.185926 0.255871     18         1000
~~~

Primary endpoint: SUPPORTED. Secondary comparisons are descriptive; no equivalence claim.

## Independent-family automatic judging
Not human gold; reference-conditioned and potentially correlated errors. Unresolved bounds are not confidence intervals.
~~~
  cohort group    method  sample_n  resolved_n  population_weight  weighted_resolution  wrong_rate_lower  wrong_rate_upper  stable_wrong_rate_lower  stable_wrong_rate_upper  wrong_given_stable_lower  wrong_given_stable_upper  resolved_only_wrong_given_stable  weighted_em_disagreement_resolved
original   all consensus       511         407             4282.0             0.801174          0.192988          0.391815                 0.114199                 0.226559                  0.150879                  0.299329                          0.177182                           0.187284
 confirm   all consensus       253         190             2381.0             0.752835          0.209996          0.457161                 0.118543                 0.283074                  0.156285                  0.373200                          0.199576                           0.146862
~~~
