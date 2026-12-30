# StableWrong — final publication CPU analysis

## Validation

- Original primary metrics reproduced.
- Confirmatory primary metrics reproduced.
- V3 weighted audit cell metrics reproduced.
- V3 weighted audit macro metrics reproduced.
- Audit weights and target identities verified.
- Frozen policy unchanged.
- No GPU computation.

## Interpretation

- Primary detection labels are exact-match proxies.
- Automatic judges are reference-conditioned.
- Neither judge nor consensus constitutes human gold.
- Judge robustness comparisons are exploratory.
- Bootstrap uses fixed design weights and question-cluster resampling within datasets.
- Bootstrap intervals are suppressed below 80% valid replicates.
- Judge-specific AUROC is conditional on resolved cases and eligible cells.
- IPW is a missing-at-random sensitivity analysis, not a proof of unbiased population performance.
- IPW estimates are descriptive point estimates.
- Unresolved-case bounds are identification bounds, not confidence intervals.

## Primary endpoint

### original

```
              method  n_total    auroc  auroc_cells       ap
      cross_disagree     3241 0.777746           18 0.683522
    discrete_entropy     3241 0.584507           18 0.516576
      exact_disagree     3241 0.584507           18 0.516576
         fusion_full     3241 0.822271           18 0.768594
         fusion_lite     3241 0.825504           18 0.771429
          target_nll     3241 0.735994           18 0.643935
target_token_entropy     3241 0.734664           18 0.652849
```

### confirm

```
              method  n_total    auroc  auroc_cells       ap
      cross_disagree     1806 0.778897           18 0.702297
    discrete_entropy     1806 0.591095           18 0.537194
      exact_disagree     1806 0.591095           18 0.537194
         fusion_full     1806 0.818412           18 0.796968
         fusion_lite     1806 0.812054           18 0.786826
          target_nll     1806 0.717885           18 0.649479
target_token_entropy     1806 0.728376           18 0.663390
```

## Judge-specific robustness

```
  cohort judge_support               method  n_total    auroc  auroc_cells       ap
 confirm     consensus       cross_disagree      109 0.731456           12 0.598463
 confirm     consensus     discrete_entropy      109 0.612646           12 0.467085
 confirm     consensus       exact_disagree      109 0.612646           12 0.467085
 confirm     consensus          fusion_full      109 0.812778           12 0.783046
 confirm     consensus          fusion_lite      109 0.772180           12 0.741380
 confirm     consensus           target_nll      109 0.658082           12 0.613801
 confirm     consensus target_token_entropy      109 0.654367           12 0.633004
 confirm          olmo       cross_disagree      132 0.655761           14 0.454683
 confirm          olmo     discrete_entropy      132 0.583002           14 0.421157
 confirm          olmo       exact_disagree      132 0.583002           14 0.421157
 confirm          olmo          fusion_full      132 0.684156           14 0.611773
 confirm          olmo          fusion_lite      132 0.677784           14 0.642894
 confirm          olmo           target_nll      132 0.554322           14 0.532171
 confirm          olmo target_token_entropy      132 0.554691           14 0.554583
 confirm          phi4       cross_disagree      138 0.764279           17 0.578170
 confirm          phi4     discrete_entropy      138 0.634677           17 0.495022
 confirm          phi4       exact_disagree      138 0.634677           17 0.495022
 confirm          phi4          fusion_full      138 0.844070           17 0.796895
 confirm          phi4          fusion_lite      138 0.817147           17 0.750872
 confirm          phi4           target_nll      138 0.710655           17 0.640367
 confirm          phi4 target_token_entropy      138 0.728504           17 0.673692
original     consensus       cross_disagree      237 0.792195           14 0.557921
original     consensus     discrete_entropy      237 0.569474           14 0.362528
original     consensus       exact_disagree      237 0.569474           14 0.362528
original     consensus          fusion_full      237 0.792061           14 0.631856
original     consensus          fusion_lite      237 0.791587           14 0.631398
original     consensus           target_nll      237 0.693013           14 0.507504
original     consensus target_token_entropy      237 0.710019           14 0.567569
original          olmo       cross_disagree      272 0.747138           16 0.456661
original          olmo     discrete_entropy      272 0.538848           16 0.308281
original          olmo       exact_disagree      272 0.538848           16 0.308281
original          olmo          fusion_full      272 0.740334           16 0.512783
original          olmo          fusion_lite      272 0.733547           16 0.495894
original          olmo           target_nll      272 0.657749           16 0.412626
original          olmo target_token_entropy      272 0.658282           16 0.434263
original          phi4       cross_disagree      279 0.760427           16 0.499075
original          phi4     discrete_entropy      279 0.543381           16 0.349674
original          phi4       exact_disagree      279 0.543381           16 0.349674
original          phi4          fusion_full      279 0.771883           16 0.610083
original          phi4          fusion_lite      279 0.775605           16 0.619748
original          phi4           target_nll      279 0.703403           16 0.523119
original          phi4 target_token_entropy      279 0.713942           16 0.587358
```

## Alternative-label paired bootstrap

```
  cohort     judge          subset      method      reference metric  eligible_cells  total_cells   n     delta  bootstrap_n  bootstrap_requested  valid_fraction  ci_low  ci_high                     ci_status
original      phi4 stable_exact_08 fusion_lite cross_disagree  auroc              16           18 247  0.015178          606                 2000          0.3030     NaN      NaN INSUFFICIENT_VALID_REPLICATES
original      olmo stable_exact_08 fusion_lite cross_disagree  auroc              16           18 244 -0.013591          325                 2000          0.1625     NaN      NaN INSUFFICIENT_VALID_REPLICATES
original consensus stable_exact_08 fusion_lite cross_disagree  auroc              14           18 184 -0.000608          331                 2000          0.1655     NaN      NaN INSUFFICIENT_VALID_REPLICATES
 confirm      phi4 stable_exact_08 fusion_lite cross_disagree  auroc              17           18 130  0.052868           90                 2000          0.0450     NaN      NaN INSUFFICIENT_VALID_REPLICATES
 confirm      olmo stable_exact_08 fusion_lite cross_disagree  auroc              14           18 106  0.022023          148                 2000          0.0740     NaN      NaN INSUFFICIENT_VALID_REPLICATES
 confirm consensus stable_exact_08 fusion_lite cross_disagree  auroc              12           18  80  0.040724           74                 2000          0.0370     NaN      NaN INSUFFICIENT_VALID_REPLICATES
```

## Unresolved-case identification bounds

```
  cohort          subset     judge   n  wrong_lower  wrong_upper  resolved_only_wrong
original stable_exact_08      phi4 288     0.226203     0.253163             0.232471
original stable_exact_08      olmo 288     0.174946     0.224044             0.183979
original stable_exact_08 consensus 288     0.150879     0.299329             0.177182
 confirm stable_exact_08      phi4 144     0.272564     0.312846             0.284004
 confirm stable_exact_08      olmo 144     0.180925     0.263289             0.197164
 confirm stable_exact_08 consensus 144     0.156285     0.373200             0.199576
```

## Selection-adjustment diagnostics

```
  cohort  propensity_floor   n  resolved_n  resolution_auc_oof  resolution_brier_oof  min_propensity      p05   median      p95  clipped_n   max_ipw  design_weight_ess    ipw_ess
original              0.05 511         407            0.785429              0.136811        0.273586 0.400856 0.856320 0.986084          0 69.777486         233.828579 225.795105
original              0.10 511         407            0.785429              0.136811        0.273586 0.400856 0.856320 0.986084          0 69.777486         233.828579 225.795105
original              0.20 511         407            0.785429              0.136811        0.273586 0.400856 0.856320 0.986084          0 69.777486         233.828579 225.795105
 confirm              0.05 253         190            0.824109              0.129600        0.096443 0.214328 0.819174 0.985152          0 83.931670         103.927748 100.504749
 confirm              0.10 253         190            0.824109              0.129600        0.096443 0.214328 0.819174 0.985152          2 83.931670         103.927748 100.491169
 confirm              0.20 253         190            0.824109              0.129600        0.096443 0.214328 0.819174 0.985152          7 83.931670         103.927748 100.161511
```
