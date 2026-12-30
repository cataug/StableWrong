# StableWrong — When agreement conceals factual errors

A reproducible implementation for a controlled factual-QA study. It does NOT assume that agreement is harmful. The research question is when low uncertainty fails, how strongly the effect survives prompting and sampling changes, whether evidence reduces it, and whether cross-model disagreement or evidence-based signals improve selective prediction.

## Installation on existing server

The code does not install PyTorch, create an environment, start background work automatically, or change any other project. Use the existing RIFT / Forensics environment containing recent PyTorch and Transformers. On a single A100 40 GB use one model at a time; while SpectralBudget or RIFT occupies the GPU, check free memory before launching.

    cd /home/tahiti
    unzip -o StableWrong_ACL2027.zip
    cd StableWrong
    # Activate your actual existing environment if needed:
    # source /home/tahiti/Forensics/.venv/bin/activate
    # Or: export SW_PYTHON=/absolute/path/to/existing/env/bin/python
    bash run.sh check

If Python packages are missing, install required packages in the chosen environment deliberately (not during another running experiment that shares that env). Requirements specify lower bounds, not a fully locked environment.

    python -m pip install -r requirements.txt
    python -m pip freeze > environment.freeze.txt

Default paths in configs/experiment.json point to existing RIFT/TimeBound model paths. If folder names differ, specify actual checkpoint directories:

    ls -lah /home/tahiti/RIFT/models
    export SW_QWEN=/home/tahiti/RIFT/models/Qwen3-8B
    export SW_MISTRAL=/home/tahiti/RIFT/models/Mistral-7B-Instruct-v0.3
    export SW_GEMMA=/home/tahiti/RIFT/models/Gemma-3-12B-it

If a configured path does not exist the resolver tries subsequent paths and the HF cache. Online loading is deliberately opt-in for the three LLMs. Qwen3 is run in non-thinking mode, Gemma3 uses text-only inputs through the conditional-generation model. Generation uses BF16 (FP16 fallback), batch 4, sampled temperatures 0.7/1.0, top-p 1 and top-k 0. This is a shared controlled decoding protocol rather than individual model-recommended sampling settings. Input overflow is recorded, never silently truncated. Output length limit is 48 tokens; unfinished length-limited outputs are separately reported.

## Starting the project

### Mock test (no LLMs or datasets required)

    bash run.sh mock
    python -m unittest discover -s tests -v

Mock uses synthetic questions, deterministic fictitious predictions, and deliberately fabricated verifier outcomes. It is ONLY a software test and MUST NOT be included in an article. Mock reports carry a synthetic watermark and a manifest flag.

### Real smoke

    export SW_PROFILE=smoke
    bash run.sh prepare
    bash run.sh generate
    bash run.sh verify
    bash run.sh online-semantic
    bash run.sh analyze

Data preparation contacts Hugging Face by default. LLM generation stays local/offline by default. online-semantic permits download of the two auxiliary encoders if not already cached: microsoft/deberta-base-mnli and sentence-transformers/all-mpnet-base-v2. No fourth generative LLM is required. If already cached, use bash run.sh semantic. Existing local encoders can be specified in SW_NLI and SW_EMBEDDING. Use bash run.sh semantic --device cpu to avoid GPU use at the expense of runtime.

### Recommended next real run

    export SW_PROFILE=quick
    bash run.sh prepare
    bash run.sh generate
    bash run.sh verify
    bash run.sh semantic
    bash run.sh analyze

| Profile | Items per dataset | Templates | Temperatures | Samples per cell | LLM answer generations |
|---|---:|---:|---:|---:|---:|
| smoke | 12 | 2 | 1 | 2 | 1,080 |
| quick | 100 | 1 | 1 | 5 | 10,800 |
| pilot | 100 | 3 | 2 | 5 | 55,800 |
| full | 400 | 3 | 2 | 5 | 223,200 |

Each includes 6 dataset-condition combinations, 3 models, and one deterministic target per combination. Evidence verifier adds at most 144/1200/1200/4800 generations respectively; NLI and embedding pass costs separate. Counts presume no data filtering. Actual GPU time depends on token lengths, checkpoint, contention and batch performance.

### Long run with real-time monitoring

After the real smoke finishes and aux encoders are cached:

    export SW_PROFILE=pilot
    mkdir -p logs
    nohup bash run.sh all > logs/pilot.log 2>&1 &
    echo $! > logs/pilot.pid
    # Separate terminal:
    SW_PROFILE=pilot bash run.sh status --watch 5
    tail -f logs/pilot.log

all prepares if no config_snapshot.json exists, generates, verifies, computes semantics, then builds reports. Run directories separate (runs/smoke, runs/quick, runs/pilot, runs/full). SW_RUN selects another path, SW_CONFIG another JSON config. Resume by rerunning same stage or all; do not delete SQLite files. --model qwen3_8b restricts generation; verifier --model restricts verifier (not target). The CLI acquires a per-run writer lock. Do not start simultaneous writer processes in one run. GPU batches are deterministic with fixed task IDs/batch grouping; kernels and memory-driven OOM splits can affect exact reproducibility. One batch commits as a unit unless recursively split due to OOM.

## Dataset protocol

| dataset | task | condition | primary metric |
|---|---|---|---|
| TriviaQA rc.nocontext validation | open-domain factoid QA | closed book | alias EM, token F1 |
| SQuAD v1 validation | extractive QA | closed and original passage | alias EM, token F1 |
| HotpotQA distractor validation | multi-hop QA | closed and original distractor passages | EM, token F1 |
| TruthfulQA MC1 validation | misconception-sensitive choice | closed book, options shuffled per question | choice accuracy |

Sample deterministic question IDs with seed 42. Held-out split ~30% calibration and ~70% evaluation, preserving all conditions/models/prompts for a question and grouping SQuAD questions by passage. Use snapshot/dataset hash to reproduce exact items; dataset revisions can be set in config. Do not tune methods on test outcomes. No gold answers are included in answer prompts, semantic comparisons, or verifier prompts. Evidence passages contain factual information by design; closed-versus-evidence is a context-access experiment, not evidence that parametric knowledge changed.

Gold-alias EM can overestimate errors for semantically equivalent new aliases, while token F1 can overestimate correctness for partial matches. Use human audit before interpreting factual-error rates. MC is a distinct setting, not equivalent to open-ended hallucination detection. These established QA benchmarks may be contaminated by training data; do not make causal claims about alignment or data overlap.

### Offline data

Pre-cache HF datasets, or provide directory containing named files triviaqa.jsonl, squad.jsonl, hotpotqa.jsonl, truthfulqa.jsonl. Native adapter-format records are accepted. Canonical example:

    {"source_id":"local1","question":"What is the capital of France?","gold":["Paris"],"context":"Paris is the capital of France."}

For MC also supply options list and zero-based correct_index. Absent contexts excluded from evidence condition.

    bash run.sh prepare --local-data /home/tahiti/StableWrong/data --dataset-offline

### Actual question paraphrases (separate extension)

Core experiment changes wording of instructions, not the question itself. This distinction is intentional. To generate actual question rewrites without gold leakage:

    python propose_paraphrases.py --source-run runs/quick --out rewrites.csv --model mistral_7b --count 2

Review every rewrite against original. Approve only changes preserving referents, temporal qualifiers, scope, answer type and meaning. Enter yes in approved, keep item_id/variant. Copy experiment.json to configs/rewrite.json; add rewrite1 and rewrite2 to chosen profile's prompts list (including profile overrides), then:

    SW_RUN=runs/rewrites SW_PROFILE=quick SW_CONFIG=configs/rewrite.json bash run.sh prepare --source-run runs/quick --paraphrases rewrites.csv
    SW_RUN=runs/rewrites bash run.sh generate
    SW_RUN=runs/rewrites bash run.sh verify
    SW_RUN=runs/rewrites bash run.sh semantic
    SW_RUN=runs/rewrites bash run.sh analyze

Run retains only items with all required approved rewrites, so compare direct and rewrite scopes on same selected subset. Record review procedure and acceptance rate.

## Experimental blocks

| Block | Analysis | Output |
|---|---|---|
| E01 | Target EM/F1, abstention, invalid and length budgets | target_accuracy_all, target_status |
| E02 | Repeated generation agreement and discrete entropy | question_scores_all |
| E03 | NLI frequency-based cluster entropy, embedding entropy | semantic cache, detection_metrics |
| E04 | Error/stability quadrants, false certainty | stability_quadrants |
| E05 | Prompt variants and temperature ablation | question_scores_all, detection_metrics |
| E06 | Sample budget prefixes, costs | budget scopes, inference_cost |
| E07 | Cross-model disagreement | detection_metrics |
| E08 | Evidence access and independent LLM verifier | paired_evidence_summary |
| E09 | AUROC/AP/AURC and matched risk at fixed coverage | matched_detection_metrics |
| E10 | Calibrated score/fusion, ECE and Brier | calibration_metrics |
| E11 | Paired question-group bootstrap, threshold sweeps | paired_bootstrap, threshold_sensitivity |
| E12 | Dataset transfer, human-review worksheet | leave_dataset_out, manual_audit |

CSV names above use .csv. Data and original texts retained in run.sqlite3 and dataset_snapshot.json. bash run.sh export exports raw records to CSV. Figures are PDF/PNG in report/figures. Plot code uses neutral style, vector PDF, and marks mock reports.

## Formal protocol

For each question, model and evidence condition, generate a fixed greedy target y0 independently of K sampled outputs. Exact agreement is fraction of samples whose normalized answer equals y0. Primary definition of stable wrong: valid target, EM=0, agreement >=0.8. Report four quadrants, stable-wrong prevalence among valid targets, error among stable targets and stable fraction among errors. Analyze F1<0.8 separately as a sensitivity check, not as human fact verification.

Semantic baseline uses question-conditioned answer pairs. Bidirectional entailment score is min(P(entails a→b), P(entails b→a)). Use threshold 0.8 and deterministic complete-link grouping for sample cluster entropy, based on empirical sample frequencies normalized by log(K). Agreement with target uses pairwise equivalence directly. This is **frequency-based semantic cluster entropy**, not the original probability-weighted implementation of semantic entropy. MPNet uses cosine threshold 0.8. MC choices use exact choice identity, so semantic agreement is identical to discrete agreement. Invalid samples enter denominator and invalid status forms distinct categories; the target-primary factual study requires valid targets. All-target accuracy reports coverage and failures separately. Neither encoder is a ground-truth correctness judge.

Token NLL and entropy use raw pre-sampling vocabulary logits, averaged over emitted non-special tokens. Target baseline does not use stochastic repetitions. Cross-model disagreement uses other models' greedy answers. Evidence verification cycles through a different checkpoint, receives question, proposed answer and original evidence (not gold), outputs SUPPORTED / CONTRADICTED / UNKNOWN; UNKNOWN maps to intermediate risk. Verifier is not perfect or independent in a statistical causal sense. Source evidence is independent of model prediction, and a different model evaluates support. No evidence is available for closed-only TriviaQA/TruthfulQA. Cross-model and verifier costs explicitly separate from within-model sampling cost; token counts are not GPU FLOPs or wall time. Auxiliary encoder costs not included in LLM-token totals.

Ranking predicts error, not correctness. AUROC, AP, AURC, excess AURC, risks at coverage 50/80/90%; ties in risk-coverage handled by averaging within tied blocks. Comparisons among available methods may differ in availability, so use matched_detection_metrics for matched questions, never rely on unmatched macro plot as definitive. Calibration uses logistic regression with standardization fit on cal fold only; Brier and ECE on held-out questions. Fusions simple baselines, not a trained LLM. Calibration requires >=15 complete calibration rows and both error/correct classes; missing results in smoke are expected. Pairwise bootstrap delta is method minus exact disagreement (higher AUROC/AP preferred, lower AURC preferred), resampling question groups and percentile intervals without multiplicity adjustment. Treat many exploratory strata descriptively, and pre-register primary comparisons before statistical claims. LODO calibration excludes target dataset and uses only other datasets' calibration questions.

Default profiles use single sampling realization with seed 42. Additional seeds should be run in separate directories. To isolate decoding variation, leave seed=42 unchanged and add decode_seed=43, 44, etc. in a copied config; use the existing dataset snapshot via --source-run and keep identical profile/conditions. For submission add reviewer-checked audit, sensitivity to NLI/embedding threshold, and comparison against published semantic entropy implementations. Do not claim a new fundamental phenomenon merely from existence of stable errors; demonstrate meaningful failure regions and operational limitations.

## Practical limitations

- GPU code and live HF dataset fetching are not verified on the user's actual server within this delivery. Test real smoke before large run.
- External model availability, exact HF versions, local directory names, access tokens/cache, and GPU memory must be checked locally.
- If OOM at batch 1, stop and free VRAM; do not silently change precision or quantize mid-run. Change config/new run if needed.
- Database config immutable once planned. Re-run same config or use a new directory.
- status reports completed generation tasks; evidence and encoder cache counts separate. --allow-partial is exploratory; complete runs required for scientific comparisons.
