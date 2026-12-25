# System One accuracy evaluation

`vllm-jev eval` measures decision accuracy and probability calibration for Choice, Noul, and Score questions. On paired Choice questions it also measures sensitivity to option order. It sends each selected state and its questions to `/v1/systemone` and accounts for every expected answer, including failures. An optional reference run compares the two endpoints' decisions and probability vectors on the same inputs.

The client can run on a CPU host. Saved predictions contain the targets and outcomes needed to repeat scoring offline. Performance and throughput benchmarking are intentionally outside the scope of v1. The runner, transport, and report format provide [extension points for future measurements](#performance-extension-points).

[Datasets and licenses](#datasets) · [Wire compatibility](#wire-compatibility) · [Accuracy and failures](#accuracy-and-failures) · [Calibration](#probability-calibration) · [A/B parity](#ab-output-parity) · [Quality gates](#quality-gates) · [Report formats](#reports-and-prediction-files)

## Quickstart

List the dataset adapters, their modalities, question types, target origins, and source terms. Both entry points use the same CLI.

```bash
vllm-jev eval --list-datasets
python -m vllm_jev.eval --help
```

With a compatible [System One server](guide.md#quickstart) running, evaluate eight text states from one JevBench config. Supply the server's **base URL**. The client probes `GET /health` once per live side and appends `/v1/systemone` for each POST. A probe error is recorded and evaluation continues. For the Mac Valen server, whose probe returns only `{"status":"ok"}`, add `--protocol valen` to send the structured ARC state as JSON text.

```bash
vllm-jev eval --url http://127.0.0.1:8795 \
  --dataset jev-bench --subset arc_challenge --split test --limit 8 \
  --save-predictions candidate.jsonl --report-json report.json --report-md report.md
```

The CLI prints a Markdown summary to stdout. The three output files above are optional. Use distinct output paths in existing directories. On a case-insensitive volume, `Run.jsonl` and `run.jsonl` conflict even when both are new. For Parquet datasets, including the Hub release of `typed-decisions`, install the optional PyArrow dependency from the repository root.

```bash
pip install '.[eval]'
```

### Local data and offline replay

To evaluate a dataset from disk, pass its local root with the published directory layout. This example reads `/data/jev-bench/data/arc_challenge/test.jsonl`. All records and media are resolved locally. The server still performs inference.

```bash
vllm-jev eval --url http://127.0.0.1:8795 \
  --dataset jev-bench --dataset-dir /data/jev-bench --subset arc_challenge --limit 8
```

To score a capture entirely offline, pass the saved prediction JSONL. Replay needs no server, dataset, media files, or PyArrow. It uses the candidate manifest's scoring settings by default. Pass `--noul-threshold` or `--ece-bins` to recompute metrics from the saved probabilities.

```bash
vllm-jev eval --predictions candidate.jsonl --report-json replay.json
```

### Compare two endpoints or captures

For live A/B, start two compatible endpoints and pass the second base URL with `--reference-url`. The evaluator selects the data once. Both sides receive the same states, ordered questions, and options. Each save flag captures its own live side.

```bash
vllm-jev eval --url http://127.0.0.1:8795 --reference-url http://127.0.0.1:8796 \
  --dataset jev-bench --subset arc_challenge --split test --limit 8 \
  --save-predictions ab-candidate.jsonl --save-reference-predictions reference.jsonl
```

Use `--compare-predictions` to compare the saved sides on a CPU host. This CI example requires every candidate question to have a valid answer and every comparable pair to agree on the top decision. The thresholds are illustrative.

```bash
vllm-jev eval --predictions ab-candidate.jsonl --compare-predictions reference.jsonl \
  --max-failure-rate 0 --max-flip-rate 0 --report-json parity.json
```

A live candidate can also use `--compare-predictions reference.jsonl` in place of `--reference-url`. This supports sequential launches when only one server can run at a time. Use the same dataset revision and selection to compare every question. Both sides are scored under the candidate's effective settings.

| Exit code | Meaning |
| --- | --- |
| `0` | Help, dataset discovery, or a completed run that passes all requested gates. With no gates, a completed run can contain failed questions. |
| `1` | Argument or configuration error, invalid dataset or prediction file, incompatible comparison inputs, missing dependency, or fatal I/O error. |
| `2` | Evaluation completed and at least one requested gate failed, including a gate with insufficient data. Requested reports and captures are written before exit. |

### Selection and transport options

- `--dataset NAME` is required with `--url`. Use repeatable `--subset NAME` and, where supported, `--split NAME`. Select each subset once. If the adapter accepts `all`, use it alone. Hub loading resolves `--revision` (default `main`) to a commit and records it in `dataset.revision`.
- Source skips and grouping happen before sampling. `--shuffle` shuffles complete states with `--seed` (default `0`). `--limit N` keeps the first N selected states, including all their questions. By default order is deterministic and the selection is unlimited. A limit of zero is valid. Without shuffling, the loader retains the selected prefix and continues scanning the source to validate IDs and count all states and questions remaining after source skips. A duplicate ID after the limit still fails the load.
- `--concurrency` defaults to `1` and `--timeout` to `60` seconds. Use repeatable `--header 'Name: value'` for the candidate and `--reference-header 'Name: value'` for the live reference. Results retain selection order under concurrency.
- `--predictions` replaces the live candidate, so dataset selection, transport, wire, and capture options belong on live runs. Replay accepts scoring options, gates, a saved comparison, and report destinations.

## Datasets

The six published adapters support both Hub and local loading. The seventh, `jsonl`, reads local files.

| Adapter and source | Selection in the CLI | Input and question types | Calibration origin |
| --- | --- | --- | --- |
| `jev-bench` · [Praveenrajus/jev-bench](https://huggingface.co/datasets/Praveenrajus/jev-bench) | Defaults to all 22 configs on `test`. Individual configs also have `train` and `validation`, except `chaosnli`, which has only `test`. | Text or structured text, one `choice`, `noul` or `score` per state | `hard`, `human_soft` |
| `typed-decisions` · [LocalLLaMA/typed-decisions](https://huggingface.co/datasets/LocalLLaMA/typed-decisions) | Defaults to `all/test`. Select `all` or individual workflows on `train` or `test`. Workflow names are `agent_trace_observability`, `customer_service`, `invoice_processing` and `security_incidents`. | Structured text, five questions per state across `choice`, `noul` and `score` | `teacher_soft` (also supplies a decision label for accuracy) |
| `leanmcp-jevbench` · [Leanmcp/jevbench](https://huggingface.co/datasets/Leanmcp/jevbench) | Defaults to all 14 files under `cases/<slice>.jsonl`. Select a slice by basename and omit `--split`. | Text or image, one `choice`, `noul` or `score` per case | `hard` |
| `visual-decision-bench` · [Valen-Team/VisualDecisionBench](https://huggingface.co/datasets/Valen-Team/VisualDecisionBench) | Defaults to `visualdecisionbench_image/test`. Use `visualdecisionbench_video` for video or `all` for both. Only split is `test`. | Image or video with one or more `choice`, `noul` or `score` questions per state | `hard`, `human_soft` |
| `valen-eval-game` · [Valen-Team/Valen-Eval-Game](https://huggingface.co/datasets/Valen-Team/Valen-Eval-Game) | Defaults to `test_actions/test`. The other static selection is `training_actions/train`. | One Sokoban board image, one `choice` named `next_action` | `solver_tie`, including single-optimum boards |
| `jev-ocr-bench` · [openbmb/JevOCRBench](https://huggingface.co/datasets/openbmb/JevOCRBench) | Choose one of `raw/test` (JSONL) and `default/test` (Parquet). With no subset, the loader prefers the raw file when present. | Source image, candidate transcription and candidate render, one `noul` verification question | `hard` (human-reviewed `pos` or `neg`) |
| `jsonl` · user-supplied file | Local file or directory, no subset. Omit `--split` for canonical records. Also reads native [Valen-Team/Valen-Eval-General-5k](https://huggingface.co/datasets/Valen-Team/Valen-Eval-General-5k) (`default/test` on the Hub). | Text, image or video, `choice`, `noul` or `score`. General-5k has one image question per record. | All four origins for canonical input. General-5k uses `hard` one-hot distributions. |

**Jev-Bench and Leanmcp subsets** correspond to the following question types.

| Type | `jev-bench` configs | `leanmcp-jevbench` slices |
| --- | --- | --- |
| `choice` | `banking77`, `clinc150`, `massive`, `ledgar`, `go_emotions`, `mmlu`, `arc_challenge`, `mnli`, `chaosnli` | `medmcqa`, `medqa_usmle`, `mmlu_pro`, `scienceqa_text`, `banking77`, `pubmedqa`, `scienceqa_image` |
| `noul` | `boolq`, `fever_evidence`, `paws`, `civil_comments`, `sms_spam`, `strategyqa_closed`, `strategyqa_grounded` | `vqa_rad`, `aegis2`, `jailbreak_classification`, `aegis2_response`, `prompt_injections`, `atbench500` |
| `score` | `sst5`, `yelp5`, `helpsteer2_helpfulness`, `helpsteer2_verbosity`, `stsb`, `measuring_hate_speech` | `sst5` (state withheld in the release) |

- **Jev-Bench** reads `data/<config>/<split>.jsonl`. The four human-soft configs retain their supplied hard label for accuracy. `go_emotions` and `chaosnli` supply keyed distributions, `civil_comments` supplies P(toxic), and `measuring_hate_speech` supplies an ordered distribution.
- **Typed Decisions** reads `<config>/<split>-00000-of-00001.parquet` from the Hub. A local `<config>/<split>.jsonl` export takes precedence over Parquet. All five questions share one request. The published label determines decision accuracy, even for ties in the teacher distribution.
- **Leanmcp** uses the case file's gold. Its `scienceqa_image` and `vqa_rad` cases reference images. The `sst5` release withholds the sentence. Each marked row increments `dataset.skipped_withheld`, and `dataset.withheld` records its case ID, state hash and reason. These cases are outside the request, accuracy and failure denominators.
- **VisualDecisionBench** uses grouped JSONL or reconstructs shared states from Parquet question rows grouped by `state_id`. Flattened Parquet rows may be interleaved. The loader groups them in first-seen order using a temporary file when its in-memory buffer fills. These are alternative representations of the same questions. Image `score` questions from `ava_aesthetics` have human rating distributions only. They contribute to soft calibration, expected-level errors and coverage, and are excluded from hard accuracy. The published video protocol requests 16 frames. The video `noul` and `score` labels are synthetic and enter the `hard` bucket.
- **Game** gives full accuracy credit to any action with positive target probability and retains the full distribution for calibration. `full_games/test` contains initial levels for interactive play. Selecting `--subset full_games` raises a dataset error. Static action image paths resolve relative to the directory containing the action JSONL.
- **OCR** asks whether the candidate text correctly transcribes the source. It maps `pos` to true and `neg` to false. The source image, candidate text, and candidate render appear in that order. The raw view resolves `image_path` and `render_image_path` independently against the dataset root. In Parquet, `source_image` and `render_image` each use their own embedded bytes when available and otherwise fall back to their respective paths. A missing render counts as missing media. The Parquet reader loads image columns on demand and caches one decoded row group across all shards and workers.

### Local JSONL

Write one complete state per line, give it a unique string `id`, and use matching question IDs in `questions` and `targets` (`gold` is an alias). This record defines one Noul question with a Boolean target.

```json
{"id":"ticket-1","state":"My parcel arrived.","questions":{"delivered":{"type":"noul","instructions":"Has the delivery arrived?"}},"targets":{"delivered":true}}
```

Save the example as `tickets.jsonl` and run it against a server with `vllm-jev eval --url http://127.0.0.1:8795 --dataset jsonl --dataset-dir tickets.jsonl`. A hard label is a Choice ID, a Noul boolean or lowercase boolean string, or a zero-based Score index. For a soft target, supply `target_origin` and a complete `probabilities` map under that question ID. Use `hard_label` when an independent decision label is available. Optional fields include ordered `media` entries with `type` and `path`, `slice_tags`, and [option-order metadata](#option-order-robustness).

A `score` question may also specify `isolated` as a JSON boolean. For example, `{"type":"score","instructions":"Rate clarity","criteria":["low","high"],"isolated":false}` requests joint scoring on Decider. Omitting the field leaves the choice to the server. The evaluator preserves an explicit value in the request, capture, and fingerprints. Any other value, or the field on a Choice or Noul question, is a dataset error.

For General-5k, point `--dataset-dir` at the local release root or its `train.jsonl`. This file is the Hub `test` split, and records carry `meta.split="eval"`. Each native row has `request`, `targets`, `assets`, `group_id` and `meta`. The loader uses `meta.record_id` as the sample ID, reads the one-hot target from `targets.decision.probabilities`, and resolves image paths relative to the JSONL or from the adjacent `assets.zip`. In a directory containing the per-source copies, the loader selects the native `train.jsonl` alone. With `--split test`, every native row must declare `meta.split` as `test` or `eval`, including rows beyond `--limit`. A missing or different value fails the load. Without an explicit split, the loader reports `test` only when every row in a nonempty file meets that condition.

### Licenses and attribution

External datasets and their media are never bundled in this repository. The table records the publishers' release labels and the source terms they identify. For a specific revision, consult the linked card, manifest or notice and retain the applicable source attributions.

| Release | Published license | Third-party terms and attribution |
| --- | --- | --- |
| Praveenrajus/jev-bench | `other` (`mixed-see-manifest`) | CC-BY-4.0 covers PolyAI BANKING77 (MIT mirror), Amazon MASSIVE (Apache-2.0 mirror), LEDGAR, both HelpSteer2 configs and Measuring Hate Speech. CLINC150 is CC-BY-3.0, GoEmotions Apache-2.0, and MMLU and both StrategyQA configs MIT. ARC, ChaosNLI and STS-B are CC-BY-SA-4.0, BoolQ and FEVER CC-BY-SA-3.0, and Civil Comments CC0-1.0. MNLI, Yelp and PAWS are listed as `other`. The card specifies research use for GLUE/MultiNLI and the Yelp Dataset License, and research and commercial use under Google PAWS terms. Stanford SST-5 is `unspecified` and UCI SMS Spam is `unknown`. [Card](https://huggingface.co/datasets/Praveenrajus/jev-bench#the-data) · [Manifest](https://huggingface.co/datasets/Praveenrajus/jev-bench/blob/main/manifest.json) |
| LocalLLaMA/typed-decisions | Apache-2.0 | LocalLLaMA's synthetic workflow states and teacher supervision. [Dataset card](https://huggingface.co/datasets/LocalLLaMA/typed-decisions) |
| Leanmcp/jevbench | `other` (`per-source`) | MedMCQA, ATBench, prompt injections and jailbreak classification are Apache-2.0. MedQA-USMLE and Aegis 2.0 are CC-BY-4.0. MMLU-Pro and PubMedQA are MIT, ScienceQA CC-BY-SA-4.0, VQA-RAD CC0-1.0. BANKING77 records an MIT mirror and PolyAI CC-BY-4.0 upstream. SST-5 has no stated license. Leanmcp releases its predictions, analysis and provenance under MIT. [License and source list](https://huggingface.co/datasets/Leanmcp/jevbench/blob/main/LICENSE.md) |
| Valen-Team/VisualDecisionBench | `other` (`mixed-upstream-dataset-terms`) | The manifest lists GameQA as Apache-2.0, GQA as MIT, ScienceQA as CC-BY-SA-4.0, and A-OKVQA and CLEVR as CC-BY-4.0. The manifest names the respective upstream terms for AVA, IconQA, ChartQA, TallyQA, DocVQA, VizWiz, RICO (RICO-ScreenQA), TextVQA, VQAv2, Visual7W and OCR-VQA. It records `unspecified in source export` for Charades, NextQA, ActivityNet, YouCook2, YouTube and WebVid-10M. [Per-source manifest](https://huggingface.co/datasets/Valen-Team/VisualDecisionBench/blob/main/source_manifest.json) |
| Valen-Team/Valen-Eval-Game | Apache-2.0 | Valen-Team's generated Sokoban boards, screenshots and solver supervision. [Dataset card](https://huggingface.co/datasets/Valen-Team/Valen-Eval-Game) |
| openbmb/JevOCRBench | `other` | Apache-2.0 covers software and eligible newly authored metadata. OpenDataLab OmniDocBench material is for noncommercial research. PaddlePaddle Real5-OmniDocBench declares Apache-2.0 and inherits OmniDocBench and source-document conditions. Allen Institute for AI's olmOCR-bench database material requires attribution under ODC-BY-1.0. Underlying documents, crops and images retain applicable rights. [Data terms](https://huggingface.co/datasets/openbmb/JevOCRBench/blob/main/DATA_LICENSE.md) · [Third-party notices](https://huggingface.co/datasets/openbmb/JevOCRBench/blob/main/NOTICE) |
| Valen-Team/Valen-Eval-General-5k (via `jsonl`) | Apache-2.0 | The card records MIT for GQA and GameQA, CC-BY-4.0 for RICO-ScreenQA, GPL-3.0 for ChartQA and `CC-BY-4.0_upstream` for CLEVR. It lists `upstream_VQAv2_terms`, `upstream_TextVQA_terms`, `upstream_ShowUI_OmniAct_terms` and `MIT_mirror_and_upstream_DocVQA_terms` for the respective sources, and `project-owned` for programmatic records. Third-party images and annotations retain these source terms. Other local JSONL files carry the terms of their provider. [Source table](https://huggingface.co/datasets/Valen-Team/Valen-Eval-General-5k#sources-and-provenance) |

## Wire compatibility

The client preserves each state and its ordered questions as one logical request. Gold targets and evaluator metadata stay in the client. Use `--protocol NAME` for the live candidate and `--reference-protocol NAME` for the live reference. Each accepts a recognized protocol ID or alias, such as `valen_qwen_v1` or `valen`, and overrides the protocol advertised by that side. Each unset flag uses its own endpoint’s health response. The reference protocol is independent of the candidate setting. An unknown name is a CLI error.

| `--media-format` | Where media is sent | Native adapter limits |
| --- | --- | --- |
| `messages` (default) | `image_url` or `video_url` parts in `state.messages[].content[]`, with a data URL in the nested `url` field and `num_frames` on video. | Valen accepts up to eight images or one MP4 in a request. Valen-Decision and V-Jev accept up to eight images each. Vision-enabled RSI-Jev accepts up to four images. |
| `clef` | Top-level `images` holds data URL strings. Each entry in `videos` has `url` and `num_frames`. | Native Clef accepts up to eight images and one MP4. |
| `jevany` | Top-level `media` holds objects such as `{"type":"image","uri":"data:…"}`. | JevAny Pointer requires exactly one question, accepts up to two images and has no video support. |

A chat state can be a list of role/content messages or an object containing that list under `messages`. Both forms resolve and fingerprint each media occurrence at its original position. The `messages` carrier wraps a media-bearing list in `{"messages": [...]}` for the endpoint. For the two top-level formats, the client places `[Image 1]`, `[Image 2]` or `[Video 1]` in the corresponding positions and attaches each modality in encounter order. For OCR this preserves the sequence of source image, candidate text and render. Valen, Valen-Decision and V-Jev also receive text-only chat lists under `messages`. Other text-only structured states retain their JSON representation except on these three protocols, which receive compact JSON text (`state_projection` is `"json_text"`).

Images may be PNG or JPEG (up to 8 MiB each). The client sends the original MP4 (up to 16 MiB) and asks the server to sample frames. VisualDecisionBench requests 16 uniformly sampled frames. Other videos use the supplied `num_frames` (an even integer from 2 through 16), or 8 by default. Short clips may yield fewer frames. The capture retains sampling metadata when the server returns it in `metadata`.

The runner records `server.supports_images` and `server.supports_video` independently as true, false, or null (unknown), using explicit booleans or an advertised modality list. RSI’s boolean `vision: false` sets `supports_images` to false even with `--protocol rsijev`. An explicit false blocks that modality before POST, including when a protocol override or `--video-capable` is set. The runner checks each side’s question and media limits before fetching or decoding media. If all sides reject a sample, its capture retains a structural hash and the content hash is null. If any side accepts, the runner prepares the shared media once. For an unidentified `messages` endpoint with unknown image support, images are sent with `wire.image_capability` recorded as `"unverified"`. Use `--video-capable` to attest video support on **every** unidentified `messages` endpoint whose video capability is unknown. Advertised video support suffices, and an explicitly selected `clef` carrier can send video to an unidentified endpoint. Known incompatible carriers, image-only protocols receiving video, and text-only protocols receiving media produce a local failure. The failed questions stay in the report. A rejected POST retains its original HTTP status.

The live reference inherits `--media-format`. For example, to compare OCR outputs from a Valen candidate and a Clef reference, use `--dataset jev-ocr-bench --media-format messages --reference-media-format clef` with the two base URLs. Two options apply to both live sides.

- `--strip-noul-criteria` moves each supplied noul rubric into a labeled line of the instructions, in `true`, `false` order, and removes the `criteria` key. Valen and V-Jev require fixed noul rubrics. Valen-Decision accepts supplied criteria when both labels are present.
- `--extra-body '{"model":"MODEL_ID"}'` adds top-level request fields from a finite JSON object. The serializer reserves `state`, `questions`, `images`, `videos` and `media`. Support for an override depends on the endpoint. The capture records the requested overrides with sensitive keys redacted.

Question limits also depend on the protocol. Native JevK5 accepts 2–16 Choice options or Score levels. The Windows JevK5 adapter enforces its 10-level Score maximum on the server. OpenJev branch requires at least two Choice options, each with a unique description. On JevBench, a blank or null Choice description is filled with the option's own ID. An unsupported grouped request counts as a failure for every question in it.

### Response validation

A successful POST must return HTTP 200 and a JSON object with an `answers` map. The evaluator checks each expected question ID and type. For Choice and Score, each of the K probability coordinates must be finite and in [0, 1]. To accommodate four-decimal rounding, the evaluator accepts positive mass within `K × 0.00005 + 1e-8` of one, then divides each coordinate by that mass. Choice uses exact option IDs. Score maps indices, unique descriptions, or a consistent legend back to the original levels. For an indexed Score response, a legend that maps every index to a distinct criterion description must agree with the requested order. The same check applies after stripping matching index prefixes. For criteria `["low","high"]`, both `{"0":"high","1":"low"}` and `{"0":"0: high","1":"1: low"}` fail. Ordered labels such as `{"0":"0: low","1":"1: high"}` and display labels that do not identify a permutation remain valid for unambiguous indexed answers. Ambiguous mappings also fail. For Noul, the scalar `answer.noul` supplies P(true) and the other coordinate is its complement.

## Accuracy and failures

The unit of scoring is one expected question. Missing media, an unsupported request, a timeout or connection error, a non-200 HTTP status, or a malformed response envelope fails every question in that request. A corrupt compressed ZIP member produces a local `media_error` for each sample that needs it. Evaluation continues with the other members. A missing or invalid individual answer fails just that question. For example, if a five-question request returns four valid answers, all five count toward coverage and one counts as failed.

For `Q` selected questions and `V` valid answers, `summary.question_coverage = V/Q` and `summary.failure_rate = (Q−V)/Q`. Withheld rows and health probes are outside `Q`. The report gives failure counts by reason, affected sample counts, and examples from up to 50 failed samples per side.

A question is eligible for decision accuracy when `exclude_from_hard_accuracy` is false and the target supplies a hard label or a nonempty accepted set. Correctness means the decision belongs to the accepted set, or matches the single label. The report uses `E` eligible questions, `V_E` valid eligible answers and `C` correct answers.

| Report metric | Formula | How it treats failures |
| --- | --- | --- |
| `accuracy.accuracy_on_total` | `C/E` | Each eligible failure earns zero credit. |
| `accuracy.accuracy_on_valid` | `C/V_E` | Only eligible questions with valid answers enter the denominator. |

Undefined ratios are JSON `null`. The same denominators apply within each type and slice. Slices can overlap when a question has multiple tags.

- **Choice.** Top-1 compares the selected option to a supplied hard label. Target-support accuracy uses every eligible Choice with nonempty `accepted_labels`. Selecting any member earns full credit, including any optimal solver move. The probability of a declared choice must be within `1e-7` of the raw maximum. Without a declared choice, the first maximum in criteria order wins. Macro-F1 averages `2TP/(2TP+FP+FN)` over observed gold or predicted classes among valid, eligible single-label decisions. Class identity includes the dataset, workflow (falling back to subset, then slice), question ID and class label.
- **Noul.** Binary accuracy uses true when `P(true) >= --noul-threshold` (default `0.5`). On valid, eligible single-label answers, true-class F1 is `2TP/(2TP+FP+FN)`, with zero for a zero denominator in a nonempty cohort. Balanced accuracy is `(TP/P + TN/N)/2`, where `P` and `N` are the positive and negative counts. AUROC is the fraction of positive/negative pairs in which the positive has a higher `P(true)`, with half credit for ties. Balanced accuracy and AUROC require both classes.
- **Score.** Top-1 compares the first maximum in level order to a hard level. Across **all valid score questions**, including soft-only ratings, compute expected levels `u = Σᵢ i·pᵢ` and `v = Σᵢ i·yᵢ` from the prediction and target distributions on zero-based indices. MAE is `mean(abs(u−v))`, RMSE is `sqrt(mean((u−v)²))`, and Spearman is the Pearson correlation of the two rank series with ties assigned average ranks. Spearman is `null` for fewer than two pairs or a constant series.

## Probability calibration

Each question enters exactly one `calibration` cohort by `target_origin`. Within each cohort, `eligible` counts every selected question of that origin, including failures. Metrics average equally over the `valid` subset. A human, teacher or solver distribution keeps its origin even when it is one-hot or the question has a separate hard label for accuracy.

For all four origins, `brier` is the categorical sum of squares `Σₖ(pₖ−yₖ)²` per question, averaged over the cohort. Its range is 0–2. For Noul, with `p = P(true)` and target true mass `y`, both binary coordinates contribute, giving `2(p−y)²`. For example, predicting 0.75 for a true hard target gives a Brier score of 0.125.

**Hard labels (`hard`).** Use a one-hot target and `eps = 1e-12`. NLL is `mean(−ln(max(p_gold, eps)))`. Top-label ECE uses confidence `c = maxₖ pₖ` and correctness of the selected Choice, first maximal Score level, or Noul decision at 0.5 (true on a tie). With `B` equal-width bins (`--ece-bins`, default 15), assign each answer to `min(B−1, floor(B·c))`. For `N` valid answers, ECE is `Σ_b (n_b/N)·abs(mean_correct_b−mean_confidence_b)`. Empty bins have null means and zero contribution. Changing the Noul operating threshold leaves ECE unchanged.

**Distribution targets (`human_soft`, `teacher_soft`, `solver_tie`).** Each origin reports soft Brier and the following per-question distances or losses. Each also reports MAE and RMSE on its valid Score questions.

| Report key | Definition |
| --- | --- |
| `ce`, `kl` | Set `rₖ = max(pₖ, 1e-12)` where `yₖ > 0` and use `rₖ = pₖ` elsewhere. Set `qₖ = rₖ/Σⱼrⱼ`. Cross-entropy is `−Σₖ yₖ ln(qₖ)`, and KL(target ∥ prediction) is `Σₖ yₖ ln(yₖ/qₖ)`. Both sums use positive target coordinates and natural logs (nats). |
| `tv` | Total variation is `½ Σₖ abs(pₖ−yₖ)` on the original normalized vectors. |
| `js` | With `m = (p+y)/2`, Jensen–Shannon divergence is `½ KL₂(p ∥ m) + ½ KL₂(y ∥ m)` on the original vectors. Base-2 logs give a range of 0–1 bit. Zero-mass terms contribute zero. |

The implementation clamps KL to a minimum of zero and JS to [0, 1] to account for floating-point roundoff.

## Option-order robustness

`robustness.option_order` groups Choice questions by dataset, slice (or subset), `family_id` and `question_id`. A comparable pair has one valid `none` and one valid `permuted` variant. Both must map bijectively to the same semantic options in different orders. After aligning options, the state, media, instructions, other questions, option meanings and targets must match. The stored `family_input_sha256` supports this check on replay.

In the Leanmcp `medmcqa`, `medqa_usmle`, `mmlu_pro` and `scienceqa_text` slices, each letter identifies a presentation slot and `option_order` gives the original index. In `banking77` the intent key remains stable. Generic JSONL uses explicit `option_ids[qid]` maps. For example, if the same answer moves from slot `a` to slot `b`, selecting `a` in the original and `b` in the variant counts as agreement.

Map both decisions and full distributions to semantic IDs. Over comparable pairs, `agreement_rate` is the fraction selecting the same ID, `flip_rate` its complement, and `mean_tv_distance` and `max_tv_distance` summarize aligned TV. Read `family_count` alongside `candidate_family_count` and `excluded_by_reason`. A sample limit can leave a missing twin. Failed answers, duplicate or invalid variants, unchanged order and inconsistent mappings, inputs or targets can also exclude a family. Ordinary accuracy scores each variant in its presented order.

## A/B output parity

`parity` uses an outer join on the exact string pair `(sample_id, question_id)`. For common keys the evaluator checks dataset identity, ordered shared question definitions, domains, targets and available logical input fingerprints. Duplicate identities and conflicting inputs are data errors (exit 1). When both sides have content hashes, they must match. If a local failure lacks a content hash, both sides must supply matching structural hashes. The comparison also checks available media digests and frame counts. A missing required hash makes the capture invalid.

The six counts partition `union_count`. Matched questions fall into `both_valid`, `candidate_only_failed`, `reference_only_failed` or `both_failed`. `unmatched_candidate` and `unmatched_reference` count keys present on just the named side. A missing answer in a live response retains its expected key as a failure.

- Over `both_valid`, `argmax_agreement_rate` and `flip_rate` use the same top decisions as ECE. `flip_rate = flip_count/both_valid`. The report pools absolute differences over aligned probability coordinates for the mean, nearest-rank p95 (rank `ceil(0.95·coordinate_count)`, starting at one) and maximum. It also gives per-question mean/max TV, mean base-2 JS, and mean/max absolute expected-level difference on valid Score pairs. `flips` lists up to 50 examples by descending TV then sample and question ID.
- `accuracy_delta` is candidate minus reference over all matched accuracy-eligible questions, with zero credit on a failed side. `brier_delta` and `ece_delta` use only common both-valid, hard-origin questions and the same bin count. Unmatched keys affect neither delta cohort. See `parity.reference` for the reference's own metrics on its full selection.

## Quality gates

Each gate compares the unrounded value, allows equality, and records the observed value and cohort size. A requested gate whose metric is `null` fails for insufficient data. For example, a `typed-decisions` run with `--max-ece` exits 2 because its hard calibration cohort is empty.

| Flag | Metric | Cohort count | Passes when |
| --- | --- | --- | --- |
| `--min-accuracy` | `accuracy.accuracy_on_total` | `accuracy.eligible` | ≥ threshold |
| `--max-failure-rate` | `summary.failure_rate` | `summary.question_count` | ≤ threshold |
| `--max-ece` | `calibration.hard.ece` | `calibration.hard.valid` | ≤ threshold |
| `--max-brier` | `calibration.hard.brier` | `calibration.hard.valid` | ≤ threshold |
| `--max-flip-rate` | `parity.flip_rate` | `parity.both_valid` | ≤ threshold |
| `--max-prob-diff` | `parity.max_abs_prob_diff` (largest coordinate difference) | `parity.both_valid` | ≤ threshold |

The first four gates measure the candidate. The final two require a reference and at least one both-valid pair to pass. Accepted thresholds are finite values in [0, 1], or [0, 2] for `--max-brier`.

## Reports and prediction files

The CLI prints the Markdown summary. `--report-md` (alias `--markdown-report`) saves that text and `--report-json` (alias `--report`) writes the machine-readable report. Both use the same metric results. The JSON identifies the format with `"schema_version": "vllm-jev-eval-v1"` and uses `null` for undefined statistics.

| Top-level key | Contents |
| --- | --- |
| `run` | UTC `started_at`, `candidate_mode`, `reference_mode`, effective `scoring`, `capture_side`, original `capture_scoring` and `wire` settings. `wire.protocol_override` is the canonical ID supplied by the flag, or null. `wire.protocol` is the effective protocol, or null when unidentified. |
| `server`, `dataset` | Candidate base URL, health probe, effective `protocol`, independent image/video capabilities (plus `response_models` when observed), dataset source, revision, selection, counts and source skips. |
| `summary`, `accuracy`, `calibration`, `robustness` | Candidate question coverage and failures, decision metrics, calibration by target origin, and option-order results. |
| `parity` | `null` for a single side. For A/B, the paired counts, agreement, deltas and drift are directly under `parity`. `parity.reference` holds the reference's own provenance, scoring settings and metric sections. |
| `slices`, `failures` | Per-tag summary, accuracy and calibration. Failure counts by reason and affected sample, with examples from up to 50 samples. |
| `gates` | One result per requested gate, or an empty list. Each has `flag`, `metric_path`, `cohort`, `count`, `observed`, `comparison`, `threshold`, `passed` and `reason`. |

`--save-predictions` and `--save-reference-predictions` write separate UTF-8 JSONL captures for their respective live sides. The first line has `record_type: "run"`, `schema_version: "vllm-jev-eval-v1"`, `input_hash_version: 1`, `side`, `sample_count`, `dataset`, `server`, `wire` and `scoring`. Each subsequent line has `record_type: "sample"` and represents one complete selected state in input order.

| Sample fields written by the runner | Meaning |
| --- | --- |
| `ordinal`, `sample_id`, `group_id`, `family_id`, `perturbation`, `option_order`, `n_options` | Zero-based selection order, identity, grouping and option-order alignment. |
| `slice_tags`, `metadata`, `media_provenance`, `state_projection` | Slice values, source metadata, ordered media records (`kind`, `reference`, `sha256`, `num_frames`) and any structured-state text projection. |
| `expected_question_ids`, `questions` | Original question order and an outcome for every expected ID. |
| `request_status`, `request_error` | `ok`, `partial` or `failed` according to the question outcomes, plus the request-wide error when present. |
| `http_status`, `elapsed_seconds`, `model`, `usage`, `internal_usage`, `server_metadata` | Observations for this request and side. `server_metadata` comes from the response's `metadata` field. Unavailable observations are `null`. |

Each entry in the sample's `questions` array carries `question_id`, `definition`, ordered `labels`, `target`, `slice_tags`, `option_ids`, `structure_sha256`, `input_sha256`, `family_input_sha256`, `prediction` and `error`. The target contains `hard_label`, `probabilities`, `accepted_labels`, `target_origin` and `exclude_from_hard_accuracy`. Exactly one outcome is populated. A prediction contains normalized `probabilities`, the original `raw_mass` and, for choice only, `choice`. An error records `kind` and `message`.

The client fingerprints each question in the context of the whole shared request before rendering either wire format. `input_sha256` covers the ordered definitions, state and ordered media identities, including content hashes and requested frame counts. `structure_sha256` covers the structure without media byte hashes. `family_input_sha256` aligns the question's options by semantic ID for order comparisons. Replay validates the version, count, distinct sample IDs, consecutive ordinals, expected questions, target domains and outcomes. Every valid answer and every transport or response failure (including timeouts, HTTP errors, and missing or invalid answers) requires a non-null `input_sha256`. Local media, unsupported modality and unsupported schema failures require a non-null `structure_sha256`. The runner also saves the content hash for these failures whenever preparation completed. Stored distributions must sum to one within `1e-12` and replay uses them directly.

### Performance extension points

1. **Execution interfaces.** A `DatasetAdapter` supplies logical samples. `EvalTransport.health()` and `EvalTransport.post_systemone(payload)` isolate endpoint I/O. `HttpSystemOneTransport` implements them. `EvalRunner.run(samples, transport, wire_options)` accepts an injected transport and returns ordered `SampleExecutionResult` records. A future scheduler can replace `AccuracyEvalRunner` while supplying the same records to `compute_eval_report`. [Transport](../vllm_jev/eval/transport.py) · [Runner](../vllm_jev/eval/runner.py) · [Report builder](../vllm_jev/eval/report.py)
2. **Request observations.** The capture stores raw `usage`, `elapsed_seconds`, `http_status` and `server_metadata` once per sample and side. The clock covers the HTTP POST through receipt of the response body or transport failure. Health probing, queueing, encoding and local preparation are outside this interval. If a sample fails before the POST, its duration and HTTP status are both `null`.
3. **Additive report section.** The `vllm-jev-eval-v1` schema reserves an optional top-level `performance` section. Readers can ignore additive fields. The accuracy runner omits this section. Throughput measurement, load profiles and latency gates are outside v1.
