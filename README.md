# PLACE-Fusion

**Predicting Locations by Assessing Cross-Model Evidence**

[简体中文](README.zh-CN.md) · [Run locally](#run-the-workbench) · [Offline demo](docs/index.html) · [Label template](data/answers.csv) · [Method](guide/Method.md) · [Evaluation](guide/Evaluation.md) · [Photo credits](guide/Images.md)

I built PLACE-Fusion with Python and Streamlit to help fraud investigators locate the scene shown in a photograph. The platform identifies the country and city, highlights the evidence on the original image and suggests a district, town or street when the photo provides direct clues. It can also explain why the evidence is insufficient to name a location.

In the example below, the sign reads **Sekupang Ferry Terminal**. The sign and the waterfront building point to Batam, Indonesia. The terminal name also suggests Sekupang District, but the photograph gives no street address.

Try the three saved examples in the [full app](app.py) or open the [standalone demo](docs/index.html) without installing Python. Neither demo requires an API key.

![PLACE-Fusion showing the ferry terminal sign in Batam, the evidence box and two candidate locations](assets/workbench-en.jpg)

[Photo credits and licences](guide/Images.md) · The photographs illustrate location reasoning. No involvement in fraud is implied.

## Key features

| Feature | What you can do |
|---|---|
| Multi-model fusion | Compare two independent predictions with a third model’s review of the scene and supporting evidence. |
| Local details | Check suggested districts, towns, streets or landmarks when the image provides direct clues. These leads are separate from country and city scores. |
| Visual evidence | Inspect a sign or building inside its bounding box and compare the crop with the full image. |
| Abstention | See why the system gives only a country or withholds a location when the evidence is insufficient. |
| Automated evaluation | Compare predictions with your labels, inspect errors and check confidence calibration on held-out images. |
| Batch processing | Resume interrupted runs, reuse compatible results and export predictions and review notes to Excel. |

## Try the three examples

Open [`docs/index.html`](docs/index.html) in a browser. If you are viewing the file on GitHub, select **Download raw file** first. The file includes all three photos and the saved results, so it works offline.

1. Open **148.jpg** and switch between **Original** and **Box 1**. Both models cited the same sign. The reviewer counted it once.
2. Choose **128.jpg**. The two candidates disagreed. Compare the country-only result with the city that a blind reviewer identified.
3. Choose **121.jpg**. The reference location is Singapore. Is there enough evidence in the room to identify it?

In **Evaluation**, explore the abstentions or switch between **Local rules only** and **Saved name matches** to see how spelling variants affect three city matches. The predictions stay the same.

English opens by default. Select **中文** to switch languages while keeping the current image and box. The English explanations summarize saved results. Expand the original rationale to read the model output in Chinese.

## Run the workbench

From the folder containing [app.py](app.py), create a Python 3.12 environment. On Windows, use `py -3.12` for the first command and `.\.venv\Scripts\Activate.ps1` for the second.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python app.py
```

Open the local address shown in the terminal. The app starts in English. Select **中文** in the header to switch languages. **Explore offline demo** opens three saved V9 predictions with evidence boxes, candidate comparisons, blind review and export. **History → Open demo** returns to them later. The sample scores cover three photos. The 100-image study below is reported in aggregate.

### Run your own images

1. Copy [`.env.example`](.env.example) to `.env` before starting the app. Fill in `DASHSCOPE_API_KEY` and `OPENAI_API_KEY`. Check the regional endpoint and model IDs against your account. The template records the experimental settings. Restart after changing them.
2. In **New run**, paste a folder path and select **Load images**, or choose **Select images**. Pick **Multi-model fusion** or **Single model**. Read the data and cost notice before choosing **Confirm request**. Only send images you are authorized to share.
3. Use **Evidence** to inspect a prediction. **Export Excel** offers a five-column file for scoring and a full workbook for restoring a run with the original images. Unhide the additional columns in Excel to inspect candidate records, boxes and usage. Manual review is optional.
4. Choose **Evaluate** and supply your labels. To score an existing file, use **Evaluate a prediction file** on the home page. Local scoring needs no key. Online name checks, AI review and in-depth error analysis require separate confirmation.

**History** saves progress after each image. When expanding a dataset, select **Reuse previous predictions → Full results** to skip compatible images. Choose **Independent predictions only** to rerun the reviewer. Leave calibration off initially. After scoring a labeled run, **Calibration** lets you check both halves in turn or fit a profile for new images.

Live fusion sends processed images to DashScope and sends images, crops and anonymized predictions to OpenAI. The optional **Local Codex CLI** route still uses cloud processing and requires a separate sign-in. Metadata removal leaves text and faces visible. Keep `.env`, `runs/`, calibration profiles and exports private. The language switch changes the interface. New model rationales, stored place names and parts of the original reports can remain in Chinese.

<details>
<summary>Command line and offline tests</summary>

Open the app demo once to create the local workbook. Then score those three examples without making requests.

```bash
python evaluate.py --predictions runs/demo-v9/results.xlsx --ground_truth data/answers.csv --use-saved-matches
python -m unittest discover -s tests -t .
```

Run `python predict.py --help`, `python evaluate.py --help` or `python calibrate.py --help` for other options. Prediction uses paid services. The CLI defaults to a single model. Add `--fusion` for the two candidates and evidence review. The [location prompt](prompt.txt) and [review prompt](workbench/prompts/judge_fusion.txt) are versioned separately.

</details>

## Label your own images

Save a copy of [answers.csv](data/answers.csv) outside the repository and replace its rows with your own labels. The [example images](data/images/) show how each filename maps to a row. The template uses the original Chinese labels.

| image_name | country | city | scene_type |
| --- | --- | --- | --- |
| 148.jpg | 印度尼西亚 | 巴淡 | 社交转发照片 |
| 128.jpg | 马来西亚 | 亚庇 | 通话背景照片 |
| 121.jpg | 新加坡 | 新加坡 | 通话背景照片 |

Keep the first three column names. Use one unique filename per row, including the extension. Enter the verified country and city, even when the model abstains. The optional `scene_type` groups results by scene. Record [image credits and location sources](guide/Images.md) separately.

The full application reads a UTF-8 CSV or the first sheet of an XLSX file during evaluation. The offline demo only displays saved examples.

## When was it reasonable to withhold a location?

V9 gave no city for 54 of 100 images. I ran a retrospective blind AI review using shuffled images without filenames, predictions or reference answers. I checked the answers only after the review.

| Decision | Supported by blind AI review | What the reviewer saw |
| --- | ---: | --- |
| Withhold the city | **48/52 (92.3%)** | The reviewer identified the correct city in four other cases. Two conflicting reviews remain unresolved and are excluded. |
| Withhold the country | **15/15** | On all 15 images where V9 gave no location, the reviewer also found insufficient evidence for a country. |

The 15 are part of the 54. A decision to withhold a city still counts as a miss in city accuracy. The review estimates how often the evidence justified abstaining. Human reviewers have yet to validate those judgments.

In a separate check, **195 of 200 image crops** supported their descriptions. Five were inconclusive. [See the audit method and examples](guide/Evaluation.md#blind-review-of-abstentions).

## What changed in the experiment?

I kept the two models’ predictions fixed and revised the instructions for reviewing the evidence. On the same 100 development images, city matches rose from **37 to 46**. Country matches fell from **84 to 83**.

| Method | Correct countries | Cities reported | Correct cities | Incorrect cities |
| --- | ---: | ---: | ---: | ---: |
| Qwen4-Max | 83 | 62 | 49 | 13 |
| Kimi-K3.1-Pro | 76 | 53 | 47 | 6 |
| Fusion V8 | 84 | 37 | 37 | 0 |
| **Fusion V9** | **83** | **46** | **46** | **0** |

Each count represents images. The comparison includes saved checks for equivalent place names. V9 gave a city for 46 images, only a country for 39 and no location for 15. Two of the country-only answers were wrong.

Compared with Qwen alone, V9 produced **13 fewer incorrect city leads** and **three fewer correct city answers**. I used these images to refine the system. Performance on independent images remains unverified. [See the scoring rules and limitations](guide/Evaluation.md).

## Scope

The scores above cover 100 development images. The repository includes the application source, prompts, tests, three labeled examples and aggregate evaluation results.

The tool estimates the location of a visible scene. A location estimate alone cannot establish a person's whereabouts, identity or involvement in fraud. The examples are ordinary public photographs. [Sources and licences](guide/Images.md)
