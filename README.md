# PLACE-Fusion

**Predicting Locations by Assessing Cross-Model Evidence**

[简体中文](README.zh-CN.md) · [Offline demo](docs/index.html) · [Method](guide/Method.md) · [Evaluation](guide/Evaluation.md) · [Photo credits](guide/Images.md)

How much can a photograph tell us about a location? A ferry terminal sign can identify a city. A waterfront may narrow the search to a country. An ordinary meeting room may give us too little to go on.

I built a Python and Streamlit workbench to locate scenes in photographs for fraud investigations. I evaluated it on 100 images. Two vision-language models propose locations independently. A third inspects the scene before checking both proposals against the photograph and close-ups of their evidence.

The full application processes batches, resumes interrupted runs and exports results to Excel. The read-only demo lets you inspect saved predictions and a blind AI review without credentials or model calls.

![PLACE-Fusion showing the ferry terminal sign in Batam, the evidence box and two candidate locations](assets/workbench-en.jpg)

[Photo credits and licences](guide/Images.md) · The photographs illustrate location reasoning. No involvement in fraud is implied.

## Try the three examples

Open [`docs/index.html`](docs/index.html) in a browser. If you are viewing the file on GitHub, select **Download raw file** first. The file includes all three photos and the saved results, so it works offline.

1. Open **148.jpg** and switch between **Original** and **Box 1**. Can you read the terminal sign?
2. Choose **128.jpg**. The two candidates disagreed. Compare the country-only result with the city that a blind reviewer identified.
3. Choose **121.jpg**. The reference location is Singapore. Is there enough evidence in the room to identify it?

In **Evaluation**, explore the abstentions or switch between **Local rules only** and **Saved name matches** to see how spelling variants affect three city matches. The predictions stay the same.

English opens by default. Select **中文** to switch languages while keeping the current image and box. The English explanations summarize saved results. Expand the original rationale to read the model output in Chinese.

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

This repository includes a read-only demo with three examples, a description of the method and aggregate results for the 100-image development set.

The tool estimates the location of a visible scene. A location estimate alone cannot establish a person's whereabouts, identity or involvement in fraud. The examples are ordinary public photographs. [Sources and licences](guide/Images.md)
