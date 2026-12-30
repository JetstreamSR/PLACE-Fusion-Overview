# What the evaluation measures

[Project overview](../README.md) · [Demo](../docs/index.html) · [Method](Method.md)

The development set contains 100 labelled images. Eighty depict scenes in Southeast Asia. The set includes 70 general images, 20 examples selected for fraud-related review scenarios and 10 additional test images. Public photographs simulated settings such as a video-call background or a forwarded post. The demo shows three of the public examples.

I used this set during development. The numbers describe these 100 cases. A separate test set is needed to estimate performance on unseen images.

## Reading the scores

| V9 result | Calculation | Interpretation |
| --- | ---: | --- |
| Country accuracy | 83 / 100 | The country matched on 46 city answers and 37 country-only answers. |
| City accuracy | 46 / 100 | A missing city counts as a miss when a reference city is available. |
| City coverage | 46 / 100 | The system supplied both a city and a country for 46 images. |
| Precision among complete answers | 46 / 46 | Both the city and the country matched on all 46 complete answers after name checks. |

V9 returned a country alone for 39 images and no location for 15. Two country-only answers were wrong. None of the 100 predictions failed technically. These figures measure location answers. They cannot establish that each explanation or evidence box is correct.

## Blind review of abstentions

Knowing where a photograph was taken does not tell us whether its location can be inferred from the pixels. I evaluated those questions separately. A missing city counts as a miss in the accuracy table above, even when the decision to abstain was well supported.

I shuffled the 54 images for which V9 withheld a city and split them across three separate Codex sessions. Each image received one judgment. The reviewer saw only the anonymized image, with no filename, original answer, reference label or prior conversation. After recording all judgments, I compared the proposed locations with the reference labels using local rules. I set aside two conflicting judgments for follow-up.

| V9 output | Images | City abstention supported | Reviewer identified the correct city | Unresolved | Supported among scored cases |
| --- | ---: | ---: | ---: | ---: | ---: |
| Country only | 39 | 33 | 4 | 2 | 33/37 (89.2%) |
| No location | 15 | 15 | 0 | 0 | 15/15 |
| **All images without a city** | **54** | **48** | **4** | **2** | **48/52 (92.3%)** |

For the 15 images without a country, the reviewer also found too little evidence to name a country in **15/15** cases. These same images appear in the city table. Adding the two levels would count them twice. Agreement on withholding a city does not validate a country prediction.

- **A missed city, 128.jpg.** V9 retained Malaysia after two different city predictions. The blind reviewer linked the red market roof, adjacent fish market, pier and islands to Kota Kinabalu. This matched the reference and flagged a potentially overcautious decision.
- **A supported abstention, 121.jpg.** Both the system and the reviewer found the classroom furniture too generic to identify a country. The reference was Singapore.

This is a retrospective AI assessment. The reviewer can miss the same clues as the original models. The study did not establish human agreement or test every image for overconfident answers. The name-matching switch in the demo affects localization scores only.

## Checking the evidence boxes

In three other sessions, the reviewer compared 200 cropped regions from 85 images with their redacted descriptions. **195/200 (97.5%)** supported the main visible claim. Five were inconclusive and none contradicted the description. The five inconclusive cases remain in the denominator. This check measures agreement between text and visible content. It cannot establish precise box boundaries or a correct geographical inference.

## Why do the scores change with the matching rule?

Local rules normalize spelling conventions such as case, simplified and traditional characters, and common city suffixes. They matched 43 city answers. During evaluation, a separate model checked unresolved names against the references. Two pairs of Chinese spellings accounted for three additional city matches. In each pair, both names refer to the same place at the same administrative level.

| Place | Predicted spelling | Reference spelling | Images |
| --- | --- | --- | ---: |
| Amarapura | 阿马拉布拉 | 阿玛拉布拉 | 1 |
| Pattaya | 芭提雅 | 芭堤雅 | 2 |

Open **Evaluation** in the [demo](../docs/index.html) to compare **Local rules only** with **Saved name matches**. Coverage stays at 46 out of 100. City accuracy changes from 43% to 46%, and precision among complete answers from 43/46 to 46/46. Only the scoring rule changes.

## What did the review step change?

Both review versions used the same 200 candidate records, two per image. The reviewer made a fresh visual assessment in each run. V9 asked it to keep well-supported agreement and explain any decision to reject it. The comparison uses the same place-name policy throughout.

- **Compared with V8**, V9 kept all 37 correct city results and added nine. Country matches fell from 84 to 83. A country clue based on clothing was judged too weak in one previously correct case.
- **Compared with Qwen4-Max**, V9 corrected four of 13 wrong city predictions and withheld the city on the other nine. It added one correct city where Qwen had supplied none, and withheld eight correct Qwen answers. The net change was three fewer correct city answers and 13 fewer wrong ones.
- **Compared with Kimi-K3.1-Pro**, V9 reported one fewer correct city and six fewer incorrect cities. It matched seven more countries.

A review team that prioritizes fewer incorrect leads may prefer the fused results. A team seeking the most correct city leads could prefer Qwen alone on this set. A fresh run can vary, and these observations have not been tested on an independent sample.
