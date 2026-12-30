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
