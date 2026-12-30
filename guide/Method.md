# How the system checks a location

[Project overview](../README.md) · [Demo](../docs/index.html) · [Evaluation](Evaluation.md)

The question is where the main visible scene is located. A landmark photographed across a border can be in a different country from the photographer.

## A worked example

In the [demo](../docs/index.html), open **148.jpg** and select **Box 1**. The words “SEKUPANG FERRY TERMINAL” appear on a building beside the water. The text names a specific terminal. Its position on the waterfront supports the interpretation that the photo shows the terminal itself. Both models cited the sign, so the review counts it as one clue.

In **128.jpg**, the models proposed Butterworth and Sandakan. An unreadable place name and a building that resembles a market could not settle that disagreement. The final answer kept Malaysia. The reference city, Kota Kinabalu, is shown during evaluation.

In **121.jpg**, chairs, screens and walls give no reliable way to tell one country from another. The system returned unknown. This still counts as a miss when calculating accuracy against a known location.

## From photograph to decision

1. **Prepare the image.** Read the pixels, correct orientation and remove metadata from the model input. Filenames and reference answers stay outside the visual prompt.
2. **Generate candidates.** Qwen4-Max and Kimi-K3.1-Pro independently propose a country and city, describe visible clues and mark their positions with boxes. Both receive the same location instructions.
3. **Check the evidence.** The reviewer first inspects the scene independently. It then compares the image and relevant crops with the two anonymized predictions. A shared clue counts once. A movable object can contribute to a decision when the surrounding scene supports it.
4. **Choose the level of detail.** Report a city when the evidence supports one. Otherwise keep a supported country or return unknown. If the reviewer rejects a location proposed by both models, it must explain why.
5. **Preserve the record.** Keep local names, display translations, candidate predictions, evidence and the final decision together. Optional reviewer notes are stored separately from the initial prediction.

The demo uses saved decisions. Its English descriptions were written for these examples. The language selector changes the display and leaves the original Chinese rationales available for inspection.

## What the full workbench adds

| Task | Workflow |
| --- | --- |
| Run a batch | Choose a local folder or image files, preview the selection, check which services will receive data, then start prediction. |
| Inspect or export | Select a result to compare the image, evidence boxes and candidates. Export directly, or review selected cases first. |
| Resume a batch | Reopen the saved run and continue from the last saved result. Matching earlier predictions can be reused after input and configuration checks. |
| Evaluate predictions | Supply reference labels, examine errors by image or scene, and compare the independent predictions with the final decision. |
| Assess confidence | Fit a score adjustment on one half of the labelled images and check it on the other half, then swap. Eligible predictions receive out-of-sample scores. Locations stay unchanged. |

The full application sends data to configured model providers when running a new prediction. Removing metadata leaves any visible faces, text and identifiers in the pixels. Use authorized material and check it before sending.

## Research reference

[Li et al., *Recognition through Reasoning*, NeurIPS 2025](https://proceedings.neurips.cc/paper_files/paper/2025/hash/59b6ba30f798d034a739297e3acbf5ae-Abstract-Conference.html) introduced GLOBE. Its three questions shaped this design. Is the scene identifiable? Which regions support the answer? What location does that evidence justify? I used existing models to run those checks during prediction. The project involved no model training or fine-tuning.
