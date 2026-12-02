# E4 fine-tuning decision

**Propagation remains L0. Stop the LesionLocator fine-tuning route for this PBL stage. Reconsider only if stronger evidence identifies a feasible domain adaptation strategy.** This decision conditions on frozen validation and identity proxies. The sealed Test cohort was not used.

## Registration

The shared rigid Oracle improved the Validation Strict reference proxy metric by +0.0749, the individual translation Oracle by +0.1009 over L0, and fixed true-volume-ratio similarity by +0.2354 over individual rigid. The learned field decreased patient-macro Dice by -0.1752 after controlling for the registration-grid path. Local rigid registration gave +0.0153 [+0.0008, +0.0291] and did not reach +0.03. These results leave a research case for Registration adaptation, with no validated deformation supervision or demonstrated urgency to fine-tune it first. Shape and volume change remain substantial, and the GT-assisted oracles do not supply deployable estimates.

## Conditional U-Net

The formal matched-path network effect was **-0.2074 [-0.2717, -0.1397]** in the full Validation Strict group. Full-cohort pooled sensitivity was 63.99% for U0 and 23.12% for U2, with 5.6667 and 6.2456 FP/pair. The average Strict controlled gains were -0.2511 for the position oracle, -0.4351 for similarity, and -0.6313 for an exact target prompt.

Bypass improved over adapted L1-Final in the historical comparison but did not recover the performance of direct propagation or the geometry-only control. Position correction raised Strict input Dice from 0.3779 to 0.4668 and yielded output Dice 0.1889 versus 0.1921 under Control. Similarity correction raised output to 0.2405, while losing 0.4351 Dice against its own passthrough. Exact-target prompting yielded 0.2389 against passthrough 0.8702. These findings weaken a prompt-location-only explanation.

Strict Prompt-null and MRI-null both scored zero mean Dice. The respective nonempty counts were 18/32 and 2/32. Prompt shifts reduced mean Dice from 0.1921 under Control to 0.1704, 0.0762 and 0.0334 at 2, 5 and 10 mm. The network responds to both inputs and the MRI-null behavior is inconsistent with a pure prompt copy. These perturbations are out-of-distribution and do not identify causal effects of individual layers. Same-scan Dice of 0.2102 supports concern about transfer to this MRI domain even without longitudinal displacement. It does not isolate normalization, model representation and export as individual causes.

Independent U-Net and Registration construction, parameter groups, static memory floors, licenses, and supervision counts appear in the [E4 static audit](E4_STATIC_AUDIT.md). The frozen Train Strict references cover 3,671 paired lesions from 193 patients, with 246 additional conservative Extended-only references. These support candidate Conditional U-Net supervision. Unmatched or ambiguous identities require separate adjudication. Registration lacks independently verified deformation targets. Clinical utility and a production memory budget remain open.

[Formal and diagnostic evidence](E3_CONDITIONAL_UNET.md) · [Oracle analysis](E1_REGISTRATION_POTENTIAL.md) · [Propagation selection](E2_PROPAGATION_SELECTION.md) · [Complete private recovery](https://github.com/Strange-Noah/BrainSeg-Longitudinal/actions/runs/46876077609)

## Accepted scientific decision

The owner accepted P*=L0 and the recommendation to stop this phase's LesionLocator fine-tuning route.

The exact full-cohort paired union bypass effect is **+0.0432** [95% interval +0.0115, +0.0779] across 45 patients. The bypass comparison does not change the L0 choice or the decision to stop this phase's fine-tuning route. [Supplemental evidence](https://github.com/Strange-Noah/BrainSeg-Longitudinal/actions/runs/46881666601)
