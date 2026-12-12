# Third-party data licenses and attribution

These notices cover the FLAME 2 images and RoboFireFuseNet segmentation masks used in the CRAGSeg experiments and linked data archive. They apply to those third-party materials, not to the original CRAGSeg implementation. The images and masks retain their respective licenses and copyright notices.

Sources and license texts were checked on **12 December 2026**.

| Material | Source | Applicable license |
| --- | --- | --- |
| RGB and infrared images | FLAME 2, Hopkins et al. | [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/); [complete local text](licenses/CC-BY-4.0.txt) |
| Background, smoke, and fire segmentation masks | RoboFireFuseNet annotation release, Fotiou et al. | [MIT License and upstream data notices](licenses/RoboFireFuseNet-MIT.txt) |

## FLAME 2 images

**Attribution:** B. Hopkins et al., *FLAME 2: Fire detection and modeLing: Aerial Multi-spectral imagE dataset*, IEEE DataPort, 2022. DOI: [10.21227/swyw-6j78](https://doi.org/10.21227/swyw-6j78).

- [Original IEEE DataPort dataset page](https://ieee-dataport.org/open-access/flame-2-fire-detection-and-modeling-aerial-multi-spectral-image-dataset)
- [Registered DOI metadata](https://api.datacite.org/dois/10.21227/swyw-6j78), which identifies the license as Creative Commons Attribution 4.0 International
- [CC BY 4.0 legal code](https://creativecommons.org/licenses/by/4.0/legalcode.en)
- [Official plaintext source](https://creativecommons.org/licenses/by/4.0/legalcode.txt), reproduced in [licenses/CC-BY-4.0.txt](licenses/CC-BY-4.0.txt)

The FLAME 2 RGB and infrared images are licensed under **Creative Commons Attribution 4.0 International (CC BY 4.0)**. Reuse requires appropriate attribution, a link to the license, and an indication of changes. Retain any supplied copyright, license, and disclaimer notices. Do not imply endorsement by the original creators or impose restrictions that conflict with the license. The complete license governs reuse.

## RoboFireFuseNet segmentation masks

**Attribution:** D. Fotiou, V. Mygdalis, and I. Pitas, "RoboFireFuseNet: Robust fusion of visible and infrared wildfire imaging for real-time flame and smoke segmentation," *Pattern Recognition Letters*, vol. 205, pp. 87-93, 2026. DOI: [10.1016/j.patrec.2026.04.024](https://doi.org/10.1016/j.patrec.2026.04.024).

- [Official repository and annotation download instructions](https://github.com/dimfot3/RoboFireFuseNet)
- [Current upstream LICENSE](https://github.com/dimfot3/RoboFireFuseNet/blob/main/LICENSE)
- [Pinned LICENSE revision](https://github.com/dimfot3/RoboFireFuseNet/blob/0d8ec502da0bafea7c388a989650aa53d1ecf278/LICENSE)
- [Complete local copy](licenses/RoboFireFuseNet-MIT.txt)

The upstream LICENSE explicitly applies the **MIT License** to the FLAME 2 segmentation masks and the code in the RoboFireFuseNet repository. Its copyright notice is:

> Copyright (c) 2026 Fotiou Dimitrios

Keep the copyright and permission notices with copies or substantial portions of the licensed material. The complete local copy preserves the MIT permission grant, warranty disclaimer, and the appended **Data Licensing & Attribution** section.

The upstream file also contains an MFNet notice. It is retained to preserve the complete source file; this does not make MFNet imagery part of the CRAGSeg FLAME 2 data release. The MIT notice for the masks does not replace the CC BY 4.0 license for the underlying FLAME 2 images.

## Use and processing in CRAGSeg

CRAGSeg uses the paired RGB and infrared images together with the released pixel masks. A selected annotated subset is organized into a fixed grouped split containing 566 training, 131 validation, and 205 test pairs; 90 additional pairs are excluded as buffers. These are the study's partitions, not an official FLAME 2 benchmark split.

The data loader converts RGB images to three channels and infrared images to one channel, resizes inputs to the configured size (256 by 256 by default), and maps mask values 0, 125, and 255 to background, smoke, and fire class IDs 0, 1, and 2. Training can also apply paired spatial transformations. These operations occur when samples are loaded; they do not imply that every stored source image or mask has been altered.

For copies or adaptations of the data, retain the relevant source attribution and license notices, and describe any further changes. Keep these notices with any redistributed data package. Citation of the associated papers complements, but does not replace, the applicable license notices.

## License text verification

The local license files preserve the downloaded source text. SHA-256 values below refer to the original source bytes; line-ending conversion alone can change a file hash.

| File | SHA-256 |
| --- | --- |
| `licenses/CC-BY-4.0.txt` | `9ba9550ad48438d0836ddab3da480b3b69ffa0aac7b7878b5a0039e7ab429411` |
| `licenses/RoboFireFuseNet-MIT.txt` | `b66774f3581be712fa1bff5f3f9715624efa98f93025586fcd590ed65093b102` |

The RoboFireFuseNet notice was verified against commit `0d8ec502da0bafea7c388a989650aa53d1ecf278`.
