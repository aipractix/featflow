# Upstream references and acknowledgments

FeatFlow is an independent starter implementation using documented public APIs. It is not an official PyTorch, PyTorch Metric Learning, timm or InsightFace project.

- PyTorch: https://github.com/pytorch/pytorch (BSD-style license)
- Torchvision: https://github.com/pytorch/vision (BSD-style license)
- PyTorch Metric Learning: https://github.com/KevinMusgrave/pytorch-metric-learning (MIT). Reviewed ArcFaceLoss and MPerClassSampler behavior in installed v2.9.0, plus documentation: https://kevinmusgrave.github.io/pytorch-metric-learning/v2/losses/
- timm: https://github.com/huggingface/pytorch-image-models (Apache-2.0); model feature extraction API: https://huggingface.co/docs/timm/en/feature_extraction
- InsightFace / ArcFace: https://github.com/deepinsight/insightface (MIT source code); inspiration for angular metric learning and IR-style backbone, not a vendored implementation. Its model/data licenses are distinct.
- ArcFace paper: https://arxiv.org/abs/1801.07698
- CosFace paper: https://arxiv.org/abs/1801.09414
- FaceNet / triplet learning: https://arxiv.org/abs/1503.03832

Review exact dependency versions, licenses and model/data terms before distribution, particularly if publishing pretrained checkpoints. The project uses generic open-source dependencies, and has no affiliation with upstream maintainers.

V0.2 upstream references reviewed: InsightFace `recognition/arcface_torch/backbones/iresnet.py` (block counts, stem, FC and BN layout), and `partial_fc_v2.py` (positive-center retention and sampled negative classes). FeatFlow implements its own compact single-device training path; it does not vendor the distributed PartialFC_V2 or InsightFace repository. See https://github.com/deepinsight/insightface/tree/master/recognition/arcface_torch and the Partial FC paper https://arxiv.org/abs/2203.15565. No upstream checkpoints are bundled.
