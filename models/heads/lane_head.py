"""
Lane segmentation head for WATF-Net V1 -- binary "is lane pixel" mask, matching
the YOLOP-style formulation referenced in the plan (rather than WAL-Former's
CULane-specific Bezier/row-anchor lane representation, which doesn't apply to
BDD100K's polyline label format).

lane-upsample change (see IDEAS_BACKLOG.md): the scaleup and weather-consist runs found detection kept improving
with more data while lane IoU and drivable mIoU plateaued -- a likely reason is
this head's original design (2 conv layers, then ONE bilinear interpolate
straight from the pyramid's finest level, ~74x74 at the default 518x518 input
resolution, to full image resolution -- nearly a 7x jump with no learned
upsampling at all). Fine lane-line structure is exactly the kind of detail a
single large bilinear jump loses. Added one learned transposed-conv upsampling
stage (2x) before the remaining bilinear interpolate, roughly halving the
unlearned final jump (~74->148 learned, then ~3.5x bilinear instead of ~7x).
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


class LaneSegHead(nn.Module):
    """drivctx-lane addition (IDEAS_BACKLOG.md item 16b): optional drivable-area
    context conditioning, disabled by default (context_channels=0 -- exact
    same architecture/forward path as every prior trial). When enabled,
    drivable_head's own intermediate decoded feature (same spatial
    resolution as finest_feature, no resize needed) is concatenated in
    BEFORE decode's first conv, giving the lane head 4 learnable stages
    (decode's 2 blocks + upsample's 2) to fuse lane- and drivable-relevant
    structure before committing to spatial upsampling. Motivation: no_line
    (BDD100K's near-empty-lane-mask category) has resisted five independent
    techniques (hardcat-sampling, 9, 16, 20, 21) -- this tests whether the model can
    infer lane position from its own drivable-area/road-edge understanding
    instead, the one mechanism-class not yet attempted."""

    def __init__(self, in_channels: int = 256, mid_channels: int = 128, context_channels: int = 0,
                 embedding_dim: int = 0, embed_detach_trunk: bool = False,
                 embed_coord_refine: bool = False, detail_channels: int = 0):
        super().__init__()
        self.context_channels = context_channels
        self.decode = nn.Sequential(
            nn.Conv2d(in_channels + context_channels, mid_channels, 3, padding=1),
            nn.GroupNorm(32, mid_channels), nn.GELU(),
            nn.Conv2d(mid_channels, mid_channels, 3, padding=1),
            nn.GroupNorm(32, mid_channels), nn.GELU(),
        )
        self.upsample = nn.Sequential(
            nn.ConvTranspose2d(mid_channels, mid_channels, kernel_size=2, stride=2),
            nn.GroupNorm(32, mid_channels), nn.GELU(),
            nn.Conv2d(mid_channels, mid_channels, 3, padding=1),
            nn.GroupNorm(32, mid_channels), nn.GELU(),
        )
        self.out_conv = nn.Conv2d(mid_channels, 1, 1)

        # lane-embed (IDEAS_BACKLOG.md, "per-lane instance F1" investigation):
        # optional LaneNet-style (Neven et al. 2018) per-pixel instance
        # embedding branch, off a SECOND 1x1 conv sharing this head's own
        # decode/upsample trunk with out_conv -- a real shared representation,
        # not a separate head. embedding_dim=0 (default) means embed_conv is
        # never constructed at all: no module, no state_dict key, byte-
        # identical architecture/forward path to every prior trial, same
        # "doesn't exist when disabled" convention as context_channels=0
        # skipping the concat path. Motivation: analysis/culane_style_lane_f1.py
        # confirmed the binary mask is well-LOCATED (81.8% dilated whole-mask
        # IoU, matching/beating the CULane-style target table) but the model
        # has no way to tell two nearby lane lines apart -- connectedComponents
        # on the raw mask recovers only ~3.87 blobs/image vs BDD100K's ~7.57
        # real separate lane objects/image. Raw embedding vectors (no norm/
        # activation on embed_conv) -- clustered post-hoc at inference
        # (mean-shift, see analysis/culane_style_lane_f1.py), not a probability
        # map like out_conv.
        self.embedding_dim = embedding_dim
        # embed-detach: lane-embed confirmed a real (if ultimately self-correcting-
        # by-epoch-8-at-full-scale) shared-trunk interference -- lane_bce/dice
        # rose through epoch 3-4 of the pre-launch smoke test as the embedding
        # loss's initially-large gradient pulled on decode/upsample, the same
        # trunk out_conv reads from. embed_detach_trunk=True cuts that path:
        # embed_conv reads a DETACHED copy of the trunk's output, so the
        # discriminative loss's gradient never reaches decode/upsample at all
        # -- out_conv's own gradient path is completely unaffected either way.
        # Real tradeoff, not a strict improvement: embed_conv can no longer
        # ask the shared trunk to shape features that are ALSO good for
        # instance separation, only use whatever the segmentation-only
        # objective already produces. False (default) reproduces lane-embed
        # exactly.
        self.embed_detach_trunk = embed_detach_trunk
        if embedding_dim > 0:
            self.embed_conv = nn.Conv2d(mid_channels, embedding_dim, 1)

        # coordconv: optional CoordConv-style (Liu et al. 2018; as used for
        # instance separation in SOLO) embedding refiner. analysis/
        # diagnose_missed_lanes.py on detctx found 69.5% of missed GT lanes
        # were fully covered by the binary mask but lost to clustering (merged
        # into a neighbour or split), and 79% of unmatched predictions overlap
        # a real lane -- instance separation, not localization, is the
        # bottleneck. embed_conv is a 1x1 conv on translation-equivariant
        # features, so two parallel, locally-identical lane lines get
        # near-identical embeddings unless the trunk happens to encode
        # position. The refiner sees normalized (x, y) coordinate channels plus
        # two 3x3 convs of extra spatial context, added as a residual whose
        # last conv is zero-initialized: exactly identity at init, so resuming
        # a pre-Trial-48 checkpoint changes nothing until training moves it.
        # False (default) never constructs the module (no state_dict keys).
        self.embed_coord_refine = embed_coord_refine and embedding_dim > 0
        if self.embed_coord_refine:
            self.embed_refine = nn.Sequential(
                nn.Conv2d(mid_channels + 2, mid_channels, 3, padding=1),
                nn.GroupNorm(32, mid_channels), nn.GELU(),
                nn.Conv2d(mid_channels, mid_channels, 3, padding=1),
            )
            nn.init.zeros_(self.embed_refine[-1].weight)
            nn.init.zeros_(self.embed_refine[-1].bias)

        # lane-detail: high-resolution DETAIL BRANCH (BiSeNet-style). DINOv2's 14px
        # patches mean every lane pixel's mask and embedding are upsampled from
        # features with no detail finer than ~3.5px (518 input), while lane paint
        # is 3-6px wide and BDD100K's twin lines sit a median 3.7px apart
        # (analysis/diagnose_missed_lanes.py: twin merges = 42% of all missed
        # lanes, partial masks a further 16%). A shallow conv stem reads the RAW
        # (normalized) image at 1/2 resolution and is fused into the trunk feature
        # at that resolution, before BOTH out_conv and embed_conv -- so mask and
        # instance embedding gain real pixel detail. Fusion is a zero-init
        # residual (identity at init apart from one extra bilinear resample); the
        # stem never touches the backbone, so detection's gradient path is
        # unchanged (cf. grad-instab/lowlight/coordconv). 0 (default) = not constructed.
        self.detail_channels = detail_channels
        if detail_channels > 0:
            self.detail_stem = nn.Sequential(
                nn.Conv2d(3, 32, 3, stride=2, padding=1), nn.GroupNorm(8, 32), nn.GELU(),
                nn.Conv2d(32, detail_channels, 3, padding=1), nn.GroupNorm(8, detail_channels), nn.GELU(),
            )
            self.detail_fuse = nn.Sequential(
                nn.Conv2d(mid_channels + detail_channels, mid_channels, 3, padding=1),
                nn.GroupNorm(32, mid_channels), nn.GELU(),
                nn.Conv2d(mid_channels, mid_channels, 3, padding=1),
            )
            nn.init.zeros_(self.detail_fuse[-1].weight)
            nn.init.zeros_(self.detail_fuse[-1].bias)

    def forward(self, finest_feature: torch.Tensor, out_hw: tuple,
                context_feature: torch.Tensor = None, image: torch.Tensor = None):
        """finest_feature: [B, C, H_p, W_p] (the pyramid's highest-resolution level).
        context_feature: optional [B, context_channels, H_p, W_p] -- drivable_head's
        intermediate decoded feature (see WATFNet.forward). Order matters: finest_feature
        FIRST in the concat, must match _adapt_resume_state_dict's channel-slice order
        in train.py when resuming from a pre-context checkpoint.
        Returns logits at out_hw resolution: [B, 1, H, W] when embedding_dim == 0,
        else (logits, embeddings [B, embedding_dim, H, W])."""
        if self.context_channels > 0:
            assert context_feature is not None, "context_channels > 0 but no context_feature passed"
            x = torch.cat([finest_feature, context_feature], dim=1)
        else:
            assert context_feature is None, "context_feature passed but context_channels == 0"
            x = finest_feature
        x = self.decode(x)
        feat = self.upsample(x)
        if self.detail_channels > 0:
            assert image is not None, "detail_channels > 0 but no image passed"
            d = self.detail_stem(image)
            feat = F.interpolate(feat, size=d.shape[-2:], mode="bilinear", align_corners=False)
            feat = feat + self.detail_fuse(torch.cat([feat, d], dim=1))
        logits = F.interpolate(self.out_conv(feat), size=out_hw, mode="bilinear", align_corners=False)
        if self.embedding_dim > 0:
            embed_input = feat.detach() if self.embed_detach_trunk else feat
            if self.embed_coord_refine:
                b, _, h, w = embed_input.shape
                ys = torch.linspace(-1, 1, h, device=embed_input.device, dtype=embed_input.dtype)
                xs = torch.linspace(-1, 1, w, device=embed_input.device, dtype=embed_input.dtype)
                yy, xx = torch.meshgrid(ys, xs, indexing="ij")
                coords = torch.stack([xx, yy]).unsqueeze(0).expand(b, -1, -1, -1)
                # coordconv-relaunch: the first launch went unstable at the end of warmup
                # (43.6% of epoch-2 batches skipped, every bad term in DETECTION,
                # same signature as grad-instab/lowlight) -- the refiner's unbounded
                # residual and its gradient path through the shared trunk into
                # the backbone. Fix: the refiner reads a detached copy of the
                # trunk feature (its gradient stays inside embed_refine; the
                # trunk gets exactly the identity-path gradient detctx gave
                # it), and its correction is tanh-bounded to +/-1 per channel
                # (trunk features are GroupNorm+GELU outputs, O(1)). Still exactly
                # identity at init: tanh(0) = 0.
                refine_in = torch.cat([embed_input.detach(), coords], dim=1)
                embed_input = embed_input + torch.tanh(self.embed_refine(refine_in))
            embeddings = F.interpolate(self.embed_conv(embed_input), size=out_hw, mode="bilinear", align_corners=False)
            return logits, embeddings
        return logits


class LaneSegLoss(nn.Module):
    """BCE + soft Dice, a standard combination for imbalanced binary segmentation
    (lane pixels are a small minority of the image).

    lane-tversky addition: optional focal-Tversky term (tversky_weight > 0,
    disabled by default -- zero behavior change for every prior trial).
    Motivation, distinct from hardcat-sampling/hardcat-lossweight's already-null "more emphasis on the
    same pixels" attempts: lane-categories/hardcat-sampling's own diagnosis of `no_line`'s collapsed
    IoU was that on near-empty ground-truth masks, a false positive inflates
    IoU's denominator far more than a false negative shrinks the numerator --
    i.e. the FAILURE MODE is asymmetric (FP-dominated), but plain BCE+Dice
    penalizes FP and FN symmetrically. Tversky's alpha/beta let false
    positives and false negatives be weighted differently in the loss itself
    (alpha=beta=0.5 reduces to soft Dice); the focal exponent gamma further
    up-weights already-hard (low-Tversky-index) samples. This changes the
    LOSS SHAPE, not the sampling distribution (hardcat-sampling) or a per-sample scalar
    multiplier on the same BCE+Dice shape (hardcat-lossweight) -- a genuinely different
    mechanism, testing whether the earlier "hard ceiling" reads were about the
    loss's blindness to this asymmetry specifically."""

    def __init__(self, dice_weight: float = 1.0, bce_weight: float = 1.0,
                 tversky_weight: float = 0.0, tversky_alpha: float = 0.7,
                 tversky_beta: float = 0.3, tversky_gamma: float = 1.0):
        super().__init__()
        self.dice_weight = dice_weight
        self.bce_weight = bce_weight
        self.tversky_weight = tversky_weight
        self.tversky_alpha = tversky_alpha
        self.tversky_beta = tversky_beta
        self.tversky_gamma = tversky_gamma

    def forward(self, logits: torch.Tensor, target_mask: torch.Tensor,
                has_labels: torch.Tensor = None, sample_weight: torch.Tensor = None) -> dict:
        """has_labels: optional [B] bool -- samples with no real lane annotation
        (e.g. from a detection-only dataset like DAWN) are excluded entirely,
        rather than trained against an all-zero mask that would falsely teach
        "no lane here" for an unlabeled (not actually lane-free) image.

        sample_weight: optional [B] float -- per-sample loss weight (hardcat-lossweight:
        upweighting hard categories like 'no_line' AT THE LOSS LEVEL, after
        hardcat-sampling found upweighting them at the SAMPLING level didn't help).
        Normalized to mean 1 over the batch so the overall loss scale (and
        therefore the effective LR) stays comparable to the unweighted case."""
        if has_labels is not None:
            if not has_labels.any():
                # culane-mix: force the reduction to fp32 before *0.0 -- closes
                # a latent inf*0.0=nan risk under fp16 autocast (see
                # detection_head.py's identical fix for the concrete
                # magnitude observed on real data).
                zero = (logits.float().sum() * 0.0).to(logits.dtype)
                out = {"lane_bce": zero, "lane_dice": zero, "lane_total": zero}
                if self.tversky_weight > 0:
                    out["lane_tversky"] = zero
                return out
            logits = logits[has_labels]
            target_mask = target_mask[has_labels]
            if sample_weight is not None:
                sample_weight = sample_weight[has_labels]

        target = target_mask.float().unsqueeze(1)  # [B, 1, H, W]
        bce_per_sample = F.binary_cross_entropy_with_logits(logits, target, reduction="none").mean(dim=(1, 2, 3))

        prob = logits.sigmoid()
        inter = (prob * target).sum(dim=(1, 2, 3))
        union = prob.sum(dim=(1, 2, 3)) + target.sum(dim=(1, 2, 3))
        dice_per_sample = 1.0 - (2 * inter + 1.0) / (union + 1.0)

        tversky_per_sample = None
        if self.tversky_weight > 0:
            fp = (prob * (1 - target)).sum(dim=(1, 2, 3))
            fn = ((1 - prob) * target).sum(dim=(1, 2, 3))
            tversky_index = (inter + 1.0) / (inter + self.tversky_alpha * fp + self.tversky_beta * fn + 1.0)
            tversky_per_sample = (1.0 - tversky_index) ** self.tversky_gamma

        if sample_weight is not None:
            w = sample_weight / sample_weight.mean().clamp(min=1e-8)
            bce = (bce_per_sample * w).mean()
            dice = (dice_per_sample * w).mean()
            tversky = (tversky_per_sample * w).mean() if tversky_per_sample is not None else None
        else:
            bce = bce_per_sample.mean()
            dice = dice_per_sample.mean()
            tversky = tversky_per_sample.mean() if tversky_per_sample is not None else None

        total = self.bce_weight * bce + self.dice_weight * dice
        out = {"lane_bce": bce, "lane_dice": dice}
        if tversky is not None:
            total = total + self.tversky_weight * tversky
            out["lane_tversky"] = tversky
        out["lane_total"] = total
        return out


def _safe_norm(x: torch.Tensor, dim: int, eps: float = 1e-8) -> torch.Tensor:
    """torch.norm()'s backward is NaN at an exactly-zero input vector -- a real,
    not theoretical, risk for DiscriminativeEmbeddingLoss below: a single-pixel
    instance has (pix - mu) == 0 exactly, and the regularization term pulls
    every instance mean toward the origin as training converges, so mean
    vectors approach (but rarely land exactly on) zero. sqrt(sum(x^2) + eps)
    is finite and has a finite gradient everywhere, including at x == 0."""
    return torch.sqrt((x ** 2).sum(dim=dim) + eps)


class DiscriminativeEmbeddingLoss(nn.Module):
    """De Brabandere et al. 2017 ("Semantic Instance Segmentation with a
    Discriminative Loss Function") variance + distance + regularization terms,
    training LaneSegHead's optional embedding branch (see its docstring) to
    separate BDD100K's real per-lane-object ground truth into distinct
    clusters in embedding space, without ever predicting a fixed number of
    lanes.

    Variance term: pulls every foreground pixel's embedding toward its own
    instance's mean, up to a margin delta_v (pixels already within delta_v of
    their mean contribute zero -- this is about tightening loose clusters, not
    collapsing them to a point). Distance term: pushes different instances'
    MEAN embeddings apart, up to a margin 2*delta_d (already-separated means
    contribute zero). Regularization term: a small pull of every mean toward
    the origin, bounding embedding magnitude so the learned space doesn't
    drift unboundedly.

    delta_v=0.5, delta_d=1.5: the paper's own defaults (delta_d=3*delta_v
    leaves a real margin -- two instances with radius<=delta_v and centers
    >=2*delta_d=3.0 apart have their boundaries >=2.0 apart at zero loss).
    embedding_dim=8 (not LaneNet's typical 2-4, which was tuned for CULane's
    ~4 ego-adjacent lanes): BDD100K's ground truth annotates every visible
    lane marking/curb across the full road width (confirmed this session:
    average 7.57 separate lane objects/image, up to ~15-17) and needs more
    usable embedding-space volume to keep that many cluster means mutually
    >=2*delta_d apart under the regularization term's pull toward the origin.

    Computed per-image (a Python loop over instances, not a padded/vectorized
    batch op) since the instance count C varies 0-~17 per image -- negligible
    cost next to the DINOv2 backbone's own forward/backward, not worth a
    padded rewrite for a first trial."""

    def __init__(self, delta_v: float = 0.5, delta_d: float = 1.5,
                 var_weight: float = 1.0, dist_weight: float = 1.0,
                 reg_weight: float = 0.001):
        super().__init__()
        self.delta_v = delta_v
        self.delta_d = delta_d
        self.var_weight = var_weight
        self.dist_weight = dist_weight
        self.reg_weight = reg_weight

    def forward(self, embeddings: torch.Tensor, instance_mask: torch.Tensor,
                has_labels: torch.Tensor = None) -> dict:
        """embeddings: [B, D, H, W] raw (no activation). instance_mask: [B, H, W]
        long, 0=background, 1..C=instance id (datasets/base.py's
        _rasterize_lane_instance_mask). has_labels: optional [B] bool, same
        convention as LaneSegLoss -- samples with no real lane annotation
        (e.g. DAWN) are excluded entirely rather than trained against an
        all-background instance map."""
        B = embeddings.shape[0]
        if has_labels is None:
            has_labels = torch.ones(B, dtype=torch.bool, device=embeddings.device)

        var_terms, dist_terms, reg_terms = [], [], []
        for b in range(B):
            if not bool(has_labels[b]):
                continue
            emb_b, inst_b = embeddings[b], instance_mask[b]
            ids = torch.unique(inst_b)
            ids = ids[ids > 0]
            C = ids.numel()
            if C == 0:
                continue  # a real zero-lane-instance sample -- nothing to separate, not an error

            means = []
            var_b = emb_b.new_zeros(())
            for cid in ids:
                pix = emb_b[:, inst_b == cid].T  # [N_c, D]
                mu = pix.mean(dim=0)
                means.append(mu)
                var_b = var_b + F.relu(_safe_norm(pix - mu, dim=1) - self.delta_v).pow(2).mean()
            var_terms.append(var_b / C)

            means = torch.stack(means, dim=0)  # [C, D]
            reg_terms.append(_safe_norm(means, dim=1).mean())

            if C > 1:
                diff = means.unsqueeze(0) - means.unsqueeze(1)  # [C, C, D]
                pair_dist = _safe_norm(diff, dim=2)  # [C, C]
                off_diag = ~torch.eye(C, dtype=torch.bool, device=means.device)
                dist_terms.append(F.relu(2 * self.delta_d - pair_dist[off_diag]).pow(2).mean())

        if not var_terms:
            # culane-mix: fp32-safe zero, same rationale as LaneSegLoss above.
            zero = (embeddings.float().sum() * 0.0).to(embeddings.dtype)
            return {"embed_var": zero, "embed_dist": zero, "embed_reg": zero, "embed_total": zero}

        var = torch.stack(var_terms).mean()
        reg = torch.stack(reg_terms).mean()
        dist = (torch.stack(dist_terms).mean() if dist_terms
                else (embeddings.float().sum() * 0.0).to(embeddings.dtype))
        total = self.var_weight * var + self.dist_weight * dist + self.reg_weight * reg
        return {"embed_var": var, "embed_dist": dist, "embed_reg": reg, "embed_total": total}
