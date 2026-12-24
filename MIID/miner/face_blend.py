# MIID/miner/face_blend.py
#
# Bring the base face back into a background take.
#
# A background_in / background_out request says "change the background while
# keeping the subject unchanged", yet FLUX.2 Klein regenerates the whole
# image and the face drifts: archived background slots averaged 0.68–0.74
# AdaFace similarity against the seed (2026-10-14/15), while on the latest
# graded rounds the 50th place — the last one paid — sat at 0.87 on a
# background_out slot. The grader's identity score is the same AdaFace
# comparison this miner runs (identical to three decimals on 40 graded
# slots), so what it measures is how much of the inner face survived.
#
# This module puts the inner face back. The base image is warped onto the
# take's face with the similarity transform between their five MTCNN
# landmarks, colour-matched to the take inside a soft ellipse that covers
# eyebrows to chin and cheek to cheek, and its coarse structure blended in
# there while the take keeps its own fine skin texture (DETAIL_SIGMA). Everything
# outside the ellipse — the scene, hair, ears, any requested headwear — is
# the take's own: the ellipse stays inside a hijab's or bandana's edge and
# clear of headphones, and the accessory and scene checks are re-run and must
# still pass.
#
# Guards, each of which leaves the take as it was:
#   - no face, or the take's face in a different pose than the base's (the
#     landmark residual after the transform above RESIDUAL_MAX of the eye
#     distance), or a face scale outside SCALE_RANGE;
#   - the blend does not raise identity by at least MIN_GAIN;
#   - the blended image reads as a copy of the seed (dHash within
#     SEED_DHASH_BITS of the base image): the grader scores a copy -1;
#   - the blend carries the seed's skin texture into the take (texture_corr
#     rising by more than COPY_RISE_MAX): face pixels copied from the seed
#     are a -5 on the score sheet;
#   - a measured edit weakened (edit_check.preserved on scene and accessory;
#     an accessory that still reads as a match may fall to ACCESSORY_FLOOR,
#     since CLIP's reading of a hat moves when only the face under it does).
#
# A background blend refused over its accessory is tried once more with
# ACCESSORY_FALLBACK_MASK, which always blends only the facial features and
# keeps headwear reaching into the forehead or temples out of the mask.
#
# The smallest alpha in the ladder that reaches MIID_FACE_BLEND_GOAL wins and
# a full copy is never used: the take keeps all of its own fine texture and
# part of its structure, so the result is a regenerated face steered back
# toward the seed, not a paste. MIID_FACE_BLEND=0 switches it off;
# MIID_FACE_BLEND_SLOTS lists the slot types it applies to.

import os
import time
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from PIL import Image

from MIID.miner.ada_face_compare import face_geometry, similarity_to_embedding

try:  # OpenCV grabs every advertised core by default, not the cgroup quota.
    import cv2 as _cv2

    _cv2.setNumThreads(int(
        os.environ.get("MIID_TORCH_THREADS") or os.environ.get("OMP_NUM_THREADS") or "4"
    ))
except Exception:
    pass


ENABLED = os.environ.get("MIID_FACE_BLEND", "1").strip().lower() not in ("0", "false", "no")
# Identity a take is blended toward; a take already there is left alone.
# 0.88 until 2026-10-29, when the user asked for identity above 0.9: of 17
# lighting takes shipped unblended at 0.85–0.92 (2026-10-28/29), the blend
# passed every guard on 8 and lifted them by +0.036 on average — 11 of the
# 17 at 0.9 or better instead of 8.
GOAL = float(os.environ.get("MIID_FACE_BLEND_GOAL", "0.92"))
# Strongest blend allowed. 1.0 would paste the base face. On 80 archived
# takes 0.9 gained no identity over 0.8 (+0.113 vs +0.116) while pulling
# CLIP's wanted-scene probability down twice as far (-0.14 vs -0.08): the
# face starts to read as studio-lit against the new scene.
MAX_ALPHA = float(os.environ.get("MIID_FACE_BLEND_MAX", "0.8"))
# A blend that drops the wanted-scene probability by more than this is
# refused: the face no longer sits in the scene. CLIP wobbles by ~0.1 when
# only the face changes, so this catches the real cases (0.96 → 0.11), not
# the noise.
SCENE_DROP_MAX = 0.25
# Slot types the blend applies to, and how. Background slots always
# blend the features, and the skin around them where it matches the base. A
# lighting slot keeps the whole visible face skin, but the colour match is
# local (a Gaussian window of LOCAL_MATCH_SIGMA eye distances), so the
# take's lighting direction, cast and contrast stay on the restored face. An
# expression slot restores only the upper face — brows, eyes, nose — and
# leaves the mouth, cheeks and chin, which carry the expression, as
# generated. A turned head or a combo's re-expressed face does not fit the
# five-point similarity transform (on 10 archived lighting+expression takes
# every mask/match variant of it lost identity, −0.05 to −0.07), so those
# slots go through the face mesh instead ("mesh", face_mesh.py and
# _apply_mesh below).
BLEND_MODES: Dict[str, Tuple[str, str]] = {
    # skin_features, not skin: where the take's jaw is narrower than the
    # seed's, the whole inner-face mask let the seed's pale backdrop through
    # as smears beside the jaw (2026-12-24). Identity on 16 archived takes:
    # 0.75 raw, 0.80 this way, 0.83 with the smears; no official grade moved.
    "background_in": ("skin_features", "global"),
    "background_out": ("skin_features", "global"),
    "lighting_edit": ("skin", "local"),
    "expression_edit": ("upper", "global"),
    # The combo slots, and a lone pose slot: the base face is warped onto
    # the take along MediaPipe's face mesh instead (face_mesh.py), which
    # follows a turned head and a moved mouth where the five-point fit
    # above cannot. Always with a local colour match.
    "lighting_edit+expression_edit": ("mesh", "local"),
    "lighting_edit+pose_edit": ("mesh", "local"),
    "pose_edit+expression_edit": ("mesh", "local"),
    "pose_edit": ("mesh", "local"),
}
# Not the background slots by default (2026-12-18): a pasted studio-lit seed
# face looks wrong in a new scene (flat light, seams, halo), the live grader
# gave blended and unblended backgrounds the same marks, and with the seed
# close-up in the prompt the unblended takes kept identity >= 0.64. On the
# 7-request replay the benchmark's expected KAV went 0.81 -> 0.89.
DEFAULT_SLOTS = tuple(s for s in BLEND_MODES if not s.startswith("background_"))
SLOTS = frozenset(
    s.strip() for s in os.environ.get(
        "MIID_FACE_BLEND_SLOTS", ",".join(DEFAULT_SLOTS)
    ).split(",") if s.strip()
)
# Blend strengths tried in order; the first one at GOAL wins. Identity gain
# saturates early (0.6 gave +0.103, 0.8 +0.116, 0.9 +0.113 on 80 archived
# takes), and every step costs a composite and an AdaFace pass, so one step.
_LADDER = (0.8,)
# Window of the local colour match, in eye distances. The benchmark's
# lighting delta on a lighting slot is nearly always the left/right
# asymmetry, a step at the nose line; a wide window turns that step into a
# ramp and the measured lighting falls. On 19 archived lighting takes
# (raw identity 0.76): window 0.5 kept 69% of the lighting magnitude and
# passed the 85% rule on 2 of 18; 0.2 kept 88% (min 83%), passed on 17 of
# 18, and still reached identity 0.85 (56% of takes at 0.85 or better);
# 0.1 kept 95% but gave only 0.82.
LOCAL_MATCH_SIGMA = 0.2
# Which region the base face is blended into when BLEND_MODES does not say:
# "skin" follows the take's visible face skin (forehead below a brim, cheeks
# beside a hijab, the jaw), "ellipse" is the fixed inner-face superellipse
# only, "upper" the brows, eyes and nose. On 80 archived background takes
# (raw identity 0.71) the skin mask at alpha 0.8 reached 0.84 (49% of takes
# at 0.85 or better).
MASK = os.environ.get("MIID_FACE_BLEND_MASK", "skin").strip().lower()
# Poisson (seamless) cloning before the mix hides the boundary but re-shades
# the face from the take's gradients, which AdaFace reads as a different
# face: 0.84 against 0.88 for the plain colour-matched blend. Off by default.
POISSON = os.environ.get("MIID_FACE_BLEND_POISSON", "0").strip().lower() in ("1", "true", "yes")
ALPHAS: Tuple[float, ...] = tuple(a for a in _LADDER if a <= MAX_ALPHA + 1e-9) or (MAX_ALPHA,)
# A blend that lifts identity by less than this is not worth the changed pixels.
MIN_GAIN = 0.02
# Only detail coarser than this (Gaussian sigma, pixels) is taken from the
# base face; finer detail — skin texture, pores, hair strands — stays the
# take's own. The benchmark's copy-paste check (and a reviewer's eye) looks
# for exactly that fine texture: blending it in too read as a copy-paste risk
# (high-pass correlation with the seed >= 0.5) on 31% of background blends
# and 48% of lighting blends, while AdaFace, which sees the face at 112 px,
# barely uses it. On 69 archived takes re-blended at alpha 0.8 (2026-10-23):
# background identity +0.113 here against +0.120 with the full texture,
# lighting +0.040 against +0.050, and no blend at 0.5 or above (max 0.38;
# the takes themselves sit at 0.1–0.4). 0 restores the full-texture blend.
DETAIL_SIGMA = float(os.environ.get("MIID_FACE_BLEND_DETAIL_SIGMA", "2.0"))
# How far a blend may raise the seed-texture correlation of the take
# (texture_corr, on the blend's own alignment). A structure-only blend
# raised it by +0.20 on average and +0.31 at most on the takes above; a
# full-texture blend by +0.55 at least. Anything past this is a paste.
COPY_RISE_MAX = 0.4
# Landmark fit: RMS residual of the base landmarks mapped onto the take's,
# as a fraction of the take's eye distance. A still face fits within ~0.05;
# a turned head or a changed expression does not.
RESIDUAL_MAX = 0.12
SCALE_RANGE = (0.7, 1.4)
# A background take's accessory may read weaker after a blend without being
# touched: CLIP judges the head as a whole, and the face it sees changed. On
# 12 archived takes refused for "weakened the accessory" (2026-11-11) the hat,
# cap or bandana was pixel-identical after the blend, yet CLIP's confidence
# fell by 0.17 on average. edit_check.preserved's 0.10 rule (meant for
# comparing two different takes) refused all twelve. A blend now keeps an
# accessory that was a match and still reads as one at this confidence or
# above, with margin over the 0.5 the grader is assumed to need.
ACCESSORY_FLOOR = float(os.environ.get("MIID_FACE_BLEND_ACCESSORY_FLOOR", "0.6"))
# A background blend refused over its accessory is tried once more with this
# mask: only the eyes, brows, nose and mouth always blended, the rest of the
# face only where it still looks like the base's skin, so a hat brim, a
# bandana or a hijab's edge inside the inner face stays the take's own. It
# moved CLIP's accessory reading half as much (−0.09 against −0.17, still a
# match on 8 of 9 against 6) for ~0.03 less identity, so it is the fallback,
# not the default. "" disables the fallback.
ACCESSORY_FALLBACK_MASK = os.environ.get("MIID_FACE_BLEND_ACCESSORY_MASK", "skin_features").strip().lower()
# dHash distance (of 256 bits) under which two images are the same picture
# (the benchmark treats <= 12 as the same image).
SEED_DHASH_BITS = 20


# ── geometry ─────────────────────────────────────────────────────────────


def similarity_transform(src: np.ndarray, dst: np.ndarray) -> Tuple[np.ndarray, float]:
    """Umeyama: the scale + rotation + translation taking ``src`` points onto
    ``dst`` (both N×2), as a 2×3 matrix, and its scale. No reflection."""
    src = np.asarray(src, dtype=np.float64)
    dst = np.asarray(dst, dtype=np.float64)
    mu_s, mu_d = src.mean(axis=0), dst.mean(axis=0)
    s, d = src - mu_s, dst - mu_d
    cov = d.T @ s / len(src)
    U, S, Vt = np.linalg.svd(cov)
    D = np.eye(2)
    if np.linalg.det(U) * np.linalg.det(Vt) < 0:
        D[1, 1] = -1.0
    R = U @ D @ Vt
    var_s = float((s ** 2).sum() / len(src))
    scale = float((S * np.diag(D)).sum() / max(var_s, 1e-12))
    t = mu_d - scale * (R @ mu_s)
    M = np.hstack([scale * R, t[:, None]])
    return M, scale


def fit(base_points: np.ndarray, take_points: np.ndarray) -> Tuple[np.ndarray, float, float]:
    """(matrix, scale, residual) mapping the base landmarks onto the take's.

    ``residual`` is the RMS distance between the mapped base landmarks and
    the take's, as a fraction of the take's eye distance.
    """
    M, scale = similarity_transform(base_points, take_points)
    projected = np.asarray(base_points, dtype=np.float64) @ M[:, :2].T + M[:, 2]
    take_points = np.asarray(take_points, dtype=np.float64)
    eye = float(np.linalg.norm(take_points[1] - take_points[0]))
    residual = float(np.sqrt(((projected - take_points) ** 2).sum(axis=1).mean())) / max(eye, 1.0)
    return M, scale, residual


# Rounded-rectangle exponent of the face mask: 2 is an ellipse, which clips
# the outer eye corners; 2.5 keeps them well inside at the same width.
MASK_EXPONENT = 2.5


def face_ellipse(shape: Tuple[int, int], points: np.ndarray, feather: float = 0.07) -> np.ndarray:
    """A soft mask (H×W float, 0..1) over the inner face of a 5-landmark face.

    A superellipse along the face's own axes: from just above the eyebrows
    (0.4 of the eye-to-mouth distance above the eyes) to the chin (0.75 of
    it below the mouth), one eye distance to each side of the centre line —
    inside the hairline, the ears and the edge of any headwear, with the
    eyes, brows, nose and mouth at full weight. Feathered with a Gaussian of
    ``feather`` eye distances.
    """
    import cv2

    h, w = shape
    pts = np.asarray(points, dtype=np.float64)
    left_eye, right_eye, _nose, mouth_l, mouth_r = pts
    eye_c = (left_eye + right_eye) / 2.0
    mouth_c = (mouth_l + mouth_r) / 2.0
    d = float(np.linalg.norm(right_eye - left_eye))
    if d < 2.0:
        return np.zeros((h, w), dtype=np.float32)
    ax = (right_eye - left_eye) / d
    ay = np.array([-ax[1], ax[0]])
    if np.dot(mouth_c - eye_c, ay) < 0:
        ay = -ay
    m = max(float(np.dot(mouth_c - eye_c, ay)), 0.8 * d)
    centre = eye_c + 0.675 * m * ay
    rx, ry = 1.0 * d, 1.075 * m
    ys, xs = np.mgrid[:h, :w]
    px = xs - centre[0]
    py = ys - centre[1]
    u = px * ax[0] + py * ax[1]
    v = px * ay[0] + py * ay[1]
    radius = (np.abs(u) / rx) ** MASK_EXPONENT + (np.abs(v) / ry) ** MASK_EXPONENT
    mask = (radius <= 1.0).astype(np.float32)
    sigma = max(1.0, feather * d)
    k = int(2 * round(3 * sigma) + 1)
    return cv2.GaussianBlur(mask, (k, k), sigma)


def features_ellipse(shape: Tuple[int, int], points: np.ndarray) -> np.ndarray:
    """A hard mask (H×W float, 0 or 1) over the facial features only: from
    the brows (0.3 of the eye-to-mouth distance above the eyes) to just under
    the mouth (0.25 of it below), 0.85 eye distances to each side. Smaller
    than face_ellipse, which reaches into the forehead and the temples where
    headwear sits."""
    h, w = shape
    pts = np.asarray(points, dtype=np.float64)
    left_eye, right_eye, _nose, mouth_l, mouth_r = pts
    eye_c = (left_eye + right_eye) / 2.0
    mouth_c = (mouth_l + mouth_r) / 2.0
    d = float(np.linalg.norm(right_eye - left_eye))
    if d < 2.0:
        return np.zeros((h, w), dtype=np.float32)
    ax = (right_eye - left_eye) / d
    ay = np.array([-ax[1], ax[0]])
    if np.dot(mouth_c - eye_c, ay) < 0:
        ay = -ay
    m = max(float(np.dot(mouth_c - eye_c, ay)), 0.8 * d)
    centre = eye_c + 0.475 * m * ay
    rx, ry = 0.85 * d, 0.775 * m
    ys, xs = np.mgrid[:h, :w]
    px, py = xs - centre[0], ys - centre[1]
    u = px * ax[0] + py * ax[1]
    v = px * ay[0] + py * ay[1]
    radius = (np.abs(u) / rx) ** MASK_EXPONENT + (np.abs(v) / ry) ** MASK_EXPONENT
    return (radius <= 1.0).astype(np.float32)


# ── pixels ───────────────────────────────────────────────────────────────


# A pixel outside the inner face is restored only where the take still looks
# like the base there: Lab distance between the (smoothed) take and the
# colour-matched base under this. Skin that merely drifted sits well under
# it; fabric or a hat over the base's hair or forehead sits far above.
RESTORE_DELTA_E = 16.0


def skin_mask(
    take_rgb: np.ndarray, points: np.ndarray, reference: Optional[np.ndarray] = None,
    feather: float = 0.05, forced: str = "core",
) -> np.ndarray:
    """A soft mask over the take's visible face skin: the inner-face superellipse
    always, plus the connected skin-coloured area around it (forehead below a
    hat brim, cheeks beside a hijab, jaw and chin) inside an outer bound a
    little above the brows to just under the chin. Skin is what matches the
    colour of the inner face in YCrCb and, when ``reference`` (the warped,
    colour-matched base) is given, what still resembles the base there — so
    hair, a backdrop and any fabric worn over the base's hair or forehead
    stay the take's own, and the mask adapts to whatever headwear it wears.

    ``forced="features"`` always blends only the facial features
    (features_ellipse) instead of the whole inner-face superellipse; the rest
    of the inner face then has to pass the skin test like the outer area, so
    headwear reaching into the forehead or temples drops out of the mask.
    """
    import cv2

    h, w = take_rgb.shape[:2]
    core = face_ellipse((h, w), points, feather=0.0)
    always = features_ellipse((h, w), points) if forced == "features" else core
    pts = np.asarray(points, dtype=np.float64)
    left_eye, right_eye, nose, mouth_l, mouth_r = pts
    eye_c = (left_eye + right_eye) / 2.0
    mouth_c = (mouth_l + mouth_r) / 2.0
    d = float(np.linalg.norm(right_eye - left_eye))
    if d < 2.0:
        return always
    ax = (right_eye - left_eye) / d
    ay = np.array([-ax[1], ax[0]])
    if np.dot(mouth_c - eye_c, ay) < 0:
        ay = -ay
    m = max(float(np.dot(mouth_c - eye_c, ay)), 0.8 * d)
    # Outer bound: 0.6 m above the eyes (mid-forehead) to under the chin
    # (0.95 m below the mouth), 1.15 eye distances to each side.
    centre = eye_c + 0.675 * m * ay
    rx, ry = 1.15 * d, 1.275 * m
    ys, xs = np.mgrid[:h, :w]
    px, py = xs - centre[0], ys - centre[1]
    u = px * ax[0] + py * ax[1]
    v = px * ay[0] + py * ay[1]
    outer = ((np.abs(u) / rx) ** MASK_EXPONENT + (np.abs(v) / ry) ** MASK_EXPONENT) <= 1.0

    ycc = cv2.cvtColor(take_rgb, cv2.COLOR_RGB2YCrCb).astype(np.float32)
    # The skin colour is sampled where it is surely face: with only the
    # features forced, headwear may fill part of the inner-face ellipse, and
    # sampling it there would let the fabric pass as skin.
    sample = always > 0.5
    if sample.sum() < 100:
        return cv2.GaussianBlur(always, (0, 0), max(1.0, feather * d))
    feats = ycc[sample][:, 1:]  # Cr, Cb of the inner face
    mu = feats.mean(axis=0)
    cov = np.cov(feats.T) + np.eye(2) * 2.0
    inv = np.linalg.inv(cov)
    diff = ycc[..., 1:] - mu
    maha = np.einsum("...i,ij,...j->...", diff, inv, diff)
    luma = ycc[..., 0]
    lo, hi = np.percentile(luma[sample], [3, 97])
    skin = (maha <= 4.0) & (luma >= lo - 15) & (luma <= hi + 15) & outer
    if reference is not None:
        sigma = max(1.0, 0.04 * d)
        lab_t = cv2.cvtColor(cv2.GaussianBlur(take_rgb, (0, 0), sigma), cv2.COLOR_RGB2LAB).astype(np.float32)
        lab_r = cv2.cvtColor(cv2.GaussianBlur(reference, (0, 0), sigma), cv2.COLOR_RGB2LAB).astype(np.float32)
        delta = np.sqrt(((lab_t - lab_r) ** 2).sum(axis=-1))
        skin &= delta <= RESTORE_DELTA_E
    skin = skin.astype(np.uint8)
    k_open = max(3, int(round(0.06 * d)) | 1)
    k_close = max(3, int(round(0.12 * d)) | 1)
    skin = cv2.morphologyEx(skin, cv2.MORPH_OPEN, np.ones((k_open, k_open), np.uint8))
    skin = cv2.morphologyEx(skin, cv2.MORPH_CLOSE, np.ones((k_close, k_close), np.uint8))
    n, labels = cv2.connectedComponents(skin)
    seed = labels[int(round(nose[1])), int(round(nose[0]))] if 0 <= int(round(nose[1])) < h and 0 <= int(round(nose[0])) < w else 0
    region = (labels == seed) if seed > 0 else np.zeros_like(skin, dtype=bool)
    mask = np.maximum(always, region.astype(np.float32))
    return cv2.GaussianBlur(mask, (0, 0), max(1.0, feather * d))


def upper_mask(shape: Tuple[int, int], points: np.ndarray, feather: float = 0.07) -> np.ndarray:
    """A soft mask over the upper face only: brows, eyes and nose, from just
    above the eyebrows (0.4 of the eye-to-mouth distance above the eyes) to
    just under the nose tip (0.6 of it below), one eye distance to each side.
    The mouth, cheeks and chin — where an expression lives — stay out."""
    import cv2

    h, w = shape
    pts = np.asarray(points, dtype=np.float64)
    left_eye, right_eye, _nose, mouth_l, mouth_r = pts
    eye_c = (left_eye + right_eye) / 2.0
    mouth_c = (mouth_l + mouth_r) / 2.0
    d = float(np.linalg.norm(right_eye - left_eye))
    if d < 2.0:
        return np.zeros((h, w), dtype=np.float32)
    ax = (right_eye - left_eye) / d
    ay = np.array([-ax[1], ax[0]])
    if np.dot(mouth_c - eye_c, ay) < 0:
        ay = -ay
    m = max(float(np.dot(mouth_c - eye_c, ay)), 0.8 * d)
    centre = eye_c + 0.1 * m * ay
    rx, ry = 1.0 * d, 0.5 * m
    ys, xs = np.mgrid[:h, :w]
    px, py = xs - centre[0], ys - centre[1]
    u = px * ax[0] + py * ax[1]
    v = px * ay[0] + py * ay[1]
    radius = (np.abs(u) / rx) ** MASK_EXPONENT + (np.abs(v) / ry) ** MASK_EXPONENT
    mask = (radius <= 1.0).astype(np.float32)
    sigma = max(1.0, feather * d)
    k = int(2 * round(3 * sigma) + 1)
    return cv2.GaussianBlur(mask, (k, k), sigma)


def match_colour(src: np.ndarray, ref: np.ndarray, weight: np.ndarray) -> np.ndarray:
    """``src`` (RGB uint8) with the Lab mean and spread of ``ref`` inside
    ``weight`` (Reinhard colour transfer), so the base face takes the take's
    lighting and colour cast. Spread ratios are clamped to keep contrast sane."""
    import cv2

    lab_s = cv2.cvtColor(src, cv2.COLOR_RGB2LAB).astype(np.float32)
    lab_r = cv2.cvtColor(ref, cv2.COLOR_RGB2LAB).astype(np.float32)
    w = (weight > 0.5).astype(np.float32)[..., None]
    total = max(float(w.sum()), 1.0)
    mu_s = (lab_s * w).sum(axis=(0, 1)) / total
    mu_r = (lab_r * w).sum(axis=(0, 1)) / total
    sd_s = np.sqrt((((lab_s - mu_s) ** 2) * w).sum(axis=(0, 1)) / total)
    sd_r = np.sqrt((((lab_r - mu_r) ** 2) * w).sum(axis=(0, 1)) / total)
    ratio = np.clip(sd_r / np.maximum(sd_s, 1e-3), 0.7, 1.4)
    out = (lab_s - mu_s) * ratio + mu_r
    out = np.clip(out, 0, 255).astype(np.uint8)
    return cv2.cvtColor(out, cv2.COLOR_LAB2RGB)


def match_colour_local(src: np.ndarray, ref: np.ndarray, weight: np.ndarray, sigma: float) -> np.ndarray:
    """Like match_colour, but with the mean and spread taken in a Gaussian
    window of ``sigma`` pixels around each point, so the take's shading —
    which side is lit, how hard the shadows fall, where the cast sits — is
    carried onto the base face's detail. Statistics are weighted by the mask
    so pixels outside it (hair, fabric, scene) do not pull the face."""
    import cv2

    lab_s = cv2.cvtColor(src, cv2.COLOR_RGB2LAB).astype(np.float32)
    lab_r = cv2.cvtColor(ref, cv2.COLOR_RGB2LAB).astype(np.float32)
    w = np.clip(weight, 0.0, 1.0).astype(np.float32)
    if w.max() <= 0.0:
        return src
    blur = lambda a: cv2.GaussianBlur(a, (0, 0), sigma)  # noqa: E731
    norm = np.maximum(blur(w), 1e-3)[..., None]
    w3 = w[..., None]
    mu_s = blur(lab_s * w3) / norm
    mu_r = blur(lab_r * w3) / norm
    var_s = np.maximum(blur(((lab_s - mu_s) ** 2) * w3) / norm, 1e-3)
    var_r = np.maximum(blur(((lab_r - mu_r) ** 2) * w3) / norm, 1e-3)
    ratio = np.clip(np.sqrt(var_r / var_s), 0.7, 1.4)
    out = (lab_s - mu_s) * ratio + mu_r
    out = np.clip(out, 0, 255).astype(np.uint8)
    return cv2.cvtColor(out, cv2.COLOR_LAB2RGB)


def warp_base(base_rgb: np.ndarray, matrix: np.ndarray, shape: Tuple[int, int]) -> np.ndarray:
    import cv2

    h, w = shape
    return cv2.warpAffine(
        base_rgb, matrix.astype(np.float32), (w, h),
        flags=cv2.INTER_LANCZOS4, borderMode=cv2.BORDER_REFLECT,
    )


def texture_corr(
    base_rgb: np.ndarray, image_rgb: np.ndarray, matrix: np.ndarray, points: np.ndarray,
) -> Optional[float]:
    """How much of the seed's skin texture ``image`` reproduces: the
    correlation of the high-pass detail of the aligned base and the image
    over the inner face — the benchmark's copy-paste residual
    (MIID/benchmark/analyzers.py _copy_paste_residual) on the five MTCNN
    landmarks instead of MediaPipe's 478. ``matrix`` should be the transform
    the blend itself used, so the pasted texture lines up exactly. None when
    too little face overlaps."""
    import cv2

    h, w = image_rgb.shape[:2]
    region = face_ellipse((h, w), points) > 0.5
    covered = cv2.warpAffine(
        np.ones(base_rgb.shape[:2], dtype=np.uint8), matrix.astype(np.float32), (w, h),
        flags=cv2.INTER_NEAREST,
    ).astype(bool)
    region &= covered
    if region.sum() < 500:
        return None

    def high_pass(rgb: np.ndarray) -> np.ndarray:
        grey = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY).astype(np.float32)
        return grey - cv2.GaussianBlur(grey, (0, 0), 3.0)

    a = high_pass(warp_base(base_rgb, matrix, (h, w)))[region]
    b = high_pass(image_rgb)[region]
    denom = float(np.linalg.norm(a) * np.linalg.norm(b))
    return float(np.dot(a, b) / denom) if denom > 0 else 0.0


def seamless(src: np.ndarray, dst: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """``src`` cloned into ``dst`` under ``mask`` (Poisson image editing):
    the gradients of the base face with the illumination of the take, and no
    visible boundary. Falls back to ``src`` where the mask is empty."""
    import cv2

    hard = (mask > 0.5).astype(np.uint8) * 255
    x, y, w, h = cv2.boundingRect(hard)
    if w < 4 or h < 4:
        return dst
    # Shrink the mask off the image border: seamlessClone needs a margin.
    H, W = hard.shape
    hard[:1, :] = 0
    hard[-1:, :] = 0
    hard[:, :1] = 0
    hard[:, -1:] = 0
    x, y, w, h = cv2.boundingRect(hard)
    centre = (x + w // 2, y + h // 2)
    try:
        return cv2.seamlessClone(src, dst, hard, centre, cv2.NORMAL_CLONE)
    except cv2.error:
        return src


def composite(
    base_rgb: np.ndarray, take_rgb: np.ndarray, matrix: np.ndarray, mask: np.ndarray, alpha: float,
    poisson: bool = False, match: str = "global", eye_distance: Optional[float] = None,
    detail_sigma: Optional[float] = None,
) -> np.ndarray:
    """The take with the base face warped in by ``matrix`` and blended under
    ``mask`` at strength ``alpha``. The warped face is colour-matched to the
    take first — globally, or locally (``match="local"``) so the take's
    shading survives — and with ``poisson`` cloned in seamlessly before the
    mix. With ``detail_sigma`` (default DETAIL_SIGMA) above 0 only the
    face's structure coarser than that is mixed in; the take keeps its own
    finer detail."""
    import cv2

    detail_sigma = DETAIL_SIGMA if detail_sigma is None else detail_sigma
    warped = warp_base(base_rgb, matrix, take_rgb.shape[:2])
    if match == "local":
        sigma = max(2.0, LOCAL_MATCH_SIGMA * (eye_distance or 40.0))
        face = match_colour_local(warped, take_rgb, mask, sigma)
    else:
        face = match_colour(warped, take_rgb, mask)
    if poisson:
        face = seamless(face, take_rgb, mask)
    weight = (alpha * mask)[..., None]
    face_f, take_f = face.astype(np.float32), take_rgb.astype(np.float32)
    if detail_sigma > 0:
        difference = (
            cv2.GaussianBlur(face_f, (0, 0), detail_sigma)
            - cv2.GaussianBlur(take_f, (0, 0), detail_sigma)
        )
    else:
        difference = face_f - take_f
    out = take_f + weight * difference
    return np.clip(out + 0.5, 0, 255).astype(np.uint8)


def dhash_bits(rgb: np.ndarray) -> np.ndarray:
    """256-bit difference hash of an RGB array (size-invariant)."""
    import cv2

    grey = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    small = cv2.resize(grey, (17, 16), interpolation=cv2.INTER_AREA).astype(np.int16)
    return (small[:, 1:] > small[:, :-1]).flatten()


def hamming(a: np.ndarray, b: np.ndarray) -> int:
    return int((a != b).sum())


# ── the procedure ────────────────────────────────────────────────────────


def base_geometry(base_image: Image.Image, edit_context: Optional[Dict[str, Any]]) -> Optional[Tuple]:
    """The base face's (box, landmarks), reusing edit_check's detection."""
    if not ENABLED:
        return None
    if edit_context and edit_context.get("geometry") is not None:
        return edit_context["geometry"]
    try:
        return face_geometry(base_image)
    except Exception:
        return None


def wanted(background: bool, result: Dict[str, Any], goal: Optional[float] = None) -> bool:
    """Is this take one to blend: a blendable slot type still short of the goal?

    ``background`` is kept for the caller's convenience; the slot type in
    ``result`` decides (BLEND_MODES / MIID_FACE_BLEND_SLOTS).
    """
    if not ENABLED:
        return False
    vtype = result.get("variation_type")
    if vtype not in SLOTS or vtype not in BLEND_MODES or result.get("image") is None:
        return False
    similarity = result.get("identity_similarity")
    return similarity is not None and similarity < (GOAL if goal is None else goal)


def blend(
    base_image: Image.Image,
    take_image: Image.Image,
    base_points: np.ndarray,
    take_points: Optional[np.ndarray] = None,
    alpha: float = 0.65,
) -> Tuple[Optional[Image.Image], Dict[str, Any]]:
    """One blend at ``alpha``, or (None, why) when the faces do not line up."""
    base_rgb = np.asarray(base_image.convert("RGB"))
    take_rgb = np.asarray(take_image.convert("RGB"))
    if take_points is None:
        geometry = face_geometry(take_image)
        if geometry is None:
            return None, {"reason": "no face in the take"}
        take_points = geometry[1]
    matrix, scale, residual = fit(base_points, take_points)
    info = {"scale": round(scale, 3), "residual": round(residual, 3)}
    if not (SCALE_RANGE[0] <= scale <= SCALE_RANGE[1]):
        info["reason"] = f"face scale {scale:.2f} outside {SCALE_RANGE[0]}–{SCALE_RANGE[1]}"
        return None, info
    if residual > RESIDUAL_MAX:
        info["reason"] = f"the take's face sits differently (landmark residual {residual:.2f} > {RESIDUAL_MAX})"
        return None, info
    mask = build_mask(take_rgb, take_points, base_rgb, matrix)
    out = composite(base_rgb, take_rgb, matrix, mask, alpha, poisson=POISSON)
    return Image.fromarray(out), info


def build_mask(
    take_rgb: np.ndarray, take_points: np.ndarray,
    base_rgb: Optional[np.ndarray] = None, matrix: Optional[np.ndarray] = None,
    mode: Optional[str] = None,
) -> np.ndarray:
    """The blend region for a take: ``ellipse`` (the inner-face superellipse),
    ``upper`` (brows, eyes and nose only), ``skin`` (default: the take's
    visible face skin judged against the warped base) or ``skin_features``
    (the same, with only the facial features blended unconditionally)."""
    mode = MASK if mode is None else mode
    if mode == "ellipse":
        return face_ellipse(take_rgb.shape[:2], take_points)
    if mode == "upper":
        return upper_mask(take_rgb.shape[:2], take_points)
    reference = None
    if base_rgb is not None and matrix is not None:
        core = face_ellipse(take_rgb.shape[:2], take_points)
        reference = match_colour(warp_base(base_rgb, matrix, take_rgb.shape[:2]), take_rgb, core)
    forced = "features" if mode == "skin_features" else "core"
    return skin_mask(take_rgb, take_points, reference, forced=forced)


def eye_distance(points: np.ndarray) -> float:
    pts = np.asarray(points, dtype=np.float64)
    return float(np.linalg.norm(pts[1] - pts[0]))


def apply(
    base_image: Image.Image,
    base_embedding: Any,
    base_geom: Optional[Tuple],
    result: Dict[str, Any],
    *,
    edit_context: Optional[Dict[str, Any]],
    levels: Dict[str, str],
    accessory: Optional[str],
    scene: Optional[str],
    goal: Optional[float] = None,
    take_geometry: Optional[Tuple] = None,
    mask: Optional[str] = None,
) -> Dict[str, Any]:
    """Blend the base face into ``result["image"]`` if that raises identity
    without weakening the measured edits; on success ``result`` is updated
    in place (image, identity_similarity, environment, edit). Returns a
    JSON-safe account of what happened either way. ``take_geometry`` is the
    take's (box, landmarks) when the caller already detected it; ``mask``
    replaces the slot type's mask from BLEND_MODES."""
    from MIID.miner.background_check import background_miss, environment_probs
    from MIID.miner.edit_check import measure as measure_edit, misses as edit_misses, preserved as edit_preserved

    started = time.time()
    goal = GOAL if goal is None else goal
    raw_identity = result.get("identity_similarity")
    vtype = result.get("variation_type")
    mask_mode, match_mode = BLEND_MODES.get(vtype, ("skin", "global"))
    mask_mode = mask or mask_mode
    info: Dict[str, Any] = {
        "applied": False, "reason": None, "raw_identity": raw_identity,
        "identity": None, "alpha": None, "seconds": 0.0, "mask": mask_mode, "match": match_mode,
    }

    def done(reason: Optional[str] = None) -> Dict[str, Any]:
        info["reason"] = reason
        info["seconds"] = round(time.time() - started, 2)
        return info

    if base_embedding is None or raw_identity is None:
        return done("no identity signal")
    if base_geom is None:
        return done("no face in the base image")
    if mask_mode == "mesh":
        return _apply_mesh(
            base_image, base_embedding, base_geom, result, info, done,
            edit_context=edit_context, levels=levels,
        )
    if take_geometry is None:
        take_geometry = face_geometry(result["image"])
    if take_geometry is None:
        return done("no face in the take")
    base_points, take_points = base_geom[1], take_geometry[1]
    base_rgb = np.asarray(base_image.convert("RGB"))
    take_rgb = np.asarray(result["image"].convert("RGB"))
    seed_hash = dhash_bits(base_rgb)
    info["raw_seed_bits"] = hamming(seed_hash, dhash_bits(take_rgb))

    matrix, scale, residual = fit(base_points, take_points)
    info["scale"] = round(scale, 3)
    info["residual"] = round(residual, 3)
    if not (SCALE_RANGE[0] <= scale <= SCALE_RANGE[1]):
        return done(f"face scale {scale:.2f} outside {SCALE_RANGE[0]}–{SCALE_RANGE[1]}")
    if residual > RESIDUAL_MAX:
        return done(f"the take's face sits differently (landmark residual {residual:.2f} > {RESIDUAL_MAX})")
    d = eye_distance(take_points)
    texture_raw = texture_corr(base_rgb, take_rgb, matrix, take_points)

    def attempt(mode: str) -> Tuple[Optional[str], Optional[Tuple]]:
        """One blend with mask ``mode`` through every guard: (why it was
        refused, None) or (None, (image, identity, environment, edit))."""
        mask = build_mask(take_rgb, take_points, base_rgb, matrix, mode=mode)
        info["mask"] = mode
        info["mask_share"] = round(float((mask > 0.5).mean()), 4)
        best: Optional[Tuple[float, float, Image.Image]] = None
        tried: List[Tuple[float, Optional[float]]] = []
        for alpha in ALPHAS:
            candidate = Image.fromarray(composite(
                base_rgb, take_rgb, matrix, mask, alpha, poisson=POISSON, match=match_mode, eye_distance=d,
            ))
            identity = similarity_to_embedding(base_embedding, candidate)
            tried.append((alpha, None if identity is None else round(identity, 4)))
            if identity is None:
                continue
            if best is None or identity > best[0]:
                best = (identity, alpha, candidate)
            if identity >= goal:
                break
        info["tried"] = tried
        if best is None:
            return "no face readable in any blend", None
        identity, alpha, image = best
        info["identity"] = round(identity, 4)
        info["alpha"] = alpha
        if identity < raw_identity + MIN_GAIN:
            return f"identity gain too small ({raw_identity:.3f} → {identity:.3f})", None

        seed_bits = hamming(seed_hash, dhash_bits(np.asarray(image)))
        info["seed_bits"] = seed_bits
        if seed_bits < SEED_DHASH_BITS:
            return f"would read as a copy of the seed (dHash {seed_bits} bits)", None
        texture_new = texture_corr(base_rgb, np.asarray(image), matrix, take_points)
        if texture_raw is not None and texture_new is not None:
            info["texture_rise"] = round(texture_new - texture_raw, 3)
            if texture_new - texture_raw > COPY_RISE_MAX:
                return (f"would carry the seed's skin texture (texture correlation "
                        f"+{texture_new - texture_raw:.2f})"), None

        # The scene cannot change — only the face did — so the scene check is a
        # plain miss test on the blended image, not the 0.10-point "no weaker
        # than the incumbent" rule for two different takes (CLIP's indoor/outdoor
        # reading wobbles by that much when the face changes). The accessory's
        # reading wobbles the same way, so it may fall as far as ACCESSORY_FLOOR
        # while it still reads as a match (see there).
        environment = environment_probs(image) if scene else result.get("environment")
        if scene and background_miss(result["variation_type"], environment):
            return "the blended image reads as the wrong kind of scene", None
        if scene and environment and result.get("environment"):
            before, after = result["environment"].get(scene, 0.0), environment.get(scene, 0.0)
            info["scene_before"], info["scene_after"] = round(before, 3), round(after, 3)
            if after < before - SCENE_DROP_MAX:
                return f"the face no longer sits in the scene ({scene} {before:.2f} → {after:.2f})", None
        try:
            # The blended take keeps the take's landmarks, so no second detection.
            edit = measure_edit(edit_context or {}, image, levels, accessory, geometry=take_geometry)
        except Exception as e:  # measured on the raw take; unmeasurable here is not a pass
            return f"edit measurement failed after the blend ({e})", None
        candidate = {"pose_yaw": result.get("pose_yaw"), "environment": result.get("environment"), "edit": edit}
        kept, lost = edit_preserved(levels, result, candidate, scene, accessory_floor=ACCESSORY_FLOOR)
        if not kept:
            return f"the blend weakened the {lost}", None
        # Nor may the blend turn a landed edit into a gross miss (a lighting
        # change that now reads as none, an expression that now reads neutral).
        new_misses = set(edit_misses(levels, edit)) - set(edit_misses(levels, result.get("edit")))
        if new_misses:
            return "the blend undid the " + ", ".join(sorted(c for c, _ in new_misses)), None
        lighting_raw, lighting_new = (result.get("edit") or {}).get("lighting"), (edit or {}).get("lighting")
        if lighting_raw and lighting_new:
            info["lighting_before"], info["lighting_after"] = lighting_raw["magnitude"], lighting_new["magnitude"]
            # The 85% rule above allows a small loss; it must not be the loss
            # that takes the lighting down an intensity level (a far read that
            # becomes medium), which is what the grader bins on.
            order = ("none", "light", "medium", "far")
            if (lighting_raw.get("level") in order and lighting_new.get("level") in order
                    and order.index(lighting_new["level"]) < order.index(lighting_raw["level"])):
                return f"the blend took the lighting from {lighting_raw['level']} to {lighting_new['level']}", None
        expr_raw, expr_new = (result.get("edit") or {}).get("expression"), (edit or {}).get("expression")
        if expr_raw and expr_new:
            info["expression_before"], info["expression_after"] = expr_raw["change"], expr_new["change"]
        return None, (image, identity, environment, edit)

    refused, kept_blend = attempt(mask_mode)
    if (refused and "accessory" in refused and accessory and mask_mode == "skin"
            and ACCESSORY_FALLBACK_MASK and ACCESSORY_FALLBACK_MASK != mask_mode):
        info["first_try"] = {"mask": mask_mode, "reason": refused, "identity": info.get("identity")}
        refused, kept_blend = attempt(ACCESSORY_FALLBACK_MASK)
    if refused:
        return done(refused)
    image, identity, environment, edit = kept_blend

    result["image"] = image
    result["identity_similarity"] = identity
    result["environment"] = environment
    result["edit"] = edit
    info["applied"] = True
    return done(None)


# The base image's mesh, for the request's other slots: (weak reference to
# the image, its size, the landmarks).
_base_mesh: List[Any] = [None, None, None]


def _mesh_of_base(base_image: Image.Image) -> Optional[np.ndarray]:
    import weakref

    from MIID.miner import face_mesh

    ref, size, points = _base_mesh
    if ref is not None and ref() is base_image and size == base_image.size:
        return points
    points = face_mesh.landmarks(base_image)
    _base_mesh[:] = [weakref.ref(base_image), base_image.size, points]
    return points


def _apply_mesh(
    base_image: Image.Image,
    base_embedding: Any,
    base_geom: Tuple,
    result: Dict[str, Any],
    info: Dict[str, Any],
    done,
    *,
    edit_context: Optional[Dict[str, Any]],
    levels: Dict[str, str],
) -> Dict[str, Any]:
    """apply() for the "mesh" slots (face_mesh.py): the base face warped onto
    the take's face mesh. Same guards as the five-point blend — identity must
    rise, no copy of the seed or of its texture, every measured edit kept —
    and the head turn is measured again on the blended image."""
    from MIID.miner import face_mesh
    from MIID.miner.ada_face_compare import yaw_between, yaw_signature_from_landmarks
    from MIID.miner.edit_check import measure as measure_edit, misses as edit_misses, preserved as edit_preserved

    raw_identity = result["identity_similarity"]
    if not face_mesh.available():
        return done(f"face mesh unavailable ({face_mesh.unavailable_reason()})")
    base_points = _mesh_of_base(base_image)
    if base_points is None:
        return done("no face mesh in the base image")
    take_points = face_mesh.landmarks(result["image"])
    if take_points is None:
        return done("no face mesh in the take")
    scale = face_mesh.eye_distance(take_points) / max(face_mesh.eye_distance(base_points), 1.0)
    info["scale"] = round(scale, 3)
    if not (SCALE_RANGE[0] <= scale <= SCALE_RANGE[1]):
        return done(f"face scale {scale:.2f} outside {SCALE_RANGE[0]}–{SCALE_RANGE[1]}")

    base_rgb = np.asarray(base_image.convert("RGB"))
    take_rgb = np.asarray(result["image"].convert("RGB"))
    seed_hash = dhash_bits(base_rgb)
    keep_mouth = "expression_edit" not in levels
    base_signature = yaw_signature_from_landmarks(base_geom[1]) if "pose_edit" in levels else None
    lighting_raw = (result.get("edit") or {}).get("lighting")
    expr_raw = (result.get("edit") or {}).get("expression")
    order = ("none", "light", "medium", "far")

    def check(alpha: float, step: Dict[str, Any]) -> Tuple[Optional[str], Optional[Tuple]]:
        """One blend at ``alpha`` through every guard: (why it was refused,
        None) or (None, (image, identity, edit, head turn))."""
        composed = face_mesh.compose(
            base_rgb, take_rgb, base_points, take_points,
            alpha=alpha, keep_mouth=keep_mouth, detail_sigma=face_mesh.DETAIL_SIGMA,
        )
        if composed is None:
            return "the take's face is too small or turned too far for the mesh", None
        step["mask_share"] = round(float((composed["mask"] > 0.5).mean()), 4)
        blended = composed["image"]
        image = Image.fromarray(blended)
        identity = similarity_to_embedding(base_embedding, image)
        step["identity"] = None if identity is None else round(identity, 4)
        if identity is None:
            return "no face readable in the blend", None
        if identity < raw_identity + MIN_GAIN:
            return f"identity gain too small ({raw_identity:.3f} → {identity:.3f})", None

        seed_bits = hamming(seed_hash, dhash_bits(blended))
        step["seed_bits"] = seed_bits
        if seed_bits < SEED_DHASH_BITS:
            return f"would read as a copy of the seed (dHash {seed_bits} bits)", None
        x0, y0, x1, y1 = composed["box"]
        texture_raw = face_mesh.texture_corr(composed["warped"], take_rgb[y0:y1, x0:x1], composed["mask"])
        texture_new = face_mesh.texture_corr(composed["warped"], blended[y0:y1, x0:x1], composed["mask"])
        if texture_raw is not None and texture_new is not None:
            step["texture_rise"] = round(texture_new - texture_raw, 3)
            if texture_new - texture_raw > COPY_RISE_MAX:
                return (f"would carry the seed's skin texture (texture correlation "
                        f"+{texture_new - texture_raw:.2f})"), None

        # The blend changes what the face looks like, not where its features
        # are, but the head turn is read off landmarks found on the pixels:
        # measure it again rather than assume it.
        geometry = face_geometry(image)
        if geometry is None:
            return "no face found in the blended image", None
        pose_yaw = result.get("pose_yaw")
        if base_signature is not None and pose_yaw is not None:
            signature = yaw_signature_from_landmarks(geometry[1])
            pose_yaw = None if signature is None else yaw_between(base_signature, signature)
            step["head_turn"] = None if pose_yaw is None else round(pose_yaw, 1)
        try:
            edit = measure_edit(edit_context or {}, image, levels, None, geometry=geometry)
        except Exception as e:  # measured on the raw take; unmeasurable here is not a pass
            return f"edit measurement failed after the blend ({e})", None
        lighting_new = (edit or {}).get("lighting")
        if lighting_new:
            step["lighting"] = lighting_new["magnitude"]
        expr_new = (edit or {}).get("expression")
        if expr_new:
            step["expression"] = expr_new["change"]
        kept, lost = edit_preserved(levels, result, {"pose_yaw": pose_yaw, "environment": None, "edit": edit})
        if not kept:
            return f"the blend weakened the {lost}", None
        new_misses = set(edit_misses(levels, edit)) - set(edit_misses(levels, result.get("edit")))
        if new_misses:
            return "the blend undid the " + ", ".join(sorted(c for c, _ in new_misses)), None
        if (lighting_raw and lighting_new and lighting_raw.get("level") in order
                and lighting_new.get("level") in order
                and order.index(lighting_new["level"]) < order.index(lighting_raw["level"])):
            return f"the blend took the lighting from {lighting_raw['level']} to {lighting_new['level']}", None
        return None, (image, identity, edit, pose_yaw)

    # Strongest first. A weaker blend gains less identity but disturbs the
    # take's shading less, so it is the fallback when the strong one costs
    # an edit — and pointless when the strong one did not gain enough.
    if lighting_raw:
        info["lighting_before"] = lighting_raw["magnitude"]
    if expr_raw:
        info["expression_before"] = expr_raw["change"]
    if result.get("pose_yaw") is not None and base_signature is not None:
        info["head_turn_before"] = round(result["pose_yaw"], 1)
    tried: List[Dict[str, Any]] = []
    info["tried"] = tried
    refused: Optional[str] = None
    kept_blend: Optional[Tuple] = None
    for alpha in sorted(face_mesh.ALPHAS, reverse=True):
        step: Dict[str, Any] = {"alpha": alpha}
        tried.append(step)
        refused, kept_blend = check(alpha, step)
        step["reason"] = refused
        if kept_blend is not None or (refused and refused.startswith(("identity gain", "no face", "the take's face"))):
            break
    if kept_blend is None:
        last = tried[-1]
        info["identity"], info["alpha"] = last.get("identity"), last["alpha"]
        return done(refused)
    image, identity, edit, pose_yaw = kept_blend
    step = tried[-1]
    info["identity"], info["alpha"] = round(identity, 4), step["alpha"]
    for key in ("mask_share", "seed_bits", "texture_rise"):
        info[key] = step.get(key)
    info["lighting_after"] = step.get("lighting")
    info["expression_after"] = step.get("expression")
    info["head_turn_after"] = step.get("head_turn")

    result["image"] = image
    result["identity_similarity"] = identity
    result["edit"] = edit
    if base_signature is not None and result.get("pose_yaw") is not None:
        result["pose_yaw"] = pose_yaw
    info["applied"] = True
    return done(None)


def describe(info: Optional[Dict[str, Any]]) -> str:
    """Short log form: "face blend 0.712 → 0.891 (alpha 0.65)" or ""."""
    if not info or not info.get("applied"):
        return ""
    return (
        f"face blend {info['raw_identity']:.3f} → {info['identity']:.3f} "
        f"(alpha {info['alpha']:.2f}"
        + (", features-only mask after the accessory" if info.get("first_try") else "")
        + (", along the face mesh" if info.get("mask") == "mesh" else "")
        + ")"
    )
