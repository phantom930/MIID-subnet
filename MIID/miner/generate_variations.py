# The MIT License (MIT)
# Copyright © 2025 YANEZ
# MIID miner: Multi-model image variation generation.

"""
This file makes the miner generate image variations.

What this file does:
1. Keeps a list of image models the miner can use.
2. Uses ``flux_klein``, or the model ``MIID_MODEL`` forces.
3. Loads that model (importing from MIID.miner.models.*).
4. Builds the prompt for each requested variation and generates one attempt
   (``generate_one``); image_generator owns retries and the identity checks.

=============================================================================
Models
=============================================================================

1. ``flux_klein`` (default)
   - Model: ``black-forest-labs/FLUX.2-klein-4B``
   - Why: fastest and lightest, good baseline for GPU-constrained setups.

2. ``pulid``
   - Model: PuLID via Nunchaku (falls back to FLUX.1 Kontext)
   - Why: very high identity fidelity without changing background/lighting.
   - Extra packages: ``pip install nunchaku`` (CUDA required for true PuLID).

3. ``flux_kontext``
   - Model: ``black-forest-labs/FLUX.1-Kontext-dev``
   - Why: best text-guided editing quality with minimal visual drift.
   - Requires ≥24 GB VRAM on GPU.

4. ``qwen``
   - Model: ``Qwen/Qwen-Image-Edit-2511``
   - Why: strong instruction-following image editor from Qwen.
   - Install latest diffusers from source for this model.

=============================================================================
Paid / API model recommendations (not integrated — for future work)
=============================================================================

These models offer excellent quality via paid APIs.  They are not yet
integrated into this file but are recommended for miners who want top-tier
output and are willing to use API credits:

- **Soul**        — high-quality identity-preserving generation
- **Grok Imagination** — xAI's image generation API
- **Seedream**    — ByteDance's SeedreamDiT image model
- **Nonobana**    — advanced image editing model
- **Nonobana2**   — next-gen Nonobana with improved identity preservation

=============================================================================
How model choice works
=============================================================================

1. If ``MIID_MODEL`` names a model above, this file uses that model.
2. Otherwise it uses ``flux_klein``.
3. A model that fails to load falls back to ``flux_klein``.

=============================================================================
How intensity works
=============================================================================

- ``light`` keeps the new image closer to the original.
- ``medium`` makes a balanced edit.
- ``far`` allows a bigger change.

Three of the five slots in a standard round are *combined* ones, where the
validator sends ``"lighting_edit+expression_edit"`` against ``"light+far"``.
Each component is phrased at its own intensity (see ``EDIT_PHRASES``), and the
slot as a whole is driven at its strongest component's bin.

=============================================================================
Simple setup steps
=============================================================================

1. Create a Hugging Face token.
2. Put it in your environment:
   ``export HF_TOKEN="hf_..."``
3. Install the packages for the model you want to use.

Packages for ``flux_klein``:
- ``pip install diffusers transformers accelerate``

Packages for ``pulid``:
- ``pip install diffusers transformers accelerate``
- For true PuLID: ``pip install nunchaku`` (requires CUDA)
- Without nunchaku, falls back to FLUX.1 Kontext automatically.

Packages for ``flux_kontext``:
- ``pip install diffusers transformers accelerate``

Packages for ``qwen``:
- ``pip install git+https://github.com/huggingface/diffusers``
- ``pip install transformers accelerate torchvision``

=============================================================================
Helpful environment variables
=============================================================================

- ``MIID_MODEL``: use another model, for example ``qwen``
- ``FLUX_DEVICE``: choose ``cuda``, ``mps``, or ``cpu``
- ``MIID_INFERENCE_STEPS``: change number of generation steps
- ``MIID_GUIDANCE_SCALE``: change prompt strength
- ``MIID_OUTPUT_WIDTH`` / ``MIID_OUTPUT_HEIGHT``: output size, default the
  1015 x 1350 the validator asks for; set both to 0 to ship raw model output
- ``HF_TOKEN``: Hugging Face access token

Identity targets, retries, polish and the generation budget are
image_generator's (``MIID_IDENTITY_*``, ``MIID_POLISH_ATTEMPTS``,
``MIID_GENERATION_BUDGET_SECONDS``); see docs/miner.md.

=============================================================================
Testing individual models
=============================================================================

Each model can be tested standalone from MIID/miner/models/:
    python MIID/miner/models/flux_klein_model.py [seed_image.png]
    python MIID/miner/models/pulid_model.py [seed_image.png]
    python MIID/miner/models/flux_kontext_model.py [seed_image.png]
    python MIID/miner/models/qwen_model.py [seed_image.png]

This lets you see the output for a given prompt and check if the model works
on your hardware before running the full miner.
"""

import gc
import os
import random
import re
import logging
import time
from typing import Any, Callable, Dict, List, Optional, Tuple

import torch
from PIL import Image

from MIID.miner import variety

logger = logging.getLogger(__name__)

# =============================================================================
# Configuration
# =============================================================================


def _resolve_device() -> str:
    """Prefer GPU when available."""
    explicit = os.environ.get("FLUX_DEVICE", "").strip()
    if explicit:
        return explicit
    if torch.cuda.is_available():
        return "cuda"
    if getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


DEVICE = _resolve_device()

# None means "let each backend use its own default", which is what you want:
# the FLUX.2-klein models are step-distilled and are done in ~8 steps, while
# FLUX.1 Kontext is not and needs ~20. A single global number either wastes
# minutes on the distilled models or starves the others. MIID_INFERENCE_STEPS
# still overrides every backend when an operator sets it.
_STEPS_ENV = os.environ.get("MIID_INFERENCE_STEPS", "").strip()
NUM_INFERENCE_STEPS: Optional[int] = int(_STEPS_ENV) if _STEPS_ENV.isdigit() else None

GUIDANCE_SCALE = float(os.environ.get("MIID_GUIDANCE_SCALE", "3.5"))

DEFAULT_INTENSITY = "medium"

INTENSITY_TO_STRENGTH: Dict[str, float] = {
    "light":  0.35,
    "medium": 0.55,
    "far":    0.75,
}

# Output geometry the validator asks for. IMAGE_VARIATION_REQUIREMENTS (in
# MIID/validator/image_variations.py) is appended to every request's `detail`:
# "Professional passport-style portraits, 3:4 aspect ratio, head-and-shoulders
# composition from chest up. Recommended output resolution: 1015 x 1350 pixels."
# The grading API scores compliance, so producing the model's default square
# frame costs points on every single variation. Set MIID_OUTPUT_WIDTH /
# MIID_OUTPUT_HEIGHT to 0 to disable resizing and ship the raw model output.
TARGET_WIDTH = int(os.environ.get("MIID_OUTPUT_WIDTH", "1015"))
TARGET_HEIGHT = int(os.environ.get("MIID_OUTPUT_HEIGHT", "1350"))

# Steered away from on every generation. The grading API judges photographic
# quality alongside identity, and these are the failure modes a portrait edit
# falls into on its own. Note the FLUX.2 Klein pipelines do not accept a
# negative prompt at all (supported_kwargs drops it), so the framing defence
# below has to hold on its own in the positive prompt.
NEGATIVE_PROMPT = (
    "different person, face swap, distorted or deformed face, asymmetric eyes, "
    "extra fingers, blurry, low resolution, jpeg artifacts, oversaturated, "
    "cartoon, anime, illustration, painting, 3d render, plastic skin, "
    "watermark, text, logo, extreme close-up, selfie crop, cropped head, "
    "shoulders out of frame, multiple people"
)

# Stated first on every generation, never suppressed.
#
# The validator already appends this requirement to each request's `detail`
# ("All images are Professional passport-style portraits, 3:4 aspect ratio,
# head-and-shoulders composition from chest up..."), but it lands at the tail of
# a long instruction string where the model under-weights it — observed result:
# correct background and accessory, but a tight selfie crop, which the grading
# API scored negative. Leading with it, in imperative form and with the failure
# mode named explicitly, is what keeps the frame compliant.
FRAMING_CLAUSE = (
    "Professional passport-style portrait photograph, 3:4 vertical format. "
    "Frame the subject head-and-shoulders from mid-chest up: the whole head "
    "with headroom above it and both shoulders fully inside the frame, subject "
    "centred and facing the camera. Not an extreme close-up, not a selfie crop "
    "— do not fill the frame with the face. Sharp focus, natural skin texture, "
    "even photographic exposure."
)

# The validator's own copy of the requirement, stripped from the edit text so it
# is stated once (above, forcefully) instead of twice (here, weakly).
_REQUIREMENTS_PREFIX = "All images are Professional passport-style portraits"

IDENTITY_CLAUSE = (
    "Keep the identity of the reference person exactly: same facial structure "
    "and proportions, same eyes, nose, mouth and jawline, same skin tone, same "
    "hair, same apparent age and gender. Do not restyle or beautify the face."
)

# A close-up of the seed's face, given to FLUX.2 klein as a second reference
# image next to the seed itself. In the seed (a passport photo, resized by
# the pipeline to at most 1 MP) the face is ~250 px wide; the close-up gives
# the model the same face at several times that, and the prompt says what
# it is. Offline on 2026-11-13 (12 archived combo slots, same prompt and
# seed with and without it): identity of a first attempt 0.633 → 0.678, higher
# on 12 of 12, head turn, lighting and expression measured as strong.
# Generation costs more (the reference tokens): 13.5 s → 21 s per attempt
# with a 1024 px close-up on the A4000.
# image_generator builds it once per request and passes it to every attempt
# (first pass, retries, polish) of the slots listed below.
# MIID_SEED_CLOSEUP is the close-up's side in pixels (0 switches it off);
# MIID_SEED_CLOSEUP_SLOTS lists the slot types that get it. The background
# slots were added on 2026-12-18: on a 7-request replay they lifted raw
# identity enough to ship them unblended (mean 0.77, all >= 0.64).
SEED_CLOSEUP_SIZE = int(os.environ.get("MIID_SEED_CLOSEUP", "1024"))
SEED_CLOSEUP_SLOTS = frozenset(
    s.strip() for s in os.environ.get(
        "MIID_SEED_CLOSEUP_SLOTS",
        "lighting_edit+expression_edit,lighting_edit+pose_edit,pose_edit+expression_edit,"
        "lighting_edit,pose_edit,expression_edit,background_in,background_out",
    ).split(",") if s.strip()
)
# The square cut around the face: SEED_CLOSEUP_SCALE times the face box's
# larger side, centred a little above the box (forehead and hairline in).
SEED_CLOSEUP_SCALE = 1.8
SEED_CLOSEUP_LIFT = 0.12
SEED_CLOSEUP_SUFFIX = (
    " Image 2 is a close-up of the reference person's face: reproduce those exact facial "
    "features (eyes, eyebrows, nose, lips, jawline, face proportions, skin) on the subject."
)


def seed_closeup(base_image: Image.Image, geometry: Optional[Tuple]) -> Optional[Image.Image]:
    """The close-up of the seed's face (see SEED_CLOSEUP_SIZE), or None when
    it is switched off or the face was not found (``geometry`` is
    ada_face_compare.face_geometry's (box, landmarks))."""
    if SEED_CLOSEUP_SIZE <= 0 or not geometry:
        return None
    (x0, y0, x1, y1), _ = geometry
    width, height = base_image.size
    side = min(SEED_CLOSEUP_SCALE * max(x1 - x0, y1 - y0), width, height)
    if side < 32:
        return None
    cx = (x0 + x1) / 2
    cy = (y0 + y1) / 2 - SEED_CLOSEUP_LIFT * (y1 - y0)
    left = int(round(min(max(cx - side / 2, 0), width - side)))
    top = int(round(min(max(cy - side / 2, 0), height - side)))
    crop = base_image.convert("RGB").crop((left, top, left + int(side), top + int(side)))
    return crop.resize((SEED_CLOSEUP_SIZE, SEED_CLOSEUP_SIZE), Image.LANCZOS)


def uses_seed_closeup(req: Any) -> bool:
    """Should this slot's attempts get the seed close-up? FLUX.2 klein only
    (the other backends take a single reference image)."""
    if SEED_CLOSEUP_SIZE <= 0:
        return False
    try:
        model_key = _cached_model_key or _select_model()
    except Exception:  # noqa: BLE001
        return False
    return (
        AVAILABLE_MODELS.get(model_key, {}).get("type") == "flux_klein"
        and canonical_variation_type(req) in SEED_CLOSEUP_SLOTS
    )

# The validator joins a combined slot's components with this, in both `type`
# ("lighting_edit+expression_edit") and `intensity` ("light+far").  See
# COMBINED_VARIATION_SEPARATOR in MIID/validator/image_variations.py.
COMBINED_SEPARATOR = "+"

# Ordering over the intensity bins, so a combined slot can be reduced to the
# single scalar the backends' guidance multiplier expects.
INTENSITY_RANK: Dict[str, int] = {"light": 0, "medium": 1, "far": 2}
_RANK_TO_INTENSITY = {rank: name for name, rank in INTENSITY_RANK.items()}

# The validator appends the accessory to a background slot's `detail` behind
# this marker, in a richer wording than the copy it puts in `description`
# ("Baseball cap or similar sports cap" vs "Add baseball cap").  It is graded
# content, so it is lifted out and stated once, from the better source.
_ACCESSORY_MARKER = "Additionally, include: "

# The validator's religious-covering request is "Religious head covering
# (hijab, turban, kippah, taqiyah, etc.) appropriate to subject". Relayed as
# is, the model reads the first item and draws a hijab on men too — and the
# grading score sheet gives -3 for a covering that does not match the seed's
# gender. That was the largest single loss in the archive (22 of 145
# variations), so the covering is chosen here, from the subject's gender.
_RELIGIOUS_MARKER = "religious head covering"
# Men get a taqiyah only. The grader classifies the accessory with a
# confidence cut-off (score sheet: "background accessory path insufficient
# match" = 0, or -1 without a background), and CLIP-style models read a
# wrapped turban as a bandana: raw CLIP put "bandana" first on 9 of 9 of our
# turbans, and the turban graded -1 by RoundTable21 on 2026-10-07 read 94%
# bandana / 6% religious covering.
#
# Colour and cut vary per request (variety.taqiyah / variety.hijab): one
# white crocheted cap on every man was the same accessory in every round.
RELIGIOUS_COVERINGS: Dict[str, Tuple[Callable[[], str], str]] = {
    "m": (
        variety.taqiyah,
        "{style}: a Muslim prayer cap (taqiyah / kufi) fitted on the crown of "
        "his head, with his ears, jawline and neck left uncovered — not a "
        "headscarf, not a turban",
    ),
    "f": (
        variety.hijab,
        "{style}: a hijab headscarf around her head that covers her hair, ears "
        "and neck while her whole face stays visible",
    ),
}


def subject_gender_from_filename(name: Optional[str]) -> Optional[str]:
    """"m" / "f" from a validator base filename (e.g. ``070f3abdfcf9_m.png``)."""
    if not name:
        return None
    match = re.search(r"_([mf])(?:_[a-z]+)?\.[a-z0-9]+$", name.lower())
    return match.group(1) if match else None


# Since 2026-12 validators send bare base filenames ("195137eabd31.png"), so
# the filename no longer names the gender and the religious covering fell
# back to the generic "matching the subject's gender" text: FLUX then drew a
# taqiyah on women (2 of 12 background slots on 2026-12-18, -3 each on the
# score sheet). CLIP zero-shot on the seed fills the gap, with the same
# prompts the benchmark uses; below GENDER_MIN_CONFIDENCE it stays unknown.
GENDER_PROMPTS = {
    "m": "a portrait photo of a man",
    "f": "a portrait photo of a woman",
}
GENDER_MIN_CONFIDENCE = float(os.environ.get("MIID_GENDER_MIN_CONFIDENCE", "0.8"))


def subject_gender(name: Optional[str], image: Optional[Image.Image] = None) -> Optional[str]:
    """"m" / "f" from the filename, else from CLIP on the seed image, else None."""
    gender = subject_gender_from_filename(name)
    if gender is not None or image is None:
        return gender
    try:
        from MIID.miner import background_check
        probs = background_check.zero_shot(image, GENDER_PROMPTS)
    except Exception as e:  # CLIP is optional; never fail a request over it
        logger.debug(f"Gender check unavailable: {e}")
        return None
    if not probs:
        return None
    best = max(probs, key=probs.get)
    if probs[best] < GENDER_MIN_CONFIDENCE:
        logger.info(f"Seed gender unclear ({probs}); religious covering left generic")
        return None
    logger.info(f"Seed gender from CLIP: {best} ({probs[best]:.2f})")
    return best


# Concrete renderings of the validator's other accessories, keyed by a phrase
# from its `detail` text. The grader scores the accessory by classifier
# confidence, and on 2026-10-07 the muted versions the bare text produced
# failed it: CLIP with the validator's own wording read 7 of 9 snug grey
# beanies and 3 of 12 dark caps as "no head accessory" (< 0.5). Contrast with
# the hair and the item's defining shape are what carry the confidence, so
# the shape stays pinned here while the colour and cut come from variety's
# decks.
ACCESSORY_RENDERINGS: Tuple[Tuple[str, Callable[[], str], str], ...] = (
    # First: the brim-hat text itself says "(not baseball cap)".
    ("brim hat", variety.brim_hat,
     "{style}, a hat with a clearly visible brim all the way round — not a "
     "baseball cap"),
    ("knit hat", variety.knit_hat,
     "{style}, pulled down over the top of the head so it clearly sits above "
     "the hair"),
    ("baseball cap", variety.cap,
     "{style} with a curved visor pointing forward, clearly a sports cap, "
     "with no logo or text"),
    ("bandana", variety.bandana,
     "{style} tied over the top of the head, knotted at the back"),
)


def _resolve_accessory(accessory: str, subject_gender: Optional[str]) -> str:
    """A concrete accessory to draw, gender-appropriate for a religious covering."""
    lowered = accessory.lower()
    if _RELIGIOUS_MARKER not in lowered:
        for phrase, style, rendering in ACCESSORY_RENDERINGS:
            if phrase in lowered:
                return rendering.format(style=style())
        return accessory
    covering = RELIGIOUS_COVERINGS.get(subject_gender or "")
    if not covering:
        return (
            f"{accessory}; choose the covering that matches the subject's own "
            "gender — a hijab only for a woman, a taqiyah prayer cap only for "
            "a man"
        )
    style, rendering = covering
    return rendering.format(style=style())

# One handwritten instruction per (type, intensity) the validator can ask for.
#
# The protocol's own `description` is a *taxonomy entry* ("Modify illumination
# direction, intensity, or color temperature") and `detail` is the actual
# directive ("Subtle brightness or contrast change") — so relaying both, which
# is what merging the two fields does, spends half the prompt restating the
# category in vaguer words that contradict the directive.  On a combined slot
# it also drags the schema tokens in with it: "Combined variation — apply all
# of the following while preserving identity: lighting_edit (light): ...".
#
# The type vocabulary is closed (5 types x 3 bins), so the miner can carry its
# own phrasing and skip the taxonomy entirely.  Anything outside this table
# falls back to the merge — see _get_prompt_from_request.
#
# Pose phrases ask for more rotation than the bin names. FLUX.2 Klein ignores
# guidance_scale (it is step-distilled), so wording is the only lever, and the
# reference image pulls the head back toward frontal: across 145 archived
# variations the measured yaw medians were 4° for "light" (asked ±15°), 19° for
# "medium" (±30°) and 22° for "far" (>45°). Asking past the target lands in it
# — but only about half-way: with "20 / 40 / 70 degrees" (2026-10-13, 100
# slots) the medians were 11° / 21° / 30°, and 13 of 32 light slots turned
# under 7°, which the benchmark bins as no pose change at all. Light and
# medium now ask for roughly twice their target; far stays at 70°, since a
# profile costs identity and its 30° already reads as a clear turn.
# {side} is filled with left/right per generation.
EDIT_PHRASES: Dict[Tuple[str, str], str] = {
    ("pose_edit", "light"): (
        "Rotate the head about 30 degrees to the {side}: the nose points "
        "clearly off-centre, one cheek shows much more than the other and "
        "the far ear disappears, while both eyes stay fully visible. The "
        "head must not face the camera straight on — the turn has to be "
        "obvious at a glance."
    ),
    ("pose_edit", "medium"): (
        "Rotate the head about 50 degrees to the {side} into a strong "
        "three-quarter view: the far cheek recedes, the far ear is hidden, "
        "the nose overlaps the far cheek and the far eye sits close to the "
        "edge of the face."
    ),
    ("pose_edit", "far"): (
        "Rotate the head 70 degrees to the {side} into a near-profile view: "
        "the nose seen in profile against the background, the far eye almost "
        "hidden, the near ear fully visible. Shoulders may stay toward the "
        "camera, but the face points to the side."
    ),
    # Generators brighten the face on their own; "a gentle shift in
    # brightness" on top of that read as a medium change in most rounds, and
    # "softer light" went further: Klein took it as licence to raise the
    # exposure of the whole face — washed-out skin, highlights clipped to
    # white. This pipeline has no negative prompt, so the exposure limit is
    # stated positively and first, and the edit is expressed as colour
    # temperature and shadow, never as brightness. The same guard sits on the
    # medium and far bins: their contrast must come from the shadow side,
    # not from pushing the lit side past white.
    ("lighting_edit", "light"): (
        "Keep the photograph at the same overall brightness as the reference: "
        "skin at its natural tone with full detail, the forehead, nose and "
        "cheeks never washed out or clipped to white, and the background no "
        "brighter than before. Make the lighting change subtle and specific: "
        "shift the light to a slightly warmer colour temperature and let "
        "faint, diffuse shadows form under the chin and along one side of the "
        "nose. The change must read as warmer light, not as a brighter image."
    ),
    # Measured on 2026-10-13 (benchmark lighting magnitude, 71 slots): medium
    # read as light on 19 of 34 and far as light or medium on 22 of 37, with
    # left/right asymmetry the term that decides both. The shadow side is
    # what has to deepen, so both phrases now say how dark it gets.
    ("lighting_edit", "medium"): (
        "Light the subject from one clear directional source on the {side}: "
        "that half of the face is lit and correctly exposed, with skin detail "
        "kept and no highlights clipped to white, while the other half falls "
        "into a distinctly darker shadow down the cheek, nose and jaw — the "
        "two halves of the face must differ in brightness at a glance."
    ),
    ("lighting_edit", "far"): (
        "Light the subject with a single hard off-axis source from the "
        "{side}: the shadow side of the face goes nearly black, with a sharp "
        "edge along the nose and cheek, and the whole image carries a strong "
        "warm or cool colour cast. The contrast comes from the depth of the "
        "shadows, not from overexposure — the lit side keeps its skin detail "
        "and is never blown out to white."
    ),
    # "Faint, barely-there" landed on both sides of light: no change at all
    # on some rounds, a full smile on others. A named, closed-mouth smile is a
    # visible but bounded change.
    ("expression_edit", "light"): (
        "Give the subject a small closed-mouth smile: the corners of the lips "
        "lifted, lips together with no teeth showing, and a relaxed brow."
    ),
    # The validator's medium is "smile" between a slight smile and laughing,
    # and the benchmark grades a smile by what the mouth does: lips apart
    # over the teeth = medium, the upper lip drawn high or the jaw dropped =
    # far. Offering "a serious set to the mouth" as an alternative read as no
    # change — on 2026-10-14 four of eight single expression_edit (medium)
    # slots graded "got light" and two "no variation detected". The "clear,
    # open smile with the teeth showing" that replaced it overshot: 104 of
    # 109 medium requests on 2026-10-22/23 read as a laugh (far), and a
    # graded one came back 3/5. Hence a smile whose mouth only just opens.
    ("expression_edit", "medium"): (
        "Give the subject a natural, relaxed smile with the lips just parted, "
        "so that only the edges of the upper teeth show. The jaw stays "
        "closed and the mouth is not open: clearly more than a closed-mouth "
        "smile, but nowhere near a broad grin or a laugh."
    ),
    ("expression_edit", "far"): (
        "Give the subject a pronounced expression — laughing with the mouth "
        "open, or visibly surprised or concerned, with the eyes and brow fully "
        "engaged."
    ),
    # The base image is a plain studio backdrop, so "keep the same room" kept
    # the blank backdrop — and the grader's background check found no
    # background. Light still has to be a real, if quiet, setting.
    # Backgrounds must read as a real scene to the grader's background check:
    # a white-walled gallery graded -1 ("no background detected") on
    # 2026-10-07, so every level names concrete, visible furniture or scenery
    # and light blur only.
    #
    # {scene} is dealt per request by variety.background — the place, its
    # light, palette and lens — away from the validator's own examples, which
    # these phrases used to name and every default miner draws (see
    # MIID/miner/variety.py for the duplicate flags that followed).
    ("background_in", "light"): (
        "Replace the plain backdrop with a real indoor room close behind the "
        "subject: {scene}. Slightly out of focus but clearly recognisable, "
        "never a blank or white backdrop."
    ),
    ("background_in", "medium"): (
        "Place the subject in a different but plausible indoor setting: "
        "{scene}. Entirely indoors, with the room clearly visible behind them."
    ),
    #
    # Far scenes keep the face as large as the seed's: the grader scores -1
    # "Face not dominant" under a face_ratio of 0.10, which 18% of graded far
    # background_out attempts hit on 2026-11-26/27.
    ("background_in", "far"): (
        "Place the subject in a clearly different indoor setting with its own "
        "interior design and visible depth: {scene}. Colourful and detailed, "
        "not white walls, and fully indoors, with no windows, sky or outdoor "
        "elements anywhere in the frame. The subject stays as large in the "
        "frame as in the reference photo."
    ),
    # Outdoor must read outdoor to the grader's own CLIP check, which scores
    # 0 ("expected outdoor, CLIP classified indoor") on 41% of our graded
    # attempts, 62% of light ones (2026-11-26/27). What it called indoor was
    # a wall, fence, door or stall close behind the subject; what passed
    # showed open sky, water, trees or landscape receding behind them. So
    # every level asks for open sky and depth, light included: a light take
    # the grader reads as medium is still scored in full ("Label close").
    ("background_out", "light"): (
        "Replace the plain backdrop with a real open-air outdoor scene behind "
        "the subject: {scene}. Open sky is visible above and behind them, with "
        "open space between the subject and the scenery. Softly out of focus "
        "but clearly recognisable as outdoors, never a blank backdrop."
    ),
    ("background_out", "medium"): (
        "Place the subject in a different but plausible outdoor setting: "
        "{scene}. The place is clearly visible behind them, open to the sky, "
        "with open space between the subject and the scenery."
    ),
    ("background_out", "far"): (
        "Place the subject in a clearly different outdoor setting with its own "
        "composition and depth: {scene}. The scene recedes into the distance "
        "behind them under open sky. The subject stays as large in the frame "
        "as in the reference photo."
    ),
}

# What a background slot dresses the subject in (variety.clothing). Every
# validator seed wears the same plain grey t-shirt; changing the setting is
# where a change of clothes is plausible, and the owner asks for it there.
CLOTHING_CLAUSE = (
    "The subject wears {garment} in place of the plain top in the reference "
    "photo — plain fabric with no text or logos."
)

# A background slot is graded "Only that variation" — and its grade comment
# listed lighting_edit as also detected on 74 of 76 graded background takes
# (pose_edit on 49) through 2026-12-19, so not one earned that point: the
# scene's light ("warm late-afternoon sun", "tungsten", "accent lighting")
# was being painted onto the face. The face keeps the seed's light, expression
# and head position; the scene's light stays on the scene.
# MIID_BACKGROUND_FACE_LOCK=0 drops the clause.
BACKGROUND_FACE_LOCK = os.environ.get("MIID_BACKGROUND_FACE_LOCK", "1").strip().lower() not in ("0", "false", "no")
BACKGROUND_FACE_CLAUSE = (
    "Only the background and the clothing change. The face is lit exactly "
    "as in the reference photo: the same soft, even, frontal studio light "
    "with neutral white balance — the scene's light stays on the scene "
    "behind and adds no shadows, highlights, rim light or colour cast to the "
    "face. The same neutral expression with the mouth closed, and the same "
    "head position: straight on, level, eyes looking into the camera."
)

# Appended on a retry after image_generator measured the head turn outside
# the requested range. Klein under-rotates far more often than it over-rotates:
# the first rounds on the "70 degrees" wording still landed at 21–34°.
POSE_HINTS: Dict[str, str] = {
    "more": (
        "The previous attempt barely turned the head: turn it clearly further "
        "this time — the change of angle must be obvious at a glance."
    ),
    "less": (
        "The previous attempt turned the head too far: turn it only as far as "
        "the angle described, no further, with both eyes clearly visible."
    ),
}

# Appended on a retry after the background check (MIID/miner/background_check.py)
# or the owner's grader (grade_check.hints) read an attempt's environment as
# the wrong kind of scene; keyed by what the check saw, so the hint names the
# failure the model just produced. The grader called clearly outdoor takes
# indoor when a wall, fence or building front stood close behind the subject
# (2026-11-26/27), so "outdoors" here means open sky and depth.
BACKGROUND_HINTS: Dict[str, str] = {
    "indoor": (
        "The previous attempt's background read as indoors. This time the "
        "scene behind the subject must be unmistakably open-air: a wide view "
        "with plenty of open sky, and trees, water, fields, hills or a distant "
        "skyline receding behind them, with no wall, fence, ceiling or "
        "building front close behind the subject."
    ),
    "outdoor": (
        "The previous attempt placed the subject outdoors. This time the scene "
        "behind the subject must be unmistakably indoors: a room with walls, "
        "interior furniture or shelving and indoor lighting, with no sky, "
        "trees or street anywhere in view."
    ),
}

# Appended on a retry after the owner's grader scored the face too small
# ("Face not dominant", face_ratio under 0.10; see grade_check.hints).
FRAMING_HINTS: Dict[str, str] = {
    "closer": (
        "The previous attempt showed the subject too small in the frame: frame "
        "them head-and-shoulders exactly as in the reference photo, the head "
        "as large in the picture as it is there."
    ),
}

# Appended on a retry after edit_check measured the lighting change outside
# the requested level's range (edit_check.LIGHT_TARGETS): "more" when it
# fell short, "less" when a light request came out stronger, "moderate" when
# a medium one did (71% of medium requests read far on 2026-10-22/23). The
# exposure guard of the lighting phrases still applies: more contrast comes
# from the shadow side, never from a brighter lit side.
LIGHT_HINTS: Dict[str, str] = {
    "more": (
        "The previous attempt's lighting change was too weak to notice: this "
        "time the change must be obvious at a glance — a clearly directional "
        "light with one side of the face in visibly deeper shadow and a "
        "distinct warm or cool colour cast, while the lit side keeps its skin "
        "detail and is never blown out."
    ),
    "less": (
        "The previous attempt changed the lighting far too much: this time "
        "keep the change subtle — the same overall exposure, only a gentle "
        "shift in colour temperature and faint, soft shadows."
    ),
    "moderate": (
        "The previous attempt's lighting was too dramatic: keep one clear "
        "directional light, but let the shadow side fall only moderately "
        "darker — never near-black, with skin detail visible on both halves "
        "of the face — and no strong colour cast."
    ),
}

# Appended on a retry after edit_check read a medium or far expression
# request as still neutral.
EXPRESSION_HINTS: Dict[str, str] = {
    "more": (
        "The previous attempt left the face neutral: this time the expression "
        "must be unmistakable at a glance, with the mouth, cheeks, eyes and "
        "brow all clearly engaged in it."
    ),
}

# Appended on a retry after edit_check found the requested accessory missing
# or read it as something else.
ACCESSORY_HINTS: Dict[str, str] = {
    "missing": (
        "The previous attempt showed a bare head: this time the named item "
        "must be clearly worn on the head and plainly visible, in a colour "
        "that contrasts with the hair and background."
    ),
    "other": (
        "The previous attempt showed a different kind of headwear: this time "
        "draw exactly the named item, with its defining shape unmistakable, "
        "and nothing else on the head."
    ),
}

# The synthetic screen replay (6th slot, P5 C1). The validator names one
# device and two visual cues; the slot is reviewed by hand and must break
# Passive Liveness v3 while showing both. A FLUX-drawn device scene never
# did (every one probed on 2026-10-26 read as a replay at 0.999+), so FLUX
# now draws only what the screen shows — the reference person in an
# everyday photo, at the screen's own shape (screen_replay.content_size) —
# and MIID/miner/screen_replay.py draws the device and the cues around it.
# What the screen shows decides /is_live's verdict more than anything drawn
# around it: over 37 composites probed on 2026-10-26, 11 of 12 showing the
# person outdoors passed, 6 of 11 indoors and 2 of 14 on a plain studio
# backdrop. Hence outdoor daylight settings only, dealt without repeats
# with the person's clothes (variety) so that consecutive screen replays do
# not look alike. No beach: the bright sand-and-sky boardwalk was the
# content in 3 of the 5 laptop replays /is_live flagged on 2026-10-27.
SCREEN_REPLAY_TYPE = "screen_replay"
SCREEN_CONTENT_SETTINGS: Tuple[str, ...] = (
    "a leafy park path in daylight",
    "a quiet city street with shop fronts and trees",
    "a garden with flowers and a hedge",
    "a waterfront promenade on a clear day",
    "a sunny town square with old buildings",
    "a tree-lined avenue in the afternoon",
    "a canal-side path lined with bicycles",
    "a residential street with front gardens",
    "a university campus lawn with old buildings",
    "a small harbour with moored boats",
    "a cafe terrace on a sunny street",
    "a park in autumn with fallen leaves",
    "a market square with fruit stalls",
    "a botanical garden path with tall palms",
)
SCREEN_REPLAY_NEGATIVE_PROMPT = (
    "different person, face swap, distorted or deformed face, asymmetric "
    "eyes, cartoon, anime, illustration, painting, 3d render, tiny face, "
    "face cut off, multiple people, screen, monitor, phone, text, watermark"
)


def _screen_replay_prompt(
    description: str, detail: str, identity_bias: float,
) -> str:
    """Prompt for what the screen replay's screen shows: the reference
    person in an ordinary photo, framed with room around the head so the
    screen edge stays clear of the face once screen_replay.compose has put
    it on the device."""
    setting = variety.deal("screen_setting", SCREEN_CONTENT_SETTINGS)
    parts = [
        "An everyday photograph of the reference person, the kind of picture "
        "kept on a phone or shown on a screen: head and shoulders, facing the "
        "camera with a relaxed, neutral expression, centred in the frame with "
        "clear space around the head.",
        f"They are in {setting}, the place clearly visible behind them and "
        "softly out of focus, in natural light. The face is sharp, evenly lit "
        "and fully visible, with natural skin texture.",
        CLOTHING_CLAUSE.format(garment=variety.clothing("any")),
        IDENTITY_CLAUSE,
    ]
    if identity_bias > 0:
        parts.append(
            "Above all the face must stay exactly the reference person's — "
            "keep the setting simple."
        )
    return " ".join(parts)


# =============================================================================
# Available models
# =============================================================================

# flux_klein is the default; the others are selected with MIID_MODEL. There is
# no PuLID adapter for this FLUX.2 Klein 4B: the only published weights
# (Fayens/Pulid-Flux2) are 4096 wide, the Klein 9B width, against the 4B's
# 3072, and the 9B transformer (~18 GB bf16) does not fit a 16 GB card
# (checked 2026-10-15).
AVAILABLE_MODELS: Dict[str, Dict[str, Any]] = {
    "flux_klein": {
        "model_id": "black-forest-labs/FLUX.2-klein-4B",
        "type": "flux_klein",
        "params": "4B",
        "license": "FLUX.1 dev non-commercial (commercial available from BFL)",
        "notes": (
            "Original default. Lightweight, fast inference. "
            "Good baseline for GPU-constrained setups."
        ),
    },
    "pulid": {
        "model_id": "guozinan/PuLID (Nunchaku) / FLUX.1-Kontext-dev (fallback)",
        "type": "pulid",
        "params": "~12B",
        "license": "NeurIPS 2024 (ByteDance) / FLUX dev non-commercial",
        # Without nunchaku this is FLUX.1 Kontext, which kept the seed's face
        # pixels (copy-paste risk) and returned unchanged images for
        # pose/expression slots.
        "notes": (
            "PuLID: Pure and Lightning ID Customization. Very high identity "
            "fidelity. Uses Nunchaku PuLIDFluxPipeline on CUDA; falls back to "
            "FLUX.1 Kontext when Nunchaku is unavailable."
        ),
    },
    "flux_kontext": {
        "model_id": "black-forest-labs/FLUX.1-Kontext-dev",
        "type": "flux_kontext",
        "params": "12B",
        "license": "FLUX.1 dev non-commercial (commercial $999/mo from BFL)",
        "notes": (
            "Context-aware editing model from Black Forest Labs. Best text-guided "
            "editing quality with minimal visual drift. Requires ≥24 GB VRAM."
        ),
    },
    "qwen": {
        "model_id": "Qwen/Qwen-Image-Edit-2511",
        "type": "qwen",
        "params": "~14B",
        "license": "Check Qwen model card",
        "notes": (
            "Qwen's instruction-based image editor. Strong prompt following. "
            "Requires latest diffusers from source and torchvision."
        ),
    },
}

DEFAULT_MODEL = "flux_klein"

# =============================================================================
# Module state
# =============================================================================

_cached_pipeline: Any = None
_cached_model_key: Optional[str] = None

# =============================================================================
# Model selection
# =============================================================================


def _select_model() -> str:
    """The model for this request: MIID_MODEL when it names one, else the default."""
    forced = os.environ.get("MIID_MODEL", "").strip().lower()
    if forced in AVAILABLE_MODELS:
        selected_model = forced
    else:
        if forced:
            logger.warning(
                "MIID_MODEL=%s is not one of %s; using %s.",
                forced, ", ".join(AVAILABLE_MODELS), DEFAULT_MODEL,
            )
        selected_model = DEFAULT_MODEL

    cfg = AVAILABLE_MODELS[selected_model]
    logger.info(
        "  model_id=%s  params=%s  license=%s",
        cfg["model_id"], cfg["params"], cfg["license"],
    )
    return selected_model


def get_selected_model_info(model_key: Optional[str] = None) -> Dict[str, Any]:
    """Return config dict for a selected model key (or choose one now)."""
    key = model_key or _select_model()
    return {"key": key, **AVAILABLE_MODELS[key]}


# =============================================================================
# HF token helper
# =============================================================================


def _get_hf_token() -> str:
    token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGINGFACE_TOKEN") or ""
    if not token:
        raise RuntimeError(
            "Missing Hugging Face token.  Set HF_TOKEN or HUGGINGFACE_TOKEN "
            "in your environment, e.g.\n  export HF_TOKEN=\"hf_...\""
        )
    return token


# =============================================================================
# Loaders — each imports from the corresponding model module.
# Lazy imports keep startup fast and avoid loading unneeded dependencies.
# =============================================================================


def _load_flux_klein() -> Any:
    from .models.flux_klein_model import load_pipeline
    return load_pipeline(device=DEVICE, token=_get_hf_token())


def _load_pulid() -> Any:
    from .models.pulid_model import load_pipeline
    return load_pipeline(device=DEVICE, token=_get_hf_token())


def _load_flux_kontext() -> Any:
    from .models.flux_kontext_model import load_pipeline
    return load_pipeline(device=DEVICE, token=_get_hf_token())


def _load_qwen() -> Any:
    from .models.qwen_model import load_pipeline
    return load_pipeline(device=DEVICE, token=_get_hf_token())


_MODEL_LOADERS: Dict[str, Any] = {
    "flux_klein":   _load_flux_klein,
    "pulid":        _load_pulid,
    "flux_kontext": _load_flux_kontext,
    "qwen":         _load_qwen,
}


def _release_pipeline() -> None:
    """Drop the cached pipeline and hand its VRAM back.

    A new pipeline must never be loaded while the previous one is still referenced:
    both would be resident at once, which OOMs anything short of a very large card.
    """
    global _cached_pipeline, _cached_model_key

    if _cached_pipeline is None:
        return

    logger.info("Releasing cached pipeline: %s", _cached_model_key)
    try:
        _cached_pipeline.remove_all_hooks()
    except Exception:  # noqa: BLE001 — not all pipelines carry offload hooks
        pass

    _cached_pipeline = None
    _cached_model_key = None
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def _get_pipeline(model_key: str) -> Any:
    """Load the selected model pipeline and reuse it.

    If loading fails, we fall back to ``flux_klein`` so the miner can still run.
    """
    global _cached_pipeline, _cached_model_key

    if _cached_pipeline is not None and _cached_model_key == model_key:
        return _cached_pipeline

    # A different model (MIID_MODEL changed, or a fallback): free the outgoing
    # pipeline before the incoming one starts allocating.
    _release_pipeline()

    loader = _MODEL_LOADERS.get(model_key)
    if loader is None:
        raise ValueError(
            f"No loader for model '{model_key}'.  "
            f"Available: {list(_MODEL_LOADERS.keys())}"
        )

    logger.info(
        "Loading pipeline: %s (%s) …",
        model_key, AVAILABLE_MODELS[model_key]["model_id"],
    )

    try:
        _cached_pipeline = loader()
    except Exception as exc:
        if model_key == "flux_klein":
            raise
        logger.warning(
            "Failed to load %s: %s — falling back to flux_klein", model_key, exc,
        )
        # A failed load (OOM in particular) can leave partial weights on the card;
        # the cache is already empty here, so reclaim directly before retrying.
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        _cached_pipeline = _load_flux_klein()
        _cached_model_key = "flux_klein"
        return _cached_pipeline

    _cached_model_key = model_key
    logger.info("Pipeline ready: %s", model_key)
    return _cached_pipeline


def free_gpu() -> None:
    """Move the cached pipeline's weights off the GPU.

    Mapped offload keeps the models it used resident between attempts and
    between requests: the miner has the GPU to itself, so the next request
    finds the transformer and VAE already there. They go only before the
    voice models need the room and when an out-of-memory attempt is
    recovered. Safe to call at any time.
    """
    pipe = _cached_pipeline
    if pipe is None:
        return
    try:
        from .models._cuda_place import release_offloaded
        release_offloaded(pipe)
    except Exception as e:  # noqa: BLE001
        logger.warning("Could not release the offloaded pipeline: %s", e)


def resident_gpu_bytes() -> int:
    """Bytes of the cached pipeline's weights resident on the GPU right now."""
    manager = getattr(_cached_pipeline, "_miid_mapped_offload", None)
    if manager is None:
        return 0
    try:
        return manager.loaded_bytes()
    except Exception:  # noqa: BLE001
        return 0


class PromptCache:
    """Prompt embeddings for one request.

    FLUX.2 klein takes ``prompt_embeds`` in place of ``prompt``. Its text
    encoder is 8.0 GB, uploaded to the GPU whenever it runs and, on a 16 GB
    card, displacing the transformer each time; encoding every first-pass
    prompt in one pass (``warm``) and re-using the embeddings for a polish
    re-roll of the same prompt turns six uploads a request into one. The
    embeddings live on the CPU (12.6 MB each) for the life of the request.
    """

    def __init__(self, pipe: Any, encode: Callable[[Any, List[str]], List[Any]]):
        self.pipe = pipe
        self._encode = encode
        self.store: Dict[str, Any] = {}
        self.hits = 0
        self.misses = 0
        self.seconds = 0.0

    def warm(self, prompts: List[str]) -> int:
        """Encode every prompt not yet known, in one pass; how many that was."""
        missing = [p for p in dict.fromkeys(prompts) if p not in self.store]
        if missing:
            self._add(missing)
        return len(missing)

    def get(self, prompt: str) -> Any:
        """The embeddings for ``prompt``, encoding it on demand."""
        if prompt in self.store:
            self.hits += 1
        else:
            self.misses += 1
            self._add([prompt])
        return self.store[prompt]

    def _add(self, prompts: List[str]) -> None:
        started = time.time()
        for prompt, embeds in zip(prompts, self._encode(self.pipe, prompts)):
            self.store[prompt] = embeds
        self.seconds += time.time() - started

    def describe(self) -> str:
        return (
            f"prompt embeddings: {len(self.store)} encoded in {self.seconds:.1f}s, "
            f"{self.hits} re-used, {self.misses} encoded on demand"
        )


def prepare_prompt_cache(model_key: Optional[str]) -> Optional[PromptCache]:
    """A PromptCache for a request on ``model_key``, or None when that model
    does not take prompt embeddings. Loads the pipeline, as generate_one would."""
    if model_key not in AVAILABLE_MODELS or AVAILABLE_MODELS[model_key]["type"] != "flux_klein":
        return None
    try:
        pipe = _get_pipeline(model_key)
        if AVAILABLE_MODELS[_cached_model_key or model_key]["type"] != "flux_klein":
            return None
        from .models.flux_klein_model import encode_prompts, supports_prompt_embeds
        if not supports_prompt_embeds(pipe):
            return None
        return PromptCache(pipe, encode_prompts)
    except Exception as e:  # noqa: BLE001 — the text prompt path still works
        logger.warning("Prompt embeddings unavailable (%s); encoding per attempt.", e)
        return None


def build_prompt(
    req: Any,
    attempt: int = 0,
    identity_bias: Optional[float] = None,
    subject_gender: Optional[str] = None,
    hints: Optional[Dict[str, str]] = None,
    pose_hint: Optional[str] = None,
    background_hint: Optional[str] = None,
    closeup: bool = False,
) -> str:
    """The prompt generate_one would build for these arguments.

    Built ahead of the first pass so the request's prompts can be encoded
    together (PromptCache) and the same text re-used for a polish re-roll.
    The scene, colour and accessory choices inside are random per call, so
    the text is passed back to generate_one rather than rebuilt.
    ``closeup``: the attempt gets the seed close-up as image 2 (seed_closeup),
    and the prompt says so.
    """
    var_type, intensity = _get_type_and_intensity(req)
    if identity_bias is None:
        # Each attempt steps 40% further toward "hold the face, soften the
        # edit", capped at 0.8 so a variation never collapses into a copy.
        identity_bias = min(0.8, 0.4 * attempt)
    text = _get_prompt_from_request(
        req, var_type, intensity, identity_bias, subject_gender=subject_gender,
        pose_hint=pose_hint, background_hint=background_hint, hints=hints,
    )
    return text + SEED_CLOSEUP_SUFFIX if closeup else text


# =============================================================================
# Helper functions for reading the request and building the prompt.
# =============================================================================


def _canonical_background_type(req: Any, var_type: str) -> str:
    """Use background_in / background_out in S3 keys; never a bare background type."""
    if var_type in ("background_in", "background_out"):
        return var_type
    if var_type not in ("background_edit", "background"):
        return var_type
    description = getattr(req, "description", None) or (
        req.get("description") if isinstance(req, dict) else None
    ) or ""
    detail = getattr(req, "detail", None) or (
        req.get("detail") if isinstance(req, dict) else None
    ) or ""
    blob = f"{description} {detail}".lower()
    # The description names the environment outright ("Indoor background
    # change"). A bare "outdoor" search is wrong: the indoor far detail ends
    # "...with no outdoor elements", which sent indoor requests out as
    # background_out — wrong label and an outdoor scene.
    if "indoor background" in blob:
        return "background_in"
    if "outdoor background" in blob:
        return "background_out"
    blob = blob.replace("no outdoor", "").replace("no indoor", "")
    if "outdoor" in blob:
        return "background_out"
    return "background_in"


def _split_components(var_type: str, raw_intensity: str) -> List[Tuple[str, str]]:
    """Split a slot into its (type, intensity) components.

    Three of the five slots in a standard round are combined ones, where the
    validator sends ``"lighting_edit+expression_edit"`` against
    ``"light+far"``. A single slot simply yields one pair.

    A malformed pairing — a differing number of types and intensities, which
    the protocol does not currently produce but miners and validators upgrade
    independently — spreads the first intensity across every component rather
    than dropping the slot.
    """
    types = [t for t in var_type.split(COMBINED_SEPARATOR) if t]
    levels = [i for i in raw_intensity.split(COMBINED_SEPARATOR) if i]

    if len(levels) != len(types):
        head = levels[0] if levels else DEFAULT_INTENSITY
        levels = [head] * len(types)

    return [
        (t, level if level in INTENSITY_RANK else DEFAULT_INTENSITY)
        for t, level in zip(types, levels)
    ]


def requested_levels(req: Any) -> Dict[str, str]:
    """Component type -> intensity for a slot, e.g. {"lighting_edit": "far",
    "pose_edit": "light"}. A background slot maps its canonical type."""
    var_type = _req_field(req, "type")
    canonical = _canonical_background_type(req, var_type) if var_type else var_type
    return dict(_split_components(canonical, _req_field(req, "intensity")))


def requested_accessory(req: Any) -> Optional[str]:
    """The accessory key a background slot asks for (see edit_check), or None."""
    from MIID.miner.edit_check import accessory_key
    return accessory_key(_req_field(req, "detail"))


def _effective_intensity(components: List[Tuple[str, str]]) -> str:
    """The single intensity bin that stands for a whole slot.

    The backends take one scalar ``intensity`` and turn it into a guidance
    multiplier, so a combined slot has to collapse to one bin. The strongest
    component is the honest reading: ``pose_edit(far)+expression_edit(light)``
    is a far edit that happens to carry a light component, and treating it as
    anything less under-drives the edit the grading API is looking for.
    """
    if not components:
        return DEFAULT_INTENSITY
    return _RANK_TO_INTENSITY[max(INTENSITY_RANK[level] for _, level in components)]


def _get_type_and_intensity(req: Any) -> Tuple[str, str]:
    """Extract .type and .intensity from a VariationRequest-like object or dict.

    The type is returned verbatim (beyond the background canonicalisation),
    because it becomes ``variation_type`` on the result and thence the S3 key
    the grading API reads — a combined slot stays ``"lighting_edit+pose_edit"``.

    The intensity is *not* verbatim: it is reduced to the single bin the
    backends understand. Rejecting the combined form outright, which is what
    a membership test against the three bins does, silently sent every
    combined slot through as ``medium`` — and ``medium`` is the one bin whose
    guidance multiplier is exactly 1.0, so the validator's intensity reached
    the model through nothing at all on three of the five scored slots.
    """
    var_type = getattr(req, "type", None) or (req.get("type") if isinstance(req, dict) else None)
    intensity = getattr(req, "intensity", None) or (req.get("intensity") if isinstance(req, dict) else None)
    if not var_type:
        raise ValueError("variation_requests entry missing 'type'")

    canonical = _canonical_background_type(req, var_type)
    return (canonical, _effective_intensity(_split_components(canonical, intensity or "")))


def _strip_requirements(text: Optional[str]) -> str:
    """Drop the validator's trailing requirements boilerplate from one field.

    FRAMING_CLAUSE restates it at the front of the prompt, so leaving the
    original in place would only repeat the constraint in its weaker wording.
    Anything after the marker is that boilerplate, so the tail goes with it.
    """
    cleaned = (text or "").strip()
    marker = cleaned.find(_REQUIREMENTS_PREFIX)
    if marker != -1:
        cleaned = cleaned[:marker]
    return cleaned.strip().rstrip(".").strip()


def _req_field(req: Any, name: str) -> str:
    """Read one field off a VariationRequest-like object or a dict."""
    value = getattr(req, name, None)
    if value is None and isinstance(req, dict):
        value = req.get(name)
    return (value or "").strip()


def _accessory_from_detail(detail: str) -> str:
    """The accessory a background slot asks for, or "" when there is none.

    The validator appends it to `detail` behind _ACCESSORY_MARKER, after the
    requirements boilerplate has been stripped off the tail.
    """
    cleaned = _strip_requirements(detail)
    marker = cleaned.find(_ACCESSORY_MARKER)
    if marker == -1:
        return ""
    return cleaned[marker + len(_ACCESSORY_MARKER):].strip().rstrip(".").strip()


def _soften(level: str) -> str:
    """One intensity bin down, floored at ``light``."""
    return _RANK_TO_INTENSITY[max(0, INTENSITY_RANK[level] - 1)]


def _edit_clause(
    components: List[Tuple[str, str]], identity_bias: float,
) -> Optional[str]:
    """Written instructions for a slot's components, or None if unrecognised.

    None means some component is outside EDIT_PHRASES — a variation type added
    on the validator side against a miner that has not been upgraded yet. The
    caller falls back to relaying the protocol text, so an unknown type still
    generates something rather than raising.
    """
    phrases = []
    # One side per slot, so a pose turn and a directional light agree.
    side = random.choice(("left", "right"))
    for comp_type, level in components:
        # A retry means the face already drifted past the identity floor, and
        # pose is what moves an embedding furthest — so give that component a
        # bin back rather than flattening the whole edit. The alternative is a
        # variation dropped at the 0.4 floor in submission_builder, which
        # scores zero; a slightly under-driven edit still scores.
        if identity_bias > 0 and comp_type == "pose_edit":
            level = _soften(level)
        phrase = EDIT_PHRASES.get((comp_type, level))
        if phrase is None:
            return None
        phrase = phrase.replace("{side}", side)
        if comp_type in _BACKGROUND_ENVIRONMENTS:
            scene, climate = variety.background(_BACKGROUND_ENVIRONMENTS[comp_type], level)
            phrase = phrase.replace("{scene}", scene)
            phrase = f"{phrase} {CLOTHING_CLAUSE.format(garment=variety.clothing(climate))}"
            if BACKGROUND_FACE_LOCK:
                phrase = f"{phrase} {BACKGROUND_FACE_CLAUSE}"
        phrases.append(phrase)

    return " ".join(phrases) if phrases else None


_BACKGROUND_ENVIRONMENTS: Dict[str, str] = {"background_in": "indoor", "background_out": "outdoor"}


def canonical_variation_type(req: Any) -> str:
    """The slot type as the grader will see it (see _get_type_and_intensity).

    A validator's generic ``background_edit`` becomes ``background_in`` or
    ``background_out`` from its description, so a caller that keys behaviour
    on the type — the background check in image_generator — sees the same
    name the S3 key and the submission carry.
    """
    return _get_type_and_intensity(req)[0]


def _get_prompt_from_request(
    req: Any, var_type: str, intensity: str, identity_bias: float = 0.0,
    subject_gender: Optional[str] = None,
    pose_hint: Optional[str] = None,
    background_hint: Optional[str] = None,
    hints: Optional[Dict[str, str]] = None,
) -> str:
    """Build the generation prompt from the protocol fields.

    Order matters, and it is: framing, then the edit, then identity. The
    grading API's validation_score is the whole ranking signal (identity is a
    1e-5 tiebreaker), and it scores both whether the requested edit landed and
    whether the result obeys the passport-portrait composition — so those two
    take the front of the prompt, where the model weights them most.

    The edit itself is written here from (type, intensity) rather than
    assembled out of the request's `description` and `detail`. Those two
    fields are a category label and a directive respectively, so merging them
    states each instruction twice in two strengths, and on a combined slot it
    carries the schema's own tokens into the prompt. EDIT_PHRASES covers every
    type the validator currently sends; anything else falls back to the merge.

    ``identity_bias`` > 0 marks a retry after the face drifted too far, and
    holds the edit back — generally, and on the pose component specifically.

    ``subject_gender`` ("m" / "f") turns the validator's generic religious
    head covering into one that matches the subject — see _resolve_accessory.

    ``pose_hint`` ("more" / "less") follows a measured head turn that missed
    the requested range, and pushes the next attempt the other way.

    ``background_hint`` ("indoor" / "outdoor") follows a background attempt
    whose environment read wrong, and names the failure to avoid.

    ``hints`` carries any of these and more by component — ``pose``,
    ``background``, ``lighting``, ``expression``, ``accessory``, ``framing``
    — each a key into the matching *_HINTS table (image_generator._Slot.next_settings).
    The two named arguments are the older spelling of the first two.
    """
    description = _req_field(req, "description")
    detail = _req_field(req, "detail")

    if var_type == SCREEN_REPLAY_TYPE:
        return _screen_replay_prompt(description, detail, identity_bias)

    merged = dict(hints or {})
    if pose_hint:
        merged.setdefault("pose", pose_hint)
    if background_hint:
        merged.setdefault("background", background_hint)

    components = _split_components(var_type, _req_field(req, "intensity"))
    written = _edit_clause(components, identity_bias)
    if written is not None:
        for component, table in (
            ("pose", POSE_HINTS), ("background", BACKGROUND_HINTS),
            ("lighting", LIGHT_HINTS), ("expression", EXPRESSION_HINTS),
            ("accessory", ACCESSORY_HINTS), ("framing", FRAMING_HINTS),
        ):
            hint = merged.get(component)
            if hint in table:
                written = f"{written} {table[hint]}"

    parts = [
        FRAMING_CLAUSE,
        "The subject is the SAME person as the reference image.",
    ]

    if written is not None:
        parts.append(written)
        # The accessory is randomised per round, so it cannot live in the
        # table — but it is graded content, so it is carried over from the
        # request. `detail` holds the fuller of the validator's two wordings.
        accessory = _accessory_from_detail(detail)
        if accessory:
            # Exactly one item: the score sheet treats a second accessory as
            # a mismatch, and generators like to add a scarf under a cap.
            parts.append(
                f"The subject is wearing {_resolve_accessory(accessory, subject_gender)}. "
                "This is the only accessory added — no other hat, scarf or "
                "head covering."
            )
    else:
        edit = ". ".join(
            _strip_requirements(p).rstrip(".")
            for p in (description, detail)
            if _strip_requirements(p)
        )
        if not edit:
            edit = f"{var_type} variation at {intensity} intensity"
        parts.append(f"Apply this edit: {edit}.")

    parts.append(IDENTITY_CLAUSE)

    if identity_bias > 0:
        parts.append(
            "Apply the edit conservatively — the face must stay clearly "
            "recognizable as the reference person."
        )

    return " ".join(parts)


# =============================================================================
# Generators — each imports from the corresponding model module.
# =============================================================================


def _common_generate_kwargs(
    intensity: str, seed: Optional[int], identity_bias: float,
    negative_prompt: str = NEGATIVE_PROMPT,
) -> Dict[str, Any]:
    """The arguments every backend's ``generate()`` takes the same way."""
    return {
        "intensity": intensity,
        "num_steps": NUM_INFERENCE_STEPS,
        "guidance_scale": GUIDANCE_SCALE,
        "width": TARGET_WIDTH,
        "height": TARGET_HEIGHT,
        "seed": seed,
        "identity_bias": identity_bias,
        "negative_prompt": negative_prompt,
    }


def _generate_with_flux_klein(
    pipe: Any, base_image: Image.Image, prompt: str, **kwargs: Any,
) -> Image.Image:
    from .models.flux_klein_model import generate
    return generate(pipe, base_image, prompt, **kwargs)


def _generate_with_pulid(
    pipe: Any, base_image: Image.Image, prompt: str, **kwargs: Any,
) -> Image.Image:
    from .models.pulid_model import generate
    return generate(pipe, base_image, prompt, **kwargs)


def _generate_with_flux_kontext(
    pipe: Any, base_image: Image.Image, prompt: str, **kwargs: Any,
) -> Image.Image:
    from .models.flux_kontext_model import generate
    return generate(pipe, base_image, prompt, **kwargs)


def _generate_with_qwen(
    pipe: Any, base_image: Image.Image, prompt: str, **kwargs: Any,
) -> Image.Image:
    from .models.qwen_model import generate
    return generate(pipe, base_image, prompt, **kwargs)


_GENERATORS: Dict[str, Any] = {
    "flux_klein":   _generate_with_flux_klein,
    "pulid":        _generate_with_pulid,
    "flux_kontext": _generate_with_flux_kontext,
    "qwen":         _generate_with_qwen,
}


# =============================================================================
# Public API
# =============================================================================


def active_model_key() -> Optional[str]:
    """The model actually loaded right now — not necessarily the one selected.

    ``_get_pipeline()`` falls back to ``flux_klein`` when the chosen model
    fails to load, and the miner records which approach really ran.
    """
    return _cached_model_key


def generate_one(
    base_image: Image.Image,
    req: Any,
    model_key: Optional[str] = None,
    attempt: int = 0,
    subject_gender: Optional[str] = None,
    identity_bias: Optional[float] = None,
    pose_hint: Optional[str] = None,
    background_hint: Optional[str] = None,
    hints: Optional[Dict[str, str]] = None,
    prompt: Optional[str] = None,
    prompt_cache: Optional[PromptCache] = None,
    closeup_image: Optional[Image.Image] = None,
) -> Dict[str, Any]:
    """Generate a single variation for one validator request.

    One slot at a time, so a caller that measured the result — the identity
    check in ``image_generator`` — can re-roll one slot without regenerating
    the others. The pipeline is cached, so a retry costs
    one denoising pass, not another model load; its weights stay on the GPU
    between attempts and requests (see free_gpu()).

    Args:
        base_image: PIL Image of the base face.
        req: One validator request with ``.type`` and ``.intensity``.
        model_key: Model to use; selected fresh when omitted.
        attempt: 0 for the first try. Higher values re-roll the seed and raise
            ``identity_bias``, trading edit strength for identity retention.
        subject_gender: "m" / "f" (see subject_gender_from_filename) or None.
        identity_bias: Overrides the attempt-derived bias. A retry for a head
            turn that fell short passes 0: the face held, the edit did not.
        pose_hint: "more" / "less" when an earlier attempt's measured head
            turn missed the requested range (see POSE_HINTS).
        background_hint: "indoor" / "outdoor" when an earlier background
            attempt's environment read wrong (see BACKGROUND_HINTS).
        hints: Hints by component (pose, background, lighting, expression,
            accessory) after measured misses; see _get_prompt_from_request.
        prompt: The prompt text to use instead of building one (build_prompt),
            so a caller can encode it ahead or re-use it exactly.
        prompt_cache: This request's PromptCache; with it a FLUX.2 klein
            attempt runs on prompt embeddings and leaves the text encoder
            off the GPU.
        closeup_image: The seed close-up (seed_closeup) to give FLUX.2 klein
            as image 2; ignored by the other backends. A prompt built here
            then carries SEED_CLOSEUP_SUFFIX; a ``prompt`` passed in must have
            been built with ``closeup=True`` to match.

    Returns:
        Dict with ``image``, ``variation_type``, ``model_key``, ``model_id``,
        ``attempt`` and ``prompt``.
    """
    model_key = model_key or _select_model()
    pipe = _get_pipeline(model_key)

    # _get_pipeline may have fallen back; generate with what is actually loaded.
    loaded_key = _cached_model_key or model_key
    model_type = AVAILABLE_MODELS[loaded_key]["type"]
    generator = _GENERATORS.get(model_type)
    if generator is None:
        raise RuntimeError(
            f"No generation handler for model type '{model_type}'.  "
            f"Registered types: {list(_GENERATORS.keys())}"
        )

    var_type, intensity = _get_type_and_intensity(req)
    if model_type != "flux_klein":
        closeup_image = None
    if identity_bias is None:
        identity_bias = min(0.8, 0.4 * attempt)
    if prompt is None:
        prompt = build_prompt(
            req, attempt, identity_bias, subject_gender=subject_gender,
            hints=hints, pose_hint=pose_hint, background_hint=background_hint,
            closeup=closeup_image is not None,
        )
    seed = random.randint(0, 2**31 - 1)
    negative_prompt = (
        SCREEN_REPLAY_NEGATIVE_PROMPT if var_type == SCREEN_REPLAY_TYPE
        else NEGATIVE_PROMPT
    )
    kwargs = _common_generate_kwargs(intensity, seed, identity_bias, negative_prompt)
    if var_type == SCREEN_REPLAY_TYPE:
        # The screen's content, drawn at the screen's own shape.
        from MIID.miner.screen_replay import content_size, parse_request

        device, _ = parse_request(_req_field(req, "description"), _req_field(req, "detail"))
        kwargs["width"], kwargs["height"] = content_size(device)
    if closeup_image is not None:
        kwargs["extra_images"] = [closeup_image]
    if prompt_cache is not None and model_type == "flux_klein" and prompt_cache.pipe is pipe:
        try:
            kwargs["prompt_embeds"] = prompt_cache.get(prompt)
        except Exception as e:  # noqa: BLE001 — the text prompt still works
            logger.warning("Prompt embedding failed (%s); using the text prompt.", e)

    try:
        gen_image = generator(pipe, base_image, prompt, **kwargs)
    except Exception as e:
        raise RuntimeError(
            f"Variation failed for {var_type}({intensity}) "
            f"with {loaded_key} on attempt {attempt}: {e}"
        ) from e

    return {
        "prompt": prompt,
        "image": gen_image,
        "variation_type": var_type,
        "model_key": loaded_key,
        "model_id": AVAILABLE_MODELS[loaded_key]["model_id"],
        "attempt": attempt,
    }

