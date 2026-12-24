# The MIT License (MIT)
# Copyright © 2023 Yuma Rao
# TODO(developer): YANEZ - MIID Team
# Copyright © 2025 YANEZ

# Permission is hereby granted, free of charge, to any person obtaining a copy of this software and associated
# documentation files (the "Software"), to deal in the Software without restriction, including without limitation
# the rights to use, copy, modify, merge, publish, distribute, sublicense, and/or sell copies of the Software,
# and to permit persons to whom the Software is furnished to do so, subject to the following conditions:

# The above copyright notice and this permission notice shall be included in all copies or substantial portions of
# the Software.

# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO
# THE WARRANTIES OF MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL
# THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION
# OF CONTRACT, TORT OR OTHERWISE, ARISING FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER
# DEALINGS IN THE SOFTWARE.

"""
Face Variation Miner Module

This module implements a Bittensor miner that generates face image variations
using a generative model (via FLUX). The miner receives image variation requests
from validators containing a base face image and variation parameters, generates
the requested variations, encrypts them with drand timelock, uploads to S3, and
returns S3 references back to the validator.

The miner pipeline:
1. Receive ImageRequest (base image + VariationRequest list — 6 synthetics)
2. Generate face variations using FLUX (background_in/out, combined edits,
   and synthetic screen_replay with device + visual cues; aim to break PL v3)
3. Validate face identity is preserved (AdaFace similarity check)
4. Encrypt each variation with drand timelock
5. Upload encrypted images to S3
6. Return S3Submission references to the validator

# PAUSED: real IOTD seeds + physical screen-replay (screen_replay.json path).
# Uncomment related blocks below and protocol fields to restore.
"""

import os


def _cpu_quota() -> int:
    """Cores this process may use: the cgroup quota, else the advertised count.

    Same rule as MIID.miner.background_check.cpu_quota, repeated here because
    it has to run before anything imports numpy or torch.
    """
    count = os.cpu_count() or 1
    try:
        count = min(count, len(os.sched_getaffinity(0)))
    except Exception:  # noqa: BLE001
        pass
    try:
        with open("/sys/fs/cgroup/cpu.max") as f:
            quota, period = f.read().split()[:2]
        if quota != "max":
            count = min(count, max(1, int(float(quota) / float(period))))
    except Exception:  # noqa: BLE001
        pass
    return max(1, count)


# Every CPU thread pool sizes itself from the host's core count, not the
# container's cgroup quota (128 advertised against 15.36 allowed here):
# OpenBLAS spawns 63 threads when numpy loads and torch another 127 at its
# first op, each thread with its own malloc arena. Those pools read their
# size from the environment once, before the miner's own torch cap runs, so
# the default is set here, ahead of every import: the whole quota, since the
# miner is the only one on the box. MIID_TORCH_THREADS or an explicit
# OMP_NUM_THREADS etc. wins.
_THREADS = os.environ.get("MIID_TORCH_THREADS", "").strip() or str(_cpu_quota())
for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_var, _THREADS)
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import asyncio
import hashlib
import json
import time
import typing
import base64
import bittensor as bt
import os
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from typing import Callable, List, Optional, Tuple

from bittensor.core.errors import NotVerifiedException

# Protocol
from MIID.protocol import IdentitySynapse, S3Submission
# from MIID.protocol import ScreenReplayUAV  # PAUSED: real screen-replay UAV
from MIID.utils.media_paths import ensure_viable_media_path, sanitize_media_filename

# Base miner class
from MIID.base.miner import BaseMinerNeuron

# Request/submission archive. Deliberately imported outside the Phase 4 try
# block below: a miner without the image stack still receives requests, and
# those approaches are worth recording too.
from MIID.miner.request_archive import (
    archive_enabled,
    archive_images_enabled,
    media_dir,
    new_record,
    record_outcome,
    resolve_archive_dir,
    save_request_media,
    write_record,
)

# One GPU shared by every validator's request: earliest deadline first.
from MIID.miner.gpu_scheduler import SCHEDULER, Turn, queue_cutoff, voice_cutoff
from MIID.miner.response_budget import BUDGETS as RESPONSE_BUDGETS, budget_for
from MIID.miner import gpu_health

# The image model keeps its weights on the GPU between attempts and between
# requests (mapped offload); they are evicted here before the voice models
# need the room.
try:
    from MIID.miner.generate_variations import free_gpu as free_gpu_models
    from MIID.miner.generate_variations import resident_gpu_bytes
except Exception:  # noqa: BLE001 — no image stack, nothing resident
    def free_gpu_models() -> None:
        return None

    def resident_gpu_bytes() -> int:
        return 0

# # --- PAUSED: real screen-replay paths (restore later) ---
# # screen_replay.json lives under MIID/miner/real_image_miner_guide/. Miners fill
# # it in (or run the helper submit_real_photo.py) to queue a real screen-replay
# # submission. See MIID/miner/real_image_miner_guide/README.md.
# SCREEN_REPLAY_JSON = os.path.join(
#     os.path.dirname(os.path.dirname(__file__)),
#     "MIID", "miner", "real_image_miner_guide", "screen_replay.json",
# )
#
# # Holds extra captures submitted (via submit_real_photo.py) while a previous
# # one was still pending, plus tomorrow-IOTD captures waiting for that UTC
# # day. FIFO: oldest due capture in the active slot goes out first.
# SCREEN_REPLAY_QUEUE_DIR = os.path.join(
#     os.path.dirname(os.path.dirname(__file__)),
#     "MIID", "miner", "real_image_miner_guide", "queue",
# )
#
# # Today's and tomorrow's IOTD, written each time a validator sends them so
# # miners can display the files for screen-replay captures.
# IOTD_SEEDS_DIR = os.path.join(
#     os.path.dirname(os.path.dirname(__file__)),
#     "MIID", "miner", "real_image_miner_guide", "seeds",
# )

# Stubs so paused helpers below still parse if left uncommented later.
SCREEN_REPLAY_JSON = os.path.join(
    os.path.dirname(os.path.dirname(__file__)),
    "MIID", "miner", "real_image_miner_guide", "screen_replay.json",
)
SCREEN_REPLAY_QUEUE_DIR = os.path.join(
    os.path.dirname(os.path.dirname(__file__)),
    "MIID", "miner", "real_image_miner_guide", "queue",
)
IOTD_SEEDS_DIR = os.path.join(
    os.path.dirname(os.path.dirname(__file__)),
    "MIID", "miner", "real_image_miner_guide", "seeds",
)

_SCREEN_REPLAY_BLANK = {
    "ready": False,
    "photo_path": "",
    "photo_path_2": "",
    "seed_image": "",
    "date": "",
    "seed_slot": "",
    "camera_used": "",
    "device_photographed": "",
    "capture_variant": "",
    "moire_pixel_grid": False,
    "screen_glare_hotspots": False,
    "perspective_keystone_distortion": False,
    "gamma_contrast_shift": False,
    "edge_crop_cues": False,
}


def _utc_today_str() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%d")


# Phase 4 imports (optional — miner still registers without these).
# submission_builder pulls in image_generator / drand_encrypt / s3_upload, so a
# missing image-generation stack still lands in this ImportError.
try:
    from MIID.miner.drand_encrypt import encrypt_image_for_drand, is_timelock_available
    from MIID.miner.s3_upload import upload_to_s3
    from MIID.miner.submission_builder import (
        build_image_submissions,
        commitment_error,
        generate_image_variations,
        upload_image_variations,
        is_valid_image_bytes as _is_valid_image_bytes,
        is_valid_video_bytes as _is_valid_video_bytes,
    )
    from MIID.miner.image_generator import cycle_estimate
    PHASE4_AVAILABLE = True
except ImportError as _phase4_err:
    PHASE4_AVAILABLE = False

    def cycle_estimate() -> float:
        return 40.0

# Time a response needs after generation ends, taken off the validator's
# deadline before generation is given its share: encrypt + S3 upload per image
# (~3 s, plus room for upload retries), the voice clips when they are
# requested, and a margin for clock skew and the response itself.
UPLOAD_SECONDS_PER_SLOT = 4.0
# Voice asks for five clips a round since P5 C2 (one per style; a validator
# from before sends none and gets one plain clip). The clone is the only part
# of the voice work that needs the GPU: one take with its word check was
# 7.4–9.2 s on 2026-11-25. Retakes run only in the time left over.
VOICE_GPU_SECONDS_PER_CLIP = 9.0
# What a request queued for its voice clips tells the others it needs per
# clip, unless recent takes ran slower: five clips of one take each took
# 57-67 s with the models' move to the GPU (2026-12-24).
VOICE_QUEUED_SECONDS_PER_CLIP = 15.0
# Held back from image generation per clip. 12 s fits about one take on an
# RTX 5060 Ti (~12 s a take with its word check), so a clip with a misheard
# word never got a retake while the images used the rest of the budget
# (2026-12-18). MIID_VOICE_RESERVE_SECONDS raises it: 30 leaves room for 2–3
# takes per clip at ~90 s less image time per five-clip request.
VOICE_RESERVE_SECONDS_PER_CLIP = float(os.environ.get("MIID_VOICE_RESERVE_SECONDS", "12.0"))
# What the voice upload needs after the last take: encrypt, then the clips'
# S3 PUTs in parallel (one PUT took 2–8 s on 2026-11-25).
VOICE_UPLOAD_SECONDS = 10.0
# Latest the voice work may start: the models' move to the GPU, the first
# clip and the upload have to end before the image uploads and the margin.
# The per-clip reserve keeps room for every clip while generation runs; this
# is the tighter figure the start is held to, and clips that no longer fit
# are skipped (clone_voice_request).
VOICE_LATE_SECONDS = 35.0
DEADLINE_MARGIN_SECONDS = float(os.environ.get("MIID_DEADLINE_MARGIN_SECONDS", "30"))


def _trim_heap() -> float:
    """Hand freed heap pages back to the kernel; the process RSS in GB after.

    glibc keeps freed memory in its arenas, and a round's CPU work (CLIP
    checks, image encoding, the voice models' trips to the GPU) leaves
    hundreds of MB behind each time. malloc_trim releases what is free in
    every arena and costs a few milliseconds.
    """
    try:
        import ctypes
        ctypes.CDLL("libc.so.6").malloc_trim(0)
    except Exception:  # noqa: BLE001
        pass
    try:
        with open("/proc/self/status") as f:
            for line in f:
                if line.startswith("VmRSS:"):
                    return int(line.split()[1]) / 1e6
    except Exception:  # noqa: BLE001
        pass
    return 0.0

# Voice challenge (same encrypt/upload stack as Phase 4)
try:
    from MIID.miner.voice_generator import (
        decode_base_voice,
        generate_voice_clone,
        hash_voice_bytes,
        release_worker as release_voice_worker,
        voice_available,
    )
    from MIID.miner import voice_generator as _voice_generator
    from MIID.miner.speech_brain_compare import (
        DEFAULT_MIN_SIMILARITY as VOICE_MIN_SIMILARITY,
        validate_voice_identity,
    )
    from MIID.miner.drand_encrypt import encrypt_image_for_drand, is_timelock_available
    from MIID.miner.s3_upload import upload_to_s3
    VOICE_AVAILABLE = True
except ImportError as _voice_err:
    VOICE_AVAILABLE = False


def _utc_iso(ts: float) -> str:
    return datetime.fromtimestamp(ts, timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


class Miner(BaseMinerNeuron):
    """
    Face Variation Miner Neuron.

    Receives image variation requests from validators and responds with
    encrypted image variations uploaded to S3.

    Configuration:
    - output_path: Directory for saving intermediate results (default: logging_dir/mining_results)
    """

    WHITELISTED_VALIDATORS = {
        "5Dvgtk1bqLycAyyc2VFKvAqmpvoQf5oWsD4qnu6vqbdWSL54": "RoundTable21",
        "5DUB7kNLvvx8Dj7D8tn54N1C7Xok6GodNPQE2WECCaL9Wgpr": "Yanez",
        "5GWzXSra6cBM337nuUU7YTjZQ6ewT2VakDpMj8Pw2i8v8PVs": "Yuma",
        "5HbUFHW4XVhbQvMbSy7WDjvhHb62nuYgP1XBsmmz9E2E2K6p": "OpenTensor",
        "5GQqAhLKVHRLpdTqRg1yc3xu7y47DicJykSpggE2GuDbfs54": "Rizzo",
        "5CAQAgXxoU3NPo1YG5VQKz4Ackh7goNx3TvPD9A6LoqA7FmJ": "Crucible",
        "5FWvVp6yrHq6REqMjreS3bBmwB4ivqsvjCKiRHnutMS5QK54": "UID64",
        "5FeKsRjZ6zYiX1VNwoDqHJKTToMbks1bstr9ah9VGaPX9DGg": "UID139",
        "5GuPvuyKBJAWQbEGAkMbfRpG5qDqqhML8uDVSWoFjqcKKvDU": "Testnet_omar",
        "5CnkkjPdfsA6jJDHv2U6QuiKiivDuvQpECC13ffdmSDbkgtt": "Testnet_asem",
    }

    def __init__(self, config=None):
        super(Miner, self).__init__(config=config)

        # GPU memory creep guards (MIID/miner/gpu_health.py): trace where live
        # GPU memory was allocated, and restart cleanly before the card fills.
        gpu_health.start_trace()
        gpu_health.start_recycler(lambda: not SCHEDULER.idle(), resident_gpu_bytes)

        self.output_path = os.path.join(self.config.logging.logging_dir, "mining_results")
        os.makedirs(self.output_path, exist_ok=True)
        bt.logging.info(f"Mining results will be saved to: {self.output_path}")
        bt.logging.info(
            "Response budgets (s from the validator's send time, MIID_VALIDATOR_BUDGETS): "
            + (", ".join(f"{k} {v:.0f}" for k, v in RESPONSE_BUDGETS.items()) or "none")
        )

        # Every validator approach is archived here: what was asked, what was
        # submitted, and why anything was dropped. Lands in the checkout at
        # miner_requests/ (gitignored), not under ~/.bittensor. Metadata only
        # unless MIID_ARCHIVE_IMAGES is set — see MIID/miner/request_archive.py.
        self.request_archive_dir = resolve_archive_dir()
        if archive_enabled():
            bt.logging.info(
                f"Request archive: {self.request_archive_dir} "
                f"(media {'kept' if archive_images_enabled() else 'not kept'} — "
                f"set MIID_ARCHIVE_IMAGES=1 to keep it)"
            )
        else:
            bt.logging.warning(
                "Request archive: DISABLED (MIID_ARCHIVE_ENABLED=0). Requests and "
                "submissions will not be stored."
            )

        self.axon.verify_fns[IdentitySynapse.__name__] = self._verify_validator_request

        if PHASE4_AVAILABLE:
            bt.logging.info("Phase 4 image generation: ENABLED")
            # The screen_replay composite is checked against Passive Liveness
            # v3 before it ships (MIID/miner/liveness_check.py), signed with
            # this miner's hotkey.
            from MIID.miner import liveness_check
            liveness_check.configure(self.wallet)
            bt.logging.info(
                f"Screen replay: /is_live check {'on' if liveness_check.available() else 'off'} "
                f"({liveness_check.API_URL}, one call per {liveness_check.spacing():.0f}s)"
            )
            # P5 C2: the owner's exact face grade (/face_grade) — each face
            # slot's takes are graded and the best graded one ships
            # (MIID/miner/grade_check.py). Access is probed in the background.
            from MIID.miner import grade_check
            grade_check.configure(self.wallet)

            forced_model = os.environ.get("MIID_MODEL", "").strip() or "(unset -> flux_klein)"
            inference_steps = os.environ.get("MIID_INFERENCE_STEPS", "6").strip()
            guidance_scale = os.environ.get("MIID_GUIDANCE_SCALE", "3.5").strip()
            flux_device = os.environ.get("FLUX_DEVICE", "(auto)").strip()
            enable_offload = os.environ.get("MIID_ENABLE_CPU_OFFLOAD", "(default)").strip()
            try:
                from MIID.miner.models._cuda_place import offload_mode as _offload_mode
                offload = _offload_mode()
            except Exception:  # noqa: BLE001
                offload = "(unknown)"
            alloc_conf = os.environ.get("PYTORCH_CUDA_ALLOC_CONF", "(unset)").strip()
            bt.logging.info(
                f"Phase 4 env: MIID_MODEL={forced_model} "
                f"MIID_INFERENCE_STEPS={inference_steps} MIID_GUIDANCE_SCALE={guidance_scale} "
                f"FLUX_DEVICE={flux_device} MIID_ENABLE_CPU_OFFLOAD={enable_offload} "
                f"offload mode={offload} PYTORCH_CUDA_ALLOC_CONF={alloc_conf}"
            )

            try:
                import torch as _torch
                if _torch.cuda.is_available():
                    _props = _torch.cuda.get_device_properties(0)
                    bt.logging.info(
                        f"CUDA device: {_props.name} "
                        f"({_props.total_memory / 1024 ** 3:.2f} GiB total)"
                    )
                else:
                    bt.logging.info("CUDA device: (not available - using CPU/MPS)")
            except Exception as _e:
                bt.logging.debug(f"Could not query CUDA device info: {_e}")

            # torch sizes its CPU thread pool from the host's core count, but a
            # container's cgroup quota can be far lower (128 advertised vs a
            # 15.36-core quota here on 2026-10-13). Oversubscribed CPU work then
            # crawls: a 0.4 s CLIP background check took 62 s. Cap the pool to
            # the quota; MIID_TORCH_THREADS overrides.
            try:
                import torch as _torch
                from MIID.miner.background_check import cpu_quota as _cpu_quota
                _quota = _cpu_quota()
                _want = int(os.environ.get("MIID_TORCH_THREADS", "0")) or _quota
                if _torch.get_num_threads() > _want:
                    _torch.set_num_threads(_want)
                    bt.logging.info(
                        f"CPU threads for torch: {_want} (host advertises "
                        f"{os.cpu_count()}, cgroup quota {_quota})"
                    )
            except Exception as _e:
                bt.logging.debug(f"Could not cap torch threads: {_e}")

            if not (os.environ.get("HF_TOKEN") or os.environ.get("HUGGINGFACE_TOKEN")):
                bt.logging.warning(
                    "Missing Hugging Face token. Set HF_TOKEN or HUGGINGFACE_TOKEN in your "
                    'environment, e.g. export HF_TOKEN="hf_..."'
                )
        if VOICE_AVAILABLE and voice_available():
            bt.logging.info(
                f"Voice challenge: enabled in-process ({_voice_generator.describe()}, "
                f"identity floor {VOICE_MIN_SIMILARITY})"
            )
            # Loads the weights into CPU memory in the background so the
            # first voice request does not pay for it (MIID_VOICE_PRELOAD).
            _voice_generator.preload_async()
        elif VOICE_AVAILABLE:
            bt.logging.warning(
                "Voice challenge: voice packages not installed — will return no "
                "voice submissions. Run scripts/miner/setup_voice.sh (installs "
                "into miner_env) to enable it."
            )
        else:
            bt.logging.info(
                "Voice challenge: helpers unavailable — will return no voice submissions."
            )

        if not PHASE4_AVAILABLE:
            bt.logging.warning(
                "Phase 4 image generation: DISABLED (missing packages). "
                "Install with: pip install -r requirements-miner.txt  "
                "See docs/miner.md for the full setup."
            )

    async def _verify_validator_request(self, synapse: IdentitySynapse) -> None:
        """
        Rejects any RPC not cryptographically proven to come from a whitelisted validator.
        Raises NotVerifiedException (→ 401) if anything is missing or incorrect.
        """
        if synapse.dendrite is None:
            msg = "Rejecting request: missing dendrite terminal."
            bt.logging.warning(msg)
            raise NotVerifiedException("Missing dendrite terminal in request")

        hotkey    = synapse.dendrite.hotkey
        nonce     = synapse.dendrite.nonce
        uuid      = synapse.dendrite.uuid
        body_hash = synapse.computed_body_hash

        if hotkey not in self.WHITELISTED_VALIDATORS:
            msg = f"Rejecting request: validator hotkey not in WHITELISTED_VALIDATORS: {hotkey}"
            bt.logging.warning(msg)
            raise NotVerifiedException(f"{hotkey} is not a whitelisted validator")

        message = (
            f"nonce: {nonce}. "
            f"hotkey {hotkey}. "
            f"self hotkey {self.wallet.hotkey.ss58_address}. "
            f"uuid {uuid}. "
            f"body hash {body_hash} "
        )
        bt.logging.info(f"Verifying message: {message}")

        try:
            await self.axon.default_verify(synapse)
        except NotVerifiedException as e:
            bt.logging.warning(f"default_verify failed for whitelisted hotkey {hotkey}: {e}")
            raise

        bt.logging.info(f"Verified call from {self.WHITELISTED_VALIDATORS[hotkey]} ({hotkey})")

    async def forward(self, synapse: IdentitySynapse) -> IdentitySynapse:
        """
        Process image variation and/or voice clone requests.

        Generates face image variations and/or a voice-cloned WAV, encrypts
        with drand timelock, uploads to S3, and returns S3 submission refs.

        The work runs in a worker thread and takes its turn on the GPU through
        gpu_scheduler.SCHEDULER (earliest deadline first). Running it inline,
        as before, blocked the axon's event loop: the next validator's request
        was not even read until this one finished, while its timeout ran.

        Args:
            synapse: IdentitySynapse containing image_request and/or voice_request

        Returns:
            The synapse with s3_submissions and/or voice_s3_submissions populated
        """
        with gpu_health.inflight():  # no clean-restart recycle while a request runs
            return await self._forward(synapse)

    async def _forward(self, synapse: IdentitySynapse) -> IdentitySynapse:
        received = time.time()
        deadline, sent_at = self._request_deadline(synapse, received)
        if synapse.image_request is None and synapse.voice_request is None:
            # Nothing to generate: answer without queueing for the GPU. Such
            # probes (RoundTable21 sends them) sat 967 s in the queue on
            # 2026-10-14 and, as phase-0 waiters, made every running request
            # hand its retries over to them.
            timing = {
                "sent_at_utc": _utc_iso(sent_at) if sent_at else None,
                "received_at_utc": _utc_iso(received),
                "queue_wait_seconds": 0.0,
                "gpu_wait_seconds": 0.0,
                "deadline_utc": _utc_iso(deadline),
            }
            return await asyncio.to_thread(self._forward_body, synapse, deadline, timing, None)
        workload = self._workload_estimate(synapse)
        return await asyncio.to_thread(
            self._forward_on_gpu, synapse, received, sent_at, deadline, workload,
        )

    def _request_deadline(
        self, synapse: IdentitySynapse, now: float,
    ) -> Tuple[float, Optional[float]]:
        """(deadline, sent_at) for a request, both wall-clock seconds.

        The validator stamps its send time into the nonce (time.time_ns()) and
        stops waiting synapse.timeout seconds later, or sooner for validators
        with a budget in response_budget (Yuma, Rizzo). Its clock and ours
        agreed within ~2 s over a week of logs; a nonce that is missing, from
        the future or older than two timeouts falls back to "now + timeout".
        """
        timeout = float(getattr(synapse, "timeout", None) or 120.0)
        dendrite = getattr(synapse, "dendrite", None)
        budget = budget_for(getattr(dendrite, "hotkey", None), self.WHITELISTED_VALIDATORS)
        limit = timeout if budget is None else min(timeout, budget)
        nonce = getattr(dendrite, "nonce", None)
        try:
            sent_at = int(nonce) / 1e9
        except (TypeError, ValueError):
            sent_at = None
        if sent_at is None or sent_at > now + 5.0 or sent_at < now - 2 * timeout:
            return now + limit, None
        return sent_at + limit, sent_at

    def _post_generation_reserve(self, synapse: IdentitySynapse) -> float:
        """Seconds the response needs after image generation ends."""
        slots = len(getattr(synapse.image_request, "variation_requests", None) or []) \
            if synapse.image_request is not None else 0
        voice = (
            self._voice_clip_count(synapse) * VOICE_RESERVE_SECONDS_PER_CLIP + VOICE_UPLOAD_SECONDS
            if synapse.voice_request is not None else 0.0
        )
        return slots * UPLOAD_SECONDS_PER_SLOT + voice + DEADLINE_MARGIN_SECONDS

    def _squeeze_voice_reserve(
        self, synapse: IdentitySynapse, deadline: float, reserve: float,
    ) -> float:
        """Shrink the voice part of ``reserve`` when the full reserve would
        leave the images no first pass.

        A request that waited out other validators' work used to reach the GPU
        with ~100–160 s left, all of it held back for voice (5 clips x
        MIID_VOICE_RESERVE_SECONDS) and the upload: no image was generated and
        the round went out with voice only — 5 of 130 requests on 2026-12-20/21,
        each a face score of 0 if live KAV sampled it. Voice degrades by itself
        (fewer takes per clip, see clone_voice_request); a face slot without
        its one attempt is simply missing. So under that pressure voice keeps
        only its minimum (one take per clip) and the images get the rest.
        """
        if synapse.image_request is None or synapse.voice_request is None:
            return reserve
        slots = len(getattr(synapse.image_request, "variation_requests", None) or [])
        if not slots:
            return reserve
        left = deadline - time.time()
        first_pass = slots * cycle_estimate()
        if left - reserve >= first_pass:
            return reserve
        clips = self._voice_clip_count(synapse)
        minimum = (
            slots * UPLOAD_SECONDS_PER_SLOT
            + clips * VOICE_GPU_SECONDS_PER_CLIP + VOICE_UPLOAD_SECONDS
            + DEADLINE_MARGIN_SECONDS
        )
        squeezed = max(minimum, min(reserve, left - first_pass))
        if squeezed < reserve:
            bt.logging.warning(
                f"Only {left:.0f}s left: voice reserve cut from {reserve:.0f}s to "
                f"{squeezed:.0f}s so the images get {left - squeezed:.0f}s "
                f"(a first pass needs ~{first_pass:.0f}s)."
            )
        return squeezed

    @staticmethod
    def _voice_clip_count(synapse: IdentitySynapse) -> int:
        """Voice clips this request asks for (one per variation, or one plain clip)."""
        if synapse.voice_request is None:
            return 0
        return max(1, len(getattr(synapse.voice_request, "variation_requests", None) or []))

    def _workload_estimate(self, synapse: IdentitySynapse) -> float:
        """Minimum GPU time this request needs: one attempt per slot, plus one take per voice clip.

        Encryption and upload run after the GPU has been handed back, so they
        are not part of what the queue waits for.
        """
        slots = len(getattr(synapse.image_request, "variation_requests", None) or []) \
            if synapse.image_request is not None else 0
        voice = self._voice_clip_count(synapse) * VOICE_GPU_SECONDS_PER_CLIP
        return slots * cycle_estimate() + voice

    def _forward_on_gpu(
        self,
        synapse: IdentitySynapse,
        received: float,
        sent_at: Optional[float],
        deadline: float,
        workload: float,
    ) -> IdentitySynapse:
        """Wait for the GPU (earliest deadline first), then run the request.

        The turn is held for generation and the voice clone only; the body
        hands it back before encrypting and uploading.
        """
        with SCHEDULER.acquire(deadline, workload) as turn:
            started = time.time()
            timing = {
                "sent_at_utc": _utc_iso(sent_at) if sent_at else None,
                "received_at_utc": _utc_iso(received),
                "queue_wait_seconds": round(started - (sent_at or received), 1),
                "gpu_wait_seconds": round(turn.waited, 1),
                "deadline_utc": _utc_iso(deadline),
            }
            bt.logging.info(
                f"Request sent {started - (sent_at or received):.0f}s ago "
                f"(waited {turn.waited:.0f}s for the GPU); "
                f"{deadline - started:.0f}s left before its deadline."
            )
            return self._forward_body(synapse, deadline, timing, turn)

    def _forward_body(
        self, synapse: IdentitySynapse, deadline: float, timing: dict,
        turn: Optional[Turn] = None,
    ) -> IdentitySynapse:
        """The request itself (see forward).

        Runs with the GPU held (``turn``) through generation and the voice
        clone, releases it, then encrypts and uploads. During retries the GPU
        is handed to any request still waiting for its first pass.
        """
        run_id = int(time.time())
        timeout = getattr(synapse, 'timeout', 120.0)
        start_time = time.time()
        bt.logging.info(f"Starting run {run_id}, timeout={timeout:.1f}s")

        record = self._new_archive_record(synapse)
        if record is not None:
            record["timing"] = timing

        reserve = self._post_generation_reserve(synapse)
        reserve = self._squeeze_voice_reserve(synapse, deadline, reserve)
        image_deadline = deadline - reserve

        def retry_cutoff() -> Optional[float]:
            # Hand the GPU over in time for every queued request to make its
            # own deadline; our upload/voice still has to fit before that.
            cutoff = queue_cutoff(SCHEDULER.waiting())
            return None if cutoff is None else cutoff - reserve

        def yield_gpu(latest_restart: float, phase: int = 1) -> Optional[float]:
            # Before each retry or polish attempt: queued work that is more
            # urgent — any first pass, an identity rescue when this is an edit
            # retry or polish, an earlier-deadline request at the same phase
            # — goes first; this request queues again at ``phase`` and gives
            # up when it could not restart by latest_restart.
            if turn is None or not SCHEDULER.waiting_ahead(phase, deadline):
                return 0.0
            # The first pass is done: while queued, this request needs only
            # one more attempt and its voice clips, not a whole first pass —
            # the workload others' queue_cutoff reserves for it.
            turn.workload = (
                cycle_estimate()
                + self._voice_clip_count(synapse) * VOICE_GPU_SECONDS_PER_CLIP
            )
            bt.logging.info(
                "More urgent work is queued for the GPU — handing it over before "
                f"{'an identity rescue' if phase == 1 else 'a retry or polish'}."
            )
            return turn.yield_turn(phase=phase, until=latest_restart)

        def step_aside(slots_left: int, settle: Callable[[], None]) -> float:
            # Between two first attempts: a queued request whose images are
            # done and whose voice clips are due before ours goes first when
            # one more of our images would cost it clips, as long as our own
            # first pass still fits afterwards (2026-12-24 19:38: voice waited
            # 135 s behind a first pass with minutes to spare, and lost two
            # clips).
            if turn is None:
                return 0.0
            ahead = SCHEDULER.first_in_line(deadline)
            now, cycle = time.time(), cycle_estimate()
            if not any(voice and due - need <= now + cycle for due, need, voice in ahead):
                return 0.0
            if now + sum(need for _, need, _ in ahead) + slots_left * cycle > image_deadline:
                return 0.0
            settle()
            # What is left of ours, so that their retakes stop in time for it.
            turn.workload = slots_left * cycle + reserve
            bt.logging.info(
                "Another request's voice clips are due sooner — lending it the GPU "
                f"with {slots_left} first attempt(s) to go."
            )
            waited = turn.yield_turn(phase=0) or 0.0
            bt.logging.info(f"Back on the GPU after {waited:.0f}s; continuing the first pass.")
            return waited

        def queue_for_voice(until: float, upload_reserve: float) -> bool:
            # Queue with what the clips and the upload really need, so that
            # whoever holds the GPU stops its optional work in time.
            per_clip = max(VOICE_QUEUED_SECONDS_PER_CLIP, _voice_generator.take_estimate() or 0.0)
            turn.voice = True
            turn.workload = (
                self._voice_clip_count(synapse) * per_clip + VOICE_UPLOAD_SECONDS + upload_reserve
            )
            waited = turn.reacquire(phase=0, until=until)
            if waited is not None and waited >= 1.0:
                bt.logging.info(f"Voice: waited {waited:.0f}s for the GPU.")
            return waited is not None

        synapse.s3_submissions = []
        synapse.voice_s3_submissions = []

        if synapse.image_request is None and synapse.voice_request is None:
            bt.logging.warning(
                "Received synapse with no image_request and no voice_request; "
                "returning empty response."
            )
            self._finish_archive_record(record, outcome="no_request", submissions=[])
            return synapse

        # Per-variation outcomes and the run's model choice, collected for the
        # archive so a past round can be explained without re-reading logs.
        s3_submissions: List[S3Submission] = []
        report: List[dict] = []
        meta: dict = {}
        pipeline_error = None
        outcome = None
        voice_summary = None
        batch = None       # generated variations, uploaded once the GPU is released
        voice_clips: List[Tuple[str, bytes]] = []  # (variation_type, clone_wav), likewise

        # --- Image path (unchanged when image_request present) ---
        if synapse.image_request is not None:
            req = synapse.image_request
            # # --- PAUSED: IOTD seed logging + persist (restore later) ---
            # today_label = req.daily_seed_filename or "(none)"
            # if req.daily_seed_date:
            #     today_label = f"{today_label} [{req.daily_seed_date} UTC]"
            # tomorrow_label = req.tomorrow_seed_filename or "(none)"
            # if req.tomorrow_seed_date:
            #     tomorrow_label = f"{tomorrow_label} [{req.tomorrow_seed_date} UTC]"
            # bt.logging.info(
            #     f"Received 3 images: "
            #     f"IMAGE 1 (face variations)='{req.image_filename}' | "
            #     f"IMAGE 2 (today IOTD)='{today_label}' | "
            #     f"IMAGE 3 (tomorrow IOTD)='{tomorrow_label}'"
            # )
            # self._persist_iotd_seeds(req)
            bt.logging.info(
                f"Received image request: face='{req.image_filename}', "
                f"variations={len(req.variation_requests)}"
            )

            bt.logging.info("Processing image variation request")

            if not PHASE4_AVAILABLE:
                bt.logging.warning(
                    "Phase 4: Received image request but packages are not installed. "
                    "Install with: pip install -r requirements-miner.txt"
                )
                outcome = "phase4_unavailable"
                pipeline_error = "image-generation packages not installed"
            else:
                try:
                    # Generation only; encryption and upload run after the
                    # GPU has been handed back (below).
                    batch = generate_image_variations(
                        req,
                        self.wallet.hotkey,
                        report=report,
                        meta=meta,
                        deadline=image_deadline,
                        retry_cutoff_fn=retry_cutoff,
                        yield_fn=yield_gpu,
                        step_aside_fn=step_aside,
                    )
                except Exception as e:
                    bt.logging.error(f"Phase 4: Failed to generate variations: {e}")
                    pipeline_error = f"{type(e).__name__}: {e}"
                    batch = None

                # # --- PAUSED: real screen-replay submission (restore later) ---
                # # Try to attach a real screen-replay submission (active slot, or a
                # # due capture from queue/ if the active one is for tomorrow).
                # sr_sub = self._try_screen_replay_submission(req)
                # if sr_sub is not None:
                #     s3_submissions.append(sr_sub)

                synapse.s3_submissions = s3_submissions
        else:
            outcome = "no_image_request"

        # --- Voice clones: the last thing that needs the GPU ---
        if synapse.voice_request is not None:
            voice_variations = [
                f"{v.type}({v.noise})"
                for v in synapse.voice_request.variation_requests or []
            ]
            bt.logging.info(
                f"Received voice request: file='{synapse.voice_request.voice_filename}', "
                f"lang={synapse.voice_request.language}, "
                f"text={synapse.voice_request.target_text!r}, "
                f"variations=[{', '.join(voice_variations)}]"
            )
            voice_summary = {
                "voice_filename": synapse.voice_request.voice_filename,
                "language": synapse.voice_request.language,
                "target_text": synapse.voice_request.target_text,
                "challenge_id": synapse.voice_request.challenge_id,
                "variations": voice_variations,
            }
            # The image uploads still have to fit in after the clone.
            upload_reserve = (
                (len(batch["variations"]) if batch else 0) * UPLOAD_SECONDS_PER_SLOT
                + DEADLINE_MARGIN_SECONDS
            )
            voice_latest_start = deadline - VOICE_LATE_SECONDS - upload_reserve
            if not VOICE_AVAILABLE:
                bt.logging.info(
                    "Voice: helper modules unavailable — returning no voice submission."
                )
                voice_summary["outcome"] = "voice_unavailable"
            elif time.time() > voice_latest_start:
                # A voice clone now would make the whole response late, and a
                # late response scores nothing.
                bt.logging.warning(
                    f"Voice: skipped, only {deadline - time.time():.0f}s left "
                    "before its deadline."
                )
                voice_summary["outcome"] = "skipped_deadline"
            elif (
                turn is not None and not turn.held
                and not queue_for_voice(voice_latest_start, upload_reserve)
            ):
                # The retries handed the GPU over and the queue did not come
                # back round in time.
                bt.logging.warning(
                    "Voice: skipped, the GPU did not come back in time for the clone."
                )
                voice_summary["outcome"] = "skipped_deadline"
            else:
                free_gpu_models()  # the image weights make room for the voice models
                voice_started = time.time()
                voice_summary["clips"] = []
                try:
                    voice_clips = self.clone_voice_request(
                        synapse, save_dir=self._archive_voice_dir(record),
                        deadline=deadline - upload_reserve - VOICE_UPLOAD_SECONDS,
                        clips_report=voice_summary["clips"],
                    )
                    voice_summary["outcome"] = "generated" if voice_clips else "empty"
                    if not voice_clips:
                        bt.logging.info("Voice: no submission this round.")
                except Exception as e:
                    bt.logging.error(f"Voice: Failed to clone the voice: {e}")
                    voice_clips = []
                    voice_summary["outcome"] = "error"
                    voice_summary["error"] = f"{type(e).__name__}: {e}"
                finally:
                    # Parks the voice models in CPU memory so their VRAM is
                    # free for the next round's FLUX run, unless
                    # MIID_VOICE_KEEP_LOADED is set.
                    release_voice_worker()
                voice_summary["seconds"] = round(time.time() - voice_started, 2)

        # --- Nothing below needs the GPU: hand it to the next request ---
        if turn is not None:
            turn.release()

        if batch is not None:
            try:
                s3_submissions = upload_image_variations(
                    batch, synapse.image_request, self.wallet.hotkey,
                    report=report, meta=meta,
                    save_images_dir=self._archive_media_dir(record, synapse.image_request),
                )
                bt.logging.info(f"Phase 4: Generated {len(s3_submissions)} S3 submissions")
            except Exception as e:
                bt.logging.error(f"Phase 4: Failed to upload variations: {e}")
                pipeline_error = f"{type(e).__name__}: {e}"
                s3_submissions = []
            synapse.s3_submissions = s3_submissions

        if voice_clips and voice_summary is not None:
            try:
                voice_subs = self.upload_voice_clone(synapse, voice_clips)
                if voice_subs:
                    bt.logging.info(f"Voice: Generated {len(voice_subs)} S3 submissions")
                else:
                    bt.logging.info("Voice: no submission this round.")
                synapse.voice_s3_submissions = voice_subs
                voice_summary["outcome"] = "submitted" if voice_subs else "empty"
            except Exception as e:
                bt.logging.error(f"Voice: Failed to upload the clone: {e}")
                synapse.voice_s3_submissions = []
                voice_summary["outcome"] = "error"
                voice_summary["error"] = f"{type(e).__name__}: {e}"
            voice_summary["submissions"] = [
                s.s3_key for s in synapse.voice_s3_submissions or []
            ]

        total_time = time.time() - start_time
        rss_gb = _trim_heap()
        bt.logging.info(
            f"Request completed in {total_time:.2f}s of {timeout:.1f}s allowed "
            f"({deadline - time.time():.0f}s before its deadline); "
            f"process RSS {rss_gb:.1f} GB."
        )

        if outcome is None:
            outcome = ("error" if pipeline_error else
                       "submitted" if s3_submissions else "empty")
        self._finish_archive_record(
            record,
            outcome=outcome,
            submissions=s3_submissions,
            report=report,
            meta=meta,
            error=pipeline_error,
            screen_replay=self._describe_screen_replay(None),
            voice=voice_summary,
        )

        return synapse

    # ------------------------------------------------------------------
    # Request archive
    #
    # None of these may raise: archiving is bookkeeping, and a failure to
    # write a record must never turn into a failed response to a validator.
    # ------------------------------------------------------------------

    def _new_archive_record(self, synapse: IdentitySynapse) -> Optional[dict]:
        """Open an archive record for this approach."""
        if not archive_enabled():
            return None
        try:
            hotkey = getattr(getattr(synapse, "dendrite", None), "hotkey", None)
            return new_record(
                "miner",
                image_request=synapse.image_request,
                validator_hotkey=hotkey,
                validator_name=self.WHITELISTED_VALIDATORS.get(hotkey),
                miner_hotkey=self.wallet.hotkey.ss58_address,
            )
        except Exception as e:
            bt.logging.debug(f"request_archive: could not open record: {e}")
            return None

    def _archive_media_dir(self, record: Optional[dict], image_request) -> Optional[str]:
        """Media directory for this record, and the seeds written into it.

        Returns None unless MIID_ARCHIVE_IMAGES is set, in which case the
        generated variations are written there by the submission builder.
        """
        if record is None or not archive_images_enabled():
            return None
        try:
            save_request_media(record, image_request, self.request_archive_dir)
            target = media_dir(record, self.request_archive_dir)
            return str(target) if target else None
        except Exception as e:
            bt.logging.debug(f"request_archive: could not prepare media dir: {e}")
            return None

    def _archive_voice_dir(self, record: Optional[dict]) -> Optional[str]:
        """Media directory for this record's voice clips, or None.

        Same MIID_ARCHIVE_IMAGES switch as the images: when it is on, the
        reference WAV the validator sent and the clone that was generated are
        written next to the variations by process_voice_request. The seeds
        are not rewritten here — _archive_media_dir already did that.
        """
        if record is None or not archive_images_enabled():
            return None
        try:
            target = media_dir(record, self.request_archive_dir)
            return str(target) if target else None
        except Exception as e:
            bt.logging.debug(f"request_archive: could not prepare voice media dir: {e}")
            return None

    @staticmethod
    def _archive_voice_clip(save_dir: Optional[str], name: str, data: bytes) -> None:
        """Write one voice clip into the archive.

        Never raises: archiving is bookkeeping and must not cost a submission.
        """
        if not save_dir or not data:
            return
        try:
            safe = "".join(c if (c.isalnum() or c in "-_.") else "_" for c in name)[:96]
            with open(os.path.join(save_dir, safe), "wb") as f:
                f.write(data)
        except Exception as e:
            bt.logging.debug(f"request_archive: could not save voice clip {name}: {e}")

    @staticmethod
    def _describe_screen_replay(submission: Optional[S3Submission]) -> dict:
        """Summarize whether a real capture rode along with this response."""
        if submission is None:
            return {"attached": False}
        uav = submission.screen_replay_uav
        return {
            "attached": True,
            "s3_key": submission.s3_key,
            "s3_key_angle2": submission.s3_key_angle2,
            "image_hash": submission.image_hash,
            "image_hash_angle2": submission.image_hash_angle2,
            "capture_variant": getattr(uav, "capture_variant", None),
            "seed_image": getattr(uav, "seed_image", None),
            "date": getattr(uav, "date", None),
        }

    def _finish_archive_record(self, record: Optional[dict], **fields) -> None:
        """Close and write a record. Swallows every failure by design."""
        if record is None:
            return
        try:
            record_outcome(record, **fields)
            write_record(record, self.request_archive_dir)
        except Exception as e:
            bt.logging.warning(f"request_archive: could not store record: {e}")

    def _persist_iotd_seeds(self, image_request) -> None:
        """Write today's and tomorrow's IOTD to disk for screen-replay captures.

        Files land in MIID/miner/real_image_miner_guide/seeds/ as
        today_<filename> and tomorrow_<filename>, plus a seeds.json index
        that submit_real_photo.py reads.
        """
        slots = [
            ("today", image_request.daily_seed_image, image_request.daily_seed_filename, image_request.daily_seed_date),
            ("tomorrow", image_request.tomorrow_seed_image, image_request.tomorrow_seed_filename, image_request.tomorrow_seed_date),
        ]
        if not any(b64 for _, b64, _, _ in slots):
            return

        os.makedirs(IOTD_SEEDS_DIR, exist_ok=True)
        meta = {}
        for slot, b64, filename, seed_date in slots:
            if not b64 or not filename:
                continue
            try:
                raw = base64.b64decode(b64)
            except Exception as e:
                bt.logging.warning(f"Could not decode {slot} IOTD: {e}")
                continue
            ext = os.path.splitext(filename)[1] or ".png"
            saved_name = f"{slot}_{filename}" if not filename.startswith(f"{slot}_") else filename
            if os.path.splitext(saved_name)[1] == "":
                saved_name = f"{saved_name}{ext}"
            path = os.path.join(IOTD_SEEDS_DIR, saved_name)
            try:
                with open(path, "wb") as f:
                    f.write(raw)
            except Exception as e:
                bt.logging.warning(f"Could not save {slot} IOTD to {path}: {e}")
                continue
            meta[slot] = {
                "filename": filename,
                "seed_date": seed_date,
                "path": path,
            }
            bt.logging.info(
                f"Saved {slot} IOTD: {filename} ({len(raw)} bytes) -> {path}"
            )

        # Drop stale files only for slots we just rewrote (don't wipe tomorrow
        # just because this validator only sent today).
        keep = {os.path.basename(info["path"]) for info in meta.values()}
        written_slots = set(meta.keys())
        try:
            for name in os.listdir(IOTD_SEEDS_DIR):
                if name in ("seeds.json", ".gitkeep") or name in keep:
                    continue
                slot_prefix = name.split("_", 1)[0]
                if slot_prefix in written_slots:
                    try:
                        os.remove(os.path.join(IOTD_SEEDS_DIR, name))
                    except Exception:
                        pass
        except Exception:
            pass

        meta_path = os.path.join(IOTD_SEEDS_DIR, "seeds.json")
        existing = {}
        if os.path.exists(meta_path):
            try:
                with open(meta_path, "r") as f:
                    existing = json.load(f) or {}
            except Exception:
                existing = {}
        existing.update(meta)
        try:
            with open(meta_path, "w") as f:
                json.dump(existing, f, indent=2)
        except Exception as e:
            bt.logging.warning(f"Could not write seeds.json: {e}")

    def is_valid_image_bytes(self, image_bytes: bytes) -> bool:
        """Validate whether raw bytes represent a valid image."""
        return _is_valid_image_bytes(image_bytes)

    def is_valid_video_bytes(self, video_bytes: bytes, suffix: str = "") -> bool:
        """Lightweight check that bytes look like a short screen-replay video."""
        return _is_valid_video_bytes(video_bytes, suffix=suffix)

    def process_image_request(
        self,
        synapse: IdentitySynapse,
        *,
        report: Optional[List[dict]] = None,
        meta: Optional[dict] = None,
        save_images_dir: Optional[str] = None,
        deadline: Optional[float] = None,
        retry_cutoff_fn=None,
    ) -> List[S3Submission]:
        """
        Process an image variation request end-to-end.

        Generates image variations via FLUX, validates face identity,
        encrypts with drand timelock, uploads to S3, and returns
        S3 submission objects.

        The pipeline itself lives in MIID/miner/submission_builder.py so that
        `python -m MIID.miner.dry_run_submission` can exercise this same code
        offline, without a validator query.

        Args:
            synapse: IdentitySynapse with image_request
            report: Optional list collecting one entry per variation, for the
                request archive.
            meta: Optional dict collecting the run's model choice and counts.
            save_images_dir: Optional directory for the unencrypted variations
                (set only when MIID_ARCHIVE_IMAGES is on).
            deadline: Wall-clock time image generation must end by.
            retry_cutoff_fn: Extra cap on retries from the request queue.

        Returns:
            List of S3Submission objects
        """
        return build_image_submissions(
            synapse.image_request,
            self.wallet.hotkey,
            report=report,
            meta=meta,
            save_images_dir=save_images_dir,
            deadline=deadline,
            retry_cutoff_fn=retry_cutoff_fn,
        )

    def clone_voice_request(
        self, synapse: IdentitySynapse, save_dir: Optional[str] = None,
        deadline: Optional[float] = None, clips_report: Optional[List[dict]] = None,
    ) -> List[Tuple[str, bytes]]:
        """The GPU half of a voice request: decode, then clone and check the
        speaker once per requested variation.

        Returns ``[(variation_type, clone_wav), ...]`` for upload_voice_clone,
        one per clip worth submitting (empty when there is none). The clones
        and the SpeechBrain checks are the only parts that need the GPU; the
        live miner hands it back before encrypting and uploading.

        Args:
            synapse: IdentitySynapse with voice_request
            save_dir: Optional directory for the unencrypted reference and
                clone WAVs (set only when MIID_ARCHIVE_IMAGES is on). Each
                clone is written as soon as it is generated, so a clip that is
                then dropped by the identity check or fails to upload is still
                there to listen to.
            deadline: Wall-clock time the last clip's last take must end by.
                A clip that could not make it is skipped, and the time left is
                shared evenly between the clips still to come, so retakes on
                the first ones cannot cost the last ones their turn.
            clips_report: Optional list that receives one summary per
                requested clip (for the request archive).
        """
        voice_request = synapse.voice_request
        if not voice_request or not VOICE_AVAILABLE:
            return []

        try:
            bt.logging.info(f"Voice: Decoding base voice: {voice_request.voice_filename}")
            base_wav = decode_base_voice(voice_request.base_voice)
        except Exception as e:
            bt.logging.error(f"Voice: could not decode the reference: {e}")
            return []
        self._archive_voice_clip(
            save_dir,
            f"voice_reference__{voice_request.voice_filename or 'reference.wav'}",
            base_wav,
        )

        # A validator from before P5 C2 sends no variations: one plain clip.
        variations = list(getattr(voice_request, "variation_requests", None) or []) or [None]
        clips: List[Tuple[str, bytes]] = []
        for index, variation in enumerate(variations):
            variation_type = getattr(variation, "type", None) or "voice"
            noise = getattr(variation, "noise", "") or ""
            entry = {"type": variation_type, "noise": noise}
            if clips_report is not None:
                clips_report.append(entry)

            now = time.time()
            if deadline is not None and index > 0 and now + VOICE_GPU_SECONDS_PER_CLIP > deadline:
                bt.logging.warning(
                    f"Voice: {variation_type} skipped, only {deadline - now:.0f}s left for voice."
                )
                entry["outcome"] = "skipped_deadline"
                continue
            clips_left = len(variations) - index
            clip_deadline = None if deadline is None else now + (deadline - now) / clips_left

            def wrap_up(started: float = now, clips_left: int = clips_left) -> Optional[float]:
                # The time left before the queue needs the GPU is shared
                # between the clips the same way as the time to our deadline.
                cutoff = voice_cutoff(SCHEDULER.waiting())
                return None if cutoff is None else started + (cutoff - started) / clips_left

            try:
                generated_wav = generate_voice_clone(
                    base_wav_bytes=base_wav,
                    target_words=list(voice_request.target_words or []),
                    language=voice_request.language or "en",
                    target_text=getattr(voice_request, "target_text", "") or "",
                    variation_type=variation_type,
                    noise=noise,
                    variation_detail=getattr(variation, "detail", "") or "",
                    deadline=clip_deadline,
                    wrap_up=wrap_up,
                )
            except Exception as e:
                bt.logging.error(f"Voice: {variation_type} clone failed: {e}")
                entry.update(outcome="error", error=f"{type(e).__name__}: {e}")
                continue
            entry.update(
                similarity=_voice_generator.last_similarity,
                words=_voice_generator.last_words,
                render=_voice_generator.last_render,
                seconds=round(time.time() - now, 2),
            )
            if not generated_wav:
                bt.logging.info(f"Voice: generate_voice_clone returned None for {variation_type}")
                entry["outcome"] = "empty"
                continue
            self._archive_voice_clip(save_dir, f"voice_clone_{variation_type}.wav", generated_wav)

            if not validate_voice_identity(
                base_wav, generated_wav, min_similarity=VOICE_MIN_SIMILARITY,
            ):
                bt.logging.warning(
                    f"Voice: Skipping {variation_type} — speaker identity not preserved"
                )
                entry["outcome"] = "identity_failed"
                continue
            entry["outcome"] = "generated"
            clips.append((variation_type, generated_wav))
        return clips

    def upload_voice_clone(
        self, synapse: IdentitySynapse, clips: Optional[List[Tuple[str, bytes]]],
    ) -> List[S3Submission]:
        """The CPU half: sign, encrypt and upload the clones from clone_voice_request.

        The clips are signed and encrypted in turn and uploaded in parallel
        (one PUT takes 2–8 s).

        Returns:
            List of S3Submission objects, one per uploaded clip, with
            variation_type set to the clip's style.
        """
        voice_request = synapse.voice_request
        if not voice_request or not clips:
            return []

        challenge_id = voice_request.challenge_id or "sandbox_test"
        target_round = voice_request.target_drand_round
        hotkey = self.wallet.hotkey.ss58_address
        path_message = f"{challenge_id}:{hotkey}"
        path_signature = self.wallet.hotkey.sign(path_message.encode()).hex()[:16]

        seed_name = voice_request.voice_filename
        for ext in (".wav", ".mp3", ".flac", ".ogg"):
            if seed_name.lower().endswith(ext):
                seed_name = seed_name[: -len(ext)]
                break

        prepared = []
        for variation_type, generated_wav in clips:
            try:
                voice_hash = hash_voice_bytes(generated_wav)
                message = f"challenge:{challenge_id}:hash:{voice_hash}"
                signature = self.wallet.hotkey.sign(message.encode()).hex()
                if is_timelock_available():
                    encrypted_data = encrypt_image_for_drand(generated_wav, target_round)
                    if encrypted_data is None:
                        bt.logging.warning(f"Voice: Encryption failed for {variation_type}")
                        continue
                else:
                    bt.logging.warning(
                        "Voice: Timelock not available, using raw bytes (SANDBOX ONLY)"
                    )
                    encrypted_data = generated_wav
                prepared.append(
                    (variation_type, generated_wav, voice_hash, signature, encrypted_data)
                )
            except Exception as e:
                bt.logging.error(f"Voice: could not prepare {variation_type} for upload: {e}")

        def upload(item) -> Optional[S3Submission]:
            variation_type, generated_wav, voice_hash, signature, encrypted_data = item
            try:
                s3_key = upload_to_s3(
                    encrypted_data=encrypted_data,
                    miner_hotkey=hotkey,
                    signature=signature,
                    image_hash=voice_hash,
                    target_round=target_round,
                    challenge_id=challenge_id,
                    variation_type=variation_type,
                    path_signature=path_signature,
                    seed_image_name=seed_name,
                    source_ext=".wav",
                )
                if not s3_key:
                    bt.logging.warning(f"Voice: S3 upload failed for {variation_type}")
                    return None
                submission = S3Submission(
                    s3_key=s3_key,
                    image_hash=voice_hash,
                    signature=signature,
                    variation_type=variation_type,
                    path_signature=path_signature,
                )
                problem = commitment_error(challenge_id, hotkey, submission, generated_wav)
                if problem:
                    bt.logging.error(
                        f"Voice: {variation_type} submission fails the validator's commitment "
                        f"check ({problem}); validators will mark it invalid"
                    )
                bt.logging.info(f"Voice: Created {variation_type} submission s3_key={s3_key}")
                return submission
            except Exception as e:
                bt.logging.error(f"Voice: Error uploading {variation_type}: {e}")
                return None

        if not prepared:
            return []
        with ThreadPoolExecutor(max_workers=len(prepared), thread_name_prefix="voice-upload") as pool:
            return [s for s in pool.map(upload, prepared) if s is not None]

    def process_voice_request(
        self, synapse: IdentitySynapse, save_dir: Optional[str] = None,
    ) -> List[S3Submission]:
        """Process a voice clone request end-to-end.

        Decodes the reference WAV, generates one clone per requested
        variation speaking target_words, checks speaker identity with
        SpeechBrain when available, encrypts with drand, uploads to S3, and
        returns S3Submission refs. The live miner runs the two halves itself
        (clone_voice_request while it holds the GPU, upload_voice_clone
        after); this is the same sequence in one call.
        """
        return self.upload_voice_clone(
            synapse, self.clone_voice_request(synapse, save_dir=save_dir),
        )

    def _screen_replay_is_due(self, data: dict, image_request) -> bool:
        """True if this capture's IOTD is allowed to upload on today's UTC date.

        Tomorrow's seed is held until that seed's date (or until a later
        validator request presents the same file as today's IOTD).
        """
        today = _utc_today_str()
        seed = (data.get("seed_image") or "").strip()
        date = (data.get("date") or "").strip()
        slot = (data.get("seed_slot") or "").strip().lower()

        today_fn = (getattr(image_request, "daily_seed_filename", None) or "").strip()
        tomorrow_fn = (getattr(image_request, "tomorrow_seed_filename", None) or "").strip()
        tomorrow_date = (getattr(image_request, "tomorrow_seed_date", None) or "").strip()

        if seed and today_fn and seed == today_fn:
            return True

        if seed and tomorrow_fn and seed == tomorrow_fn:
            target = tomorrow_date or date
            if target:
                return today >= target
            return False

        if slot == "tomorrow":
            target = date or tomorrow_date
            if target:
                return today >= target
            return False

        if date:
            return date <= today
        return True

    def _iter_queued_screen_replays(self) -> List[Tuple[str, str, dict]]:
        """Oldest-first (filename timestamp) queued captures."""
        if not os.path.isdir(SCREEN_REPLAY_QUEUE_DIR):
            return []
        try:
            names = sorted(
                f for f in os.listdir(SCREEN_REPLAY_QUEUE_DIR)
                if f.endswith(".json")
            )
        except Exception as e:
            bt.logging.warning(f"screen_replay queue: could not list: {e}")
            return []
        out = []
        for name in names:
            path = os.path.join(SCREEN_REPLAY_QUEUE_DIR, name)
            try:
                with open(path, "r") as f:
                    data = json.load(f)
            except Exception as e:
                bt.logging.warning(f"screen_replay queue: could not read {path}: {e}")
                continue
            out.append((name, path, data))
        return out

    def _pick_due_screen_replay(
        self, image_request
    ) -> Optional[Tuple[str, str, dict]]:
        """Return (kind, path, data) for the oldest due capture, or None.

        kind is "active" (screen_replay.json) or "queue".
        """
        active = None
        if os.path.exists(SCREEN_REPLAY_JSON):
            try:
                with open(SCREEN_REPLAY_JSON, "r") as f:
                    active = json.load(f)
            except Exception as e:
                bt.logging.warning(f"screen_replay.json: could not read: {e}")
                active = None

        if active and bool(active.get("ready", False)):
            if self._screen_replay_is_due(active, image_request):
                return ("active", SCREEN_REPLAY_JSON, active)
            bt.logging.info(
                f"screen_replay.json: holding until {active.get('date') or 'seed date'} "
                f"(seed={active.get('seed_image') or '?'}, slot={active.get('seed_slot') or '?'}) "
                f"— not uploading tomorrow's IOTD early"
            )

        for name, path, data in self._iter_queued_screen_replays():
            if not bool(data.get("ready", False)):
                continue
            if self._screen_replay_is_due(data, image_request):
                bt.logging.info(
                    f"screen_replay queue: submitting due capture {name} "
                    f"(seed={data.get('seed_image')}, date={data.get('date')})"
                )
                return ("queue", path, data)

        return None

    def _try_screen_replay_submission(self, image_request) -> Optional[S3Submission]:
        """Submit one due screen-replay capture (active slot, else oldest due in queue).

        Tomorrow-IOTD captures stay queued until that UTC day. Today's due
        captures in queue/ are not blocked by a not-yet-due active slot.
        After a successful active-slot upload the file is reset and the
        oldest *due* queued capture is promoted. Queue files are deleted
        after they themselves are uploaded.
        """
        picked = self._pick_due_screen_replay(image_request)
        if picked is None:
            return None
        source_kind, source_path, data = picked

        photo_path = ensure_viable_media_path(data.get("photo_path", "").strip())
        photo_path_2 = ensure_viable_media_path(data.get("photo_path_2", "").strip())
        if photo_path != data.get("photo_path") or photo_path_2 != data.get("photo_path_2"):
            data["photo_path"] = photo_path
            data["photo_path_2"] = photo_path_2
            try:
                with open(source_path, "w") as f:
                    json.dump(data, f, indent=2)
            except Exception as e:
                bt.logging.warning(
                    f"screen_replay: could not rewrite sanitized paths: {e}"
                )
        if not photo_path or not os.path.exists(photo_path):
            bt.logging.warning(
                f"screen_replay.json: ready=true but photo_path is missing/invalid "
                f"('{photo_path}'). Expected the FACE CLOSE-UP path. "
                f"Leaving ready=true and will retry next round."
            )
            return None
        if not photo_path_2 or not os.path.exists(photo_path_2):
            bt.logging.warning(
                f"screen_replay.json: ready=true but photo_path_2 (environment shot) is "
                f"missing/invalid ('{photo_path_2}'). A screen-replay submission needs "
                f"TWO files of the same capture (face close-up + environment). "
                f"Leaving ready=true and will retry next round."
            )
            return None

        # Validator now sends today's and tomorrow's IOTD. Prefer the filename
        # the miner recorded for this capture; fall back to today's IOTD.
        chosen_seed_image = (data.get("seed_image") or "").strip() or (image_request.daily_seed_filename or "")
        if not chosen_seed_image:
            bt.logging.warning(
                "screen_replay.json: ready=true but 'seed_image' is missing — record "
                "which IOTD you photographed (today or tomorrow; re-run "
                "submit_real_photo.py with --seed-image or answer the prompt). "
                "Leaving ready=true and will retry next round."
            )
            return None

        capture_variant = (data.get("capture_variant") or "seed_unchanged").strip()
        # photo_path is always the primary (face close-up); photo_path_2 is
        # always the environment shot. Photo vs video is implied by variant.
        video_variants = {
            "seed_video_blinking",
            "seed_video_smiling",
            "seed_video_smile_and_blink",
            "synthetic_video_blinking",
            "synthetic_video_smiling",
            "synthetic_video_smile_and_blink",
            "synthetic_video_expression",
        }
        primary_is_video = capture_variant in video_variants

        try:
            photo_bytes = open(photo_path, "rb").read()
            photo_bytes_2 = open(photo_path_2, "rb").read()
        except Exception as e:
            bt.logging.warning(f"screen_replay.json: cannot read media: {e}")
            return None

        if primary_is_video:
            suffix = os.path.splitext(photo_path)[1]
            if not self.is_valid_video_bytes(photo_bytes, suffix=suffix):
                bt.logging.warning(
                    f"screen_replay.json: '{photo_path}' is not a valid video "
                    f"(variant={capture_variant})"
                )
                return None
        else:
            if not self.is_valid_image_bytes(photo_bytes):
                bt.logging.warning(f"screen_replay.json: '{photo_path}' is not a valid image")
                return None

        if not self.is_valid_image_bytes(photo_bytes_2):
            bt.logging.warning(
                f"screen_replay.json: '{photo_path_2}' is not a valid environment image"
            )
            return None

        try:
            challenge_id   = image_request.challenge_id or "sandbox_test"
            image_hash     = hashlib.sha256(photo_bytes).hexdigest()
            image_hash_2   = hashlib.sha256(photo_bytes_2).hexdigest()

            if image_hash == image_hash_2:
                bt.logging.warning(
                    "screen_replay.json: both files hash identically (same file "
                    "submitted twice) — need a FACE CLOSE-UP and a distinct "
                    "ENVIRONMENT shot. Rejecting locally; take a second, distinct capture."
                )
                return None

            message        = f"challenge:{challenge_id}:hash:{image_hash}"
            signature      = self.wallet.hotkey.sign(message.encode()).hex()
            message_2      = f"challenge:{challenge_id}:hash:{image_hash_2}"
            signature_2    = self.wallet.hotkey.sign(message_2.encode()).hex()
            path_message   = f"{challenge_id}:{self.wallet.hotkey.ss58_address}"
            path_signature = self.wallet.hotkey.sign(path_message.encode()).hex()[:16]

            if is_timelock_available():
                encrypted_data = encrypt_image_for_drand(photo_bytes, image_request.target_drand_round)
                encrypted_data_2 = encrypt_image_for_drand(photo_bytes_2, image_request.target_drand_round)
                if encrypted_data is None or encrypted_data_2 is None:
                    bt.logging.warning("screen_replay.json: timelock encryption failed")
                    return None
            else:
                encrypted_data = photo_bytes
                encrypted_data_2 = photo_bytes_2

            seed_name = os.path.splitext(sanitize_media_filename(chosen_seed_image))[0]
            primary_ext = os.path.splitext(photo_path)[1] or (".mp4" if primary_is_video else ".png")
            env_ext = os.path.splitext(photo_path_2)[1] or ".png"

            s3_key = upload_to_s3(
                encrypted_data=encrypted_data,
                miner_hotkey=self.wallet.hotkey.ss58_address,
                signature=signature,
                image_hash=image_hash,
                target_round=image_request.target_drand_round,
                challenge_id=challenge_id,
                variation_type="screen_replay",
                path_signature=path_signature,
                seed_image_name=seed_name,
                source_ext=primary_ext,
            )
            if not s3_key:
                bt.logging.warning("screen_replay.json: S3 upload failed (face close-up)")
                return None

            s3_key_2 = upload_to_s3(
                encrypted_data=encrypted_data_2,
                miner_hotkey=self.wallet.hotkey.ss58_address,
                signature=signature_2,
                image_hash=image_hash_2,
                target_round=image_request.target_drand_round,
                challenge_id=challenge_id,
                variation_type="screen_replay_angle2",
                path_signature=path_signature,
                seed_image_name=seed_name,
                source_ext=env_ext,
            )
            if not s3_key_2:
                bt.logging.warning("screen_replay.json: S3 upload failed (environment shot)")
                return None

            uav = ScreenReplayUAV(
                seed_image=chosen_seed_image,
                date=data.get("date", ""),
                camera_used=data.get("camera_used", ""),
                device_photographed=data.get("device_photographed", "phone"),
                capture_variant=capture_variant,
                moire_pixel_grid=bool(data.get("moire_pixel_grid", False)),
                screen_glare_hotspots=bool(data.get("screen_glare_hotspots", False)),
                perspective_keystone_distortion=bool(data.get("perspective_keystone_distortion", False)),
                gamma_contrast_shift=bool(data.get("gamma_contrast_shift", False)),
                edge_crop_cues=bool(data.get("edge_crop_cues", False)),
            )

            # Drop this capture so it is not sent twice. Active slot is
            # reset; a queued file is deleted. Then promote the next *due*
            # queued capture (tomorrow's IOTD stays in queue until that day).
            if source_kind == "active":
                with open(SCREEN_REPLAY_JSON, "w") as f:
                    json.dump(_SCREEN_REPLAY_BLANK, f, indent=2)
                self._promote_next_queued_screen_replay(image_request)
            else:
                try:
                    os.remove(source_path)
                except Exception as e:
                    bt.logging.warning(f"screen_replay queue: could not remove {source_path}: {e}")

            media_note = "video + environment" if primary_is_video else "face + environment"
            bt.logging.info(
                f"Screen-replay submitted ({media_note}, variant={capture_variant}): "
                f"{s3_key} + {s3_key_2}"
            )
            return S3Submission(
                s3_key=s3_key,
                image_hash=image_hash,
                signature=signature,
                variation_type="screen_replay",
                path_signature=path_signature,
                s3_key_angle2=s3_key_2,
                image_hash_angle2=image_hash_2,
                signature_angle2=signature_2,
                screen_replay_uav=uav,
            )

        except Exception as e:
            bt.logging.error(f"screen_replay.json: submission failed: {e}")
            return None

    def _promote_next_queued_screen_replay(self, image_request=None) -> None:
        """Promote the oldest *due* queued capture into the active slot.

        Tomorrow-IOTD files stay in queue/ until their UTC day. Called after
        a successful active-slot submission so today's captures keep flowing.
        """
        for name, path, data in self._iter_queued_screen_replays():
            if image_request is not None and not self._screen_replay_is_due(data, image_request):
                continue
            try:
                with open(SCREEN_REPLAY_JSON, "w") as f:
                    json.dump(data, f, indent=2)
                os.remove(path)
                remaining = sum(
                    1 for n, _, _ in self._iter_queued_screen_replays()
                )
                bt.logging.info(
                    f"Screen-replay queue: promoted {name} to active slot "
                    f"({remaining} still queued)."
                )
            except Exception as e:
                bt.logging.warning(f"screen_replay queue: failed to promote {path}: {e}")
            return

    async def blacklist(self, synapse: IdentitySynapse) -> typing.Tuple[bool, str]:
        """Blacklist requests from non-whitelisted validators."""
        if synapse.dendrite is None or synapse.dendrite.hotkey is None:
            bt.logging.warning("Received a request without a dendrite or hotkey.")
            return True, "Missing dendrite or hotkey"

        if synapse.dendrite.hotkey not in self.WHITELISTED_VALIDATORS:
            hk = synapse.dendrite.hotkey
            msg = f"Blacklisting request (hotkey not in WHITELISTED_VALIDATORS): {hk}"
            bt.logging.warning(msg)
            return True, "Unrecognized hotkey"

        bt.logging.trace(f"Not Blacklisting recognized hotkey {synapse.dendrite.hotkey}")
        return False, "Hotkey recognized!"

    async def priority(self, synapse: IdentitySynapse) -> float:
        """Priority derived from the validator's stake (higher stake → higher priority)."""
        if synapse.dendrite is None or synapse.dendrite.hotkey is None:
            bt.logging.warning("Received a request without a dendrite or hotkey.")
            return 0.0

        caller_uid = self.metagraph.hotkeys.index(synapse.dendrite.hotkey)
        priority = float(self.metagraph.S[caller_uid])
        bt.logging.trace(f"Prioritizing {synapse.dendrite.hotkey} with value: {priority}")
        return priority


if __name__ == "__main__":
    with Miner() as miner:
        while True:
            bt.logging.info(f"----------------------------------Face Variation Miner running... {time.time()}")
            time.sleep(30)
