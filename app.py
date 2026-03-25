import os
import re
import shutil
import json
import subprocess
from pathlib import Path

import torch
import gradio as gr
import soundfile as sf
from pydub import AudioSegment
from diffusers import StableDiffusionXLPipeline
from transformers import pipeline

try:
    import spaces
except Exception:
    class _SpacesStub:
        @staticmethod
        def GPU(fn=None, **kwargs):
            if fn is None:
                return lambda f: f
            return fn
    spaces = _SpacesStub()

# ─────────────────────────────────────────────────────────────
# PATHS
# ─────────────────────────────────────────────────────────────
BASE_DIR = Path(__file__).resolve().parent
AUDIO_DIR = BASE_DIR / "audio_samples"
IMAGE_DIR = BASE_DIR / "generated_images"

AUDIO_DIR.mkdir(exist_ok=True)
IMAGE_DIR.mkdir(exist_ok=True)

SUPPORTED_AUDIO_EXTS = {".mp3", ".wav", ".flac", ".ogg", ".m4a", ".aac"}

ASR_MODELS = {
    "quality": "openai/whisper-large-v3",
    "speed": "openai/whisper-small",
}

SDXL_MODEL_ID = "stabilityai/stable-diffusion-xl-base-1.0"

_SDXL_PIPE = None
_ASR_PIPELINES = {}
_SENTIMENT_PIPE = None

STOPWORDS = {
    "a", "an", "and", "are", "as", "at", "be", "but", "by", "for", "from", "has", "have",
    "he", "her", "him", "i", "if", "in", "is", "it", "its", "me", "my", "of", "on", "or",
    "our", "so", "that", "the", "their", "them", "there", "they", "this", "to", "we", "with",
    "you", "your", "yours", "was", "were", "will", "would", "don't", "im", "i'm", "oh", "yeah",
}

IMAGERY_WORDS = {
    "sky", "ocean", "sea", "river", "moon", "sun", "star", "fire", "flame", "rain", "storm",
    "shadow", "light", "night", "dream", "road", "city", "mountain", "wind", "cloud", "color",
    "gold", "silver", "neon", "angel", "devil", "heart", "wings", "dust", "mirror", "garden",

    # nature / place imagery
    "desert", "sand", "cactus", "rocks", "stone", "plants", "birds", "horse", "trail",
    "path", "valley", "hill", "forest", "tree", "flowers", "field", "sunset", "sunrise",
    "horizon", "highway", "street", "water", "waves", "shore", "beach",
}

ASR_NOISE_PATTERNS = {
    "i dont want to be here",
    "i don't want to be here",
    "thank you for watching",
    "subscribe",
    "thanks for listening",
}


def current_device():
    # Keep GPU/CPU selection in one place so model-loading logic stays simple.
    return "cuda" if torch.cuda.is_available() else "cpu"


def current_text_device_id():
    # HF pipelines use numeric IDs (0 = first GPU, -1 = CPU).
    return 0 if torch.cuda.is_available() else -1


def get_sdxl_pipe():
    global _SDXL_PIPE

    device = current_device()
    dtype = torch.float16 if device == "cuda" else torch.float32

    if _SDXL_PIPE is None:
        # Load SDXL once, then reuse the same object across requests.
        kwargs = {"torch_dtype": dtype}
        if device == "cuda":
            kwargs["variant"] = "fp16"

        _SDXL_PIPE = StableDiffusionXLPipeline.from_pretrained(
            SDXL_MODEL_ID,
            **kwargs,
        )
        _SDXL_PIPE.safety_checker = None

    _SDXL_PIPE = _SDXL_PIPE.to(device)
    return _SDXL_PIPE


def get_sentiment_pipe():
    global _SENTIMENT_PIPE

    device_id = current_text_device_id()
    # Rebuild only if the runtime device changed (e.g., CPU <-> GPU).
    if _SENTIMENT_PIPE is None or getattr(_SENTIMENT_PIPE, "_device_id", None) != device_id:
        _SENTIMENT_PIPE = pipeline(
            "sentiment-analysis",
            model="distilbert-base-uncased-finetuned-sst-2-english",
            device=device_id,
        )
        _SENTIMENT_PIPE._device_id = device_id

    return _SENTIMENT_PIPE


def get_asr_pipeline(mode: str):
    # Invalid UI values silently fall back to the safer default.
    normalized_mode = mode if mode in ASR_MODELS else "quality"
    device_id = current_text_device_id()
    key = (normalized_mode, device_id)

    if key not in _ASR_PIPELINES:
        # Cache by (mode, device) to avoid re-downloading/re-initializing models.
        _ASR_PIPELINES[key] = pipeline(
            "automatic-speech-recognition",
            model=ASR_MODELS[normalized_mode],
            chunk_length_s=30,
            device=device_id,
        )

    return _ASR_PIPELINES[key], ASR_MODELS[normalized_mode]


def _audio_style_descriptors(wav_path: str):
    # Pull lightweight audio features and convert them into prompt-ready adjectives.
    wav, sr = sf.read(wav_path, always_2d=True)
    wav = torch.tensor(wav.T, dtype=torch.float32)
    wav = wav.mean(dim=0)  # mono

    peak = wav.abs().max().clamp(min=1e-6)
    wav = wav / peak

    rms = torch.sqrt(torch.mean(wav ** 2)).item()
    zcr = ((wav[:-1] * wav[1:]) < 0).float().mean().item() if wav.numel() > 1 else 0.0

    n_fft = 1024
    hop = 256
    stft = torch.stft(wav, n_fft=n_fft, hop_length=hop, return_complex=True)
    mag = stft.abs().mean(dim=1)
    freqs = torch.linspace(0, sr / 2, mag.numel())
    centroid = (freqs * mag).sum().item() / (mag.sum().item() + 1e-6)

    energy_desc = "high-energy" if rms > 0.20 else "gentle"
    tempo_desc = "fast-paced" if zcr > 0.12 else "slow-flowing"

    if centroid > 2600:
        tone_desc = "bright, crisp highlights"
    elif centroid < 1200:
        tone_desc = "warm, dark tones"
    else:
        tone_desc = "balanced color tones"

    return energy_desc, tempo_desc, tone_desc


def _looks_like_proper_noun(token: str):
    # Small heuristic to keep likely names from being filtered as noise.
    return bool(re.match(r"^[A-Z][a-z]+(?:['-][A-Z][a-z]+)?$", token or ""))


def _tokenize_with_offsets(text: str):
    # Offsets make it possible to line words up with ASR chunks when confidence exists.
    return [(m.group(0), m.start(), m.end()) for m in re.finditer(r"[A-Za-z']+", text or "")]


def _clean_transcript(text: str, asr_out=None):
    # Remove obvious filler loops while keeping potentially meaningful words.
    raw_text = (text or "").strip()
    if not raw_text:
        return ""

    filler_pattern = re.compile(r"^(?:oh+|la+|yeah+|uh+|ha+)$", flags=re.IGNORECASE)
    tokens = _tokenize_with_offsets(raw_text)
    if not tokens:
        return ""

    chunks = asr_out.get("chunks") if isinstance(asr_out, dict) else None
    token_confidence = [None] * len(tokens)
    if isinstance(chunks, list):
        for i, token in enumerate(tokens):
            word, _, _ = token
            overlaps = []
            for ch in chunks:
                if not isinstance(ch, dict):
                    continue
                ch_text = str(ch.get("text", "")).strip()
                if not ch_text:
                    continue
                ts = ch.get("timestamp")
                if isinstance(ts, (list, tuple)) and len(ts) == 2 and all(isinstance(v, (int, float)) for v in ts):
                    t0, t1 = float(ts[0]), float(ts[1])
                    if t1 < t0:
                        t0, t1 = t1, t0
                    if t0 <= i <= t1:
                        overlaps.append(ch)
                elif word.lower() in re.findall(r"[A-Za-z']+", ch_text.lower()):
                    overlaps.append(ch)

            if overlaps:
                scores = [
                    float(ch.get("score", ch.get("confidence")))
                    for ch in overlaps
                    if isinstance(ch.get("score", ch.get("confidence")), (int, float))
                ]
                if scores:
                    token_confidence[i] = sum(scores) / len(scores)

    freq = {}
    for token, _, _ in tokens:
        key = token.lower()
        freq[key] = freq.get(key, 0) + 1

    kept_tokens = []
    token_count = len(tokens)

    for i, (token, _, _) in enumerate(tokens):
        key = token.lower()
        conf = token_confidence[i]
        near_boundary = i < 2 or i >= token_count - 2
        is_proper_noun = _looks_like_proper_noun(token)
        is_rare = freq.get(key, 0) == 1 and len(key) > 4

        should_drop_filler = (
            bool(filler_pattern.match(key))
            and not near_boundary
            and not is_proper_noun
            and not is_rare
            and (conf is None or conf < 0.62)
        )

        if should_drop_filler:
            continue

        kept_tokens.append(token)

    return re.sub(r"\s+", " ", " ".join(kept_tokens)).strip()


def _select_raw_snippet(raw_text: str, cleaned_text: str):
    # If cleanup removed a lot, keep a short raw fragment for transparency/debugging.
    raw_tokens = re.findall(r"[A-Za-z']+", raw_text or "")
    clean_tokens = re.findall(r"[A-Za-z']+", cleaned_text or "")
    if not raw_tokens:
        return ""

    removed_ratio = 1.0 - (len(clean_tokens) / max(len(raw_tokens), 1))
    if removed_ratio < 0.25:
        return ""

    max_words = min(24, len(raw_tokens))
    return " ".join(raw_tokens[:max_words])

def _friendly_mood(label: str) -> str:
    """
    Convert classifier labels into image-friendly mood words.
    'negative' is often too blunt for visual prompts.
    """
    label = (label or "").lower().strip()
    mood_map = {
        "negative": "reflective",
        "positive": "warm",
    }
    return mood_map.get(label, label or "atmospheric")


def _clean_snippet_for_prompt(snippet: str, max_words: int = 12) -> str:
    """
    Make ASR snippets shorter and safer for image prompts.
    Keeps the phrase readable without trying to rewrite lyrics.
    """
    snippet = re.sub(r"\s+", " ", snippet or "").strip(" ,;:-")
    words = re.findall(r"[A-Za-z']+", snippet)

    cleaned_words = []
    last_word = None

    for word in words:
        lowered = word.lower()

        # Remove immediate repeated words from ASR loops.
        if lowered == last_word:
            continue

        cleaned_words.append(word)
        last_word = lowered

    return " ".join(cleaned_words[:max_words]).strip()


def _is_prompt_safe_snippet(snippet: str) -> bool:
    """
    Reject snippets that look like ASR noise instead of useful lyrics.
    """
    words = re.findall(r"[A-Za-z']+", (snippet or "").lower())
    if len(words) < 4:
        return False

    content_words = [w for w in words if w not in STOPWORDS]
    if not content_words:
        return False

    unique_ratio = len(set(words)) / max(len(words), 1)
    max_content_repeat = max((content_words.count(w) for w in set(content_words)), default=0)

    # Reject obvious ASR loops like "name ... name ... name".
    if unique_ratio < 0.55 or max_content_repeat > 2:
        return False

    # Reject common ASR weirdness.
    normalized = " ".join(words)
    if "for give" in normalized:
        return False

    return True


def _extract_visual_anchors(text: str, max_terms: int = 6) -> str:
    """
    Pull visual nouns from the transcript so the image prompt still has clear scene anchors
    even when the ASR wording is imperfect.
    """
    words = re.findall(r"[A-Za-z']+", (text or "").lower())

    anchors = []
    for word in words:
        if word in IMAGERY_WORDS and word not in anchors:
            anchors.append(word)
        if len(anchors) >= max_terms:
            break

    return ", ".join(anchors)


def _prepare_prompt_snippets(snippets, fallback_text: str = "", max_snippets: int = 2):
    """
    Clean, filter, and limit lyric snippets before they are placed into the SDXL prompt.
    """
    cleaned = []

    for snippet in snippets:
        prompt_snippet = _clean_snippet_for_prompt(snippet)

        if not prompt_snippet:
            continue

        if not _is_prompt_safe_snippet(prompt_snippet):
            continue

        if prompt_snippet.lower() not in {s.lower() for s in cleaned}:
            cleaned.append(prompt_snippet)

        if len(cleaned) >= max_snippets:
            break

    if not cleaned and fallback_text:
        fallback = _clean_snippet_for_prompt(fallback_text, max_words=14)
        if fallback:
            cleaned.append(fallback)

    return cleaned[:max_snippets]


def _compute_quality_metrics(asr_out: dict, cleaned: str):
    # Produce rough quality signals to decide whether ASR fallback is needed.
    tokens = re.findall(r"[A-Za-z']+", cleaned.lower())
    total_tokens = len(tokens)

    repeated_pairs = sum(1 for i in range(1, total_tokens) if tokens[i] == tokens[i - 1])
    repetition_ratio = (repeated_pairs / max(total_tokens, 1)) if total_tokens else 1.0

    dictionary_hits = sum(1 for t in tokens if len(t) > 2 and re.search(r"[aeiou]", t))
    oov_ratio = 1.0 - (dictionary_hits / max(total_tokens, 1)) if total_tokens else 1.0

    chunks = asr_out.get("chunks") if isinstance(asr_out, dict) else None
    confidence_values = []
    logprob_values = []
    if isinstance(chunks, list):
        for ch in chunks:
            if not isinstance(ch, dict):
                continue
            score_val = ch.get("score", ch.get("confidence"))
            if isinstance(score_val, (int, float)):
                confidence_values.append(float(score_val))

            for key in ("avg_logprob", "logprob", "mean_logprob"):
                lp = ch.get(key)
                if isinstance(lp, (int, float)):
                    logprob_values.append(float(lp))
                    break

    avg_confidence = (sum(confidence_values) / len(confidence_values)) if confidence_values else None
    avg_logprob = (sum(logprob_values) / len(logprob_values)) if logprob_values else None

    quality_score = 0.0
    quality_score += (1.0 - min(max(repetition_ratio, 0.0), 1.0)) * 0.45
    quality_score += (1.0 - min(max(oov_ratio, 0.0), 1.0)) * 0.35
    if avg_confidence is not None:
        quality_score += min(max(avg_confidence, 0.0), 1.0) * 0.20
    elif avg_logprob is not None:
        quality_score += min(max((avg_logprob + 2.5) / 2.5, 0.0), 1.0) * 0.20

    poor_quality = (
        total_tokens < 5
        or repetition_ratio > 0.22
        or oov_ratio > 0.55
        or (avg_confidence is not None and avg_confidence < 0.45)
        or (avg_logprob is not None and avg_logprob < -1.2)
    )

    return {
        "token_count": total_tokens,
        "repetition_ratio": repetition_ratio,
        "oov_ratio": oov_ratio,
        "avg_confidence": avg_confidence,
        "avg_logprob": avg_logprob,
        "quality_score": quality_score,
        "poor_quality": poor_quality,
    }


def _ngram_counts(tokens, n):
    # Tiny helper used by lyric scoring to detect repeated hooks.
    grams = {}
    if len(tokens) < n:
        return grams
    for i in range(len(tokens) - n + 1):
        gram = tuple(tokens[i:i + n])
        grams[gram] = grams.get(gram, 0) + 1
    return grams


def _split_lyric_candidates(text: str):
    # Break long transcript text into candidate lyric chunks with reasonable lengths.
    normalized = re.sub(r"\s+", " ", (text or "")).strip()
    if not normalized:
        return []

    parts = [
        p.strip(" ,;:-")
        for p in re.split(r"[\n\r]+|(?<=[.!?])\s+|\s{2,}", normalized)
        if p.strip()
    ]

    candidates = []
    for part in parts:
        words = re.findall(r"[A-Za-z']+", part)
        if len(words) < 4:
            continue
        if len(words) <= 16:
            candidates.append(" ".join(words))
            continue
        for i in range(0, len(words), 8):
            window = words[i:i + 16]
            if len(window) >= 5:
                candidates.append(" ".join(window))

    seen = set()
    deduped = []
    for c in candidates:
        key = c.lower()
        if key in seen:
            continue
        seen.add(key)
        deduped.append(c)
    return deduped


def _select_representative_lyrics(cleaned_text: str, raw_text: str = "", top_k: int = 3):
    # Rank lyric candidates by imagery, uniqueness, and hook-like repetition.
    candidates = _split_lyric_candidates(cleaned_text or raw_text)
    if not candidates:
        return []

    full_tokens = re.findall(r"[A-Za-z']+", (cleaned_text or raw_text).lower())
    bigrams = _ngram_counts(full_tokens, 2)
    trigrams = _ngram_counts(full_tokens, 3)

    scored = []
    for cand in candidates:
        words = re.findall(r"[A-Za-z']+", cand)
        lowered = [w.lower() for w in words]
        if not lowered:
            continue

        unique_ratio = len(set(lowered)) / len(lowered)
        imagery_hits = sum(1 for w in lowered if w in IMAGERY_WORDS)
        proper_noun_hits = sum(
            1 for w in words
            if _looks_like_proper_noun(w) and w.lower() not in STOPWORDS
        )

        repeated_hook_boost = 0.0
        for gram in _ngram_counts(lowered, 3):
            freq = trigrams.get(gram, 0)
            if freq > 1 and all(tok not in STOPWORDS and len(tok) > 2 for tok in gram):
                repeated_hook_boost += min(freq - 1, 3) * 0.75
        for gram in _ngram_counts(lowered, 2):
            freq = bigrams.get(gram, 0)
            if freq > 2 and all(tok not in STOPWORDS and len(tok) > 2 for tok in gram):
                repeated_hook_boost += min(freq - 2, 3) * 0.35

        normalized = " ".join(lowered)
        loopiness = max((normalized.count(p) for p in ASR_NOISE_PATTERNS), default=0)
        repeated_word_ratio = sum(
            1 for i in range(1, len(lowered)) if lowered[i] == lowered[i - 1]
        ) / max(len(lowered), 1)

        asr_noise_penalty = loopiness * 4.0
        if unique_ratio < 0.52:
            asr_noise_penalty += (0.52 - unique_ratio) * 8.0
        asr_noise_penalty += repeated_word_ratio * 5.0

        score = 0.0
        score += imagery_hits * 1.0
        score += proper_noun_hits * 1.4
        score += repeated_hook_boost
        score += unique_ratio * 2.0
        score -= asr_noise_penalty

        scored.append({"text": cand, "score": score, "tokens": set(lowered)})

    scored.sort(key=lambda x: x["score"], reverse=True)
    if not scored:
        return []

    selected = []
    target_k = max(2, min(top_k, 3))
    for item in scored:
        if len(selected) >= target_k:
            break
        too_similar = False
        for existing in selected:
            overlap = len(item["tokens"] & existing["tokens"]) / max(len(item["tokens"] | existing["tokens"]), 1)
            if overlap > 0.68:
                too_similar = True
                break
        if not too_similar:
            selected.append(item)

    if len(selected) < 2:
        selected = scored[:target_k]

    return [s["text"] for s in selected]


def generate_sd_prompt(wav_path: str, asr_mode: str, language_hint: str = ""):
    # Core brain: transcribe audio, estimate mood, then compose an SDXL-friendly prompt.
    energy_desc, tempo_desc, tone_desc = _audio_style_descriptors(wav_path)

    asr_pipe, asr_model = get_asr_pipeline(asr_mode)
    sentiment_pipe = get_sentiment_pipe()

    generate_kwargs = {
        "task": "transcribe",
        "num_beams": 5,
        "temperature": [0.0, 0.2, 0.4, 0.6, 0.8],
    }
    if language_hint.strip():
        generate_kwargs["language"] = language_hint.strip()

    def _run_asr_candidate(candidate_mode: str, candidate_kwargs: dict):
        # Evaluate one ASR strategy so multiple candidates can be compared fairly.
        candidate_pipe, candidate_model = get_asr_pipeline(candidate_mode)
        try:
            candidate_out = candidate_pipe(
                wav_path,
                generate_kwargs=candidate_kwargs,
                return_timestamps="word",
            )
        except Exception:
            candidate_out = candidate_pipe(
                wav_path,
                generate_kwargs=candidate_kwargs,
                return_timestamps=True,
            )

        candidate_text = (candidate_out.get("text", "") if isinstance(candidate_out, dict) else "").strip()
        candidate_cleaned = _clean_transcript(candidate_text, candidate_out)
        candidate_metrics = _compute_quality_metrics(candidate_out, candidate_cleaned)

        return {
            "asr_mode": candidate_mode,
            "asr_model": candidate_model,
            "generate_kwargs": dict(candidate_kwargs),
            "raw_transcript": candidate_text,
            "cleaned_transcript": candidate_cleaned,
            "asr_output": candidate_out,
            "quality_metrics": candidate_metrics,
        }

    primary_candidate = _run_asr_candidate(asr_mode, generate_kwargs)
    candidates = [primary_candidate]

    if primary_candidate["quality_metrics"]["poor_quality"]:
        # If transcription looks weak, try the opposite model configuration once.
        alt_mode = "speed" if asr_mode == "quality" else "quality"
        alt_generate_kwargs = {
            "task": "transcribe",
            "num_beams": 1,
            "temperature": 0.0,
            "condition_on_prev_tokens": False,
        }
        if language_hint.strip():
            alt_generate_kwargs["language"] = language_hint.strip()
        candidates.append(_run_asr_candidate(alt_mode, alt_generate_kwargs))

    selected_candidate = max(candidates, key=lambda c: c["quality_metrics"]["quality_score"])
    asr_out = selected_candidate["asr_output"]
    full_text = selected_candidate["raw_transcript"]
    cleaned = selected_candidate["cleaned_transcript"]
    asr_model = selected_candidate["asr_model"]

    words = [w for w in cleaned.split() if len(w) > 2]
    if len(words) < 5:
        # Very short transcripts are treated as instrumental/near-instrumental input.
        mood = sentiment_pipe(cleaned or "instrumental")[0]["label"].lower()
        return (
            f"A {mood} instrumental {energy_desc}, {tempo_desc} scene with {tone_desc}; "
            "abstract shapes, flowing colors, cinematic lighting, volumetric atmosphere, ultra detailed digital art."
        ), {
            "asr_model": asr_model,
            "asr_mode": selected_candidate["asr_mode"],
            "generate_kwargs": selected_candidate["generate_kwargs"],
            "raw_transcript": full_text,
            "cleaned_transcript": cleaned,
            "asr_output": asr_out,
            "transcript_candidates": candidates,
            "selected_candidate_index": candidates.index(selected_candidate),
            "instrumental_detected": True,
        }

    if len(words) > 200:
        cleaned = " ".join(words[:200])

    lyric_snippets = _select_representative_lyrics(cleaned, raw_text=full_text, top_k=3)
    if not lyric_snippets:
        lyric_snippets = [cleaned[:160].strip()]

    prompt_snippets = _prepare_prompt_snippets(
        lyric_snippets,
        fallback_text=cleaned[:160],
        max_snippets=2,
    )

    snippet_blob = " . ".join(prompt_snippets) if prompt_snippets else cleaned[:160].strip()
    mood = _friendly_mood(sentiment_pipe(snippet_blob or "instrumental")[0]["label"])

    raw_snippet = _select_raw_snippet(full_text, cleaned)
    visual_anchors = _extract_visual_anchors(f"{cleaned} {full_text}")

    anchor_phrase = ""
    if visual_anchors:
        anchor_phrase = f" with {visual_anchors}"

    if prompt_snippets:
        lyric_hint = " ".join(prompt_snippets)
        lyric_hint = re.sub(r"\s+", " ", lyric_hint).strip()
        lyric_hint = _clean_snippet_for_prompt(lyric_hint, max_words=18)

        lyric_fragment = (
            f"inspired by lyrical imagery of {lyric_hint.lower()}{anchor_phrase}"
        )
    else:
        lyric_fragment = f"inspired by the audio{anchor_phrase}"

    return (
        f"A {mood}, {energy_desc}, {tempo_desc} scene {lyric_fragment}; "
        f"{tone_desc}, cinematic lighting, high detail, depth, atmospheric perspective, ultra detailed digital art."
    ), {
        "asr_model": asr_model,
        "asr_mode": selected_candidate["asr_mode"],
        "generate_kwargs": selected_candidate["generate_kwargs"],
        "raw_transcript": full_text,
        "cleaned_transcript": cleaned,
        "lyric_snippets": lyric_snippets,
        "prompt_snippets": prompt_snippets,
        "snippet_blob": snippet_blob,
        "raw_snippet": raw_snippet,
        "visual_anchors": visual_anchors,
        "sentiment": mood,
        "asr_output": asr_out,
        "transcript_candidates": candidates,
        "selected_candidate_index": candidates.index(selected_candidate),
        "instrumental_detected": False,
    }


def _separate_vocals(wav_path: str):
    # Optional Demucs pass that can make lyrics easier for ASR to capture.
    abs_wav_path = os.path.abspath(wav_path)
    song_name = os.path.splitext(os.path.basename(wav_path))[0]
    separator_out = os.path.join(AUDIO_DIR, "separated")

    cmd = [
        "python",
        "-m",
        "demucs.separate",
        "--two-stems",
        "vocals",
        "-o",
        separator_out,
        abs_wav_path,
    ]

    try:
        subprocess.run(cmd, check=True, capture_output=True, text=True)
    except Exception as exc:
        return wav_path, {
            "vocal_isolation_used": False,
            "vocal_isolation_error": str(exc),
            "asr_audio_path": wav_path,
        }

    vocals_candidates = [
        os.path.join(separator_out, "htdemucs", song_name, "vocals.wav"),
        os.path.join(separator_out, "mdx_extra_q", song_name, "vocals.wav"),
    ]
    vocals_path = next((p for p in vocals_candidates if os.path.exists(p)), None)

    if vocals_path:
        return vocals_path, {
            "vocal_isolation_used": True,
            "vocal_isolation_error": "",
            "asr_audio_path": vocals_path,
        }

    return wav_path, {
        "vocal_isolation_used": False,
        "vocal_isolation_error": "Demucs completed but vocals stem was not found.",
        "asr_audio_path": wav_path,
    }


@spaces.GPU
def process(audio_filepath: str, asr_mode: str, language_hint: str, use_vocal_isolation: bool):
    # End-to-end request handler for the Gradio UI.
    if not audio_filepath:
        return "❌ Please upload an audio file.", None

    ext = Path(audio_filepath).suffix.lower()
    if ext not in SUPPORTED_AUDIO_EXTS:
        return f"❌ Unsupported format: {ext}", None

    safe_name = re.sub(r"[^a-zA-Z0-9._-]+", "_", Path(audio_filepath).stem)

    original_dest = AUDIO_DIR / f"{safe_name}{ext}"
    wav_dest = AUDIO_DIR / f"{safe_name}.wav"
    img_dest = IMAGE_DIR / f"{safe_name}_scene.png"

    shutil.copy(audio_filepath, original_dest)
    # Normalize to WAV so downstream tools handle a predictable format.
    AudioSegment.from_file(audio_filepath).export(wav_dest, format="wav")

    asr_wav_path = str(wav_dest)
    vocal_isolation_meta = {
        "vocal_isolation_requested": bool(use_vocal_isolation),
        "vocal_isolation_used": False,
        "vocal_isolation_error": "",
        "asr_audio_path": str(wav_dest),
    }

    if use_vocal_isolation:
        asr_wav_path, sep_meta = _separate_vocals(str(wav_dest))
        vocal_isolation_meta.update(sep_meta)

    prompt, transcript_meta = generate_sd_prompt(
        asr_wav_path,
        asr_mode=asr_mode,
        language_hint=language_hint,
    )

    transcript_dest = AUDIO_DIR / f"{safe_name}_transcript_meta.json"
    with open(transcript_dest, "w", encoding="utf-8") as f:
        # Save full metadata to make prompt decisions inspectable later.
        json.dump(
            {
                "source_audio": original_dest.name,
                "wav_path": str(wav_dest),
                "asr_wav_path": asr_wav_path,
                "asr_mode": asr_mode,
                "language_hint": language_hint,
                **vocal_isolation_meta,
                **transcript_meta,
            },
            f,
            ensure_ascii=False,
            indent=2,
        )

    negative_prompt = (
        "blurry, low quality, noisy, text, watermark, logo, bad anatomy, "
        "oversaturated, underexposed, jpeg artifacts"
    )

    pipe = get_sdxl_pipe()
    # Generate and save a single scene image from the composed prompt.
    with torch.inference_mode():
        image = pipe(
            prompt=prompt,
            negative_prompt=negative_prompt,
            num_inference_steps=35,
            guidance_scale=7.5,
        ).images[0]

    image.save(img_dest)

    return prompt, image


def get_uploaded_filename(audio_filepath: str):
    # Show filename in the UI as soon as the file input changes.
    if not audio_filepath:
        return ""
    return Path(audio_filepath).name

# ─── LAUNCH ────────────────────────────────────────────────────────────────────
with gr.Blocks(title="Sound2Scene 🎶→🖼") as demo:
    gr.Markdown("# Sound2Scene 🎶→🖼")
    gr.Markdown("Upload an audio file and get a lyric-driven abstract scene.")

    with gr.Row():
        with gr.Column():
            song_filename = gr.Markdown("")

            audio_input = gr.Audio(
                type="filepath",
                label="Upload audio"
            )

            asr_mode = gr.Radio(
                choices=["quality", "speed"],
                value="speed",
                label="ASR Mode",
                info="quality = whisper-large-v3, speed = whisper-small",
            )

            language_hint = gr.Textbox(
                value="",
                label="Language hint (optional)",
                placeholder="e.g. en, fr, es",
            )

            use_vocal_isolation = gr.Checkbox(
                value=False,
                label="Use vocal isolation (slower, more accurate lyrics)",
            )

            submit_btn = gr.Button("Submit", variant="primary")

        with gr.Column():
            gr.Markdown("## Output")  # adds visual balance
            generated_prompt = gr.Text(label="Generated Prompt")
            generated_scene = gr.Image(label="Generated Scene")

    clear_btn = gr.ClearButton(
        [song_filename, audio_input, asr_mode, language_hint, use_vocal_isolation, generated_prompt, generated_scene]
    )

    audio_input.change(
        fn=get_uploaded_filename,
        inputs=audio_input,
        outputs=song_filename,
    )

    submit_btn.click(
        fn=process,
        inputs=[audio_input, asr_mode, language_hint, use_vocal_isolation],
        outputs=[generated_prompt, generated_scene],
    )

if __name__ == "__main__":
    demo.queue().launch()