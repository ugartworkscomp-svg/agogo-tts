#!/usr/bin/env python
import argparse
import os
import re
import sys
import wave

import numpy as np
import onnxruntime as ort

SAMPLE_RATE = 22050
MODEL_DIR = os.environ.get(
    "AGOGOTTS_MODEL_DIR",
    os.path.join(os.environ.get("PREFIX", "/data/data/com.termux/files/usr"),
                 "share", "agogotts", "models"),
)
VITS_PATH = os.path.join(MODEL_DIR, "vits_chichewa_int8.onnx")
VITS_CONFIG_PATH = VITS_PATH + ".json"
G2P_PATH = os.path.join(MODEL_DIR, "acoustic_g2p.onnx")

PHONEME_MAP = {
    "_": 0, "^": 1, "$": 2, " ": 3, "1": 4,
    "a": 5, "b": 6, "c": 7, "d": 8, "e": 9, "f": 10,
    "g": 11, "h": 12, "i": 13, "j": 14, "k": 15, "l": 16,
    "m": 17, "n": 18, "o": 19, "p": 20, "r": 21, "s": 22,
    "t": 23, "u": 24, "v": 25, "w": 26, "y": 27, "z": 28,
}
CHARS = "abcdefghijklmnoprstuvwyz"
CHAR2ID = {char: index + 1 for index, char in enumerate(sorted(set(CHARS)))}


def log(message, level="INFO"):
    labels = {
        "INFO": "\\033[94m[INFO]\\033[0m",
        "OK": "\\033[92m[SUCCESS]\\033[0m",
        "WARN": "\\033[93m[WARNING]\\033[0m",
        "ERR": "\\033[91m[ERROR]\\033[0m",
    }
    print(f"{labels.get(level, '[INFO]')} {message}")


def load_models():
    required = (VITS_PATH, VITS_CONFIG_PATH, G2P_PATH)
    missing = [path for path in required if not os.path.isfile(path)]
    if missing:
        for path in missing:
            log(f"Missing model file: {path}", "ERR")
        raise FileNotFoundError("The agogoTTS model installation is incomplete.")

    log("Loading Chichewa INT8 voice and pronunciation models...")
    options = ort.SessionOptions()
    options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    options.intra_op_num_threads = 1 if os.cpu_count() and os.cpu_count() <= 4 else min(4, os.cpu_count() or 1)
    options.inter_op_num_threads = 1
    options.add_session_config_entry("session.intra_op.allow_spinning", "0")

    available = ort.get_available_providers()
    providers = (["XNNPACKExecutionProvider", "CPUExecutionProvider"]
                 if "XNNPACKExecutionProvider" in available
                 else ["CPUExecutionProvider"])
    log(f"Execution provider: {providers[0]}")
    try:
        vits = ort.InferenceSession(VITS_PATH, sess_options=options, providers=providers)
        g2p = ort.InferenceSession(G2P_PATH, sess_options=options, providers=providers)
    except Exception:
        log("Could not initialize ONNX Runtime models on this device.", "ERR")
        raise
    log("Models loaded.", "OK")
    return vits, g2p


def get_tones(word, g2p_session):
    word = re.sub(r"[^a-z]", "", word.lower())
    if not word:
        return ""
    x = np.array([[CHAR2ID.get(char, 0) for char in word]], dtype=np.int64)
    predictions = g2p_session.run(None, {"input": x})[0][0]
    tag_ids = np.argmax(predictions, axis=-1)
    toned = []
    for char, tag_id in zip(word, tag_ids):
        toned.append(char)
        if int(tag_id) in (2, 3, 4):
            toned.append("1")
    return "".join(toned)


def generate_audio(text, output_filename, vits_session, g2p_session):
    chunks = re.split(r"(?<=[.!?])\\s+", text.lower().strip())
    chunks = [chunk for chunk in chunks if chunk.strip()]
    if not chunks:
        raise ValueError("Enter some text to speak.")

    pcm_parts = []
    for chunk in chunks:
        toned_text = " ".join(get_tones(word, g2p_session) for word in chunk.split())
        log(f"Pronunciation: {toned_text}")
        ids = [PHONEME_MAP["^"]]
        ids.extend(PHONEME_MAP[char] for char in toned_text if char in PHONEME_MAP)
        ids.append(PHONEME_MAP["$"])

        input_ids = np.asarray([ids], dtype=np.int64)
        input_lengths = np.asarray([len(ids)], dtype=np.int64)
        scales = np.asarray([0.6, 1.15, 0.8], dtype=np.float32)
        audio = vits_session.run(
            None,
            {"input": input_ids, "input_lengths": input_lengths, "scales": scales},
        )[0].squeeze()
        audio = np.asarray(audio, dtype=np.float32)
        peak = float(np.max(np.abs(audio))) if audio.size else 0.0
        if peak > 0:
            audio = audio * (0.95 / peak)
        fade_len = int(SAMPLE_RATE * 0.08)
        if len(audio) > fade_len * 2:
            audio[:fade_len] *= np.linspace(0, 1, fade_len, dtype=np.float32)
            audio[-fade_len:] *= np.linspace(1, 0, fade_len, dtype=np.float32)
        pcm_parts.append(audio)
        pcm_parts.append(np.zeros(int(SAMPLE_RATE * 0.4), dtype=np.float32))

    final_audio = np.concatenate(pcm_parts)
    audio_int16 = np.clip(final_audio * 32767, -32768, 32767).astype(np.int16)
    with wave.open(output_filename, "wb") as wav_file:
        wav_file.setnchannels(1)
        wav_file.setsampwidth(2)
        wav_file.setframerate(SAMPLE_RATE)
        wav_file.writeframes(audio_int16.tobytes())
    log(f"Saved: {os.path.abspath(output_filename)}", "OK")


def main():
    parser = argparse.ArgumentParser(
        prog="Agogo",
        description="Offline Chichewa text-to-speech using the agogoTTS INT8 voice.",
    )
    parser.add_argument("-o", "--output", default="chichewa_offline.wav",
                        help="output WAV path (default: chichewa_offline.wav)")
    parser.add_argument("text", nargs="+", help="Chichewa text to speak")
    args = parser.parse_args()
    text = " ".join(args.text).strip()
    if not text:
        parser.error('text is required. Example: Agogo "Moni, muli bwanji?"')
    try:
        vits, g2p = load_models()
        generate_audio(text, args.output, vits, g2p)
    except Exception as error:
        log(str(error), "ERR")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
