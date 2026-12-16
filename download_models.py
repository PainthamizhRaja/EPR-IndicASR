"""
One-time online setup script to download and cache all AI models locally
so EPR-IndicASR Software can run 100% offline afterward.
"""

import os
import sys

os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"


def main():
    print("=== EPR-IndicASR Offline Model Downloader ===\n")

    print("[1/4] Downloading English ASR model (faster-whisper small.en)...")
    try:
        from faster_whisper import WhisperModel
        WhisperModel("small.en", device="cpu", compute_type="int8")
        print("      OK: faster-whisper small.en cached.\n")
    except Exception as exc:
        print(f"      WARNING: Could not cache small.en: {exc}\n")

    print("[2/4] Downloading Indic ASR model (ai4bharat/indic-conformer-600m-multilingual)...")
    print("      (Requires prior Hugging Face model access approval & huggingface-cli login)")
    try:
        from transformers import AutoModel
        AutoModel.from_pretrained("ai4bharat/indic-conformer-600m-multilingual", trust_remote_code=True)
        print("      OK: IndicConformer-600M cached.\n")
    except Exception as exc:
        print(f"      WARNING: Could not cache IndicConformer-600M: {exc}\n")

    print("[3/4] Downloading Indic Punctuation model (Cadence-Fast)...")
    try:
        try:
            from Cadence import PunctuationModel
        except ImportError:
            from cadence import PunctuationModel
        PunctuationModel(model="Cadence-Fast", cpu=True)
        print("      OK: Cadence-Fast cached.\n")
    except Exception as exc:
        print(f"      WARNING: Could not cache Cadence-Fast: {exc}\n")

    ans = input("[4/4] Download Meta NLLB-200 (600M) for offline translation (~2.4 GB)? [y/N]: ").strip().lower()
    if ans == "y":
        try:
            from transformers import AutoTokenizer, AutoModelForSeq2SeqLM
            model_id = "facebook/nllb-200-distilled-600M"
            AutoTokenizer.from_pretrained(model_id)
            AutoModelForSeq2SeqLM.from_pretrained(model_id)
            print("      OK: NLLB-200-distilled-600M cached.\n")
        except Exception as exc:
            print(f"      WARNING: Could not cache NLLB-200: {exc}\n")
    else:
        print("      Skipped NLLB-200 download.\n")

    print("All selected models processed. You can now run launch.bat 100% offline!")


if __name__ == "__main__":
    main()
