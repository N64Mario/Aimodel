#!/usr/bin/env bash
# Phase 2: train an RVC v2 48 kHz voice on a RunPod GPU, check our engine, measure live speed.
#
#   bash tools/runpod_train_voice.sh NAME TRAINING.wav [EPOCHS] [AUTO_STOP_MINUTES]
#
# Uses RVC WebUI 2.2.231006's own training steps (slice, pitch, train, index), except the
# feature step, which uses our HuBERT loader (tools/rvc_extract_features.py), so training and
# live conversion read speech the same way (and fairseq is not needed).
#
# Results in results/voice-NAME/ (copy them back): NAME.pth + NAME.index, train.log,
# parity.json (our HuBERT/RMVPE vs RVC's), speed.txt (live speed on this GPU), demo_*.wav.
# Safety first: the pod stops itself after AUTO_STOP_MINUTES (default 240) even if nobody
# remembers, and again right after the script ends if STOP_WHEN_DONE=1.
set -euo pipefail
cd "$(dirname "$0")/.."
REPO="$PWD"

NAME="${1:?usage: runpod_train_voice.sh NAME TRAINING.wav [EPOCHS] [AUTO_STOP_MINUTES]}"
WAV="$(realpath "${2:?training wav missing}")"
EPOCHS="${3:-200}"
AUTO_STOP_MIN="${4:-240}"
SAVE_EVERY=25
RVC_TAG=2.2.231006
RVC=/workspace/rvc
ENV=/workspace/rvcenv
OUT="$REPO/results/voice-$NAME"
HF=https://huggingface.co/lj1995/VoiceConversionWebUI/resolve/e6d0c1a17da07c33557852f9dfa2bd44cc75737d
mkdir -p "$OUT"

stop_pod() {
  if [[ -n "${RUNPOD_POD_ID:-}" ]] && command -v runpodctl >/dev/null; then
    runpodctl stop pod "$RUNPOD_POD_ID" || true
  fi
}
if [[ -n "${RUNPOD_POD_ID:-}" ]]; then
  nohup bash -c "sleep $((AUTO_STOP_MIN * 60)); runpodctl stop pod $RUNPOD_POD_ID" \
    >/tmp/autostop.log 2>&1 &
  echo ">>> Safety timer: this pod stops itself in ${AUTO_STOP_MIN} minutes."
fi
if [[ "${STOP_WHEN_DONE:-0}" == "1" ]]; then
  trap stop_pod EXIT  # success, error or Ctrl+C: the pod stops
fi

echo ">>> 1/8 System packages"
apt-get update -qq
apt-get install -y -qq ffmpeg libportaudio2 libsndfile1 build-essential >/dev/null
if ! command -v uv >/dev/null; then curl -LsSf https://astral.sh/uv/install.sh | sh; fi
export PATH="$HOME/.local/bin:$PATH" UV_LINK_MODE=copy AIP_DATA_DIR=/workspace/aip-data

echo ">>> 2/8 Our engine (Python 3.11) + shared models (pinned, hash-checked)"
uv sync --extra voice -q
uv run aip models download rvc_hubert_base rvc_rmvpe
HUBERT="$AIP_DATA_DIR/models/rvc/hubert_base.pt"
RMVPE="$AIP_DATA_DIR/models/rvc/rmvpe.pt"

echo ">>> 3/8 RVC $RVC_TAG training code + its Python 3.10 env"
if [[ ! -d "$RVC/.git" ]]; then
  git clone -q --depth 1 --branch "$RVC_TAG" \
    https://github.com/RVC-Project/Retrieval-based-Voice-Conversion-WebUI.git "$RVC"
fi
if [[ ! -x "$ENV/bin/python" ]]; then
  uv venv -q --seed -p 3.10 "$ENV"
  uv pip install -q -p "$ENV" torch==2.1.2 torchaudio==2.1.2 \
    --index-url https://download.pytorch.org/whl/cu121
  uv pip install -q -p "$ENV" numpy==1.23.5 scipy==1.10.1 librosa==0.9.1 numba==0.56.4 \
    llvmlite==0.39.0 soundfile av ffmpeg-python tensorboard faiss-cpu==1.7.3 scikit-learn \
    tqdm praat-parselmouth Cython "matplotlib<3.8" "setuptools<70"
  uv pip install -q -p "$ENV" pyworld==0.3.2 || uv pip install -q -p "$ENV" pyworld
  # fairseq is only for the optional parity check; it often fails to build, which is fine.
  ( "$ENV/bin/python" -m pip install -q "pip<24.1" && \
    "$ENV/bin/python" -m pip install -q fairseq==0.12.2 ) >/tmp/fairseq.log 2>&1 \
    || echo "    (fairseq not installed: the feature parity check will be skipped)"
fi
PY="$ENV/bin/python"
# RVC 2.2's load_audio uses old PyAV APIs that current PyAV (the only wheels left) rejects.
# Override it with the plain ffmpeg decode older RVC releases used (same output: mono f32).
if ! grep -q "AIP_FFMPEG_LOADER" "$RVC/infer/lib/audio.py"; then
  cat >> "$RVC/infer/lib/audio.py" <<'PYEOF'


# AIP_FFMPEG_LOADER: replaces the PyAV-based loader above.
def load_audio(file, sr):
    import subprocess

    file = file.strip(" ").strip('"').strip("\n").strip('"').strip(" ")
    cmd = ["ffmpeg", "-nostdin", "-loglevel", "error", "-i", file,
           "-f", "f32le", "-acodec", "pcm_f32le", "-ac", "1", "-ar", str(sr), "-"]
    out = subprocess.run(cmd, capture_output=True, check=True).stdout
    return np.frombuffer(out, np.float32).flatten()
PYEOF
fi
mkdir -p "$RVC/assets/hubert" "$RVC/assets/rmvpe" "$RVC/assets/pretrained_v2"
cp "$HUBERT" "$RVC/assets/hubert/hubert_base.pt"
cp "$RMVPE" "$RVC/assets/rmvpe/rmvpe.pt"
fetch() {  # url dest sha256
  [[ -f "$2" ]] && echo "$3  $2" | sha256sum -c --quiet - 2>/dev/null && return 0
  curl -fsSL -o "$2" "$1"
  echo "$3  $2" | sha256sum -c --quiet -
}
fetch "$HF/pretrained_v2/f0G48k.pth" "$RVC/assets/pretrained_v2/f0G48k.pth" \
  b5d51f589cc3632d4eae36a315b4179397695042edc01d15312e1bddc2b764a4
fetch "$HF/pretrained_v2/f0D48k.pth" "$RVC/assets/pretrained_v2/f0D48k.pth" \
  2269b73c7a4cf34da09aea99274dabf99b2ddb8a42cbfb065fb3c0aa9a2fc748

cd "$RVC"
EXP="$RVC/logs/$NAME"
DATA=/workspace/voice-data/$NAME
mkdir -p "$EXP" "$DATA"
cp "$WAV" "$DATA/"
NCPU=$(nproc)

echo ">>> 4/8 Slice + resample the recording"
"$PY" infer/modules/train/preprocess.py "$DATA" 48000 "$NCPU" "$EXP" False 3.7 \
  | tail -2
echo "    $(ls "$EXP/0_gt_wavs" | wc -l) clips"

echo ">>> 5/8 Pitch (RVC's RMVPE) + features (our HuBERT)"
"$PY" infer/modules/train/extract/extract_f0_rmvpe.py 1 0 0 "$EXP" True | tail -1
PYTHONPATH="$REPO" "$PY" "$REPO/tools/rvc_extract_features.py" "$EXP" "$HUBERT" v2 | tail -1
PYTHONPATH="$REPO" "$PY" "$REPO/tools/rvc_check_parity.py" "$EXP" "$HUBERT" "$RMVPE" \
  "$OUT/parity.json" || echo "    (parity check failed to run; see above)"

echo ">>> 6/8 Train $EPOCHS epochs (saves every $SAVE_EVERY)"
"$PY" - "$EXP" "$RVC" <<'EOF'
import json, os, random, sys
exp, rvc = sys.argv[1], sys.argv[2]
names = {n.split(".")[0] for n in os.listdir(f"{exp}/0_gt_wavs")}
for sub in ("3_feature768", "2a_f0", "2b-f0nsf"):
    names &= {n.split(".")[0] for n in os.listdir(f"{exp}/{sub}")}
rows = [f"{exp}/0_gt_wavs/{n}.wav|{exp}/3_feature768/{n}.npy|{exp}/2a_f0/{n}.wav.npy|"
        f"{exp}/2b-f0nsf/{n}.wav.npy|0" for n in sorted(names)]
mute = f"{rvc}/logs/mute"
rows += [f"{mute}/0_gt_wavs/mute48k.wav|{mute}/3_feature768/mute.npy|{mute}/2a_f0/mute.wav.npy|"
         f"{mute}/2b-f0nsf/mute.wav.npy|0"] * 2
random.shuffle(rows)
open(f"{exp}/filelist.txt", "w").write("\n".join(rows))
cfg = json.load(open(f"{rvc}/configs/v2/48k.json"))
json.dump(cfg, open(f"{exp}/config.json", "w"), indent=4, sort_keys=True)
print(f"    {len(rows) - 2} training clips")
EOF
BS=$("$PY" -c "import torch;m=torch.cuda.get_device_properties(0).total_memory/2**30;print(12 if m>20 else 8 if m>11 else 4)")
"$PY" infer/modules/train/train.py -e "$NAME" -sr 48k -f0 1 -bs "$BS" -g 0 -te "$EPOCHS" \
  -se "$SAVE_EVERY" -pg assets/pretrained_v2/f0G48k.pth -pd assets/pretrained_v2/f0D48k.pth \
  -l 1 -c 0 -sw 1 -v v2 > "$OUT/train.log" 2>&1 || true  # RVC exits with code 2333333 at the end
tail -3 "$OUT/train.log"
cp "assets/weights/$NAME.pth" "$OUT/$NAME.pth"
mkdir -p "$OUT/checkpoints" && cp assets/weights/"$NAME"_e*.pth "$OUT/checkpoints/" 2>/dev/null || true

echo ">>> 7/8 Index"
"$PY" "$REPO/tools/rvc_make_index.py" "$EXP" "$OUT/$NAME.index"

echo ">>> 8/8 Our engine on this GPU: speed + demo files"
cd "$REPO"
ffmpeg -loglevel error -y -i "$WAV" -t 30 "$OUT/demo_input.wav"
for blk in 160 100; do
  uv run aip voice process "$OUT/demo_input.wav" "$OUT/demo_block${blk}.wav" \
    --model "$OUT/$NAME.pth" --index "$OUT/$NAME.index" --rvc-block-ms "$blk" \
    | tee -a "$OUT/speed.txt"
done
uv run aip voice process "$OUT/demo_input.wav" "$OUT/demo_pitch+4.wav" \
  --model "$OUT/$NAME.pth" --index "$OUT/$NAME.index" --pitch 4 | tail -1
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader >> "$OUT/speed.txt"
echo ">>> Done. Copy results/voice-$NAME back, then STOP or TERMINATE the pod."
