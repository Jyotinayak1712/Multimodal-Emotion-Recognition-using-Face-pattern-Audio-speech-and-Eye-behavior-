# ============================================================
# MULTIMODAL EMOTION RECOGNITION — LIVE REAL-TIME PREDICTION
# Face (60%) + Audio (30%) + Eye (10%)
# Audio: frame-synced sliding window (FIXED)
# ============================================================

import os
os.environ["HF_HUB_DISABLE_WARNING"] = "1"

import cv2
import torch
import numpy as np
import mediapipe as mp
import torchvision.models as models
import torchvision.transforms as transforms
import torch.nn as nn
import soundfile as sf
import torchaudio
from moviepy import VideoFileClip
from collections import deque, Counter, defaultdict
import threading
import queue
import time
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

from transformers import logging
logging.set_verbosity_error()
from transformers import Wav2Vec2Processor, Wav2Vec2ForSequenceClassification

# ------------------------------------------------------------
# PATHS
# ------------------------------------------------------------
DATASET_PATH     = r"C:\Users\Jyoti\Desktop\MER\DATASET\RAVDESS"
FACE_MODEL_PATH  = "face_model.pt"
AUDIO_MODEL_PATH = "ravdess_final_best_v1.pt"
EYE_MODEL_PATH   = "eye_tracking_mlp_model.pt"
EYE_NORM_PATH    = "eye_norm_stats.pt"

MAX_LENGTH  = 16000 * 5
NUM_CLASSES = 8

# ── Audio sliding-window constants ───────────────────────
AUDIO_WINDOW_SEC  = 3
AUDIO_INFER_EVERY = 15
SAMPLE_RATE       = 16000

# ── Global waveform store (reset per video) ───────────────
_WAVEFORM_STORE = {"waveform": None, "ready": False,
                   "lock": threading.Lock()}

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Using device:", device)

emotion_names = [
    "Neutral", "Calm", "Happy", "Sad",
    "Angry", "Fearful", "Disgust", "Surprised"
]

EMOTION_COLORS = {
    "Neutral":   (200, 200, 200),
    "Calm":      (255, 200, 100),
    "Happy":     (0,   220,  50),
    "Sad":       (255,  80,  80),
    "Angry":     (0,    0,  255),
    "Fearful":   (180,  0,  180),
    "Disgust":   (0,   180, 180),
    "Surprised": (0,   200, 255),
}

# ============================================================
# MODELS
# ============================================================

class ResNetBiLSTM(nn.Module):
    def __init__(self):
        super().__init__()
        self.resnet = models.resnet50(weights=None)
        self.resnet.fc = nn.Identity()
        self.lstm = nn.LSTM(2048, 256, batch_first=True, bidirectional=True)
        self.dropout = nn.Dropout(0.5)
        self.fc = nn.Linear(512, NUM_CLASSES)

    def forward(self, x):
        B, T, C, H, W = x.size()
        x = x.view(B*T, C, H, W)
        f = self.resnet(x)
        f = f.view(B, T, -1)
        out, _ = self.lstm(f)
        out = self.dropout(out[:, -1, :])
        return self.fc(out)


class EyeMLP(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(9, 64), nn.BatchNorm1d(64), nn.ReLU(), nn.Dropout(0.4),
            nn.Linear(64, 32), nn.ReLU(), nn.Dropout(0.3),
            nn.Linear(32, NUM_CLASSES)
        )
    def forward(self, x):
        return self.net(x)


print("\nLoading models...")

face_model = ResNetBiLSTM().to(device)
face_model.load_state_dict(torch.load(FACE_MODEL_PATH, map_location=device))
face_model.eval()
print("  Face model loaded")

feature_extractor = Wav2Vec2Processor.from_pretrained("facebook/wav2vec2-base")

def load_audio_model(model_path, num_classes, device):
    if os.path.isdir(model_path):
        try:
            m = Wav2Vec2ForSequenceClassification.from_pretrained(model_path)
            return m, "HuggingFace folder"
        except Exception as e:
            print(f"    [Strategy 1 failed: {e}]")

    ckpt = torch.load(model_path, map_location=device)
    if isinstance(ckpt, dict):
        for key in ("model_state_dict", "model", "state_dict"):
            if key in ckpt:
                ckpt = ckpt[key]
                break

    m = Wav2Vec2ForSequenceClassification.from_pretrained(
        "facebook/wav2vec2-base",
        num_labels=num_classes,
        ignore_mismatched_sizes=True
    )
    missing, _ = m.load_state_dict(ckpt, strict=False)
    classifier_missing = [k for k in missing if "classifier" in k or "projector" in k]
    if not classifier_missing:
        return m, "exact state dict"

    saved_keys = list(ckpt.keys())
    for prefix in ("module.", "model.", "wav2vec2_model."):
        if saved_keys[0].startswith(prefix):
            stripped = {k[len(prefix):]: v for k, v in ckpt.items()}
            missing2, _ = m.load_state_dict(stripped, strict=False)
            if not [k for k in missing2 if "classifier" in k or "projector" in k]:
                return m, f"state dict after stripping '{prefix}'"

    prefixed = {"wav2vec2." + k: v for k, v in ckpt.items()}
    merged   = {**m.state_dict(), **prefixed}
    missing3, _ = m.load_state_dict(merged, strict=False)
    if not [k for k in missing3 if "classifier" in k or "projector" in k]:
        return m, "state dict with 'wav2vec2.' prefix"

    print("  WARNING: classifier head could not be loaded.")
    return m, "partial (classifier head missing)"


audio_model, strategy = load_audio_model(AUDIO_MODEL_PATH, NUM_CLASSES, device)
audio_model.to(device).eval()
print(f"  Audio model loaded  [{strategy}]")

with torch.no_grad():
    _dummy  = torch.zeros(1, 16000).to(device)
    _probs  = torch.softmax(audio_model(input_values=_dummy).logits, dim=1)[0]
    _max_p  = _probs.max().item()
    _pred   = emotion_names[_probs.argmax().item()]
# print(f"   Audio sanity check   [zeros → {_pred} @ {_max_p*100:.1f}%]")
# if _max_p > 0.95:
#     print("  ⚠ WARNING: audio model may be stuck.")
# elif _max_p > 0.70:
#     print("  ⚠ Note: audio confidence on silent input is high.")
# else:
#     print("   Audio model looks healthy.")

eye_model = EyeMLP().to(device)
eye_model.load_state_dict(torch.load(EYE_MODEL_PATH, map_location=device))
eye_model.eval()
eye_norm = torch.load(EYE_NORM_PATH, map_location=device)
EYE_MEAN = eye_norm["mean"].to(device)
EYE_STD  = eye_norm["std"].to(device)
print("  Eye model loaded")

# ============================================================
# MEDIAPIPE
# ============================================================

mp_face_mesh = mp.solutions.face_mesh

face_mesh_live = mp_face_mesh.FaceMesh(
    static_image_mode=False, max_num_faces=1,
    refine_landmarks=True,
    min_detection_confidence=0.5, min_tracking_confidence=0.5
)

LEFT_EYE          = [33, 160, 158, 133, 153, 144]
RIGHT_EYE         = [362, 385, 387, 263, 373, 380]
LEFT_EYE_CONTOUR  = [33, 7, 163, 144, 145, 153, 154, 155,
                     133, 173, 157, 158, 159, 160, 161, 246]
RIGHT_EYE_CONTOUR = [362, 382, 381, 380, 374, 373, 390, 249,
                     263, 466, 388, 387, 386, 385, 384, 398]

face_cascade = cv2.CascadeClassifier(
    cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
)

transform = transforms.Compose([
    transforms.ToPILImage(),
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
])

# ============================================================
# HELPERS
# ============================================================

def eye_aspect_ratio(lm, points):
    pts = [np.array([lm[i].x, lm[i].y]) for i in points]
    v = np.linalg.norm(pts[1] - pts[5]) + np.linalg.norm(pts[2] - pts[4])
    h = np.linalg.norm(pts[0] - pts[3]) + 1e-6
    return v / (2 * h)

def draw_panel(frame, x, y, w, h, alpha=0.55):
    overlay = frame.copy()
    cv2.rectangle(overlay, (x, y), (x+w, y+h), (20, 20, 20), -1)
    cv2.addWeighted(overlay, alpha, frame, 1 - alpha, 0, frame)

def put_text(frame, text, pos, font_scale=0.55,
             color=(255, 255, 255), thickness=1):
    cv2.putText(frame, text, pos, cv2.FONT_HERSHEY_SIMPLEX,
                font_scale, (0, 0, 0), thickness + 2, cv2.LINE_AA)
    cv2.putText(frame, text, pos, cv2.FONT_HERSHEY_SIMPLEX,
                font_scale, color, thickness, cv2.LINE_AA)

# ============================================================
# AUDIO PLAYBACK
# ============================================================

def find_ffplay():
    import shutil
    ffplay = shutil.which("ffplay")
    if ffplay:
        return ffplay
    for c in [r"C:\ffmpeg\bin\ffplay.exe",
              r"C:\Program Files\ffmpeg\bin\ffplay.exe",
              r"C:\Users\Jyoti\Desktop\MER\ffmpeg\bin\ffplay.exe"]:
        if os.path.exists(c):
            return c
    return None

_ffplay_proc = None

def play_audio_thread(video_path):
    global _ffplay_proc
    try:
        import subprocess
        ffplay = find_ffplay()
        if ffplay is None:
            print("  [ffplay not found — audio skipped]")
            return
        _ffplay_proc = subprocess.Popen(
            [ffplay, "-nodisp", "-autoexit", "-vn",
             "-loglevel", "quiet", video_path],
            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL
        )
        # print(f"  ♪ Audio playing via ffplay (PID {_ffplay_proc.pid})")
        _ffplay_proc.wait()
    except Exception as e:
        print(f"  [Audio playback error: {e}]")

# ============================================================
# LIVE INFERENCE HELPERS
# ============================================================

class SharedPredictions:
    def __init__(self, num_classes, device):
        uniform = torch.full((1, num_classes), 1.0 / num_classes).to(device)
        self._face  = uniform.clone()
        self._audio = uniform.clone()
        self._eye   = uniform.clone()
        self._lock  = threading.Lock()
        self.audio_ready = False
        self.eye_ready   = False

    def update_face(self, prob):
        with self._lock:
            self._face = prob.clone()

    def update_audio(self, prob):
        with self._lock:
            self._audio      = prob.clone()
            self.audio_ready = True

    def update_eye(self, prob):
        with self._lock:
            self._eye      = prob.clone()
            self.eye_ready = True

    def get(self):
        with self._lock:
            return (self._face.clone(),
                    self._audio.clone(),
                    self._eye.clone())


class EyeRunningStats:
    def __init__(self):
        self.blink_count     = 0
        self.ear_threshold   = 0.20
        self.prev_ear        = 1.0
        self.gaze_changes    = 0
        self.saccade_speeds  = []
        self.fixation_frames = 0
        self.prev_center     = None
        self.ear_values      = []

    def update(self, lm):
        ear = (eye_aspect_ratio(lm, LEFT_EYE) +
               eye_aspect_ratio(lm, RIGHT_EYE)) / 2.0
        self.ear_values.append(ear)
        if ear < self.ear_threshold and self.prev_ear >= self.ear_threshold:
            self.blink_count += 1
        self.prev_ear  = ear
        eye_center = np.array([lm[33].x, lm[33].y])
        if self.prev_center is not None:
            velocity = np.linalg.norm(eye_center - self.prev_center)
            self.saccade_speeds.append(velocity)
            if velocity < 0.002:
                self.fixation_frames += 1
            else:
                self.gaze_changes += 1
        self.prev_center = eye_center

    def infer(self):
        ear_arr = np.array(self.ear_values) if self.ear_values else np.array([0.25])
        sv      = np.mean(self.saccade_speeds) if self.saccade_speeds else 0.0
        feats   = [
            float(self.blink_count),
            float(self.fixation_frames),
            float(self.gaze_changes),
            float(sv),
            float(ear_arr.mean()),
            float(ear_arr.std()),
            float(ear_arr.max()),
            float(ear_arr.min()),
            float(len(self.ear_values)),
        ]
        x = torch.tensor([feats], dtype=torch.float32).to(device)
        x = (x - EYE_MEAN) / EYE_STD
        with torch.no_grad():
            return torch.softmax(eye_model(x), dim=1)

# ============================================================
# BACKGROUND INFERENCE WORKERS
# ============================================================

def face_inference_worker(frame_queue: queue.Queue,
                          shared: SharedPredictions,
                          stop_event: threading.Event):
    buf         = deque(maxlen=24)
    frames_seen = 0
    while not stop_event.is_set():
        try:
            item = frame_queue.get(timeout=0.05)
        except queue.Empty:
            continue
        if item is None:
            break
        buf.append(item)
        frames_seen += 1
        if len(buf) == 24 and frames_seen % 8 == 0:
            batch = torch.stack(list(buf)).unsqueeze(0).to(device)
            with torch.no_grad():
                prob = torch.softmax(face_model(batch), dim=1)
            shared.update_face(prob)


def audio_extract_worker(video_path: str, stop_event: threading.Event):
    TEMP_WAV = "temp_live_audio.wav"
    try:
        clip = VideoFileClip(video_path)
        clip.audio.write_audiofile(TEMP_WAV, logger=None)
        clip.close()
    except Exception as e:
        print(f"  [Audio extract] failed: {e}")
        return

    if stop_event.is_set():
        return

    try:
        waveform, sr = sf.read(TEMP_WAV)
        waveform = np.array(waveform, dtype=np.float32)
        if waveform.ndim > 1:
            waveform = waveform.mean(axis=-1)
        if sr != SAMPLE_RATE:
            waveform = torchaudio.transforms.Resample(sr, SAMPLE_RATE)(
                torch.tensor(waveform)).numpy()

        with _WAVEFORM_STORE["lock"]:
            _WAVEFORM_STORE["waveform"] = waveform
            _WAVEFORM_STORE["ready"]    = True
    except Exception as e:
        print(f"  [Audio extract] read/resample failed: {e}")


def audio_infer_at_frame(frame_idx: int, fps: float,
                         shared: SharedPredictions):
    with _WAVEFORM_STORE["lock"]:
        if not _WAVEFORM_STORE["ready"]:
            return
        waveform = _WAVEFORM_STORE["waveform"]

    current_sec  = frame_idx / max(fps, 1.0)
    half         = AUDIO_WINDOW_SEC / 2.0
    start_sample = max(0, int((current_sec - half) * SAMPLE_RATE))
    end_sample   = min(len(waveform),
                       int((current_sec + half) * SAMPLE_RATE))
    window = waveform[start_sample:end_sample]

    target_len = AUDIO_WINDOW_SEC * SAMPLE_RATE
    if len(window) < target_len:
        window = np.pad(window, (0, target_len - len(window)))

    try:
        inputs = feature_extractor(
            window, sampling_rate=SAMPLE_RATE, return_tensors="pt",
            padding="max_length", truncation=True,
            max_length=MAX_LENGTH, return_attention_mask=True
        )
        with torch.no_grad():
            logits = audio_model(
                input_values=inputs.input_values.to(device),
                attention_mask=inputs.attention_mask.to(device)
            ).logits
        shared.update_audio(torch.softmax(logits, dim=1))
    except Exception as e:
        print(f"  [Audio infer] error at frame {frame_idx}: {e}")

# ============================================================
# LIVE VIDEO
# ============================================================

FACE_WARMUP_FRAMES = 24
EYE_INFER_EVERY    = 30


def run_live_video(video_path, video_number, total_videos, ground_truth):

    with _WAVEFORM_STORE["lock"]:
        _WAVEFORM_STORE["waveform"] = None
        _WAVEFORM_STORE["ready"]    = False

    shared     = SharedPredictions(NUM_CLASSES, device)
    stop_event = threading.Event()
    eye_stats  = EyeRunningStats()

    face_queue  = queue.Queue(maxsize=64)
    face_thread = threading.Thread(
        target=face_inference_worker,
        args=(face_queue, shared, stop_event),
        daemon=True)
    face_thread.start()

    extract_thread = threading.Thread(
        target=audio_extract_worker,
        args=(video_path, stop_event),
        daemon=True)
    extract_thread.start()

    audio_play_thread = threading.Thread(
        target=play_audio_thread, args=(video_path,), daemon=True)
    audio_play_thread.start()

    cap           = cv2.VideoCapture(video_path)
    fps           = cap.get(cv2.CAP_PROP_FPS) or 25
    total_frames  = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    frame_interval= 1.0 / fps
    frame_idx     = 0
    history_log   = []
    face_smooth_buf = deque(maxlen=8)
    face_prob_sum   = torch.zeros(1, NUM_CLASSES).to(device)
    face_prob_count = 0

    print(f"\n  Video FPS : {fps:.2f}  |  Total Frames : {total_frames}"
          f"  |  Duration : {total_frames/fps:.2f} s")
    print(f"\n  ─── Video {video_number}/{total_videos}  |  GT: {ground_truth} ───")
    print(f"  {'Frame':>6}  {'Face':>10}  {'Audio':>10}  "
          f"{'Eye':>10}  {'FUSED':>10}")
    print("  " + "-"*53)

    playback_start = time.time()

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        h, w = frame.shape[:2]
        rgb  = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

        gray  = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = face_cascade.detectMultiScale(gray, 1.3, 5)
        if len(faces) > 0:
            x, y, fw, fh = faces[0]
            try:
                face_tensor = transform(
                    cv2.cvtColor(frame[y:y+fh, x:x+fw], cv2.COLOR_BGR2RGB))
                try:
                    face_queue.put_nowait(face_tensor)
                except queue.Full:
                    pass
            except Exception:
                pass

        if frame_idx % AUDIO_INFER_EVERY == 0:
            threading.Thread(
                target=audio_infer_at_frame,
                args=(frame_idx, fps, shared),
                daemon=True).start()

        mesh_res = face_mesh_live.process(rgb)
        if mesh_res.multi_face_landmarks:
            lm = mesh_res.multi_face_landmarks[0].landmark

            for idx_list in [LEFT_EYE_CONTOUR, RIGHT_EYE_CONTOUR]:
                pts = [(int(lm[i].x * w), int(lm[i].y * h))
                       for i in idx_list]
                for p in pts:
                    cv2.circle(frame, p, 1, (0, 220, 180), -1)
            for iris_idx in [468, 473]:
                try:
                    cv2.circle(frame,
                               (int(lm[iris_idx].x * w),
                                int(lm[iris_idx].y * h)),
                               3, (255, 100, 0), -1)
                except Exception:
                    pass

            eye_stats.update(lm)
            if frame_idx > 0 and frame_idx % EYE_INFER_EVERY == 0:
                shared.update_eye(eye_stats.infer())

        face_prob_raw, audio_prob, eye_prob = shared.get()

        face_smooth_buf.append(face_prob_raw)
        current_face_prob = torch.stack(list(face_smooth_buf)).mean(dim=0)

        if frame_idx >= FACE_WARMUP_FRAMES:
            face_prob_sum   += current_face_prob
            face_prob_count += 1

        if len(faces) > 0:
            x, y, fw, fh = faces[0]
            border_col = EMOTION_COLORS.get(
                emotion_names[current_face_prob.argmax().item()], (0, 255, 0))
            cv2.rectangle(frame, (x, y), (x+fw, y+fh), border_col, 2)

        face_conf  = current_face_prob.max().item()
        audio_conf = audio_prob.max().item()
        eye_conf   = eye_prob.max().item()
        w_face     = 0.60 * face_conf
        w_audio    = 0.30 * audio_conf
        w_eye      = 0.10 * eye_conf
        w_total    = w_face + w_audio + w_eye + 1e-8

        fused_prob = ((w_face  / w_total) * current_face_prob +
                      (w_audio / w_total) * audio_prob +
                      (w_eye   / w_total) * eye_prob)

        face_name      = emotion_names[current_face_prob.argmax().item()]
        audio_name     = emotion_names[audio_prob.argmax().item()]
        eye_name       = emotion_names[eye_prob.argmax().item()]
        fused_name     = emotion_names[fused_prob.argmax().item()]
        fused_conf_pct = fused_prob.max().item() * 100

        history_log.append((face_name, audio_name, eye_name, fused_name))

        if frame_idx % 15 == 0:
            print(f"  {frame_idx:>6}  {face_name:>10}  {audio_name:>10}  "
                  f"{eye_name:>10}  {fused_name:>10} ({fused_conf_pct:.1f}%)")

        panel_w, panel_h = 300, 210
        px, py = 10, 10
        draw_panel(frame, px, py, panel_w, panel_h, alpha=0.6)
        fused_col = EMOTION_COLORS.get(fused_name, (255, 255, 255))

        put_text(frame,
                 f"Video {video_number}/{total_videos}  |  GT: {ground_truth}",
                 (px+8, py+20), 0.48, (200, 200, 200))
        cv2.line(frame, (px+8, py+26),
                 (px+panel_w-8, py+26), (100, 100, 100), 1)

        put_text(frame, f"Face  : {face_name}",
                 (px+8, py+50), 0.50, (100, 230, 100))
        put_text(frame, f"  ({face_conf*100:.0f}%)",
                 (px+160, py+50), 0.42, (150, 255, 150))

        if shared.audio_ready:
            cur_t     = frame_idx / max(fps, 1.0)
            audio_tag = f"[{cur_t:.1f}s]"
            audio_col = (100, 180, 255)
        else:
            audio_tag = ""
            audio_col = (160, 160, 80)
        put_text(frame, f"Audio : {audio_name} {audio_tag}",
                 (px+8, py+74), 0.50, audio_col)


        eye_col = (255, 200, 100) if shared.eye_ready else (160, 160, 80)
        put_text(frame, f"Eye   : {eye_name}",
         (px+8, py+98), 0.50, eye_col)
        # eye_status = "" if shared.eye_ready else ""
        # eye_col    = (255, 200, 100) if shared.eye_ready else (160, 160, 80)
        # put_text(frame, f"Eye   : {eye_name} {eye_status}",
        #          (px+8, py+98), 0.50, eye_col)

        aud_play_col = (100, 255, 180) if audio_play_thread.is_alive() else (120, 120, 120)
        put_text(frame, "AUD:ON" if audio_play_thread.is_alive() else "AUD:END",
         (px + panel_w - 70, py + 20), 0.40, aud_play_col)

        cv2.line(frame, (px+8, py+108),
                 (px+panel_w-8, py+108), (100, 100, 100), 1)
        put_text(frame, f"FUSED : {fused_name} ({fused_conf_pct:.1f}%)",
                 (px+8, py+135), 0.58, fused_col, 2)

        if frame_idx >= FACE_WARMUP_FRAMES:
            tag     = "OK" if fused_name == ground_truth else "WRONG"
            tag_col = (0, 220, 50) if fused_name == ground_truth else (50, 50, 255)
            put_text(frame, f"GT:{ground_truth}  {tag}",(px+8, py+160), 0.46, tag_col)

        progress  = frame_idx / max(total_frames - 1, 1)
        bar_x, bar_y, bar_w2 = 10, h - 18, w - 20
        cv2.rectangle(frame, (bar_x, bar_y),
                      (bar_x+bar_w2, bar_y+8), (50, 50, 50), -1)
        cv2.rectangle(frame, (bar_x, bar_y),
                      (bar_x+int(bar_w2*progress), bar_y+8),
                      (80, 200, 120), -1)
        put_text(frame, f"Frame {frame_idx}/{total_frames}",
                 (bar_x, bar_y-4), 0.38, (160, 160, 160))

        cv2.imshow("Multimodal Emotion Recognition", frame)

        elapsed   = time.time() - playback_start
        sleep_for = (frame_idx + 1) * frame_interval - elapsed
        if sleep_for > 0:
            time.sleep(sleep_for)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            print("\n  [Quit early by user]")
            if _ffplay_proc and _ffplay_proc.poll() is None:
                _ffplay_proc.terminate()
            break

        frame_idx += 1

    stop_event.set()
    try:
        face_queue.put_nowait(None)
    except queue.Full:
        pass
    face_thread.join(timeout=3)
    extract_thread.join(timeout=3)

    cap.release()
    cv2.destroyAllWindows()
    if _ffplay_proc and _ffplay_proc.poll() is None:
        _ffplay_proc.terminate()
    # print("  ♪ Audio stopped")

    avg_face_prob = (face_prob_sum / face_prob_count
                     if face_prob_count > 0
                     else torch.full((1, NUM_CLASSES), 1.0/NUM_CLASSES).to(device))

    _, final_audio_prob, final_eye_prob = shared.get()
    return history_log, avg_face_prob, final_audio_prob, final_eye_prob

# ============================================================
# CHARTS
# ============================================================

def save_confusion_matrix(y_true, y_pred,
                          save_path="confusion_matrix.png"):
    n  = NUM_CLASSES
    cm = np.zeros((n, n), dtype=int)
    lbl2idx = {name: i for i, name in enumerate(emotion_names)}
    for gt, pred in zip(y_true, y_pred):
        if gt in lbl2idx and pred in lbl2idx:
            cm[lbl2idx[gt]][lbl2idx[pred]] += 1

    fig, ax = plt.subplots(figsize=(10, 8))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                xticklabels=emotion_names,
                yticklabels=emotion_names,
                linewidths=0.5, ax=ax)
    ax.set_xlabel("Predicted", fontsize=13)
    ax.set_ylabel("Ground Truth", fontsize=13)
    ax.set_title(
        "Confusion Matrix — Multimodal Emotion Recognition\n"
        f"({len(y_true)} videos tested)", fontsize=14)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()
    print(f"  Confusion matrix saved  →  {save_path}")


def save_bar_chart(y_true, y_pred, overall_acc,
                   save_path="per_emotion_accuracy.png"):
    lbl2idx = {name: i for i, name in enumerate(emotion_names)}
    correct = [0] * NUM_CLASSES
    total   = [0] * NUM_CLASSES
    for gt, pred in zip(y_true, y_pred):
        if gt in lbl2idx:
            idx = lbl2idx[gt]
            total[idx] += 1
            if gt == pred:
                correct[idx] += 1

    accs   = [100 * correct[i] / total[i] if total[i] > 0 else 0
              for i in range(NUM_CLASSES)]
    colors = ["#4CAF50" if a >= 60 else
              "#FF9800" if a >= 40 else "#F44336"
              for a in accs]

    fig, ax = plt.subplots(figsize=(11, 6))
    bars = ax.bar(emotion_names, accs, color=colors,
                  edgecolor="white", width=0.6)
    ax.set_ylim(0, 120)
    ax.set_ylabel("Accuracy (%)", fontsize=12)
    ax.set_xlabel("Emotion", fontsize=12)
    ax.set_title(
        f"Per-Emotion Accuracy — Multimodal Emotion Recognition\n"
        f"Overall Accuracy: {overall_acc:.1f}%  "
        f"({sum(correct)}/{sum(total)} correct)",
        fontsize=13)
    ax.axhline(y=overall_acc, color="navy", linestyle="--",
               linewidth=1.5, label=f"Overall: {overall_acc:.1f}%")
    ax.legend(fontsize=11)
    for bar, acc, c, t in zip(bars, accs, correct, total):
        label = f"{acc:.0f}%\n({c}/{t})" if t > 0 else "N/A"
        ax.text(bar.get_x() + bar.get_width() / 2,
                bar.get_height() + 2, label,
                ha="center", va="bottom", fontsize=9)

    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()
    print(f"  Bar chart saved          →  {save_path}")

# ============================================================
# VIDEO LIST + EMOTION MAP
# ============================================================

emotion_map = {
    "01": "Neutral", "02": "Calm",    "03": "Happy",   "04": "Sad",
    "05": "Angry",   "06": "Fearful", "07": "Disgust", "08": "Surprised"
}

test_videos = []
for outer in os.listdir(DATASET_PATH):
    outer_path = os.path.join(DATASET_PATH, outer)
    if not os.path.isdir(outer_path):
        continue
    for actor in os.listdir(outer_path):
        try:
            actor_id = int(actor.split("_")[-1])
        except ValueError:
            continue
        if actor_id > 20:
            actor_path = os.path.join(outer_path, actor)
            for file in os.listdir(actor_path):
                if file.endswith(".mp4"):
                    parts = file.replace(".mp4", "").split("-")
                    if len(parts) > 0 and parts[0] == "01":
                        test_videos.append(os.path.join(actor_path, file))

if not test_videos:
    raise RuntimeError("No test videos found for actors 21–24. Check DATASET_PATH.")

# ============================================================
# STARTUP MENU
# ============================================================

print("\n" + "="*55)
print("  SELECT MODE")
print("="*55)
print("  [1]  Single video  (live overlay + audio)")
print("  [2]  Batch evaluation  (pick N videos manually,")
print("       live overlay for each, accuracy + charts at end)")
print("="*55)
mode = input("\n  Enter 1 or 2: ").strip()

def print_video_list():
    print("\n" + "="*65)
    print("  AVAILABLE TEST VIDEOS  (Actors 21–24)")
    print("="*65)
    for i, vid in enumerate(test_videos):
        fname = os.path.basename(vid)
        parts = fname.replace(".mp4", "").split("-")
        code  = parts[2] if len(parts) > 2 else ""
        label = emotion_map.get(code, "Unknown")
        print(f"  [{i:>3}]  {fname:<50}  GT: {label}")
    print("="*65)

# ============================================================
# MODE 1 — SINGLE VIDEO
# ============================================================

if mode == "1":
    print_video_list()
    choice       = int(input("\n  Select video number: "))
    video_path   = test_videos[choice]
    parts        = os.path.basename(video_path).replace(".mp4", "").split("-")
    emo_code     = parts[2] if len(parts) > 2 else None 
    ground_truth = emotion_map.get(emo_code, "Unknown")

    print(f"\n  Selected : {os.path.basename(video_path)}")
    print(f"  GT label : {ground_truth}")
    print("\n  Starting live playback — all inference runs in real time...\n")

    history_log, avg_face_prob, audio_prob_final, eye_prob_final = \
        run_live_video(video_path,
                       video_number=1, total_videos=1,
                       ground_truth=ground_truth)

    # ── Majority vote per modality ────────────────────────
    fused_votes = [h[3] for h in history_log]
    face_votes  = [h[0] for h in history_log]
    audio_votes = [h[1] for h in history_log]
    eye_votes   = [h[2] for h in history_log]
    total_frames = len(fused_votes)

    vote_counts  = Counter(fused_votes)
    final_pred   = vote_counts.most_common(1)[0][0]
    final_votes  = vote_counts.most_common(1)[0][1]
    final_conf   = 100 * final_votes / max(total_frames, 1)
    correct_sym  = "CORRECT" if final_pred == ground_truth else " WRONG"
    vote_str     = "  " + "  ".join(
        f"{name}:{cnt}" for name, cnt in vote_counts.most_common())

    face_majority  = Counter(face_votes).most_common(1)[0][0]
    audio_majority = Counter(audio_votes).most_common(1)[0][0]
    eye_majority   = Counter(eye_votes).most_common(1)[0][0]
    face_pct  = 100 * Counter(face_votes)[face_majority]  / max(total_frames, 1)
    audio_pct = 100 * Counter(audio_votes)[audio_majority] / max(total_frames, 1)
    eye_pct   = 100 * Counter(eye_votes)[eye_majority]    / max(total_frames, 1)

    print("\n" + "="*55)
    print("  ===  FINAL RESULTS  ===")
    print("="*55)
    print(f"  Ground Truth  : {ground_truth}")
    print(f"  {'─'*50}")
    print(f"  Face : {face_majority:<10} ({face_pct:.0f}% of frames)")
    print(f"  Audio: {audio_majority:<10} ({audio_pct:.0f}% of frames)")
    print(f"  Eye  : {eye_majority:<10} ({eye_pct:.0f}% of frames)")
    print(f"  {'─'*50}")
    print(f"  Vote breakdown: {vote_str}")
    print(f"  {'─'*50}")
    print(f"  FINAL EMOTION : {final_pred}  "
          f"({final_votes}/{total_frames} frames = {final_conf:.1f}%)")
    print(f"  Verdict       : {correct_sym}")
    print("="*55 + "\n")

# ============================================================
# MODE 2 — BATCH EVALUATION
# ============================================================

elif mode == "2":

    try:
        n_videos = int(
            input("  How many videos to test? : "
                  ).strip() or "10")
    except ValueError:
        n_videos = 10

    print_video_list()
    print(f"\n  Please select {n_videos} video numbers one by one.\n")

    selected_videos = []
    for pick_num in range(1, n_videos + 1):
        while True:
            try:
                choice = int(input(f"  Pick #{pick_num}/{n_videos} → "))
                if 0 <= choice < len(test_videos):
                    vp   = test_videos[choice]
                    pts  = os.path.basename(vp).replace(".mp4","").split("-")
                    code = pts[2] if len(pts) > 2 else ""
                    gt   = emotion_map.get(code, "Unknown")
                    if vp in [s[0] for s in selected_videos]:
                        print(f"    Already added — pick a different number.")
                    else:
                        selected_videos.append((vp, gt))
                        print(f"    Added: {os.path.basename(vp)}  GT: {gt}")
                        break
                else:
                    print(f"   Enter 0–{len(test_videos)-1}")
            except ValueError:
                print("    Invalid — enter a number.")

    print("\n" + "="*65)
    print(f"  STARTING BATCH — {n_videos} videos")
    print("  All inference runs live during each video.")
    print("  (Press Q during any video to skip to the next one)")
    print("="*65)

    y_true       = []
    y_pred       = []
    result_table = []

    for vid_idx, (video_path, ground_truth) in enumerate(selected_videos, 1):
        fname = os.path.basename(video_path)
        print(f"\n  ══ Video {vid_idx}/{n_videos}: {fname}  GT: {ground_truth} ══")

        history_log, avg_face_prob, audio_prob_ret, eye_prob_ret = \
            run_live_video(video_path,
                           video_number=vid_idx,
                           total_videos=n_videos,
                           ground_truth=ground_truth)

        # ── Majority vote on fused ────────────────────────
        fused_votes = [h[3] for h in history_log]
        vote_counts = Counter(fused_votes)
        final_pred  = vote_counts.most_common(1)[0][0]
        final_votes = vote_counts.most_common(1)[0][1]
        total_f     = len(fused_votes)
        conf        = 100 * final_votes / max(total_f, 1)
        ok          = " CORRECT" if final_pred == ground_truth else " WRONG"

        # ── Majority vote per modality ────────────────────
        face_votes  = [h[0] for h in history_log]   # col 0 = face
        audio_votes = [h[1] for h in history_log]   # col 1 = audio
        eye_votes   = [h[2] for h in history_log]   # col 2 = eye

        face_majority  = Counter(face_votes).most_common(1)[0][0]
        audio_majority = Counter(audio_votes).most_common(1)[0][0]
        eye_majority   = Counter(eye_votes).most_common(1)[0][0]

        face_majority_pct  = 100 * Counter(face_votes)[face_majority]  / max(total_f, 1)
        audio_majority_pct = 100 * Counter(audio_votes)[audio_majority] / max(total_f, 1)
        eye_majority_pct   = 100 * Counter(eye_votes)[eye_majority]    / max(total_f, 1)

        # ── Print modality summary + result ──────────────
        print(f"\n  {'─'*50}")
        print(f"  Face: {face_majority:<10} ({face_majority_pct:.0f}% of frames)")
        print(f"  Audio: {audio_majority:<10} ({audio_majority_pct:.0f}% of frames)")
        print(f"  Eye: {eye_majority:<10} ({eye_majority_pct:.0f}% of frames)")
        print(f"  {'─'*50}")
        print(f"  FUSED FINAL : {final_pred}  ({final_votes}/{total_f} frames = {conf:.0f}%)")
        print(f"  Result      : GT={ground_truth}  Pred={final_pred}  {ok}")
        print(f"  {'─'*50}")

        y_true.append(ground_truth)
        y_pred.append(final_pred)
        result_table.append((vid_idx, fname, ground_truth,
                             face_majority, audio_majority, eye_majority,
                             final_pred, ok, f"{conf:.0f}%"))

    # ── Final batch summary ───────────────────────────────
    correct_total = sum(1 for a, b in zip(y_true, y_pred) if a == b)
    total_total   = len(y_true)
    accuracy      = 100 * correct_total / max(total_total, 1)

    print("\n\n" + "="*75)
    print("  ███  BATCH COMPLETE — FINAL RESULTS  ███")
    print("="*75)
    print(f"\n  {'#':>3}  {'Filename':<38}  {'GT':>9}  {'Face':>9}  "
          f"{'Audio':>9}  {'Eye':>9}  {'Pred':>9}  Result")
    print("  " + "-"*73)
    for row in result_table:
        print(f"  [{row[0]:>2}]  {row[1]:<38}  {row[2]:>9}  {row[3]:>9}  "
              f"{row[4]:>9}  {row[5]:>9}  {row[6]:>9}  {row[7]}  {row[8]}")

    print("\n" + "="*75)
    print(f"  Videos tested    : {total_total}")
    print(f"  Correct          : {correct_total}")
    print(f"  Wrong            : {total_total - correct_total}")
    print(f"\n  Overall Accuracy : {accuracy:.1f}%  "
          f"({correct_total}/{total_total})")

    per_em_correct = defaultdict(int)
    per_em_total   = defaultdict(int)
    for gt, pred in zip(y_true, y_pred):
        per_em_total[gt]   += 1
        per_em_correct[gt] += int(gt == pred)

    tested = [em for em in emotion_names if per_em_total[em] > 0]
    if tested:
        print("\n  Per-emotion breakdown:")
        print(f"  {'Emotion':<12}  {'Correct/Total':>14}  {'Accuracy':>10}")
        print("  " + "-"*42)
        for em in emotion_names:
            t = per_em_total[em]
            c = per_em_correct[em]
            if t > 0:
                print(f"  {em:<12}  {str(c)+'/'+str(t):>14}  "
                      f"{100*c/t:>9.0f}%")
    print("="*75)

    if total_total > 0:
        print("\n  Saving charts ...")
        save_confusion_matrix(y_true, y_pred, "confusion_matrix_1.png")
        save_bar_chart(y_true, y_pred, accuracy, "per_emotion_accuracy_1.png")
        print("\n  Saved files:")
        print("     confusion_matrix_1.png")
        print("     per_emotion_accuracy_1.png")

else:
    print("  Invalid choice. Run again and enter 1 or 2.")

