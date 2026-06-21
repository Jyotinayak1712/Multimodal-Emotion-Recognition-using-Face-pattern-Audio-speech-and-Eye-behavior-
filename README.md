MoodSync AI 🎭

MoodSync AI is a real-time multimodal emotion recognition system that 
synchronizes multiple human signals simultaneously to detect mood with 
high accuracy.

Unlike single-signal systems that rely only on face or voice, MoodSync AI 
fuses three independent data streams:

- 🎭 Face (60%) — Facial expression analysis using ResNet50 + BiLSTM
- 🎙️ Audio (30%) — Voice acoustic analysis using Wav2Vec2
- 👁️ Eye  (10%) — Eye movement & blink pattern analysis using MLP

All three signals are captured live, processed in parallel threads, and 
fused using confidence-weighted scoring to produce a single final emotion 
prediction across 8 mood classes:

Neutral · Calm · Happy · Sad · Angry · Fearful · Disgust · Surprised

Why Multi-Signal?
A person can fake a smile but their voice may sound stressed.
Their eyes may show fear even when their face looks calm.
MoodSync AI catches what single-signal systems miss.
