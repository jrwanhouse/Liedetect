🔍 Hybrid Forensic FACS Analyzer (GUI / CLI)
This software uses Artificial Intelligence and the geometric architecture of MediaPipe to perform behavioral analysis on video files based on the FACS (Facial Action Coding System).
🌟 Smart Startup Detection
 * Graphical Mode (GUI): Automatically activated on conventional desktops. Opens the player window in PySide6 (Qt for Python, LGPL license).
 * Terminal Mode (CLI): Activated on remote servers (SSH or cloud). Operates entirely via text commands.
🎭 Action Units and Emotions
Facial AUs come from the 52 blendshapes of MediaPipe FaceLandmarker, and head AUs (51–58) come from the 3D head rotation estimated by the model itself (facial transformation matrix). Each AU is assigned a FACS intensity from A (trace) to E (maximum) and side L/R when unilateral.
 * Detected: 1, 2, 4, 5, 6, 7, 9, 10, 12, 14, 15, 16, 17, 18, 20, 22, 23/24, 25, 26, 27, 28, 29, 30, 34, 43, 45, 46, 51–58, 61–64.
 * Not detectable (no signal in the model): 8, 11, 13, 19, 21, 31–33, 35–39, 41, 42, 44. AU24 cannot be distinguished from AU23 and is reported as AU23/24.
Emotions based on EMFACS combinations (prototypes and variants by Ekman & Friesen), defined in EMOCOES in facs.py:

| Emotion | Main combinations |
|---|---|
| Happiness | 6+12 |
| Sadness | 1+4+15, 1+4+15+17, 6+15 |
| Surprise | 1+2+5+26/27, 1+2+26, 1+2+5 |
| Fear | 1+2+4+5+7+20+26, 1+2+4+5+20(+26), 1+2+4+5(+25/26/27), 1+2+4+20, 5+20 |
| Anger | 4+5+7+23, 4+5+23, 4+7+23, 4+5+7 (never with AU2) |
| Disgust | 9, 9+15+16, 9+17, 10+17, 10+16+25, 10+15 |
| Contempt | Unilateral AU12 or AU14 |
Webcam video: webcams in selfie mode record a mirrored image, which flips left/right. Check "Webcam video (mirrored image)" in the graphical interface (or answer s in terminal mode). This way, each frame is unmirrored before analysis, and the AU sides (L/R), gaze (61/62), and head pose (51/52, 55/56) stay in the subject's true frame of reference. Saved clips remain identical to the original file.
Calibration: the first second of the face at rest defines the subject's neutral baseline (blendshapes have individual bias). Frames with speech, smiles, blinks, or raised eyebrows are excluded. If the face does not remain at rest within 5× the calibration duration, calibration uses whatever data it has. It is still ideal to start the video with the face at rest.
Stability (MediaPipe): blendshapes pass through a One-Euro filter, which removes frame-to-frame jitter without delaying the onset of expressions (a step reaches ~75% of its value on the very first frame). Additionally, an active AU only turns off when it drops below 70% of the threshold (hysteresis). When the face is turned more than 30° to the side, or 25° up or down, blendshapes are no longer reliable: facial AUs and emotions for those frames are suspended (with a warning on the video), and only the head is measured.
Outputs: on the video, each active AU is marked at the point on the face where it occurs, in the color of the emotion it belongs to. The graphical interface shows an AU meter (the 12 strongest AUs of the displayed frame, in bars: yellow = active, dim = below threshold, white line = AU threshold), a timeline per emotion, and terminal mode prints a summary of the segments. The output folder (<project>_saida/ or, in terminal mode without a project, trechos_suspeitos/) stores relatorio_emocoes.csv (start, end, emotion, and AU combination) and a 5 s clip of each episode.
🔬 AU Detectors: MediaPipe, OpenFace, and Py-Feat
Each project chooses the detector that measures the AUs, under File › Project Settings (or in Preferences, as the default for new projects). The rest of the system is the same for all three: episodes, points of interest, questions, review player, reports, and FACS validation. Each analysis records which detector it used, and the thresholds tuned by validation are stored in one file per detector.
|  | MediaPipe (default) | OpenFace 2.2 | Py-Feat |
|---|---|---|---|
| How it measures AUs | rules on 52 animation blendshapes | models trained on FACS datasets (0–5 intensity) | classifier trained on FACS datasets (probability) |
| Facial AUs | 27 | 17 (1, 2, 4, 5, 6, 7, 9, 10, 12, 14, 15, 17, 20, 23, 25, 26, 28) | 19 (includes 11 and 24) |
| A–E Intensity | signal scale | direct FACS scale (1 = A … 5 = E) | approximated by probability |
| L/R Side and Contempt | yes | no | no |
| Blinks (43/45/46) | blendshapes | eyelid openness on 68 landmarks (EAR) | EAR (the model's AU43 is ignored because it triggers on smiles) |
| Head (51–58) | landmark geometry | geometry on 68 landmarks | geometry on 68 landmarks |
| Gaze (61–64) | yes | no | no |
| Emotions | EMFACS rules | EMFACS rules | Py-Feat classifier or EMFACS rules |
| CPU Speed | real-time | ~20 frames/s (1 min of video ≈ 1.5 min) | ~2.4 s per frame (1 min ≈ 70 min) |
| Installation | included | separate executable, in openface/ | separate Python environment, in .venv-pyfeat/ |
| License | Apache 2.0 | CMU: non-commercial research, no redistribution | MIT code; non-commercial weights |
OpenFace and Py-Feat process the entire video first, with progress shown in the status bar, and the extraction is saved in the project's output folder. When re-analyzing (for example, with a different emotion mode), it is reused.
OpenFace 2.2 (optional)
> License: "academic or non-profit organization noncommercial research use only". OpenFace may only be used for non-commercial research, and may not be redistributed. That is why it is not in the repository: each installation downloads its own from the official repository.
> 
Installation (Windows): download OpenFace_2.2.0_win_x64.zip from release 2.2.0, extract it to openface/ in the program folder, and download the models (~410 MB):
cd openface\OpenFace_2.2.0_win_x64
.\download_models.ps1

If it is located elsewhere, specify FeatureExtraction.exe under Preferences › OpenFace FeatureExtraction. The system runs FeatureExtraction.exe as an external process. For mirrored webcam videos, it first generates an unmirrored copy, because OpenFace does not have that option.
Py-Feat (optional)
> License: Py-Feat's code is MIT. The model weights have their own terms (academic training datasets; img2pose CC BY-NC) that allow non-commercial use, which is the case for this system.
> 
Installation. Py-Feat requires PyTorch, which does not exist for Python 3.15. Therefore, it runs in a separate environment with Python 3.11 to 3.14, called by the program as an external process (pyfeat_worker.py):
py -3.14 -m venv .venv-pyfeat
.venv-pyfeat\Scripts\pip install -r requirements-pyfeat.txt

If the environment is located elsewhere, specify its Python executable under Preferences › Py-Feat Python. The first analysis downloads the model weights (a few minutes). Per-project options: emotion mode, model (Detectorv2, default, or v1), and analyze 1 every N frames, which speeds things up but may miss microexpressions.
🔊 Voice Emotions
With Detect emotions in voice (audio) enabled (default for new projects, in project settings and preferences), the audio is analyzed in parallel with the face:
 * ffmpeg extracts the audio (mono, 16 kHz).
 * Speech is split into utterances by pauses: segments 25 dB below the peak count as silence. Pauses shorter than 0.4 s do not split utterances, utterances shorter than 1 s are discarded, and long utterances are split into chunks of up to 8 s.
 * Each utterance is classified by the emotion2vec+ large model into anger, disgust, fear, happiness, sadness, surprise, or neutral. The model's "other" and "unknown" classes count as neutral, and below 60% confidence the utterance also counts as neutral.
The results appear:
 * on the Voice track of the timeline;
 * as 🔊 Voice events;
 * overlaid on the video ("Voice: Anger 92%");
 * in the per-question summary and in relatorio_emocoes.csv.
They also generate the Face/voice incongruence point of interest (see below).
> ⚠ Important limitation: voice emotion is a difficult problem, and no model is reliable on real speech. emotion2vec+ replaced the previous model (wav2vec2-IEMOCAP, trained on acted English speech), which in a real grief statement classified 16 out of 41 utterances as "happiness 100%". In that same video, emotion2vec+ saw no happiness in any utterance and found sadness in 8. Even so, it still makes mistakes and is sometimes overconfident. In particular, the 6 disgust utterances it found in that same video are dubious, and disgust is the emotion these models most frequently confuse in voice. Treat voice as a lead for human review, never as a conclusion.
> 
Installation. The model uses only what the Py-Feat environment (.venv-pyfeat, see below) already installs (PyTorch and huggingface_hub), and requires ffmpeg in the PATH (winget install ffmpeg). On the first analysis with voice, the weights (~1.9 GB) are downloaded to modelos/emotion2vec_plus_large/. On CPU, voice takes about 0.5 s per second of speech, in parallel with the face. The extraction is cached in the output folder, so re-analyzing the same video is instant. If the video has no audio, this step is skipped. If the environment or ffmpeg is missing, facial analysis proceeds normally and an alert explains why.
The FunASR package, which distributes the model, does not run on Python 3.14 in this environment and would pull in many dependencies. Therefore, voz_modelo.py reimplements only its inference path (about 130 lines, based on FunASR's MIT code). Probabilities were checked against the original FunASR on sample audio and real utterances and matched identically.
◆ Points of Interest
> ⚠ Points of interest indicate emotional or stress variation for human review. They DO NOT indicate lying. There is no reliable facial cue for deception (DePaulo et al., 2003; Bond & DePaulo, 2006). Nervousness, embarrassment, and the interview situation itself produce the same signals.
> 
| Point | Criterion |
|---|---|
| Microexpression | emotion lasting < 0.5 s |
| Asymmetry | AU active on only one side of the face for ≥ 0.2 s (except 30 and 46, which are naturally lateral) |
| Smile without AU6 | bilateral AU12 without AU6 for ≥ 0.2 s (a smile that does not reach the eyes) |
| Elevated blinking / suppression | 10 s window with ≥ 2× or ≤ 0.3× the median of previous windows in the same video |
| Face/voice incongruence | utterance with anger, sadness, fear, or disgust in the voice while the face, visible in ≥ 50% of the utterance, shows no negative emotion (neutral, or only happiness/surprise) |
Criteria are defined in atencao.py.
❓ Questions (optional)
Marking questions is optional; without them the analysis works normally. Each question covers the segment from its mark until the next one.
 * In the player (graphical interface): type the text, which is optional, and press F2 or Mark question. The mark uses the timestamp of the frame currently on screen. In Review mode you can pause and scrub back before marking, and the summary is recalculated immediately.
 * File: in Import questions... or in terminal mode, use one line per question, in the format time;text. Time can be in seconds, mm:ss, or hh:mm:ss:
   0:00;What is your name?
0:20;Where were you yesterday?
0:45;Do you know the victim?

At the end, the per-question summary (relatorio_perguntas.csv) shows for each question:
 * detected emotions and the reaction in the 3 s following the mark;
 * points of interest and blinks per minute;
 * whether the question stands out from the others, when there are at least 3 questions to compare.
✅ Validation with FACS Coders
AUs come from rules on MediaPipe blendshapes, which were made for animation and not trained on FACS. Before using the results as evidence, validate the system against human coding.
 * Export a sample from an analyzed project (menu FACS Validation › Export sample for coding, or python main.py --projeto caso.liedetect --exportar-validacao PASTA --amostras 100). Sampling is reproducible (--semente) and mixes frames where the system saw each AU with random frames, at least 0.5 s apart. For each sample, an image (without overlays) and a ~1 s clip are saved, plus the blank spreadsheet codificacao_modelo.csv and a LEIA-ME.txt.
 * Blind coding: each certified coder fills out their own copy of the spreadsheet without seeing the system's answers, which are stored in predicoes_sistema.csv (do not hand out that file). In each cell: blank/0 = absent, 1/X = present, A–E = present with intensity.
 * Evaluate (menu FACS Validation › Evaluate coding, or python main.py --avaliar-validacao PASTA cod1.csv cod2.csv ...). Consensus is the majority of coders, and tied samples are excluded. relatorio_validacao.csv provides, per AU:
   * System × consensus: TP/FP/FN/TN, precision, recall, F1, and Cohen's kappa.
   * Inter-coder: average kappa, which is the reference ceiling.
   * Intensity: mean error in letters.
   * Suggested threshold: the one that maximizes F1.
   * Status: validated (F1 ≥ 0.6), validated with adjusted threshold, not validated, or insufficient sample (< 10 positive cases).
 * Apply suggested thresholds (button in the evaluation results, or --aplicar-limiares PASTA). They are saved in limiares_aus.json in the program folder and apply to future analyses. Each analysis records in the project the adjusted thresholds it used (limiares_ajustados), for traceability.
Use your own videos recorded with consent: public FACS-coded datasets (DISFA, BP4D, etc.) usually have academic-only licenses.
🧪 Tests
python -m unittest discover -s tests -v

 * tests/test_aus.py: each isolated AU should generate only itself. Also covers AU6×AU7 in smiling, AU25/26/27 by mouth opening, eyelids (AU43/45/46, with no false AU7 or gaze while blinking), gaze (61–64), L/R side, head (51–58, no false AU53 with an open mouth), intensity, and consistency of tables with FACS.
 * tests/test_mediapipe.py: One-Euro filter, hysteresis, calibration only on resting frames (and wait timeout), and 3D pose (AU51–58 from the matrix, suspension of facial AUs when the face is turned too far).
 * tests/test_web.py: the web interface via the API (create, analyze, live events, per-frame results, questions, video with Range requests, video upload, settings, stop analysis).
 * tests/test_validacao.py: kappa, F1, and cell parsing. Full workflow: blind export, consensus with ties, detected false positives, suggested threshold, and application.
 * tests/test_gui.py: the headless interface (create, analyze, AU meter, mark questions, save, reopen, switch project during analysis, validation menu) and creation of the real MediaPipe detector in a PySide6 thread.
 * tests/test_openface.py: the OpenFace detector with a mock FeatureExtraction (progress, 1-indexed frames, success 0, mirrored video, error, interruption, reuse) and, if OpenFace is installed, with real OpenFace (~15 s).
 * tests/test_voz.py: speech segmentation by pauses, reading and thresholding, face/voice incongruence, and analysis with a mock voice worker (events, frames, report, per-question summary, project, cache, error, and video without audio). The test with the real model runs with LIEDETECT_TESTE_VOZ=<video with speech>.
 * tests/test_pyfeat.py: the Py-Feat detector without Py-Feat installed (synthetic rows and a mock worker with the same protocol): AUs, emotions in both modes, blinks via eyelid openness, head, 1 every N frames, errors, interruption, and reuse. The test with real Py-Feat runs with LIEDETECT_TESTE_PYFEAT=1.
 * tests/test_medo.py: EMFACS rules for fear, the blendshapes → AUs → emotion pipeline (with calibration), and a simulated video sequence with a microexpression and a sustained episode.
The tests use a simulated detector: they verify the system's logic, not MediaPipe's accuracy on real faces. Two model conventions were verified on a real photo: "Left" in blendshapes is the subject's left side, and closing the eyes also raises eyeSquint and eyeLookDown, which is why those AUs are suppressed during a blink.
📜 Licenses
The system is Apache 2.0 and for non-commercial use. Main dependencies:
 * PySide6: LGPL-3.0.
 * MediaPipe and OpenCV: Apache 2.0.
 * NumPy: BSD.
 * Py-Feat (optional, separate environment): MIT code; non-commercial weights.
 * OpenFace 2.2 (optional, separate executable): CMU license for non-commercial research; do not redistribute.
 * Voice emotions (optional, Py-Feat environment): emotion2vec+ weights (Ma et al., arXiv:2312.15185) under the FunASR Model License, which requires attribution to the authors; voz_modelo.py is derived from FunASR code (MIT); ffmpeg LGPL/GPL, called as an external program.
The interface uses PySide6 (LGPL), rather than PyQt6 (GPL), because the project originally considered closed-source commercial sale. When distributing the program, respect Qt's LGPL: use Qt libraries as dynamic libraries and include the license notice.
Python 3.15 + PySide6 6.12: compat.py disables deferred imports (PEP 810), because shiboken6 prevents them from resolving and MediaPipe failed with "'lazy_import' object is not callable". It must be the first import.
🛠️ Installing Dependencies
python -m venv .venv
.venv\Scripts\activate        # Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt

On the first run, the face_landmarker.task model (MediaPipe Tasks) is automatically downloaded to the project folder.
🚀 How to Run
python main.py                                  # graphical interface (or terminal, without a graphical environment)
python main.py --projeto caso01.liedetect       # open the project in the graphical interface
python main.py --terminal --projeto caso01.liedetect   # analyze the project in the terminal and save the result to it
python main.py --terminal                       # interactive terminal mode, without a project
python main.py --web                            # web interface in the browser (http://127.0.0.1:8765/)

🌐 Web Interface
python web.py (or python main.py --web) starts a local server and opens the browser with the same interface as the graphical version: video with drawn AUs, AU meter, timeline, events, questions (F2, Delete, import), per-question summary, settings, preferences, and FACS validation. It uses only the Python standard library (no new dependencies) and the same .liedetect files, so a project created on the web opens in the graphical interface and vice versa.
python web.py                         # http://127.0.0.1:8765/ ; projects in projetos_web/
python web.py --porta 9000 --pasta D:\casos --projeto caso01
python web.py --host 0.0.0.0          # accessible on the local network (no login!)

 * New project: upload the video through the browser (it is copied to projetos_web/videos/) or provide the path to a video already on this computer.
 * Player: the video plays in the browser, which only supports formats such as MP4 (H.264) and WebM. Other formats (AVI, some MKV) are analyzed normally, but need to be converted to be reviewed on the web.
 * "Real-time audio analysis" mode: the video plays with audio and the speed matches the analysis pace, just like in the graphical interface. If the browser blocks autoplay audio, click the page.
 * Shortcuts: Space (play/pause), F2 (mark question), Delete (remove question), Ctrl+O, Ctrl+S, Ctrl+Shift+S, and Ctrl+,. "New project" uses Ctrl+Alt+N, because the browser reserves Ctrl+N.
 * Link to a timestamp: add #t=seconds to the URL (e.g., [http://127.0.0.1:8765/#t=95](http://127.0.0.1:8765/#t=95)) to open the player at that point.
 * Security: by default only this computer can access it (127.0.0.1). With --host 0.0.0.0, anyone on the network can view and modify projects, because there is no login. One project is open at a time on the server, as in the graphical interface.
📁 Projects
Each analysis is a project (.liedetect), a readable JSON file that stores:
 * the video, with its path relative to the project, so that video and project can be moved together;
 * the settings (webcam video, calibration, clips);
 * the questions;
 * the analysis results.
Reports, clips, and per-frame data (quadros.json.gz, used by the review player) are stored in <project>_saida/, next to the project file.
In the graphical interface, from the File menu:
 * New project (Ctrl+N): choose the video and where to save the project. Initial settings come from preferences.
 * Open project (Ctrl+O): if the project has already been analyzed, the timeline, events, summary, and review player return without needing to re-analyze. If the video has moved, the system asks you to locate it.
 * Save (Ctrl+S) / Save as (Ctrl+Shift+S): "Save as" also copies the output folder. The title shows * when there are unsaved changes, and the system prompts before closing or switching projects.
 * Project settings: webcam, calibration, and clips. Changes apply to the next analysis.
When finished, the analysis is automatically saved to the project, and the Stop analysis button saves the partial result. Questions marked or imported after the analysis immediately recalculate the summary. To remove a question, select it in the list and press Delete.
⚙️ Preferences
Preferences are stored in a JSON file used by both the graphical interface and terminal mode. By default it is preferencias.json in the program folder, and another file can be specified with --config:
python main.py --config minhas_preferencias.json

In the graphical interface they are edited under File › Preferences (Ctrl+,) and saved to the same file. Missing or invalid keys revert to their default values.
| Key | Default | Usage |
|---|---|---|
| modo_player | "analise" | GUI. "analise": the video is displayed during analysis, with audio matching the analysis pace while keeping the voice pitch. "revisao": analysis runs as fast as possible, showing only a preview. In both modes, at the end of the analysis (or when opening an analyzed project), the review player opens: real-time audio, play/pause (Space), and navigation by clicking the timeline or double-clicking an event |
| audio / volume | true / 80 | GUI: turns sound on/off and sets the volume (0–100) |
| webcam_espelhada | false | Default for new projects and for terminal mode without a project |
| calibracao_segundos | 1.0 | Same: duration of neutral calibration |
| pasta_saida | "trechos_suspeitos" | Terminal mode without a project: where reports and clips are stored |
| salvar_recortes | true | Default for new projects and for terminal mode without a project: records the 5 s clip of each event. Turning it off makes analysis faster |
