# Formwerk — Real-time AI Gym Trainer
 
> *Form* + *Werk* (German: work). Perfect your form, rep by rep.
 
An AI gym coach that watches you through your webcam, counts your reps, checks your form and talks to you while you train.
 
Pose detection runs on your machine with MediaPipe. An LLM turns detected form mistakes into short coaching cues, and text-to-speech speaks them out loud, like a trainer standing next to you.
 
<!-- Add a screenshot or demo GIF here:
![Formwerk demo](docs/demo.gif)
 -->
 | Biceps Curl | Lunges | Push-up |
| :---: | :---: | :---: |
| <img src="image/biceps curl.png" width="260" alt="Biceps Curl"> | <img src="image/lunges.png" width="260" alt="Lunges"> | <img src="image/push up.png" width="260" alt="Push-up"> |

| Shoulder Press | Squat |
| :---: | :---: |
| <img src="image/shoulder press.png" width="260" alt="Shoulder Press"> | <img src="image/squat.png" width="260" alt="Squat"> |

## Features
 
- **Live rep counting** for 5 exercises: squats, push-ups, biceps curls (dumbbell), shoulder press and lunges
- **Real-time form analysis**: depth, back angle, hip sag, elbow drift, torso swing, balance and more
- **Voice coach**: spoken feedback for workout start, wrong form, corrected form, set complete and workout complete
- **AI-written cues** from a Groq LLM (Llama 3.3 70B), with built-in phrases as a fallback, so the coach still talks if the API fails or no key is set
- **Workout plan**: choose exercise, sets and reps per set. The app tracks sets automatically
- **Workout history** saved in SQLite and shown as a daily summary table
- **Skeleton overlay** drawn on the live video with the current form status
 
## How It Works
 
```
Webcam ──> streamlit-webrtc ──> MediaPipe Pose (33 landmarks)
                                      │
                                      ▼
                         Exercise detector (angles + thresholds)
                         reps · stage · form status
                                      │
                    ┌─────────────────┴─────────────────┐
                    ▼                                   ▼
            Sidebar metrics + SQLite             Voice pipeline
            (reps, sets, history)         event + form issue ──> Groq LLM ──> gTTS ──> audio
```
 
Each exercise is a small detector class built on `BaseExercise`. It computes joint angles from the landmarks and runs a simple state machine (`up` / `down`) to count reps.
 
| Exercise | Rep is counted when | Form checks |
|---|---|---|
| Squats | knee angle goes below 100° and back above 160° | depth, back angle |
| Push-ups | elbow goes below 90° and back above 160° | body alignment, hip sag / piked hips |
| Biceps curls | elbow goes below 50° and back above 160° | elbow drift, torso swing |
| Shoulder press | elbow goes above 160° then below 90° | arm extension, back arch |
| Lunges | front knee goes below 100° and back above 160° | torso angle, balance |
 
Landmarks with visibility below 0.7 are ignored, so reps are not counted when you are out of frame.
 
## Tech Stack
 
- **UI:** Streamlit, streamlit-webrtc
- **Computer vision:** MediaPipe Pose Landmarker, OpenCV, NumPy
- **AI coach:** Groq API (`llama-3.3-70b-versatile`)
- **Voice:** gTTS (Google Text-to-Speech)
- **Storage:** SQLite
- **Data:** pandas
 
## Project Structure
 
```
.
├── main.py                          # Streamlit app entry point
├── core/
│   └── base_exercise.py             # Base class: angle math, landmark helpers
├── detectors/                       # One detector per exercise
│   ├── squat.py
│   ├── pushup.py
│   ├── biceps_curl.py
│   ├── shoulder_press.py
│   └── lunges.py
├── services/
│   ├── auth/login_wall.py           # Simple username screen
│   ├── config/workout_config.py     # Exercises, skeleton, metrics, LLM prompt
│   ├── state/session_defaults.py    # Streamlit session state defaults
│   ├── ui/style_loader.py           # CSS and font injection
│   ├── vision/exercise_video_processor.py   # Video frames -> pose -> metrics
│   ├── tracking/metrics.py          # Reps/sets logic and voice events
│   ├── coaching/
│   │   ├── llm.py                   # Groq coach (with fallback phrases)
│   │   ├── tts.py                   # gTTS wrapper with cache
│   │   └── voice_pipeline.py        # When to speak, cooldowns, audio playback
│   └── persistence_services/exercise_repository.py   # SQLite workout history
├── static/                          # style.css, fonts
├── ml_models/
│   └── pose_landmarker_full.task    # MediaPipe pose model
├── requirements.txt
├── .env.example
└── .gitignore
```
 
## Getting Started
 
### 1. Clone and install
 
```bash
git clone https://github.com/<Dimpal-sahal-05>/formwerk-ai-trainer.git
cd formwerk-ai-trainer
 
python -m venv venv
# Windows:      venv\Scripts\activate
# macOS/Linux:  source venv/bin/activate
 
pip install -r requirements.txt
```
 
### 2. Get the pose model
 
Make sure `ml_models/pose_landmarker_full.task` exists. If it is missing, download it:
 
https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_full/float16/latest/pose_landmarker_full.task
 
### 3. Add your Groq API key (optional)
 
Create a free key at [console.groq.com](https://console.groq.com), then copy `.env.example` to `.env`:
 
```
GROQ_API_KEY=your_key_here
```
 
You can also use an environment variable or `.streamlit/secrets.toml`. Without a key the app still works and the coach uses built-in phrases.
 
### 4. Run
 
Run this from the project root (the folder that contains `main.py` and `.env`):
 
```bash
streamlit run main.py
```
 
Open the app, allow camera access, choose an exercise, sets and reps in the sidebar, then click **Start Workout**.
 
## Using the App
 
1. Enter a username.
2. Pick an exercise, sets and reps per set.
3. Click **Start Workout** and press **START** on the video panel.
4. Stand so your full body (or the working side of your body) is visible. A side view works best for squats, push-ups and curls.
5. Train. The sidebar shows live angles and form status, and the coach talks to you.
6. Click **End Workout** when you finish.
 
## Troubleshooting
 
| Problem | Fix |
|---|---|
| No voice | Click **Test voice** in the sidebar. gTTS needs an internet connection. Make sure the browser tab is not muted, and click once on the page, since browsers block autoplay until you interact |
| "GROQ_API_KEY not found" | The warning shows where the app looked. Put `.env` in the folder you run `streamlit run` from, then restart Streamlit |
| Groq `401` / `AuthenticationError` | The key is wrong or expired. Create a new one |
| "NO POSE DETECTED" | Step back, improve lighting, and keep your whole body in frame |
| Reps not counting | Make sure the joints are clearly visible (visibility threshold is 0.7) and use a side view |
| Camera does not start | Allow camera permission in the browser and close other apps using the camera |
 
## Privacy
 
- Video is processed locally by MediaPipe and is never uploaded or stored.
- Only short text events and form descriptions (for example "hips are sagging") are sent to Groq, and the spoken text is sent to Google for text-to-speech.
- Workout history is stored locally in `data.db`.
 
## Limitations
 
- Angles are measured in 2D from a single camera, so camera position affects accuracy.
- Thresholds are fixed defaults and are not tuned for every body type or camera setup.
- Form feedback is a training aid, not a replacement for a qualified coach.
 
## Roadmap
 
- [ ] Proper login and per-user history
- [ ] More exercises (deadlift, plank, jumping jacks)
- [ ] Calibration per user and camera angle
- [ ] Progress charts over time
- [ ] Offline text-to-speech option
 
## License
 
Add a license of your choice (for example MIT) as a `LICENSE` file.

## Author 
  Dimpal Sahal
 
 
---
 
<div align="center">
Made with ❤️ using Python, MediaPipe and Streamlit
 
</div>
 