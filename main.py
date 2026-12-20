import json
import os
import time
import urllib.parse
import urllib.request
import pandas as pd
import streamlit as st
from streamlit_webrtc import WebRtcMode, webrtc_streamer

from services.coaching.llm import LLMCoach
from services.coaching.tts import TextToSpeech
from services.coaching.voice_pipeline import VoicePipeline, autoplay_audio
from services.config.workout_config import EXERCISE_OPTIONS
from services.persistence_services.exercise_repository import get_users_exercises, init_db
from services.state.session_defaults import initial_session_defaults
from services.tracking.metrics import sync_metrics_update
from services.ui.style_loader import inject_local_font, load_css
from services.vision.exercise_video_processor import VideoProcessorClass

APP_NAME = "FormWerk AI"
ENABLE_LOGIN_WALL = False


def _get_secret(name):
    """Environment variable first, then Streamlit secrets. Never raises."""
    value = os.environ.get(name, "").strip()
    if value:
        return value
    try:
        return str(st.secrets[name]).strip()
    except Exception:
        return ""


def _load_turn_secrets():
    """streamlit-webrtc reads the Cloudflare TURN keys from environment variables.
    Copy them from Streamlit secrets so they work on Streamlit Community Cloud too."""
    for name in ("CLOUDFLARE_TURN_KEY_ID", "CLOUDFLARE_TURN_KEY_API_TOKEN"):
        value = _get_secret(name)
        if value:
            os.environ[name] = value


@st.cache_data(ttl=3600, show_spinner=False)
def _fetch_metered_ice_servers(app_name, api_key):
    """Free TURN credentials from Metered (https://www.metered.ca/tools/openrelay/).
    Raises on failure, so a failed lookup is never cached."""
    app_name = app_name.strip().replace("https://", "").replace(".metered.live", "").strip("/")
    url = (
        f"https://{urllib.parse.quote(app_name, safe='')}.metered.live"
        f"/api/v1/turn/credentials?apiKey={urllib.parse.quote(api_key, safe='')}"
    )
    request = urllib.request.Request(url, headers={"User-Agent": "formwerk-ai"})
    with urllib.request.urlopen(request, timeout=8) as response:
        servers = json.loads(response.read())
    if not isinstance(servers, list) or not servers:
        raise ValueError("unexpected response from Metered")
    return servers


def _build_static_metered_servers(username, credential):
    """Builds ICE servers from static Metered TURN username/password credentials."""
    return [
        {"urls": "stun:stun.relay.metered.ca:80"},
        {
            "urls": "turn:global.relay.metered.ca:80",
            "username": username,
            "credential": credential,
        },
        {
            "urls": "turn:global.relay.metered.ca:80?transport=tcp",
            "username": username,
            "credential": credential,
        },
        {
            "urls": "turn:global.relay.metered.ca:443",
            "username": username,
            "credential": credential,
        },
        {
            "urls": "turns:global.relay.metered.ca:443?transport=tcp",
            "username": username,
            "credential": credential,
        },
    ]


def get_ice_servers():
    """Returns (servers, status_text) for webrtc_streamer."""
    app_name = _get_secret("METERED_APP_NAME")
    api_key = _get_secret("METERED_API_KEY")
    if app_name and api_key:
        servers = _fetch_metered_ice_servers(app_name, api_key)
        return servers, f"Metered TURN OK ({len(servers)} servers)"

    turn_username = _get_secret("METERED_TURN_USERNAME")
    turn_credential = _get_secret("METERED_TURN_CREDENTIAL")
    if turn_username and turn_credential:
        servers = _build_static_metered_servers(turn_username, turn_credential)
        return servers, "Metered static TURN configured"

    return [{"urls": ["stun:stun.l.google.com:19302"]}], "Google STUN fallback"


def _build_rtc_configuration():
    """Returns (rtc_configuration or None, status text).

    None lets streamlit-webrtc choose by itself (Cloudflare TURN if its keys are set,
    otherwise Google STUN)."""
    status = None

    app_name = _get_secret("METERED_APP_NAME")
    api_key = _get_secret("METERED_API_KEY")
    if app_name and api_key:
        try:
            servers, status = get_ice_servers()
            return {"iceServers": servers}, status
        except Exception as e:
            status = f"Metered TURN FAILED ({type(e).__name__}: {e})"

    turn_username = _get_secret("METERED_TURN_USERNAME")
    turn_credential = _get_secret("METERED_TURN_CREDENTIAL")
    if turn_username and turn_credential:
        servers = _build_static_metered_servers(turn_username, turn_credential)
        return {"iceServers": servers}, "Metered static TURN configured"

    if _get_secret("CLOUDFLARE_TURN_KEY_ID") and _get_secret("CLOUDFLARE_TURN_KEY_API_TOKEN"):
        return None, (status + " | " if status else "") + "Cloudflare TURN keys set (check logs if no video)"

    return None, status or "No TURN configured (STUN only)"


def _get_groq_key():
    """Returns (key, source). Looks in: env var, .streamlit/secrets.toml, .env. Never raises."""
    key = os.environ.get("GROQ_API_KEY", "").strip().strip('"').strip("'")
    if key:
        return key, "environment variable"

    try:
        key = str(st.secrets["GROQ_API_KEY"]).strip()
        if key:
            return key, "secrets.toml"
    except Exception:
        pass

    env_path = os.path.join(os.getcwd(), ".env")
    for encoding in ("utf-8-sig", "utf-16"):
        try:
            with open(env_path, encoding=encoding) as f:
                for line in f:
                    line = line.strip()
                    if line.startswith("export "):
                        line = line[len("export "):].strip()
                    if line.startswith("GROQ_API_KEY"):
                        key = line.partition("=")[2].strip().strip('"').strip("'")
                        if key:
                            return key, ".env file"
            break
        except (OSError, UnicodeError):
            continue

    return "", None


def _build_voice_pipeline(api_key, source):
    """Always returns a working pipeline."""
    groq_client = None
    note = None

    if not api_key:
        cwd = os.getcwd()
        env_path = os.path.join(cwd, ".env")
        env_state = (
            "exists but has no readable GROQ_API_KEY=... line"
            if os.path.exists(env_path)
            else "does NOT exist"
        )
        note = (
            "GROQ_API_KEY not found. Using built-in FormWerk AI coach phrases. "
            f"Streamlit was started from: {cwd}. "
            f".env {env_state} at {env_path}. "
            f"Also checked the environment variable and {os.path.join(cwd, '.streamlit', 'secrets.toml')}."
        )
    else:
        try:
            from groq import Groq

            groq_client = Groq(api_key=api_key, timeout=8.0, max_retries=0)
        except Exception as e:
            note = f"Groq setup failed ({type(e).__name__}: {e}). Using built-in FormWerk AI coach phrases."

    st.session_state.voice_init_note = note

    return VoicePipeline(LLMCoach(groq_client), TextToSpeech())


def _speak(result):
    """Store a pipeline result (voice, text) so it is shown and played."""
    if result:
        st.session_state.audio_to_play, st.session_state.coach_feedback = result


def _button(label, key):
    try:
        return st.button(label, width="stretch", key=key)
    except TypeError:
        return st.button(label, use_container_width=True, key=key)


def main():
    st.set_page_config(
        page_icon="🏋️‍♀️",
        page_title=f"{APP_NAME} — Real-Time Gym Coach",
        initial_sidebar_state="expanded",
        layout="centered",
    )

    _load_turn_secrets()

    load_css(os.path.join(os.getcwd(), "static", "style.css"))
    inject_local_font(os.path.join(os.getcwd(), "static", "AdobeClean.otf"), "AdobeClean")

    init_db()

    if ENABLE_LOGIN_WALL:
        from services.auth.login_wall import render_login_wall

        if not render_login_wall():
            return

    initial_session_defaults()
    st.session_state.setdefault("user_id", 0)

    api_key, key_source = _get_groq_key()
    existing = st.session_state.get("voice_pipeline")
    needs_rebuild = (
        existing is None
        or not hasattr(getattr(existing, "llm", None), "last_error")
        or (api_key and existing.llm.client is None and not st.session_state.get("groq_init_failed"))
    )
    if needs_rebuild:
        st.session_state.voice_pipeline = _build_voice_pipeline(api_key, key_source)
        st.session_state.groq_init_failed = (
            bool(api_key) and st.session_state.voice_pipeline.llm.client is None
        )
        st.session_state.voice_key_source = key_source

    if not hasattr(st.session_state.voice_pipeline.llm, "last_error"):
        st.error(
            "services/coaching/llm.py is still the OLD version. "
            "Replace it with the new llm.py, then restart FormWerk AI."
        )
        st.stop()

    workout_started = st.session_state.get("workout_started", False)

    with st.sidebar:
        st.title(f"🏋️‍♂️  {APP_NAME}")
        st.caption("Guest demo mode (no login required)")

        st.divider()

        st.subheader("Workout Plan")

        if not workout_started:
            plan_exercise = st.selectbox("Exercise", options=EXERCISE_OPTIONS, key="plan_exercise")
            plan_sets = st.number_input("Sets", min_value=0, max_value=50, key="plan_sets", step=1)
            plan_reps = st.number_input(
                "Reps per Set", min_value=0, max_value=50, key="plan_reps", step=1
            )

            st.markdown("")

            if _button("Start Workout", "start_session_button"):
                st.session_state.exercise_type = plan_exercise
                st.session_state.target_sets = int(plan_sets)
                st.session_state.reps_per_set = int(plan_reps)
                st.session_state.reps = 0
                st.session_state.workout_started = True
                st.session_state.set_cycle_started_at = time.time()
                st.session_state.last_saved_sets_completed = 0

                _speak(
                    st.session_state.voice_pipeline.process_event(
                        event="workout_started",
                        exercise=plan_exercise,
                        metrics={},
                    )
                )

                st.session_state.last_notified_sets_completed = 0
                st.session_state.last_notified_workout_complete = False
                st.rerun()
        else:
            exercise = st.session_state.get("exercise_type")
            sets = st.session_state.get("target_sets")
            reps = st.session_state.get("reps_per_set")

            st.info(f"**{exercise}** -- {sets} Sets / {reps} Reps")

            if _button("End Workout", "end_session_button"):
                st.session_state.workout_started = False

                _speak(
                    st.session_state.voice_pipeline.process_event(
                        event="workout_completed",
                        exercise=exercise,
                        metrics={},
                    )
                )

                st.rerun()

        if workout_started:
            st.divider()

            exercise = st.session_state.get("exercise_type")
            total_reps = st.session_state.get("reps")
            current_set_reps = st.session_state.get("current_set_reps")
            reps_per_set = st.session_state.get("reps_per_set")
            sets_completed = st.session_state.get("sets_completed")
            target_sets = st.session_state.get("target_sets")

            st.subheader("Progress")

            st.metric("Total Reps", f"{total_reps}")
            st.metric("Current Set Reps", f"{current_set_reps} / {reps_per_set}")
            st.metric("Sets Completed", f"{sets_completed} / {target_sets}")

            st.divider()

            if exercise == "Squats":
                st.subheader("Squat Metrics")
                st.metric("Knee Angle", f"{st.session_state.knee_angle}°")
                st.metric("Back Angle", f"{st.session_state.back_angle}°")
                st.metric("Depth Status", st.session_state.depth_status)

            elif exercise == "Push-ups":
                st.subheader("Push-up Metrics")
                st.metric("Elbow Angle", f"{st.session_state.elbow_angle}°")
                st.metric("Body Alignment", st.session_state.body_alignment)
                st.metric("Hip Position", st.session_state.hip_status)

            elif exercise == "Biceps Curls (Dumbbell)":
                st.subheader("Curl Metrics")
                st.metric("Elbow Angle", f"{st.session_state.elbow_angle}°")
                st.metric("Shoulder Stability", st.session_state.shoulder_status)
                st.metric("Swing Detection", st.session_state.swing_status)

            elif exercise == "Shoulder Press":
                st.subheader("Shoulder Press Metrics")
                st.metric("Elbow Angle", f"{st.session_state.elbow_angle}°")
                st.metric("Arm Extension", st.session_state.extension_status)
                st.metric("Back Arch", st.session_state.back_arch_status)

            elif exercise == "Lunges":
                st.subheader("Lunge Metrics")
                st.metric("Front Knee Angle", f"{st.session_state.front_knee_angle}°")
                st.metric("Torso Angle", f"{st.session_state.torso_angle}°")
                st.metric("Balance Status", st.session_state.balance_status)

        st.divider()
        st.subheader("🔊 Voice Coach")

        pipeline = st.session_state.voice_pipeline

        if _button("Test voice", "test_voice_button"):
            test_text = f"Voice test. Your {APP_NAME} coach is ready!"
            try:
                st.session_state.audio_to_play = pipeline.tts.speak(test_text)
                st.session_state.coach_feedback = test_text
                pipeline.last_error = None
            except Exception as e:
                pipeline.last_error = f"TTS error: {type(e).__name__}: {e}"

        if st.session_state.get("voice_init_note"):
            st.warning(st.session_state.voice_init_note)
        elif st.session_state.get("voice_key_source"):
            st.caption(f"✅ Groq key loaded from {st.session_state.voice_key_source}")

        llm_error = getattr(pipeline.llm, "last_error", None)
        if llm_error:
            st.warning(llm_error)

        tts_error = getattr(pipeline, "last_error", None)
        if tts_error:
            st.error(f"{tts_error}\n\ngTTS needs an internet connection.")

    st.title(APP_NAME)
    st.markdown("#### Real-time pose detection with proactive AI voice coaching")

    if st.session_state.get("audio_to_play"):
        autoplay_audio(st.session_state.audio_to_play)

    if st.session_state.get("coach_feedback"):
        st.markdown("")
        st.success(f"🤖 **{APP_NAME} Coach:** {st.session_state.coach_feedback}")

    if not workout_started:
        st.markdown(
            f"""
            <div style="
                border: 10px dashed #444;
                border-radius: 0px;
                padding: 48px 32px;
                text-align: center;
                color: #888;
                margin-top: 32px;
                margin-bottom: 32px;
            ">
                <h2 style="color:#ccc; margin-bottom:8px;">👈 Set your {APP_NAME} workout plan</h2>
                <p style="font-size:1.05rem;">
                    Choose your exercise, sets and reps in the sidebar,<br>
                    then click <strong>Start Workout</strong> to activate the camera and AI coach.
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )
    else:
        rtc_config, turn_status = _build_rtc_configuration()

        context = webrtc_streamer(
            key="exercise-analysis",
            mode=WebRtcMode.SENDRECV,
            video_processor_factory=VideoProcessorClass,
            rtc_configuration=rtc_config,
            media_stream_constraints={
                "video": {
                    "width": {"ideal": 640},
                    "height": {"ideal": 480},
                    "frameRate": {"ideal": 15},
                },
                "audio": False,
            },
            async_processing=True,
        )

        sync_metrics_update(context)

        st.caption(
            f"Camera link: {'playing' if context.state.playing else 'waiting'} · "
            f"{turn_status}"
        )

        if context.state.playing:
            time.sleep(0.25)
            st.rerun()

    st.divider()

    st.markdown("#### Workout History")

    user_id = st.session_state.get("user_id", 0)

    if isinstance(user_id, int):
        history_rows = get_users_exercises(user_id)

        arr = [
            {
                "Exercise": row["exercise_name"],
                "Reps": row["reps"],
                "Sets": row["sets"],
                "Time (sec)": round(float(row["time"]), 1),
                "Date": row["created_at"],
            }
            for row in history_rows
        ]

        df = pd.DataFrame(arr)

        if not df.empty:
            df["Date"] = pd.to_datetime(df["Date"]).dt.date
            agg_df = (
                df.groupby(["Exercise", "Date"])
                .agg({"Reps": "sum", "Sets": "sum", "Time (sec)": "sum"})
                .reset_index()
            )
            agg_df["Time (sec)"] = agg_df["Time (sec)"].round(1)
            agg_df.index += 1
            try:
                st.table(agg_df, border="horizontal")
            except TypeError:
                st.table(agg_df)
        else:
            st.info("No workout history found.")


if __name__ == "__main__":
    main()
