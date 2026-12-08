import time
import streamlit as st


MAJOR_EVENTS = ("workout_started", "set_completed", "workout_completed")


class VoicePipeline:
    def __init__(self, llm, tts):
        self.llm = llm
        self.tts = tts
        self.last_spoken_at = 0.0
        self.last_issue = None
        self.active_issue = None  # Tracks ongoing form issue until corrected
        self.last_error = None    # shown in the sidebar

    def _find_form_issue(self, exercise, metrics):
        if not metrics:
            return None

        if metrics.get("issue"):
            return metrics["issue"]

        if exercise == "Squats":
            depth = metrics.get("depth_status", "")
            back_angle = metrics.get("back_angle", 180)

            if depth == "TOO HIGH":
                return "The user's squat is not deep enough — knees are not bending sufficiently."

            if isinstance(back_angle, (int, float)) and back_angle < 130:
                return "The user is leaning too far forward during the squat."

        elif exercise == "Push-ups":
            alignment = metrics.get("body_alignment", "")
            hip_status = metrics.get("hip_status", "")

            if alignment == "Poor Form":
                return "The user's body is not straight during the push-up."

            if hip_status == "SAGGING":
                return "The user's hips are sagging down during the push-up."

            if hip_status == "PIKED UP":
                return "The user's hips are too high — lower them to form a straight line."

        elif exercise == "Biceps Curls (Dumbbell)":
            swing = metrics.get("swing_status", "")
            shoulder = metrics.get("shoulder_status", "")

            if swing == "SWINGING":
                return "The user is swinging their torso during the curl — keep the body still."

            if shoulder == "ELBOW DRIFTING":
                return "The user's elbow is drifting away from their side during the curl."

        elif exercise == "Shoulder Press":
            back_arch = metrics.get("back_arch_status", "")
            extension = metrics.get("extension_status", "")

            if back_arch == "Excessive Arch":
                return "The user is arching their lower back excessively during the press."

            if back_arch == "Slight Arch":
                return "Slight back arch detected — encourage the user to brace their core."

            if extension == "INCOMPLETE":
                return "The user is not fully extending their arms overhead during the press."

        elif exercise == "Lunges":
            balance = metrics.get("balance_status", "")

            if balance == "OFF BALANCE":
                return "The user is losing balance during the lunge — feet should be hip-width apart."

        return None

    def process_event(self, event, exercise, metrics):
        now = time.time()
        is_major_event = event in MAJOR_EVENTS

        if event == "workout_started":
            self.active_issue = None
            self.last_issue = None

        effective_event = event
        effective_issue = None

        if is_major_event:
            pass

        elif event == "no_pose_detected":
            # FIX: this event was silently dropped before (only "form_check" was handled)
            if (now - self.last_spoken_at) < 8.0:
                return None
            effective_issue = (metrics or {}).get(
                "issue", "No pose detected! Please step into the camera frame."
            )

        else:
            issue = self._find_form_issue(exercise, metrics) if event == "form_check" else None

            if issue:
                # Form is wrong: speak if new issue or cooldown passed
                issue_changed = issue != self.last_issue
                min_gap = 2.5 if issue_changed else 10.0
                if (now - self.last_spoken_at) < min_gap:
                    return None
                self.active_issue = issue
                effective_event = "form_wrong"
                effective_issue = issue
            else:
                # Form is good: only speak if the user just corrected a previous mistake
                if self.active_issue is not None and (now - self.last_spoken_at) >= 3.0:
                    effective_event = "posture_correct"
                    effective_issue = f"Previously had issue ({self.active_issue}), now posture is corrected and right for {exercise}."
                    self.active_issue = None
                else:
                    return None

        text = self.llm.give_feedback(effective_event, effective_issue)
        if not text:
            return None

        voice = None
        try:
            voice = self.tts.speak(text)
            self.last_error = None
        except Exception as e:
            # gTTS needs internet. Still show the text note even if audio fails.
            self.last_error = f"TTS error: {type(e).__name__}: {e}"

        self.last_spoken_at = now
        if effective_issue:
            self.last_issue = effective_issue

        return voice, text


def autoplay_audio(audio_bytes):
    """Render the audio and keep it rendered across reruns.

    The app reruns every 0.25 s. If the <audio> element is removed on the next
    rerun (the old code cleared audio_to_play right after rendering it), the
    browser kills the sound after a fraction of a second. So the caller must NOT
    clear audio_to_play; Streamlit does not remount an unchanged element,
    so it keeps playing and does not replay.
    """
    if not audio_bytes:
        return

    st.markdown("<style>[data-testid='stAudio'] {display: none;}</style>", unsafe_allow_html=True)
    st.audio(audio_bytes, format="audio/mp3", autoplay=True)