import os
from services.config.workout_config import PROMPT

# The pipeline sends two events that the original PROMPT did not describe.
EXTRA_PROMPT = (
    "\n### Extra Events\n"
    "- 'form_wrong' + Form Issue -> A precise, supportive correction for the detected error.\n"
    "- 'posture_correct' -> Short praise: the user just fixed their form.\n"
)

# Used when Groq is not configured or the API call fails,
# so the coach still talks (gTTS needs no API key).
FALLBACK_BY_EVENT = {
    "workout_started": "Let's go! Get in position and start your first rep.",
    "set_completed": "Great job! Set complete. Take a short breather.",
    "workout_completed": "Workout complete! Amazing effort today. Well done!",
    "no_pose_detected": "I can't see you. Please step back so your full body is in the camera frame.",
    "posture_correct": "Perfect! Your posture is correct now. Keep it up!",
    "form_check": "Looking good. Keep going, stay strong!",
}

# (keyword found in the issue text, spoken cue)
FALLBACK_CUES = [
    ("not deep enough", "Go a little deeper. Bend your knees more."),
    ("leaning too far forward", "Keep your chest up and your back straight."),
    ("not straight", "Keep your body in one straight line."),
    ("sagging", "Lift your hips and keep your core tight."),
    ("hips are too high", "Lower your hips into a straight line."),
    ("swinging", "Stop swinging. Keep your torso still."),
    ("elbow is drifting", "Keep your elbow tucked in at your side."),
    ("arching", "Brace your core. Do not arch your back."),
    ("brace their core", "Brace your core and keep your back neutral."),
    ("fully extending", "Press all the way up until your arms are straight."),
    ("losing balance", "Plant your feet and keep your balance."),
]

DEFAULT_GROQ_MODEL = "openai/gpt-oss-120b"
FALLBACK_GROQ_MODELS = ("openai/gpt-oss-20b",)


class LLMCoach:
    def __init__(self, groq_client=None, model=None):
        self.client = groq_client
        configured_model = (model or os.environ.get("GROQ_MODEL", "")).strip()
        self.model = configured_model or DEFAULT_GROQ_MODEL
        self.history = []
        self.system_prompt = PROMPT + EXTRA_PROMPT
        self.last_error = None  # shown in the sidebar so failures are not silent

    def _candidate_models(self):
        models = [self.model]
        for fallback in FALLBACK_GROQ_MODELS:
            if fallback not in models:
                models.append(fallback)
        return models

    def give_feedback(self, event, issue):
        prompt = f"Event: {event}"

        if issue:
            prompt += f" Form Issue: {issue}"

        if self.client is not None:
            messages = [
                {"role": "system", "content": self.system_prompt},
                *self.history[-10:],
                {"role": "user", "content": prompt},
            ]

            last_exception = None
            for model_name in self._candidate_models():
                try:
                    response = self.client.chat.completions.create(
                        model=model_name,
                        messages=messages,
                        temperature=0.4,
                    )

                    text = (response.choices[0].message.content or "").strip()

                    if text:
                        self.model = model_name
                        self.history.append({"role": "user", "content": prompt})
                        self.history.append({"role": "assistant", "content": text})
                        self.last_error = None
                        return text
                except Exception as e:
                    last_exception = e
                    continue

            if last_exception is not None:
                self.last_error = f"Groq error: {type(last_exception).__name__}: {last_exception}"

        return self._fallback(event, issue)

    def _fallback(self, event, issue):
        if event == "form_wrong" and issue:
            lowered = issue.lower()
            for keyword, cue in FALLBACK_CUES:
                if keyword in lowered:
                    return cue
            return "Check your form and keep your core tight."

        return FALLBACK_BY_EVENT.get(event, "Keep going, you are doing great!")
