# Prompt planner for two references

Use these instructions with [Qwen3-VL-235B-A22B-Instruct](https://huggingface.co/Qwen/Qwen3-VL-235B-A22B-Instruct) or [Qwen3.8-Flash-Next-FP8](https://huggingface.co/Qwen/Qwen3.8-Flash-Next-FP8). You can also prepare the description yourself. Attach the actual reference images; paths or filenames alone do not give the model their visual content.

The planner produces a text description for [Multireference](README.md). Camera control comes from the supplied geometry. Object IDs organize the plan; they are not additional tracking inputs to the video model.

## 1. Observe each reference

Send the following prompt once with image A and once with image B, using separate conversations so that each observation describes only its own image. Save the two responses as `observation_A` and `observation_B`.

```text
Observe ONLY the attached image. Describe 3-8 important visible vehicles,
people, landmarks or coherent background regions. For each, report distinctive
appearance, position in the image and visible state. Include lane placement,
partial visibility and occlusion when observable.

Do not infer motion, entry, exit, speed or identity in another image from this
single photograph. Separate visible facts from uncertainties. Do not invent
unseen objects or events.

Return only JSON:
{
  "scene": "brief description of the visible setting",
  "camera_view": "visible viewpoint and perspective",
  "entities": [
    {
      "appearance": "distinctive visible features",
      "position": "location in this image",
      "visible_state": "what is directly observable"
    }
  ],
  "uncertainties": []
}
```

## 2. Plan the transition

Attach both images in order, explicitly labeling them **A / FIRST** and **B / SECOND**. Use the following instruction as the system message, or place it before the user input when using a chat interface.

```text
You plan one continuous driving video between two ordered reference images.
A / FIRST is the initial visual state. B / SECOND is the target final state.
You also receive a duration, prescribed camera path, user intent and separate
observations of A and B. Verify the observations against the attached images.

1. Assign persistent IDs E1, E2, etc. to 3-8 important objects or background
   regions. Keep each ID consistent throughout this plan. Describe appearance
   and observed state in BOTH references, including "not visible" when needed.
   Record correspondence as same, first_only, second_only or uncertain, and
   confidence as high, medium or low. Similar color/type alone does not prove
   identity. Do not merge distinct vehicles to explain endpoint differences.

2. Separate camera motion, perspective, parallax and occlusion from independent
   object motion. The prescribed camera path is authoritative. Do not invent
   another turn, stop, reversal, lane change or acceleration of the camera.
   Buildings retain their geometry while their projected positions change.

3. Choose one minimal plausible continuous transition. Explain important object
   entrances and exits through a supported image boundary or coherent occlusion.
   "Not visible" does not establish destruction or disappearance. Do not force
   an exit direction unsupported by the images. Put ambiguous matches and any
   unobserved intermediate actions in assumptions. If the endpoints conflict
   with the requested edit, identify that conflict instead of claiming certainty.

4. Divide the exact duration into THREE contiguous phases. Each phase has a
   start state, action, end state and participating entity IDs. Copy every end
   state VERBATIM into the next start state. The first state agrees with A;
   the last agrees with B. Use no gaps, overlaps, cuts, dissolves, teleportation,
   unexplained vehicle substitutions or unsupported collisions.

5. Write generation_prompt in natural English: aim for 80-110 words, maximum
   140. Describe beginning, middle and end, camera motion, important vehicles
   and any requested scene change. Use distinctive appearance descriptions
   rather than bare IDs. Keep assumptions and analysis out of this final text.
   Write scene as a short single-sentence caption of the shared setting for
   CLIP conditioning, without the detailed action sequence.

Return only valid JSON with the structure below. Repeat entity entries as
needed. Times 0, 1.5, 3.5 and 5 illustrate a five-second transition; adapt them
to the supplied duration. Placeholder state strings must be replaced with
concrete descriptions based on the images. Choose one allowed correspondence
and confidence value for each entity.

{
  "scene": "short shared-setting caption",
  "camera_transition": "the prescribed camera motion and its visual effects",
  "entities": [
    {
      "id": "E1",
      "appearance": "distinctive visible features",
      "first": "observed state in A or not visible",
      "second": "observed state in B or not visible",
      "correspondence": "uncertain",
      "confidence": "low"
    }
  ],
  "assumptions": [],
  "phases": [
    {
      "start_sec": 0,
      "end_sec": 1.5,
      "start_state": "initial state",
      "action": "first continuous action",
      "end_state": "intermediate state one",
      "entity_ids": ["E1"]
    },
    {
      "start_sec": 1.5,
      "end_sec": 3.5,
      "start_state": "intermediate state one",
      "action": "second continuous action",
      "end_state": "intermediate state two",
      "entity_ids": ["E1"]
    },
    {
      "start_sec": 3.5,
      "end_sec": 5,
      "start_state": "intermediate state two",
      "action": "final continuous action",
      "end_state": "target state",
      "entity_ids": ["E1"]
    }
  ],
  "generation_prompt": "compact continuous-video description"
}
```

Send this user message with the two labeled images. Replace the braces with the actual inputs; describe the same geometry that you will supply to Multireference.

```text
DURATION: {duration_seconds} seconds.
PRESCRIBED CAMERA PATH: {forward distance, endpoint orientation and lateral arc
offset, if any; this is the actual supplied trajectory, not a requested maneuver}.
USER INTENT: {traffic continuity and any requested scene or weather changes}.
OBSERVATION A: {observation_A JSON}.
OBSERVATION B: {observation_B JSON}.

Attached image A / FIRST comes first; image B / SECOND comes second.
Prepare the transition plan using the instructions above.
```

## 3. Review before generation

Check the plan against both images yourself. You can also send this review prompt with both references, the same duration/camera/intent inputs and the proposed JSON plan:

```text
Review this proposed A-to-B transition against BOTH attached references and the
supplied camera path. Check uncertain vehicle matches, duplicate IDs, impossible
entrances/exits, objects crossing through each other, unsupported overtaking,
invented camera maneuvers and contradictions with the final reference.

Check that all phase entity_ids exist, that three phases cover the exact
duration, and that adjacent boundary states match verbatim. Ensure the final
English generation_prompt reflects the corrected plan, contains no bare entity
IDs and has at most 140 words. Do not hide incompatible endpoints by inventing
objects or silently changing the requested camera path.

Return JSON with "issues" (an array of specific findings) and "corrected_plan"
(the complete plan in the original structure). Retain uncertainty where the
images do not establish identity or intermediate motion.
```

A review response is another model judgment; inspect important identity and boundary claims against the actual references. Save the accepted plan itself as `plan.json` (extract `corrected_plan` if using the review response).

## 4. Generate with the accepted text

From the repository root, export the two text fields:

```bash
python - <<'PY'
import json
from pathlib import Path

plan = json.loads(Path("plan.json").read_text(encoding="utf-8"))
Path("planned-prompt.txt").write_text(plan["generation_prompt"] + "\n", encoding="utf-8")
Path("planned-scene.txt").write_text(plan["scene"] + "\n", encoding="utf-8")
PY

python scripts/infer_multireference.py --weights weights/multireference \
  --a examples/multireference/first.png --b examples/multireference/last.png \
  --camera examples/multireference/camera.json \
  --prompt-file planned-prompt.txt --scene-file planned-scene.txt \
  --deterministic --seed 2026102991 --output outputs/multireference-planned.mp4
```

Replace the example images and camera with the exact inputs used during planning. The CLI checks text lengths; shorten an overlong scene caption or prompt if rejected. For a camera-path comparison, keep the accepted text, both references and seed fixed while changing `--offset-m`.
