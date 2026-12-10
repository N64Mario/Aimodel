# Phase 4 research: upper body + hands models (2026-10-28)

Goal: one character image + the user's webcam -> the character's upper body, arms and hands move
with the user, live (>= ~20 fps, low delay), and **commercial use allowed**.

Short answer: **no model does all of that today.** The closest commercial-OK model is
Wan-Animate-2 (Apache 2.0): full quality but offline; its real-time "Lite" variant is announced
but its weights are not public (checked on Hugging Face 2026-10-28).

## Candidates

| Model | What it does | Speed | Licence | Verdict |
|---|---|---|---|---|
| **Wan-Animate-2** (Alibaba Wan, Aug 2026) | Character image + driving video -> animated character, body/hands/face, no pose extraction | Offline. Defaults 8x A800 (720p), 2x A800 (480p). Distilled 10-step model released | **Apache 2.0** (HF: `Wan-AI/Wan2.2-Animate-2-14B`, `...-Distilled-Diffusers`) | Best commercial-OK quality. Test it. |
| **Wan-Animate-2-Lite** | Same, streaming | Claimed 24 fps at 400x720 | Apache 2.0 (expected) | **Weights not on HF yet.** Watch it: this is the one we want. |
| **LiveAvatar** (Alibaba Quark) | Image + **audio** -> talking upper body with gestures, streaming | 20 fps on 5x H800; 1 GPU needs 80 GB | Apache 2.0 (LoRA on Wan2.2-S2V-14B) | Audio-driven, does not copy the user's hands. Maybe a later "voice only" mode. |
| **GUAVA** (upper-body 3D Gaussian avatar) | One image -> 3D upper-body avatar, real-time render, >= 6 GB VRAM | Real time (no fps given), 512x512 | Code Apache 2.0, **but needs SMPL-X + FLAME: non-commercial**. Commercial SMPL-X via Meshcapade (from ~EUR 1,500/yr micro tier, prices change) | Only real-time + local-capable option. Needs a paid body-model licence, even for product R&D. Hands unclear. |
| PersonaLive (CVPR 2026) | Portrait (face) streaming animation | ~16 fps, 12 GB | Apache 2.0 code, but README says **"academic research only"** | Face only, and unclear licence. Excluded. |
| TalkingPose (WACV 2026) | Upper body + hands from pose | Not stated | **"Research-Only"** badge (MIT in sidebar: conflicting) | Excluded until clarified. |
| StreamDiffusionV2 | Real-time video-to-video restyle (Wan 1.3B) | High fps on multiple H100s | Code Apache 2.0, checkpoint licences unclear | No reference-image identity: not a character animator. |
| StreamV2V | Real-time video restyle | 4090 real time | **UT Austin research licence (non-commercial)** | Excluded. |
| StreamAvatar, ChatAnyone, LiveAnimate, SoulX-LiveAct, MotionStream, ViSA | Real-time body/avatar research | 20-30 fps, mostly on H100s | **No code/weights released** | Watch only. |

Banned as before: InsightFace, pyvirtualcam, CodeFormer, FLUX.1-dev, XPose.

## Plan

1. **Test Wan-Animate-2 (distilled) on RunPod** (1x H100 80 GB or similar): its examples + our
   character, driven by `samples/talk.mp4`. Measure seconds per frame, VRAM, quality of hands and
   face. This tells us how good "commercial-OK" can look and what the cloud mode would cost.
2. **Watch for Wan-Animate-2-Lite weights.** The pipeline is built so the body model is a
   swappable renderer (same `needs` interface as LivePortrait), so Lite can drop in.
3. Decide on GUAVA only with the owner (paid SMPL-X licence first, then test).
   **2026-12-09: skipped for now** (team: use what is available, no paid licence).
   Test inputs: `samples/phase4/driving.mp4` (84 s, 1080x1920) + the 7 pictures there.
4. Ask the owner for pictures/video once the model is chosen (see the reply of 2026-10-28:
   waist-up, hands visible, same character/outfit/light, 1024+ px, plus a waist-up webcam clip).

## Status check (2026-12-09)

- Wan-Animate-2 README still lists only Base + Distillation weights
  (`Wan-AI/Wan2.2-Animate-2-14B`, `...-Diffusers`, `...-Distilled-Diffusers`). **Lite: still no
  weights, no date.** Repo licence Apache 2.0; check each HF model card before use.
- Distilled settings: 10 steps, guidance 1.0, Euler. Example size 640x800, output 24 fps.
  The README wants a text caption describing the character's look + background (not actions).

## RunPod test: what is missing (2026-12-10, task #27)

Model facts (HF + GitHub README, read 2026-12-10): `Wan-AI/Wan2.2-Animate-2-14B-Distilled-Diffusers`
is 45.9 GB, Apache 2.0. Uses diffusers `WanAnimate2Pipeline` (diffusers from git + flash-attn),
10 steps, guidance 1.0, Euler, 24 fps out. The driving video is used directly (no pose
extraction). No minimum VRAM stated (README defaults: 8x A800 720p, 2x A800 480p), so start with
1x H100 80 GB at 480p-class size and a short clip (5-10 s).

Ready: character pictures, `driving.mp4`, caption draft, licence check.

Missing, our side:
- `tools/runpod_wan_test.sh` (self-stop timer, install, download weights to the volume, trim
  `driving.mp4` to a short 16:9 crop, run, log seconds/frame + VRAM, pack results).

Missing, owner side:
- RunPod credit for an H100 (about 2-3 USD/hour, plan 1-2 hours) and a spending limit.
- Pod settings: 1x H100 80 GB, RunPod PyTorch template, container 50 GB, volume 150 GB.
- SSH public key added in RunPod, and a way to copy files: the bot still can't run `ssh`/`scp`
  (needs a permission OK on the PC). Either allow `ssh`/`scp` for the bot, or the owner uploads
  the script + `samples/phase4/` with the pod's web page (Jupyter upload) and runs one command.
- Terminate the pod by hand at the end (the bot is blocked from doing it).

## What the team must provide to start Phase 4

Put files in `samples/phase4/` (git-ignored, never committed).

**Big files (task #17):** anything over the 20 MB Telegram limit (e.g. the driving video) is
copied by hand straight into `samples/phase4/` on the project PC (USB stick, cloud drive
download, etc.), then the team tells Claude the file name in Telegram. No size limit, nothing
leaves the PC, git ignores the folder. Suggested name: `samples/phase4/driving.mp4`. The 7
pictures received so far are already copied there (`main_front.jpg`, `main_fullbody.jpg`,
`extra_front_old.jpg`, `extra_left34.jpg`, `extra_right.jpg`, `extra_down.jpg`,
`extra_hands.jpg`). Note: this folder is only on this PC, so a cloud pod needs the files
uploaded at test time (the RunPod script does that, not git).

1. **Character pictures** (we must own them or have commercial rights; no real-person likeness
   without written consent):
   - 1 main picture: waist-up, front-facing, both hands visible and open (e.g. at chest
     height), plain or simple background, 1024 px or bigger, sharp, even light.
   - 3-5 extra pictures of the **same** character, outfit and light: slight left/right turn,
     hands in different poses (pointing, waving, fingers spread), one close-up of the hands.
2. **Driving video** (a real person = us, the "webcam" side):
   - 30-60 s, waist-up, landscape 16:9 (like a stream), 1080p, 30 fps, camera not moving.
   - Hands **inside the picture** the whole time (the old `talk.mp4` has them out of frame):
     talking gestures, counting on fingers, waving, pointing, hands crossing the face once.
   - Plain background, good front light, sleeves that don't hide the wrists.
3. **A short text** describing the character (hair, clothes, colours, background) for the
   caption. Claude can draft it from the picture.
### Received so far

- 2026-12-09, task #5: front-view photo, 1280x1138, saved at
  `teambot/runtime/default/files/task-5/photo-51.jpg` (git-ignored; copy it to
  `samples/phase4/main_front.jpg`). Good: sharp, front-facing, even soft light, neutral face,
  mouth closed, eyes open. Missing for Phase 4: it is chest-up and the **hands are not in the
  picture**, the background is busy (shelf, plant, painting), and 1280 px wide is the minimum.
  Usable now as a Phase 3 (head + shoulders) LivePortrait source. Still need: a waist-up version
  with open hands at chest height, same person/outfit/light, plus the 3-5 extra pictures.
  Rights: confirm we own it (e.g. made by us with a commercial-OK generator) and it is not a
  real person's likeness.
- Draft caption (item 3): "A young woman with long, wavy dark-brown hair parted in the middle,
  hazel-green eyes, light skin with a few freckles and natural makeup, wearing a navy-blue
  ribbed knit crew-neck sweater. Bright, cosy room with white walls, a framed mountain-lake
  painting, a green potted plant and a white bookshelf. Soft, even daylight."
- 2026-12-09, task #6: full-body photo, 864x1152 (portrait), saved at
  `teambot/runtime/default/files/task-6/photo-55.jpg` (git-ignored; copy it to
  `samples/phase4/main_fullbody.jpg`). Same character, sweater and room as task #5, so it fits
  as one of the 3-5 extras. Good: front-facing, standing straight, both hands visible with the
  fingers apart, wrists not hidden, even light, sharp. Limits: 864 px wide is below the 1024 px
  we asked for; the face is only ~110 px tall, too small for face/lip detail; hands hang at the
  hips (we need them open at chest height); background still busy. Framing mismatch: our
  driving video is waist-up, so a full-body reference makes the model invent or crop legs. Use
  it for outfit/body-shape consistency, not as the main picture. Still need the waist-up main
  picture (hands open at chest height, >= 1024 px), a hands close-up, and rights confirmation.
- Caption update: add "dark-blue slim jeans and white sneakers, standing on a beige rug, light
  wooden floor, grey sofa" when the full-body picture is used.
- 2026-12-09, task #7: left-side photo, roughly 1056x940 (size read from the preview, not
  measured), saved at `teambot/runtime/default/files/task-7/photo-56.jpg` (git-ignored; copy it
  to `samples/phase4/extra_left34.jpg`). Same character, sweater and room. It is a
  three-quarter view (head turned about 45 degrees to picture-left, body about 30 degrees), not
  a full profile. Good: **waist-up framing, the same as our driving video**, face large and sharp
  (~200 px), hands in the picture, soft even light, mouth closed. Limits: the hands are clasped
  together at the waist, so the fingers overlap and can't be counted (bad for learning hands);
  eyes look sideways, away from the camera; background still busy; a little under 1280 px wide.
  Use it as one of the 3-5 extras (gives the model the side of the face and hair). Still need:
  the main waist-up front picture with open hands at chest height, a hands close-up, ideally a
  matching right-side picture, and rights confirmation.
- Caption note for this view: "three-quarter view facing left, hands loosely clasped at the
  waist, looking off to the side".
- 2026-12-09, task #8: right-side photo, 1056x938 (measured), saved at
  `teambot/runtime/default/files/task-8/photo-63.jpg` (git-ignored; copy it to
  `samples/phase4/extra_right.jpg`). Same character, sweater, jeans and room. Head turned about
  60-70 degrees to picture-right (near profile, the far eye barely shows), body about 30-40
  degrees. Good: **waist-up framing, matching the left-side picture**, face sharp (~180 px),
  soft even light, mouth closed, the right hand is open with fingers apart (tucking hair behind
  the ear), so it shows hand shape better than the left-side picture. Limits: only one hand is
  in the picture (the other arm hangs out of view); the raised hand covers part of the hair and
  ear; eyes look away from the camera; background still busy; a little under 1280 px wide.
  Use it as one of the 3-5 extras together with the left-side picture (the pair covers both
  sides of the face and hair). Still need: the main waist-up front picture with both hands
  open at chest height, a hands close-up, and rights confirmation.
- Caption note for this view: "near-profile view facing right, right hand tucking hair behind
  the ear, looking off to the side".
- 2026-12-09, task #9: looking-down photo, 1056x938 (measured), saved at
  `teambot/runtime/default/files/task-9/photo-66.jpg` (git-ignored; copy it to
  `samples/phase4/extra_down.jpg`). Same character, sweater, jeans and room. Body and face
  front-on, head tipped down about 15-20 degrees, eyes almost closed looking down at a white mug
  held in both hands at chest height, small closed-mouth smile. Good: **waist-up framing like
  the side pictures**, face sharp (~190 px), soft even light, both hands in view at chest
  height with clear fingers and nails, shows the eyelids and the top of the head/hair parting
  (helps when the user looks down at notes or a keyboard). Limits: the hands hold a mug, so
  fingers are curled and partly hidden (not the open-hands main picture); the mug is a prop the
  model may copy into other frames; eyes nearly closed; background still busy; a little under
  1280 px wide. Use it as one of the 3-5 extras (covers the downward head pose). With left,
  right and down we now have 3 extras. Still need: the main waist-up front picture with both
  hands open and empty at chest height, eyes to camera; a hands close-up; rights confirmation.
  Optional: a looking-up picture.
- Caption note for this view: "front view, head tilted down, eyes lowered, holding a white mug
  with both hands at chest height, slight smile".
- 2026-12-09, task #10: "looking up, hands" photo, 1056x938 (measured), saved at
  `teambot/runtime/default/files/task-10/photo-68.jpg` (git-ignored; copy it to
  `samples/phase4/main_front.jpg`). Same character, sweater, jeans and room. Body and face
  front-on, chin very slightly raised (a few degrees, not a real looking-up pose), eyes
  straight to camera, small closed-mouth smile. Both hands **open and empty, palms up**, in a
  "talking" gesture just below chest height, all ten fingers visible and apart. Good: this is
  the **main waist-up front picture we were missing**: face sharp (~190 px), eyes to camera,
  soft even light, open hands with clear fingers, no props. Limits: head is basically level, so
  it does not cover the looking-up pose; hands are a bit low (lower chest / stomach) and small
  (~140 px each), so still not a hands close-up; background busy; a little under 1280 px wide.
  Use it as the **main reference picture**. Extras are left, right, down (3). Still need: a
  hands close-up and rights confirmation. Optional: a real looking-up picture (head tipped back
  15-20 degrees, eyes up).
- Caption note for this view: "front view, eyes to camera, slight smile, both hands open with
  palms up at chest height in a talking gesture".
- 2026-12-09, task #11: hands close-up (palm and back), roughly 1152x864 (size read from the
  preview, not measured), saved at `teambot/runtime/default/files/task-11/photo-73.jpg`
  (git-ignored; copy it to `samples/phase4/extra_hands.jpg`). Same navy ribbed sweater, dark
  jeans and room (plant, white bookshelf), light skin tone matches. Framed from the sweater
  chest down to the thighs, no face. The character's right hand (picture-left) shows the
  **palm**, the left hand (picture-right) shows the **back** of the hand, both hanging in
  front of the hips with fingers pointing down. Good: this is the **hands close-up we were
  missing**: hands large (~430x600 px each), sharp, all ten fingers apart and countable, thumbs
  on the anatomically right side, palm lines, knuckles, nails and wrists all visible, sleeves
  do not hide the wrists, soft even light, no props. Limits: no face, so the model can't tie it
  to the face by itself (use it only together with the main picture); fingers point down, not
  the raised "talking" pose; background still busy. Use it as an extra. We now have the main
  picture + 4 extras (left, right, down, hands), which covers item 1. Still need: rights
  confirmation. Optional: a real looking-up picture.
- Caption note for this view: "close-up of both hands in front of the hips, right palm facing
  the camera, back of the left hand facing the camera, fingers relaxed and apart".
- 2026-12-09, task #13 (Leo): rights answer, "This photo is built With AI" (no file attached;
  read as covering the whole picture set from tasks #5-#11, since it is the same character).
  Good: a made-up AI character, not a photo of a real person, fits our rule. Still open before
  commercial use (one short reply is enough): (a) **which AI tool/site** made the pictures and
  on which plan (free plans of some tools forbid commercial use or keep rights), and (b)
  confirm the character was **not made to look like a real person** (no celebrity or
  real-person photo used as the input/reference). Fine for internal tests meanwhile.
- 2026-12-09, task #14 (Leo): the pictures are **for testing only, not for the commercial
  product**. So the rights item is closed for tests. Before launch the shipped character must be
  made again (or re-checked) with a tool/plan whose terms allow commercial use.
  Verdict on the set: **enough pictures for Phase 4 tests** (main + 4 extras covers item 1).
  No more pictures needed now. Nice-to-have only: a real looking-up picture, and a plainer
  background. The real blocker is now **item 2, the driving video** (hands in frame), plus the
  owner decisions in item 4.

4. **Owner decisions:**
   - OK to rent RunPod for the offline quality test: 1x H100 80 GB, about 1-2 hours
     (roughly a few USD per hour; check the price on the page). Owner starts/stops the pod as before.
   - GUAVA (real-time, local-capable) needs a paid commercial SMPL-X licence (Meshcapade,
     from ~EUR 1,500/yr). Yes or no to look into it, or wait for Wan-Animate-2-Lite.
