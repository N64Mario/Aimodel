# AI Presenter: user guide

AI Presenter turns your webcam and microphone into a **live AI character with a changed
voice**. OBS, TikTok Live Studio, YouTube, Zoom, Discord and others see it as a normal camera and
microphone.

> Only use faces and voices that are yours, or that you have permission to use.

---

## 1. Install

1. Run **AI-Presenter-Setup.exe**. No administrator rights are needed.
2. At the end, leave **Start AI Presenter now** ticked.
3. The first start downloads the AI parts, about 4 GB. With a normal connection this takes
   10–30 minutes, and you can use your PC meanwhile. If the internet drops, open AI Presenter
   again: it continues where it stopped.
4. A short **getting-started guide** opens (about 5 minutes):
   - **Where the AI runs:** choose this PC's graphics card, or a rented cloud GPU on Runpod.
     The cloud GPU is for PCs without an NVIDIA RTX card.
   - **The AI files:** they download with a progress bar.
   - **Your camera and microphone:** pick them, or choose "I'll pick later".
   - **The virtual camera:** press **Install virtual camera**. Windows asks for permission once.
   - **The virtual microphone:** install the free
     [VB-Audio Virtual Cable](https://vb-audio.com/Cable/), then restart the PC.

You can open the guide again any time: **Settings → Getting-started guide**.

**What your PC needs**
- **Your own graphics card:** Windows 10 or 11, and an NVIDIA RTX graphics card with 8 GB or
  more.
- **Without such a card:** any Windows 10/11 PC with a good internet connection, using a
  cloud GPU.

---

## 2. The screens

### Studio: going live
- **Run on:** **This PC**, or **Cloud GPU (Runpod)**.
- **Go live:** starts the character and the voice. **Stop** ends them.
- **Reset face:** look straight at the camera with a calm face and press it. The character
  then copies your movements from that starting point.
- **Watching your speed:** the status shows frames per second and delay.

### Characters
- **Adding a character:** add a clear, **front-facing photo** of the character, with even light
  and the face not covered.
- **The photo check:** the app checks the photo and tells you if something could look bad.
- **Extra photos (Pro):** select a character and press **Add photos…** in the "Extra photos" box.
  Add up to 6 more photos of the same character, with the head turned left or right or looking
  down: same person, same clothes and light. When you turn that way, the matching photo is
  faded in, so the face looks more natural. This needs a stronger graphics card, because the
  face is drawn twice while an extra photo is in use.

### Voices
- **Import a voice (.pth):** adds a voice someone trained for you. It takes about a minute.
- **Train a new voice…:** makes a voice from recordings of one person speaking (see section 4).
- **Live controls:** **Pitch** and **Accent strength** change the sound live.
- **Presets:** save a voice together with its settings under a name.
- **Try it on a recording:** hear the voice without a microphone.

### Setup
- **Camera and microphone:** pick them, or use a video or sound file instead.
- **Virtual camera:** its status is shown here, with an **Install virtual camera** button.
- **Virtual microphone:** VB-Cable is checked, and you choose where the voice goes. Choose
  "CABLE Input" so other apps can hear it.
- **Output size:** landscape (YouTube, Zoom) or portrait (TikTok).

### Settings
- **Look and output:** appearance and output options.
- **Files:** **Open data folder**, **Open log files**, **Make a problem report**.
- **Cloud GPU (Runpod):** your key, the graphics card and the time limit.

---

## 3. Using it in other apps

- **OBS:** Sources → **Video Capture Device** → pick **DirectShow Softcam** (the AI Presenter camera). For audio, add an
  **Audio Input Capture** set to **CABLE Output**.
- **Zoom / Teams / Discord:** set the camera to **DirectShow Softcam** and the microphone to
  **CABLE Output (VB-Audio Virtual Cable)**.
- **TikTok Live Studio:** add a camera source **DirectShow Softcam** and set the microphone to
  **CABLE Output**.
- **AI tag:** the picture carries a small tag saying it is AI-generated. Some platforms require
  this, so leave it on.

---

## 4. Cloud GPU (Runpod), for PCs without a strong graphics card

You rent a graphics card by the minute with **your own** Runpod account. Runpod bills you
directly, about **$0.70 an hour** for an RTX 4090.

1. Make an account on [runpod.io](https://www.runpod.io/) and add credit. $10 is plenty to
   start.
2. On Runpod, open **Settings → API Keys** → **Create API Key**, give it **Read/Write** access,
   and copy it. You need an **API key**, not an SSH key.
3. In AI Presenter, open **Settings → Cloud GPU**: paste the key, press **Save key**, then
   **Test key**.
4. In the **Studio**, set **Run on** to **Cloud GPU** and press **Go live**. The first start
   takes 5–10 minutes; later ones are faster.

**The app always stops the GPU:**
- when you press **Stop**
- when you close the app
- when the time limit is reached (set in Settings)
- when the connection is lost for too long

**Training a new voice** (Voices → Train a new voice…):
1. Add recordings of **one** person speaking clearly, with no music and no other voices. 10–30
   minutes in total is ideal.
2. Pick **Quick** or **Best**, tick the permission box, and press **Start training**.
3. You see progress, cost and time left. For 30 minutes of audio, **Best** takes about 1 hour
   and costs about $0.70. When it's done the new voice is added and selected, and the GPU is
   stopped.

---

## 5. When something goes wrong

| Problem | What to do |
|---|---|
| Other apps don't show "DirectShow Softcam" as a camera | Setup → **Install virtual camera**. Then restart the other app. |
| Other apps don't hear the voice | Install VB-Cable and restart the PC. In Setup, send the voice to **CABLE Input**; in the other app, pick **CABLE Output** as the microphone. |
| The video is slow or jerky | Use a smaller output size. Without an NVIDIA RTX card, use the Cloud GPU. |
| "Runpod didn't accept the key" | Make a new key with **Read/Write** access and paste it again. |
| "No GPU available right now" | The app already tries several card types. Wait a few minutes and try again. |
| The app closed suddenly | The next start offers a **problem report**. |

**Problem reports** are saved on your PC. Send one to support by WhatsApp or email:
- **To make one:** Settings → **Make a problem report**.
- **Open report folder:** shows the file, so you can attach it.
- **Copy for WhatsApp/email:** copies a short summary that you paste into the message.
- **What's inside:** logs and settings. There are no keys, voices or faces, and your Windows
  account name is removed.

---

## 6. Updating and removing

- **Update:** run the new **AI-Presenter-Setup.exe** over the old one. The next start
  downloads only what changed.
- **Remove:** Windows Settings → Apps → **AI Presenter** → Uninstall. The virtual camera is
  removed too.
- **Your files:** your characters, voices and settings stay in
  `%LOCALAPPDATA%\AIPresenter`. Delete that folder by hand if you want them gone as well.
