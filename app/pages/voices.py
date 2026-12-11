"""Voices: My Voices, import, live sliders, presets, and trying a voice on a recording."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from PySide6.QtCore import Qt, QUrl
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QFileDialog,
    QFormLayout,
    QHBoxLayout,
    QInputDialog,
    QLabel,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QMessageBox,
    QProgressBar,
    QPushButton,
    QScrollArea,
    QVBoxLayout,
    QWidget,
)

from app import jobs, library, tasks, voice_training
from app.cloud_control import gpu_order
from app.controller import Controller
from app.widgets import Card, LabeledSlider, Toggle, muted
from engine.voice import presets

AUDIO_FILTER = "Recordings (*.wav *.mp3 *.m4a *.flac *.ogg *.mp4 *.mov)"


class ImportDialog(QDialog):
    """Name the voice, confirm the .index, and confirm permission to use the voice."""

    def __init__(self, pth: Path, existing: set[str], parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setWindowTitle("Import a voice")
        self.existing = existing
        self.index: Path | None = library.find_index_for(pth)
        lay = QVBoxLayout(self)
        form = QFormLayout()
        self.name = QLineEdit(library.safe_name(pth.stem, "voice"))
        form.addRow("Name", self.name)
        self.index_label = QLabel()
        idx_row = QHBoxLayout()
        idx_row.addWidget(self.index_label, 1)
        change = QPushButton("Change…")
        change.clicked.connect(self._pick_index)
        idx_row.addWidget(change)
        form.addRow("Accent file (.index)", idx_row)
        lay.addLayout(form)
        lay.addWidget(muted(
            "The accent file is optional; with it the voice sounds closer to the original. "
            "Converting takes about a minute."
        ))  # fmt: skip
        self.consent = QCheckBox(
            "This is my own voice, or the person whose voice this is agreed to its use."
        )
        lay.addWidget(self.consent)
        self.replace = QCheckBox("Replace the voice with the same name")
        lay.addWidget(self.replace)
        self.buttons = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel
        )
        self.buttons.button(QDialogButtonBox.StandardButton.Ok).setText("Import")
        self.buttons.accepted.connect(self.accept)
        self.buttons.rejected.connect(self.reject)
        lay.addWidget(self.buttons)
        self.consent.toggled.connect(self._validate)
        self.name.textChanged.connect(self._validate)
        self.replace.toggled.connect(self._validate)
        self._show_index()
        self._validate()

    def _show_index(self) -> None:
        self.index_label.setText(self.index.name if self.index else "none")

    def _pick_index(self) -> None:
        f, _ = QFileDialog.getOpenFileName(self, "Accent file", "", "RVC index (*.index)")
        if f:
            self.index = Path(f)
            self._show_index()

    def clean_name(self) -> str:
        return library.safe_name(self.name.text(), "")

    def _validate(self) -> None:
        name = self.clean_name()
        taken = name in self.existing
        self.replace.setVisible(taken)
        ok = bool(name) and self.consent.isChecked() and (not taken or self.replace.isChecked())
        self.buttons.button(QDialogButtonBox.StandardButton.Ok).setEnabled(ok)


class TrainDialog(QDialog):
    """Pick recordings of one person speaking, name the voice, confirm permission."""

    def __init__(self, existing: set[str], parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setWindowTitle("Train a new voice")
        self.setMinimumWidth(560)
        self.existing = existing
        self.files: list[Path] = []
        lay = QVBoxLayout(self)
        lay.addWidget(muted(
            "Add recordings of ONE person speaking clearly: no music, no other voices. "
            "10-30 minutes in total is ideal (3 minutes at least). Training runs on a rented "
            "cloud GPU with your Runpod key; it stops by itself when the voice is ready."
        ))  # fmt: skip
        self.file_list = QListWidget()
        self.file_list.setMinimumHeight(110)
        lay.addWidget(self.file_list)
        frow = QHBoxLayout()
        add = QPushButton("Add recordings…")
        add.clicked.connect(self._add)
        self.drop_btn = QPushButton("Remove")
        self.drop_btn.clicked.connect(self._drop)
        frow.addWidget(add)
        frow.addWidget(self.drop_btn)
        frow.addStretch(1)
        lay.addLayout(frow)
        form = QFormLayout()
        self.name = QLineEdit()
        self.name.setPlaceholderText("e.g. my-voice")
        form.addRow("Name", self.name)
        self.quality = QComboBox()
        for q in voice_training.QUALITIES:
            self.quality.addItem(q.label, q)
        self.quality.setCurrentIndex(1)
        form.addRow("Quality", self.quality)
        lay.addLayout(form)
        self.estimate = QLabel()
        self.estimate.setWordWrap(True)
        lay.addWidget(self.estimate)
        self.note = QLabel()
        self.note.setWordWrap(True)
        self.note.setObjectName("warn")
        lay.addWidget(self.note)
        self.consent = QCheckBox(
            "These are recordings of my own voice, or the person speaking agreed to have "
            "their voice trained."
        )
        lay.addWidget(self.consent)
        self.buttons = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel
        )
        self.buttons.button(QDialogButtonBox.StandardButton.Ok).setText("Start training")
        self.buttons.accepted.connect(self.accept)
        self.buttons.rejected.connect(self.reject)
        lay.addWidget(self.buttons)
        self.consent.toggled.connect(self._validate)
        self.name.textChanged.connect(self._validate)
        self.quality.currentIndexChanged.connect(self._validate)
        self.plan: voice_training.Plan | None = None
        self._validate()

    def add_files(self, files: list[Path]) -> None:
        for f in files:
            if f not in self.files:
                self.files.append(f)
                mins = voice_training.audio_minutes(f)
                text = f"{f.name}  ({mins:.1f} min)" if mins is not None else f.name
                self.file_list.addItem(text)
        if not self.name.text() and self.files:
            self.name.setText(library.safe_name(self.files[0].stem, "voice"))
        self._validate()

    def _add(self) -> None:
        fs, _ = QFileDialog.getOpenFileNames(self, "Recordings", "", voice_training.AUDIO_FILTER)
        self.add_files([Path(f) for f in fs])

    def _drop(self) -> None:
        row = self.file_list.currentRow()
        if row >= 0:
            self.file_list.takeItem(row)
            del self.files[row]
            self._validate()

    def clean_name(self) -> str:
        return library.safe_name(self.name.text(), "")

    def chosen_quality(self) -> voice_training.Quality:
        q: voice_training.Quality = self.quality.currentData()
        return q

    def _validate(self) -> None:
        name = self.clean_name()
        pl = voice_training.plan(self.files, self.chosen_quality()) if self.files else None
        self.plan = pl
        if pl is None:
            self.estimate.setText("")
        else:
            mins = f"{pl.minutes:.1f} minutes of audio" + (
                f" (+{pl.unknown} file(s) checked on the GPU)" if pl.unknown else ""
            )
            self.estimate.setText(
                f"{mins}. Takes about {round(pl.train_minutes / 5) * 5:.0f} minutes and costs "
                f"about ${pl.cost_guess:.2f} on an RTX 4090. You see the real cost live. "
                f"The GPU stops by itself after {pl.limit_minutes} minutes at most."
            )
        note = ""
        if pl is not None:
            note = pl.problem or pl.advice
        if name and name in self.existing:
            note = f'You already have a voice called "{name}": choose another name.'
        self.note.setText(note)
        ok = (pl is not None and not pl.problem and bool(name) and name not in self.existing
              and self.consent.isChecked())  # fmt: skip
        self.buttons.button(QDialogButtonBox.StandardButton.Ok).setEnabled(ok)


TRAIN_STEPS = {
    "slicing": "Preparing the recordings…",
    "pitch": "Reading the pitch…",
    "features": "Reading the speech…",
    "index": "Making the accent file…",
    "sending": "Sending the voice to this PC…",
}


def training_text(phase: str, data: dict[str, Any]) -> str:
    """One plain line for the training card."""
    if phase == "renting":
        return "Renting a cloud GPU…"
    if phase == "starting":
        return "Starting the cloud GPU (the first time can take 5-10 minutes)…"
    if phase == "uploading":
        pct = data.get("pct")
        return (
            f"Uploading the recordings… {pct:.0f}%"
            if pct is not None
            else "Uploading the recordings…"
        )
    if phase == "training":
        step = str(data.get("step", ""))
        if step == "training" and data.get("epochs"):
            eta = data.get("eta_s")
            left = f", about {max(1, round(float(eta) / 60))} min left" if eta else ""
            return f"Training: round {data.get('epoch', 0)} of {data['epochs']}{left}"
        return TRAIN_STEPS.get(step, "Training…")
    if phase == "receiving":
        return "Downloading the voice…"
    if phase == "importing":
        return "Adding the voice to My Voices…"
    if phase == "ready":
        return "The new voice is ready."
    if phase == "cancelled":
        return "Cancelled. The cloud GPU was stopped."
    if phase == "failed":
        return f"Training stopped: {data.get('reason', 'unknown problem')}"
    return ""


class VoicesPage(QWidget):
    def __init__(self, ctl: Controller, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setObjectName("page")
        self.ctl = ctl
        self._player: Any = None
        self._audio_out: Any = None
        outer = QHBoxLayout(self)
        outer.setContentsMargins(24, 20, 24, 20)
        outer.setSpacing(18)

        # --- left: the list --------------------------------------------------------------------
        left = QVBoxLayout()
        title = QLabel("My Voices")
        title.setObjectName("h1")
        left.addWidget(title)
        left.addWidget(muted("RVC voice models. Only use voices you own or have permission for."))
        self.list = QListWidget()
        self.list.itemClicked.connect(self._use)
        left.addWidget(self.list, 1)
        row = QHBoxLayout()
        imp = QPushButton("Import a voice (.pth)…")
        imp.setObjectName("primary")
        imp.clicked.connect(self._import)
        self.del_btn = QPushButton("Remove")
        self.del_btn.setObjectName("danger")
        self.del_btn.clicked.connect(self._remove)
        train = QPushButton("Train a new voice…")
        train.setObjectName("primary")
        train.clicked.connect(self._train)
        self.train_btn = train
        row.addWidget(imp)
        row.addWidget(train)
        row.addStretch(1)
        row.addWidget(self.del_btn)
        left.addLayout(row)
        self.import_status = muted("")
        left.addWidget(self.import_status)
        self.train_card = Card("Training a new voice")
        self.train_label = QLabel()
        self.train_label.setWordWrap(True)
        self.train_bar = QProgressBar()
        self.train_bar.setRange(0, 100)
        self.train_cost = muted("")
        trow = QHBoxLayout()
        trow.addWidget(self.train_cost, 1)
        self.train_cancel = QPushButton("Cancel")
        self.train_cancel.setObjectName("danger")
        self.train_cancel.clicked.connect(self._cancel_training)
        self.train_close = QPushButton("Close")
        self.train_close.clicked.connect(lambda: self.train_card.setVisible(False))
        trow.addWidget(self.train_cancel)
        trow.addWidget(self.train_close)
        for w in (self.train_label, self.train_bar):
            self.train_card.body.addWidget(w)
        self.train_card.body.addLayout(trow)
        self.train_card.setVisible(False)
        left.addWidget(self.train_card)
        self.ctl.training.status.connect(self._training_status)
        self.ctl.training.tick.connect(self._training_tick)
        self.ctl.training.importer = self._import_trained
        outer.addLayout(left, 1)

        # --- right: settings -------------------------------------------------------------------
        side = QVBoxLayout()
        side.setSpacing(14)
        a = ctl.settings.audio
        tune = Card("Sound of the voice")
        tune.body.addWidget(muted("Changes are heard live, no restart."))
        self.pitch = LabeledSlider("Pitch", -12, 12, 1, a.pitch_shift, "{:+.0f} semitones",
                                   "Higher or lower. +12 is one octave up.")  # fmt: skip
        self.accent = LabeledSlider(
            "Accent strength",
            0,
            1,
            0.05,
            a.index_rate,
            "{:.0%}",
            "How much of the voice's own accent and tone to use.",
        )
        self.protect = LabeledSlider(
            "Keep breaths",
            0,
            0.5,
            0.01,
            a.protect,
            "{:.2f}",
            "Higher keeps breaths and s/t sounds more natural.",
        )
        for sl, path in ((self.pitch, "audio.pitch_shift"), (self.accent, "audio.index_rate"),
                         (self.protect, "audio.protect")):  # fmt: skip
            sl.committed.connect(lambda v, p=path: self.ctl.change({p: v}))
            tune.body.addWidget(sl)
        side.addWidget(tune)

        mic = Card("Microphone clean-up")
        self.gate = Toggle("Silence the mic between words (noise gate)")
        self.gate.setChecked(a.gate)
        self.gate.toggled.connect(lambda on: self.ctl.change({"audio.gate": on}))
        self.gate_db = LabeledSlider("Gate opens at", -80, -20, 1, a.gate_open_db, "{:.0f} dB",
                                     "Lower = quieter sounds get through.")  # fmt: skip
        self.gate_db.committed.connect(lambda v: self.ctl.change({"audio.gate_open_db": v}))
        self.gain = LabeledSlider("Output volume", -12, 12, 0.5, a.output_gain_db, "{:+.1f} dB")
        self.gain.committed.connect(lambda v: self.ctl.change({"audio.output_gain_db": v}))
        mic.body.addWidget(self.gate)
        mic.body.addWidget(self.gate_db)
        mic.body.addWidget(self.gain)
        side.addWidget(mic)

        pre = Card("Presets")
        pre.body.addWidget(muted("Save the voice and these settings under a name."))
        prow = QHBoxLayout()
        self.preset = QComboBox()
        load = QPushButton("Use")
        load.clicked.connect(self._load_preset)
        prow.addWidget(self.preset, 1)
        prow.addWidget(load)
        pre.body.addLayout(prow)
        prow2 = QHBoxLayout()
        save = QPushButton("Save as…")
        save.clicked.connect(self._save_preset)
        delete = QPushButton("Delete")
        delete.setObjectName("danger")
        delete.clicked.connect(self._delete_preset)
        prow2.addWidget(save)
        prow2.addWidget(delete)
        prow2.addStretch(1)
        pre.body.addLayout(prow2)
        side.addWidget(pre)

        test = Card("Try it on a recording")
        test.body.addWidget(muted(
            "Pick a recording of your voice: the first 20 seconds are changed with the settings "
            "above and played back. No microphone needed."
        ))  # fmt: skip
        trow = QHBoxLayout()
        self.try_btn = QPushButton("Pick a recording…")
        self.try_btn.clicked.connect(self._try)
        self.play_btn = QPushButton("Play again")
        self.play_btn.setEnabled(False)
        self.play_btn.clicked.connect(self._play)
        trow.addWidget(self.try_btn)
        trow.addWidget(self.play_btn)
        trow.addStretch(1)
        test.body.addLayout(trow)
        self.try_status = muted("")
        test.body.addWidget(self.try_status)
        side.addWidget(test)
        side.addStretch(1)

        holder = QWidget()
        holder.setLayout(side)
        scroll = QScrollArea()
        scroll.setWidget(holder)
        scroll.setWidgetResizable(True)
        scroll.setFixedWidth(430)
        outer.addWidget(scroll)
        self._try_source: Path | None = None
        self._try_out: Path | None = None
        ctl.settingsChanged.connect(self._settings_changed)
        self.refresh()

    # --- list --------------------------------------------------------------------------------

    def refresh(self) -> None:
        s = self.ctl.settings
        self.list.clear()
        none = QListWidgetItem("No voice change\nYour own voice, cleaned up")
        none.setData(Qt.ItemDataRole.UserRole, None)
        self.list.addItem(none)
        cur = s.audio.voice_model.name if s.audio.voice_model else None
        for v in library.voices(s.paths.voices):
            detail = "fast (imported)" if v.kind == "onnx" else "PyTorch file (slower)"
            if not v.has_index:
                detail += ", no accent file"
            item = QListWidgetItem(f"{v.name}\n{detail}")
            item.setData(Qt.ItemDataRole.UserRole, v.file_name)
            self.list.addItem(item)
        for i in range(self.list.count()):
            if self.list.item(i).data(Qt.ItemDataRole.UserRole) == cur:
                self.list.setCurrentRow(i)
        self.del_btn.setEnabled(cur is not None)
        self.preset.clear()
        self.preset.addItems(presets.list_presets(s.paths.voices))
        self._sync_sliders()

    def _sync_sliders(self) -> None:
        a = self.ctl.settings.audio
        self.pitch.set_value(a.pitch_shift)
        self.accent.set_value(a.index_rate)
        self.protect.set_value(a.protect)
        self.gate.blockSignals(True)
        self.gate.setChecked(a.gate)
        self.gate.blockSignals(False)
        self.gate_db.set_value(a.gate_open_db)
        self.gate_db.setEnabled(a.gate)
        self.gain.set_value(a.output_gain_db)
        has_voice = a.voice_model is not None
        for w in (self.pitch, self.accent, self.protect):
            w.setEnabled(has_voice)

    def _settings_changed(self, paths: list[str]) -> None:
        if "audio.voice_model" in paths:
            self.refresh()
        else:
            self._sync_sliders()

    def _use(self, item: QListWidgetItem) -> None:
        name = item.data(Qt.ItemDataRole.UserRole)
        self.ctl.change({"audio.voice_model": name, "audio.voice_index": None})
        self.del_btn.setEnabled(name is not None)

    def _import(self) -> None:
        f, _ = QFileDialog.getOpenFileName(self, "Import a voice", "", "RVC voice (*.pth)")
        if not f:
            return
        s = self.ctl.settings
        existing = {v.path.stem for v in library.voices(s.paths.voices)}
        dlg = ImportDialog(Path(f), existing, self)
        if dlg.exec() != QDialog.DialogCode.Accepted:
            return
        name, index, replace = dlg.clean_name(), dlg.index, dlg.replace.isChecked()
        self.import_status.setText(f'Converting "{name}"… (about a minute)')

        def done(out: Any) -> None:
            self.import_status.setText(f'"{name}" is ready.')
            self.ctl.change({"audio.voice_model": Path(out).name, "audio.voice_index": None})
            self.refresh()

        def failed(msg: str, _d: str) -> None:
            self.import_status.setText("")
            QMessageBox.warning(self, "Import failed", f"The voice could not be imported:\n{msg}")

        snap = s.model_copy(deep=True)
        jobs.run(lambda: tasks.import_voice(snap, Path(f), name, index, replace), done, failed)

    # --- training a new voice ---------------------------------------------------------------

    def _train(self) -> None:
        from cloud.provider import ProviderError

        if self.ctl.training.busy:
            return
        s = self.ctl.settings
        existing = {v.path.stem for v in library.voices(s.paths.voices)}
        dlg = TrainDialog(existing, self)
        if dlg.exec() != QDialog.DialogCode.Accepted or dlg.plan is None:
            return
        self._train_name = dlg.clean_name()
        try:
            self.ctl.training.start(s.cloud, gpu_order(s.cloud.gpu), self._train_name,
                                    list(dlg.files), dlg.chosen_quality(),
                                    dlg.plan.limit_minutes)  # fmt: skip
        except ProviderError as e:
            QMessageBox.warning(self, "Cloud GPU", f"{e}\n\nAdd your Runpod key in "
                                                   "Settings → Cloud GPU first.")  # fmt: skip
            return

    def _import_trained(self, job: Any, pth: Path, index: Path | None) -> Path:
        snap = self.ctl.settings.model_copy(deep=True)
        return tasks.import_voice(snap, pth, job.name, index, False)

    def _cancel_training(self) -> None:
        if QMessageBox.question(
            self, "Cancel training",
            "Stop training and stop the cloud GPU? What was paid so far is not refunded.",
        ) == QMessageBox.StandardButton.Yes:  # fmt: skip
            self.ctl.training.cancel()

    def _training_status(self, phase: str, data: dict[str, Any]) -> None:
        busy = phase not in ("ready", "failed", "cancelled")
        self.train_card.setVisible(True)
        self.train_btn.setEnabled(not busy)
        self.train_cancel.setVisible(busy)
        self.train_close.setVisible(not busy)
        text = training_text(phase, data)
        if phase == "ready":
            name = getattr(self, "_train_name", "")
            text = f'"{name}" is ready and selected. Try it on a recording below.'
            voice = data.get("voice")
            if voice:
                self.ctl.change({"audio.voice_model": Path(voice).name, "audio.voice_index": None})
            self.refresh()
        self.train_label.setText(text)  # "failed" with an unconfirmed pod says what to do
        if phase in ("renting", "starting"):
            self.train_bar.setRange(0, 0)  # moving bar: no percentage yet
        else:
            self.train_bar.setRange(0, 100)
            if "pct" in data:
                self.train_bar.setValue(int(float(data["pct"])))
            elif phase in ("receiving", "importing", "ready"):
                self.train_bar.setValue(100)
        self.train_bar.setVisible(busy)
        if "cost" in data and not busy:
            self.train_cost.setText(f"Cost: ${float(data['cost']):.2f}")

    def _training_tick(self, cost: float, left_s: float) -> None:
        left = f" · stops by itself in {left_s / 60:.0f} min at most" if left_s >= 0 else ""
        self.train_cost.setText(f"${cost:.2f} so far{left}")

    def _remove(self) -> None:
        item = self.list.currentItem()
        name = item.data(Qt.ItemDataRole.UserRole) if item else None
        if not name:
            return
        s = self.ctl.settings
        entry = next((v for v in library.voices(s.paths.voices) if v.file_name == name), None)
        if entry is None:
            return
        ok = QMessageBox.question(self, "Remove voice",
                                  f"Remove the voice \"{entry.name}\" from My Voices?")  # fmt: skip
        if ok != QMessageBox.StandardButton.Yes:
            return
        if s.audio.voice_model and s.audio.voice_model.name == name:
            self.ctl.change({"audio.voice_model": None, "audio.voice_index": None})
        library.remove_voice(s.paths.voices, entry)
        self.refresh()

    # --- presets -----------------------------------------------------------------------------

    def _save_preset(self) -> None:
        name, ok = QInputDialog.getText(self, "Save preset", "Name:")
        if not ok or not name.strip():
            return
        try:
            presets.save_preset(
                self.ctl.settings.paths.voices,
                name.strip(),
                presets.VoicePreset.from_audio(self.ctl.settings.audio),
            )
        except ValueError as e:
            QMessageBox.warning(self, "Could not save", str(e))
            return
        self.refresh()
        self.preset.setCurrentText(name.strip())

    def _load_preset(self) -> None:
        name = self.preset.currentText()
        if not name:
            return
        try:
            p = presets.load_preset(self.ctl.settings.paths.voices, name)
        except (ValueError, OSError) as e:
            QMessageBox.warning(self, "Could not load", str(e))
            return
        self.ctl.change({
            "audio.voice_model": None if p.voice_model is None else str(p.voice_model),
            "audio.voice_index": None if p.voice_index is None else str(p.voice_index),
            "audio.pitch_shift": p.pitch_shift, "audio.index_rate": p.index_rate,
            "audio.protect": p.protect,
        })  # fmt: skip
        self.refresh()

    def _delete_preset(self) -> None:
        name = self.preset.currentText()
        if name and QMessageBox.question(self, "Delete preset", f"Delete the preset \"{name}\"?"
                                         ) == QMessageBox.StandardButton.Yes:  # fmt: skip
            presets.delete_preset(self.ctl.settings.paths.voices, name)
            self.refresh()

    # --- try on a recording --------------------------------------------------------------------

    def _try(self) -> None:
        f, _ = QFileDialog.getOpenFileName(self, "Pick a recording", "", AUDIO_FILTER)
        if not f:
            return
        self._try_source = Path(f)
        self.try_btn.setEnabled(False)
        self.play_btn.setEnabled(False)
        self.try_status.setText("Changing the voice… (this can take a little while)")
        snap = self.ctl.settings.model_copy(deep=True)
        src = self._try_source

        def done(r: Any) -> None:
            self.try_btn.setEnabled(True)
            self._try_out = Path(r["path"])
            speed = "fast enough for live" if r["rtf"] < 0.8 else "too slow for live on this PC"
            self.try_status.setText(f"Done ({r['seconds']:.0f} s). Speed: {speed}.")
            self.play_btn.setEnabled(True)
            self._play()

        def failed(msg: str, _d: str) -> None:
            self.try_btn.setEnabled(True)
            self.try_status.setText(f"Could not change the voice: {msg}")

        jobs.run(lambda: tasks.try_voice(snap, src), done, failed)

    def _play(self) -> None:
        if self._try_out is None:
            return
        from PySide6.QtMultimedia import QAudioOutput, QMediaPlayer

        if self._player is None:
            self._player = QMediaPlayer(self)
            self._audio_out = QAudioOutput(self)
            self._player.setAudioOutput(self._audio_out)
        self._player.stop()
        self._player.setSource(QUrl())  # re-read the file even if the name is the same
        self._player.setSource(QUrl.fromLocalFile(str(self._try_out)))
        self._player.play()
