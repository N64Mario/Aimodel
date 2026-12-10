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
    QPushButton,
    QScrollArea,
    QVBoxLayout,
    QWidget,
)

from app import jobs, library, tasks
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
        row.addWidget(imp)
        row.addStretch(1)
        row.addWidget(self.del_btn)
        left.addLayout(row)
        self.import_status = muted("")
        left.addWidget(self.import_status)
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
