"""Characters: My Characters grid, add (with a picture check), delete, and the background."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from PySide6.QtCore import QSize, Qt
from PySide6.QtGui import QColor, QIcon, QImageReader, QPixmap
from PySide6.QtWidgets import (
    QButtonGroup,
    QColorDialog,
    QComboBox,
    QFileDialog,
    QHBoxLayout,
    QLabel,
    QListView,
    QListWidget,
    QListWidgetItem,
    QMessageBox,
    QPushButton,
    QRadioButton,
    QVBoxLayout,
    QWidget,
)

from app import jobs, library, tasks
from app.controller import Controller
from app.widgets import Card, muted

THUMB = QSize(150, 190)
EXTRA_THUMB = QSize(60, 76)
IMAGE_FILTER = "Pictures (*.png *.jpg *.jpeg *.webp *.bmp)"


def thumbnail(path: Path, size: QSize = THUMB) -> QIcon:
    reader = QImageReader(str(path))
    reader.setAutoTransform(True)
    full = reader.size()
    if full.isValid():
        reader.setScaledSize(full.scaled(size, Qt.AspectRatioMode.KeepAspectRatio))
    img = reader.read()
    return QIcon(QPixmap.fromImage(img))


class CharactersPage(QWidget):
    def __init__(self, ctl: Controller, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setObjectName("page")
        self.ctl = ctl
        root = QHBoxLayout(self)
        root.setContentsMargins(24, 20, 24, 20)
        root.setSpacing(18)

        left = QVBoxLayout()
        title = QLabel("My Characters")
        title.setObjectName("h1")
        left.addWidget(title)
        left.addWidget(muted(
            "A clear, front-facing photo or picture of one person, from the chest up, at least "
            "1024 pixels. Use only pictures you made or have the rights to."
        ))  # fmt: skip
        self.grid = QListWidget()
        self.grid.setViewMode(QListView.ViewMode.IconMode)
        self.grid.setIconSize(THUMB)
        self.grid.setGridSize(QSize(THUMB.width() + 24, THUMB.height() + 40))
        self.grid.setResizeMode(QListView.ResizeMode.Adjust)
        self.grid.setMovement(QListView.Movement.Static)
        self.grid.setWordWrap(True)
        self.grid.currentItemChanged.connect(lambda *_: self._show_selected())
        self.grid.itemDoubleClicked.connect(lambda _i: self._use())
        left.addWidget(self.grid, 1)
        buttons = QHBoxLayout()
        add = QPushButton("Add a character…")
        add.setObjectName("primary")
        add.clicked.connect(self._add)
        self.use_btn = QPushButton("Use this character")
        self.use_btn.clicked.connect(self._use)
        self.del_btn = QPushButton("Remove")
        self.del_btn.setObjectName("danger")
        self.del_btn.clicked.connect(self._remove)
        buttons.addWidget(add)
        buttons.addWidget(self.use_btn)
        buttons.addStretch(1)
        buttons.addWidget(self.del_btn)
        left.addLayout(buttons)
        root.addLayout(left, 1)

        side = QVBoxLayout()
        self.check_card = Card("Picture check")
        self.check_text = muted("Pick a character to see its check.")
        self.check_card.body.addWidget(self.check_text)
        side.addWidget(self.check_card)

        # Pro: extra photos of the same character (engine/avatar/liveportrait/multi_photo.py)
        self.extras_card = Card("Extra photos (Pro)")
        self.extras_card.body.addWidget(muted(
            "Optional: more photos of the same character with the head turned left or right, "
            "or looking down. When you turn that way, the matching photo is used: the face "
            "looks more natural. Same person, same clothes and light, one face per photo."
        ))  # fmt: skip
        self.extras_list = QListWidget()
        self.extras_list.setViewMode(QListView.ViewMode.IconMode)
        self.extras_list.setIconSize(EXTRA_THUMB)
        self.extras_list.setGridSize(QSize(EXTRA_THUMB.width() + 10, EXTRA_THUMB.height() + 10))
        self.extras_list.setMovement(QListView.Movement.Static)
        self.extras_list.setFixedHeight(EXTRA_THUMB.height() * 2 + 30)
        self.extras_list.currentItemChanged.connect(lambda *_: self._extras_buttons())
        self.extras_card.body.addWidget(self.extras_list)
        row = QHBoxLayout()
        self.add_extra_btn = QPushButton("Add photos…")
        self.add_extra_btn.clicked.connect(self._add_extras)
        self.del_extra_btn = QPushButton("Remove")
        self.del_extra_btn.clicked.connect(self._remove_extra)
        row.addWidget(self.add_extra_btn)
        row.addStretch(1)
        row.addWidget(self.del_extra_btn)
        self.extras_card.body.addLayout(row)
        side.addWidget(self.extras_card)

        bg = Card("Background")
        bg.body.addWidget(muted("Replace what is behind the character."))
        self.bg_group = QButtonGroup(self)
        self.bg_original = QRadioButton("Keep the picture's own background")
        self.bg_color = QRadioButton("Plain colour")
        self.bg_image = QRadioButton("A picture")
        for i, b in enumerate((self.bg_original, self.bg_color, self.bg_image)):
            self.bg_group.addButton(b, i)
            bg.body.addWidget(b)
        self.color_btn = QPushButton("Choose colour…")
        self.color_btn.clicked.connect(self._pick_color)
        bg.body.addWidget(self.color_btn)
        self.bg_pick = QComboBox()
        self.bg_pick.activated.connect(self._bg_picked)
        bg.body.addWidget(self.bg_pick)
        self.add_bg = QPushButton("Add a background picture…")
        self.add_bg.clicked.connect(self._add_background)
        bg.body.addWidget(self.add_bg)
        self.bg_group.idClicked.connect(self._bg_mode)
        side.addWidget(bg)
        side.addStretch(1)
        holder = QWidget()
        holder.setLayout(side)
        holder.setFixedWidth(320)
        root.addWidget(holder)

        ctl.settingsChanged.connect(lambda _p: self._refresh_background())
        self.refresh()

    # --- list --------------------------------------------------------------------------------

    def refresh(self) -> None:
        s = self.ctl.settings
        current = str(s.avatar.character_image) if s.avatar.character_image else None
        self.grid.clear()
        for f in library.characters(s.paths.characters):
            item = QListWidgetItem(thumbnail(f), f.stem)
            item.setData(Qt.ItemDataRole.UserRole, str(f))
            if str(f) == current and s.avatar.renderer == "liveportrait":
                item.setText(f"{f.stem}\n(in use)")
            self.grid.addItem(item)
        if self.grid.count():
            self.grid.setCurrentRow(0)
        else:
            hint = QListWidgetItem('No characters yet.\nPress "Add a character…".')
            hint.setFlags(Qt.ItemFlag.NoItemFlags)
            hint.setSizeHint(QSize(THUMB.width() * 2, 60))
            self.grid.addItem(hint)
        self._show_selected()
        self._refresh_background()

    def _selected(self) -> Path | None:
        item = self.grid.currentItem()
        data = item.data(Qt.ItemDataRole.UserRole) if item else None
        return Path(data) if data else None

    def _show_selected(self) -> None:
        path = self._selected()
        self.use_btn.setEnabled(path is not None)
        self.del_btn.setEnabled(path is not None)
        self._show_extras()
        if path is None:
            self.check_text.setText("Add a character to start.")
            return
        issues = library.load_check(path)
        if issues is None:
            self.check_text.setText("Checking the picture…")
            self._run_check(path)
        else:
            self._show_issues(issues)

    def _run_check(self, path: Path) -> None:
        models = self.ctl.settings.paths.models

        def done(issues: Any) -> None:
            library.save_check(path, issues)
            if self._selected() == path:
                self._show_issues(issues)

        def failed(msg: str, _detail: str) -> None:
            if self._selected() == path:
                self.check_text.setText(f"Could not check the picture: {msg}")

        jobs.run(lambda: tasks.check_character(path, models), done, failed)

    def _show_issues(self, issues: list[dict[str, Any]]) -> None:
        if not issues:
            self.check_text.setText("✔ Looks good.")
            return
        lines = [("✖ " if i.get("blocking") else "• ") + str(i.get("message")) for i in issues]
        if any(i.get("blocking") for i in issues):
            lines.append("\nThis picture can't be used. Try another one.")
        self.check_text.setText("\n".join(lines))

    def _add(self) -> None:
        files, _ = QFileDialog.getOpenFileNames(self, "Add a character", "", IMAGE_FILTER)
        added = None
        for f in files:
            try:
                added = library.add_image(self.ctl.settings.paths.characters, Path(f))
            except (ValueError, OSError) as e:
                QMessageBox.warning(self, "Could not add", str(e))
        if added is not None:
            self.refresh()
            for i in range(self.grid.count()):
                if self.grid.item(i).data(Qt.ItemDataRole.UserRole) == str(added):
                    self.grid.setCurrentRow(i)

    def _use(self) -> None:
        path = self._selected()
        if path is None:
            return
        issues = library.load_check(path) or []
        if any(i.get("blocking") for i in issues):
            QMessageBox.warning(
                self,
                "Can't use this picture",
                "This picture didn't pass the check. Please pick another.",
            )
            return
        extras = [str(p) for p in library.extra_photos(path)]
        if self.ctl.change({"avatar.renderer": "liveportrait", "avatar.character_image": str(path),
                            "avatar.extra_images": extras}):  # fmt: skip
            self.refresh()

    def _remove(self) -> None:
        path = self._selected()
        if path is None:
            return
        answer = QMessageBox.question(
            self, "Remove character",
            f"Remove \"{path.stem}\" from My Characters?\n\nOnly the copy in the app is removed; "
            "your original file is not touched.",
        )  # fmt: skip
        if answer != QMessageBox.StandardButton.Yes:
            return
        s = self.ctl.settings
        if s.avatar.character_image and Path(s.avatar.character_image) == path:
            self.ctl.change({"avatar.renderer": "debug", "avatar.character_image": None,
                             "avatar.extra_images": []})  # fmt: skip
        library.remove_file(s.paths.characters, path)
        self.refresh()

    # --- extra photos (Pro) -------------------------------------------------------------------

    def _show_extras(self) -> None:
        path = self._selected()
        self.extras_list.clear()
        for f in library.extra_photos(path) if path else []:
            item = QListWidgetItem(thumbnail(f, EXTRA_THUMB), "")
            item.setData(Qt.ItemDataRole.UserRole, str(f))
            item.setToolTip(f.name)
            self.extras_list.addItem(item)
        self._extras_buttons()

    def _extras_buttons(self) -> None:
        path = self._selected()
        full = path is not None and len(library.extra_photos(path)) >= library.MAX_EXTRAS
        self.add_extra_btn.setEnabled(path is not None and not full)
        self.del_extra_btn.setEnabled(self.extras_list.currentItem() is not None)

    def _sync_extras(self, path: Path) -> None:
        """If this character is in use, the engine picks up its extra photos."""
        s = self.ctl.settings
        if s.avatar.character_image and Path(s.avatar.character_image) == path:
            self.ctl.change({"avatar.extra_images": [str(p) for p in library.extra_photos(path)]})

    def _add_extras(self) -> None:
        path = self._selected()
        if path is None:
            return
        files, _ = QFileDialog.getOpenFileNames(self, "Add extra photos", "", IMAGE_FILTER)
        models = self.ctl.settings.paths.models
        for f in files:
            try:
                added = library.add_extra(path, Path(f))
            except (ValueError, OSError) as e:
                QMessageBox.warning(self, "Could not add", str(e))
                break
            self._check_extra(path, added, models)
        self._show_extras()
        self._sync_extras(path)

    def _check_extra(self, character: Path, photo: Path, models: Path) -> None:
        """An extra photo needs exactly one face; otherwise it's taken out again."""

        def done(issues: Any) -> None:
            bad = [i for i in issues if i.get("code") in library.EXTRA_BLOCKING]
            if not bad:
                return
            library.remove_extra(character, photo)
            if self._selected() == character:
                self._show_extras()
            self._sync_extras(character)
            QMessageBox.warning(self, "Photo not added",
                                f"{photo.name}: {bad[0].get('message')}")  # fmt: skip

        jobs.run(lambda: tasks.check_character(photo, models), done, lambda *_: None)

    def _remove_extra(self) -> None:
        path = self._selected()
        item = self.extras_list.currentItem()
        if path is None or item is None:
            return
        library.remove_extra(path, Path(item.data(Qt.ItemDataRole.UserRole)))
        self._show_extras()
        self._sync_extras(path)

    # --- background ------------------------------------------------------------------------

    def _refresh_background(self) -> None:
        s = self.ctl.settings
        mode = s.avatar.background
        {"original": self.bg_original, "color": self.bg_color, "image": self.bg_image}[
            mode
        ].setChecked(True)
        self.color_btn.setText(f"Colour: {s.avatar.background_color}")
        self.color_btn.setStyleSheet(f"border-left: 14px solid {s.avatar.background_color};")
        self.color_btn.setVisible(mode == "color")
        self.bg_pick.clear()
        for f in library.backgrounds(s.paths.backgrounds):
            self.bg_pick.addItem(f.stem, str(f))
        cur = s.output.background_path
        if cur is not None:
            idx = self.bg_pick.findData(str(cur))
            if idx >= 0:
                self.bg_pick.setCurrentIndex(idx)
        self.bg_pick.setVisible(mode == "image" and self.bg_pick.count() > 0)
        self.add_bg.setVisible(mode == "image")

    def _bg_mode(self, i: int) -> None:
        mode = ("original", "color", "image")[i]
        values: dict[str, Any] = {"avatar.background": mode}
        if mode == "image":
            if self.bg_pick.count() == 0:
                if not self._add_background():
                    self._refresh_background()
                return
            if self.ctl.settings.output.background_path is None:
                values["output.background_path"] = self.bg_pick.itemData(0)
        self.ctl.change(values)

    def _pick_color(self) -> None:
        c = QColorDialog.getColor(QColor(self.ctl.settings.avatar.background_color), self,
                                  "Background colour")  # fmt: skip
        if c.isValid():
            self.ctl.change({"avatar.background_color": c.name()})

    def _bg_picked(self, i: int) -> None:
        self.ctl.change({"output.background_path": self.bg_pick.itemData(i)})

    def _add_background(self) -> bool:
        f, _ = QFileDialog.getOpenFileName(self, "Add a background picture", "", IMAGE_FILTER)
        if not f:
            return False
        try:
            dst = library.add_image(self.ctl.settings.paths.backgrounds, Path(f))
        except (ValueError, OSError) as e:
            QMessageBox.warning(self, "Could not add", str(e))
            return False
        self.ctl.change({"avatar.background": "image", "output.background_path": str(dst)})
        return True
