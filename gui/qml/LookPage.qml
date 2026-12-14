// SPDX-License-Identifier: MIT-0
// Look: effects on/off, the look (preset: choose / save / import), then every
// available effect with its switch and settings. A look is just a saved set of
// these switches and values: any change shows "modified" until it is saved.
// The selected effect's settings open in a full-width pane at the bottom
// (EffectSettings.qml, own scroll area); the divider can be dragged.
import QtQuick
import QtQuick.Controls
import QtQuick.Dialogs
import QtQuick.Layouts

Item {
    id: look
    property string selected: ""    // effect whose settings are in the bottom pane
    // Why AI depth is greyed out: the NVIDIA-only rule, or the real reason on an NVIDIA GPU.
    readonly property string aiDepthWhy: rk.gpu.vendor === "nvidia" && (rk.gpu.aiDepthReason || "") !== ""
                                         ? rk.gpu.aiDepthReason
                                         : "NVIDIA GPU required for now (Vulkan backend in progress)"
    readonly property var selectedInfo: {
        if (selected === "") return ({})
        for (const e of rk.enabledEffects) if (e.name === selected) return e
        for (const g of rk.effectGroups) for (const e of g.effects) if (e.name === selected) return e
        return ({ name: selected })
    }
    function select(name) { selected = (selected === name ? "" : name) }
    // keep the selected row visible in the (now shorter) effect list
    function revealRow(item) {
        const fl = sv.contentItem
        const p = item.mapToItem(fl.contentItem, 0, 0)
        if (p.y < fl.contentY) fl.contentY = Math.max(0, p.y - Theme.s2)
        else if (p.y + item.height > fl.contentY + fl.height)
            fl.contentY = Math.max(0, p.y + item.height - fl.height + Theme.s2)
    }
    // tests (--effect, --check-text)
    function showSettings(name, openAll) {
        selected = name
        if (openAll) settingsPane.openAll()
    }
    function allEffectNames() {
        const out = []
        for (const g of rk.effectGroups) for (const e of g.effects) if (e.hasParams && out.indexOf(e.name) < 0) out.push(e.name)
        return out
    }
    function openAllGroups() {
        const o = {}
        for (const g of rk.effectGroups) o[g.title] = true
        openGroups = o
    }
    property var openGroups: ({})   // collapsed by default: tools, ReShade
    readonly property var cur: { rk.presets; return rk.presetInfo(rk.currentPreset) }
    // Enabled effects the game's hints mark off / off unless (rk.gameHints).
    readonly property var conflicts: {
        const h = rk.gameHints.effects || {}
        return rk.enabledEffects.filter(e => h[e.name] !== undefined && h[e.name].rec !== "on")
    }

    function openPicker() { openGroup("ReShade effects", true); rk.listReshadeEffects() }
    function openSave() { saveDialog.open() }
    function expandFirst() {
        for (const e of rk.enabledEffects)
            if (e.hasParams) { selected = e.name; return }
    }
    function openGroup(t, on) { const o = Object.assign({}, openGroups); o[t] = on; openGroups = o }
    function groupOpen(g) {
        if (openGroups[g.title] !== undefined) return openGroups[g.title]
        if (!g.tools && !g.reshade) return true
        return g.effects.some(e => e.active)
    }

    FileDialog {
        id: importDialog
        title: "Import a ReShade preset"
        nameFilters: ["ReShade presets (*.ini *.txt)", "All files (*)"]
        onAccepted: rk.importReshade(selectedFile.toString())
    }

    // Save: overwrite the current look or save as a new one.
    Dialog {
        id: saveDialog
        title: "Save this look"
        modal: true
        parent: Overlay.overlay
        anchors.centerIn: parent
        width: Math.min(parent ? parent.width - 2 * Theme.s6 : 420, 440)
        property bool asNew: rk.currentPreset === ""
        readonly property bool shipped: look.cur.shipped === true
        onOpened: {
            asNew = rk.currentPreset === ""
            nameField.text = rk.currentPreset !== "" ? rk.currentPreset + " custom" : ""
        }
        footer: DialogButtonBox {
            Button {
                text: saveDialog.asNew ? "Save as new" : "Overwrite"
                highlighted: true
                enabled: !saveDialog.asNew || nameField.text.trim() !== ""
                DialogButtonBox.buttonRole: DialogButtonBox.AcceptRole
            }
            Button { text: "Cancel"; DialogButtonBox.buttonRole: DialogButtonBox.RejectRole }
        }
        onAccepted: rk.savePreset(asNew ? nameField.text : rk.currentPreset)
        ColumnLayout {
            anchors.fill: parent
            spacing: Theme.s2
            RadioButton {
                visible: rk.currentPreset !== ""
                checked: !saveDialog.asNew
                text: "Overwrite “" + rk.currentPreset + "”"
                onClicked: saveDialog.asNew = false
            }
            Label {
                visible: rk.currentPreset !== "" && saveDialog.shipped
                Layout.fillWidth: true
                Layout.leftMargin: 32
                wrapMode: Text.WordWrap
                color: Theme.subtext
                font.pointSize: Theme.fCaption
                text: "“" + rk.currentPreset + "” ships with refrakt: your version is saved as your own copy under the same name. "
                      + "“Reset to default” brings the shipped one back."
            }
            RadioButton {
                checked: saveDialog.asNew
                text: "Save as new…"
                onClicked: { saveDialog.asNew = true; nameField.forceActiveFocus(); nameField.selectAll() }
            }
            TextField {
                id: nameField
                Layout.fillWidth: true
                Layout.leftMargin: 32
                enabled: saveDialog.asNew
                placeholderText: "Name of the new look"
                onAccepted: if (text.trim() !== "") saveDialog.accept()
                Accessible.name: "Name of the new look"
            }
        }
    }
    Dialog {
        id: deleteDialog
        title: "Delete “" + rk.currentPreset + "”?"
        modal: true
        parent: Overlay.overlay
        anchors.centerIn: parent
        standardButtons: Dialog.Yes | Dialog.No
        onAccepted: rk.deletePreset(rk.currentPreset)
        Label { text: "The effects stay as they are; only the saved look is removed."; wrapMode: Text.WordWrap }
    }

    SplitView {
        id: split
        anchors.fill: parent
        orientation: Qt.Vertical
        handle: Rectangle {
            objectName: "settingsSplitHandle"
            implicitHeight: 9
            color: SplitHandle.pressed ? Theme.accentSoft : SplitHandle.hovered ? Theme.cardHover : Theme.window
            Rectangle {
                anchors.centerIn: parent
                width: 48; height: 3; radius: 1.5
                color: parent.SplitHandle.hovered || parent.SplitHandle.pressed ? Theme.accent : Theme.faint
            }
        }

    ScrollView {
        id: sv
        objectName: "effectListScroll"
        SplitView.fillHeight: true
        SplitView.minimumHeight: 120
        contentWidth: availableWidth
        clip: true

        ColumnLayout {
            width: sv.availableWidth
            spacing: Theme.s3

            // ---- on/off ------------------------------------------------------------
            Rectangle {
                Layout.fillWidth: true
                Layout.margins: Theme.s4
                Layout.bottomMargin: 0
                radius: Theme.radius
                color: rk.enabled ? Theme.soft(Theme.ok) : Theme.soft(Theme.warn)
                border.color: rk.enabled ? Theme.ok : Theme.warn
                implicitHeight: onRow.implicitHeight + 2 * Theme.s3
                RowLayout {
                    id: onRow
                    anchors.fill: parent
                    anchors.margins: Theme.s3
                    spacing: Theme.s3
                    ColumnLayout {
                        Layout.fillWidth: true
                        spacing: 0
                        Label {
                            text: rk.enabled ? "Effects are ON" : "Effects are OFF"
                            font.pointSize: Theme.fTitle
                            font.bold: true
                            color: rk.enabled ? Theme.ok : Theme.warn
                        }
                        Label {
                            Layout.fillWidth: true
                            wrapMode: Text.WordWrap
                            color: Theme.subtext
                            font.pointSize: Theme.fCaption
                            text: rk.enabled ? "The game is shown with the look below."
                                             : "The game picture is unchanged. Choosing a look turns effects on again."
                        }
                    }
                    Switch {
                        checked: rk.enabled
                        onToggled: rk.enabled = checked
                        Accessible.name: "Effects on"
                    }
                }
            }

            // ---- depth / motion inputs: by mode ----------------------------------
            // Overlay (and idle): the estimated inputs, with their switches.
            // Inject: the game's own depth and motion; no estimate switches, only
            // a note (and the one switch that helps) when the game lacks one.
            Flow {
                objectName: "estimatedInputs"
                visible: rk.settingVisible("ai_depth") || rk.settingVisible("estimated_motion")
                Layout.fillWidth: true
                Layout.leftMargin: Theme.s4
                Layout.rightMargin: Theme.s4
                spacing: Theme.s4
                Switch {
                    objectName: "aiDepthSwitch"
                    visible: rk.settingVisible("ai_depth")
                    // greyed out (not hidden) where AI depth can't run (no NVIDIA GPU for now)
                    enabled: rk.gpu.aiDepth !== false
                    text: rk.panelMode === "" ? "AI depth (Overlay mode)" : "AI depth (estimated)"
                    checked: rk.aiDepth && enabled
                    onToggled: rk.aiDepth = checked
                    ToolTip.visible: aiHover.hovered
                    ToolTip.text: enabled
                        ? "Depth guessed by refrakt's AI model for shadows, haze and GI in Overlay mode. Off: no depth requests; "
                          + "effects that need depth are skipped. Inject mode uses the game's own depth instead."
                        : "AI depth unavailable: " + look.aiDepthWhy
                    HoverHandler { id: aiHover }
                }
                Switch {
                    objectName: "motionSwitch"
                    visible: rk.settingVisible("estimated_motion")
                    text: rk.panelMode === "" ? "Estimated motion (Overlay mode)" : "Motion vectors (estimated)"
                    checked: rk.motionVectors
                    onToggled: rk.motionVectors = checked
                    ToolTip.visible: hovered
                    ToolTip.text: "Motion estimated from the picture (optical flow) for TAA, stabiliser and smoothing. "
                                  + "Off: no motion estimation; effects that need it are skipped."
                }
            }
            InlineMessage {
                objectName: "aiDepthUnavailableNote"
                visible: rk.settingVisible("ai_depth") && rk.gpu.aiDepth === false
                Layout.leftMargin: Theme.s4
                Layout.rightMargin: Theme.s4
                kind: "info"
                title: "AI depth unavailable on this GPU"
                text: look.aiDepthWhy + ". Effects that need depth (shadows, haze, focus, GI) are greyed out in Overlay mode; "
                      + "Inject mode uses the game's own depth and keeps them."
            }
            InlineMessage {
                objectName: "overlayDepthNote"
                visible: rk.panelMode === "overlay" && !rk.aiDepth && rk.lookNeedsDepth && rk.gpu.aiDepth !== false
                Layout.leftMargin: Theme.s4
                Layout.rightMargin: Theme.s4
                kind: "warn"
                text: "This look has depth effects (shadows, haze, focus). They are skipped while AI depth is off."
            }
            InlineMessage {
                objectName: "overlayMotionNote"
                visible: rk.panelMode === "overlay" && !rk.motionVectors && rk.lookNeedsMotion
                Layout.leftMargin: Theme.s4
                Layout.rightMargin: Theme.s4
                kind: "warn"
                text: "This look has motion effects (TAA, smoothing). They are skipped while estimated motion is off."
            }

            ColumnLayout {
                objectName: "gameInputs"
                visible: rk.settingVisible("engine_depth") && rk.panelMode === "inject"
                Layout.fillWidth: true
                Layout.leftMargin: Theme.s4
                Layout.rightMargin: Theme.s4
                spacing: Theme.s2
                Flow {
                    Layout.fillWidth: true
                    spacing: Theme.s2
                    Chip {
                        text: "Depth: " + (rk.live ? rk.depthSource : "from the game")
                        tint: rk.depthOk ? Theme.ok : Theme.warn
                    }
                    Chip {
                        text: "Motion: " + (rk.live ? rk.motionSource : "from the game when it has it")
                        tint: rk.motionOk ? Theme.ok : Theme.warn
                    }
                }
                // Engine depth missing (copy point found nothing usable): the AI model
                // may stand in, clearly labelled; never instead of working engine depth.
                InlineMessage {
                    objectName: "engineDepthNote"
                    readonly property string src: rk.depthSourceKey
                    visible: rk.live && rk.lookNeedsDepth && src !== "" && src !== "engine"
                    Layout.fillWidth: true
                    kind: "warn"
                    title: src === "none" ? "The game's depth isn't available here" : "Using AI depth as a fallback"
                    text: src === "none"
                          ? (rk.aiDepth && rk.gpu.aiDepth !== false
                             ? "Depth effects wait; AI depth stands in if the game's depth stays missing."
                             : "Depth effects are skipped until the game's depth is found."
                               + (rk.gpu.aiDepth === false ? " (AI fallback: " + look.aiDepthWhy + ")" : ""))
                          : "refrakt found no usable depth in this game, so the AI model stands in (softer edges). "
                            + "It switches back to the game's depth as soon as it appears."
                    Switch {
                        objectName: "aiFallbackSwitch"
                        text: "AI depth fallback"
                        enabled: rk.gpu.aiDepth !== false
                        checked: rk.aiDepth && enabled
                        onToggled: rk.aiDepth = checked
                        ToolTip.visible: fbHover.hovered && !enabled
                        ToolTip.text: "AI depth unavailable: " + look.aiDepthWhy
                        HoverHandler { id: fbHover }
                    }
                }
                InlineMessage {
                    objectName: "engineMotionNote"
                    visible: rk.live && rk.lookNeedsMotion && !rk.motionUsable
                    Layout.fillWidth: true
                    kind: "warn"
                    text: "This game gives no motion vectors, so motion effects (TAA, smoothing) need motion estimated from the picture."
                    Button {
                        text: "Estimate motion"
                        onClicked: rk.motionVectors = true
                    }
                }
            }

            // ---- look (preset) -------------------------------------------------------
            Card {
                Layout.fillWidth: true
                Layout.leftMargin: Theme.s4
                Layout.rightMargin: Theme.s4
                RowLayout {
                    Layout.fillWidth: true
                    Label { text: "Look"; font.pointSize: Theme.fTitle; font.bold: true; Layout.fillWidth: true }
                    Chip { visible: rk.presetModified; text: "modified"; tint: Theme.warn; strong: true }
                    Chip { visible: look.cur.user === true && look.cur.shipped === true && !rk.presetModified; text: "your version"; tint: Theme.accent }
                }
                PresetPicker {
                    Layout.fillWidth: true
                    current: rk.currentPreset
                    onPicked: (name) => rk.applyPreset(name)
                }
                Flow {
                    Layout.fillWidth: true
                    spacing: Theme.s2
                    Button {
                        text: rk.presetModified ? "Save…" : "Save as…"
                        icon.name: "document-save"
                        highlighted: rk.presetModified
                        onClicked: saveDialog.open()
                    }
                    Button {
                        text: "Reset to default"
                        icon.name: "edit-undo"
                        visible: look.cur.user === true && look.cur.shipped === true
                        onClicked: rk.resetPresetToDefault(rk.currentPreset)
                        ToolTip.visible: hovered
                        ToolTip.text: "Drop your copy and go back to the look shipped with refrakt"
                    }
                    Button {
                        text: "Discard changes"
                        flat: true
                        visible: rk.presetModified
                        onClicked: rk.applyPreset(rk.currentPreset)
                    }
                    Button {
                        text: "Delete"
                        icon.name: "edit-delete"
                        flat: true
                        visible: look.cur.user === true && look.cur.shipped !== true
                        onClicked: deleteDialog.open()
                    }
                    Button { text: "Import ReShade preset…"; icon.name: "document-import"; flat: true; onClicked: importDialog.open() }
                }
            }

            // ---- per-game hints (data/game_hints.json) -------------------------------------
            InlineMessage {
                objectName: "gameHints"
                visible: rk.gameHints.name !== undefined
                Layout.leftMargin: Theme.s4
                Layout.rightMargin: Theme.s4
                kind: look.conflicts.length > 0 ? "warn" : "info"
                title: "Hints for " + (rk.gameHints.name || "")
                       + (rk.gameHints.engine ? " · " + rk.gameHints.engine : "")
                       + (rk.gameHints.live ? "" : " (last opened in Play)")
                text: (look.conflicts.length > 0
                       ? look.conflicts.length + (look.conflicts.length === 1 ? " effect doubles" : " effects double")
                         + " something the game already does: " + look.conflicts.map(e => e.title).join(", ") + "."
                       : "Nothing in this look doubles the game's own effects.")
                      + (rk.gameHints.unverified || rk.gameHints.fromEngine
                         ? " Some hints are unverified or engine defaults." : "")
                Button {
                    objectName: "applyHintsButton"
                    visible: look.conflicts.length > 0
                    text: "Recommended for this game"
                    highlighted: true
                    onClicked: rk.applyGameHints()
                    ToolTip.visible: hovered
                    ToolTip.text: "Switch off " + look.conflicts.map(e => e.title).join(", ")
                                  + ". If you turn the game's own version off in its settings, you can switch refrakt's back on."
                }
            }

            Repeater {
                model: rk.chainWarnings
                delegate: InlineMessage {
                    required property string modelData
                    Layout.leftMargin: Theme.s4
                    Layout.rightMargin: Theme.s4
                    kind: "warn"
                    text: modelData
                }
            }

            // ---- enabled (the look, in run order) ------------------------------------
            RowLayout {
                Layout.fillWidth: true
                Layout.leftMargin: Theme.s4
                Layout.rightMargin: Theme.s4
                Layout.topMargin: Theme.s2
                ColumnLayout {
                    Layout.fillWidth: true
                    spacing: 0
                    RowLayout {
                        spacing: Theme.s2
                        Label { text: "Enabled"; font.pointSize: Theme.fTitle; font.bold: true }
                        Chip { text: rk.enabledEffects.length + (rk.enabledEffects.length === 1 ? " effect" : " effects"); tint: Theme.ok }
                        Chip {
                            visible: rk.enabledCostText !== ""
                            text: "GPU " + rk.enabledCostText
                            tint: Theme.subtext
                            ToolTip.visible: costTipMa.containsMouse
                            ToolTip.text: "Sum of the measured GPU time of the effects (while a game runs)"
                            MouseArea { id: costTipMa; anchors.fill: parent; hoverEnabled: true }
                        }
                    }
                    Label {
                        Layout.fillWidth: true
                        wrapMode: Text.WordWrap
                        color: Theme.subtext
                        font.pointSize: Theme.fCaption
                        text: rk.manualOrder ? "In the order they run (your order): ↑ ↓ to move, × to remove."
                                             : "In the order they run (sorted automatically). × removes an effect."
                    }
                }
                Button {
                    flat: true
                    text: rk.manualOrder ? "Sort automatically" : "Set my own order"
                    onClicked: rk.setManualOrder(!rk.manualOrder)
                }
            }
            Repeater {
                model: rk.enabledEffects
                delegate: EffectRow {
                    required property var modelData
                    required property int index
                    Layout.fillWidth: true
                    Layout.leftMargin: Theme.s4
                    Layout.rightMargin: Theme.s4
                    effect: modelData
                    removable: true
                    movable: rk.manualOrder
                    canUp: index > 0
                    canDown: index < rk.enabledEffects.length - 1
                    expanded: look.selected === modelData.name
                    reveal: look.revealRow
                    onToggleExpand: look.select(modelData.name)
                }
            }
            Label {
                visible: rk.enabledEffects.length === 0
                Layout.fillWidth: true
                Layout.leftMargin: Theme.s4
                Layout.rightMargin: Theme.s4
                wrapMode: Text.WordWrap
                color: Theme.subtext
                text: "No effect is on. Pick a look above or switch effects on below."
            }

            // ---- all effects -------------------------------------------------------------
            ColumnLayout {
                Layout.fillWidth: true
                Layout.leftMargin: Theme.s4
                Layout.rightMargin: Theme.s4
                Layout.topMargin: Theme.s4
                spacing: 0
                Label { text: "All effects"; font.pointSize: Theme.fTitle; font.bold: true }
                Label {
                    Layout.fillWidth: true
                    wrapMode: Text.WordWrap
                    color: Theme.subtext
                    font.pointSize: Theme.fCaption
                    text: "Switch an effect on to add it to Enabled; ⚙ shows its settings at the bottom."
                }
            }

            Repeater {
                model: rk.effectGroups
                delegate: ColumnLayout {
                    id: grp
                    required property var modelData
                    readonly property bool open: look.groupOpen(modelData)
                    readonly property int onCount: modelData.effects.filter(e => e.active).length
                    Layout.fillWidth: true
                    Layout.leftMargin: Theme.s4
                    Layout.rightMargin: Theme.s4
                    spacing: Theme.s1
                    ItemDelegate {
                        Layout.fillWidth: true
                        leftPadding: 0
                        onClicked: {
                            look.openGroup(grp.modelData.title, !grp.open)
                            if (grp.modelData.reshade && !grp.open) rk.listReshadeEffects()
                        }
                        contentItem: RowLayout {
                            spacing: Theme.s2
                            Label { text: grp.open ? "▾" : "▸"; color: Theme.subtext }
                            Label {
                                text: grp.modelData.title.toUpperCase()
                                font.pointSize: Theme.fCaption
                                font.bold: true
                                font.letterSpacing: 1
                                color: Theme.subtext
                                Layout.fillWidth: true
                            }
                            Label {
                                text: grp.onCount > 0 ? grp.onCount + " on" : ""
                                color: Theme.ok
                                font.pointSize: Theme.fCaption
                            }
                        }
                    }
                    Label {
                        visible: grp.open && grp.modelData.reshade
                        Layout.fillWidth: true
                        wrapMode: Text.WordWrap
                        color: Theme.subtext
                        font.pointSize: Theme.fCaption
                        text: (rk.reshadeListed ? "" : "Loading the installed ReShade shaders… ")
                              + (rk.panelMode === "inject" ? "ReShade effects run inside the game."
                                 : "In Overlay mode ReShade effects need refrakt's gamescope build (refrakt gamescope update); "
                                   + "with stock gamescope they are skipped.")
                    }
                    Repeater {
                        model: grp.open ? grp.modelData.effects : []
                        delegate: EffectRow {
                            required property var modelData
                            Layout.fillWidth: true
                            effect: modelData
                            expanded: look.selected === modelData.name
                            reveal: modelData.active ? null : look.revealRow
                            onToggleExpand: look.select(modelData.name)
                        }
                    }
                }
            }
            Item { Layout.preferredHeight: Theme.s6 }
        }
    }

    EffectSettings {
        id: settingsPane
        objectName: "settingsPane"
        effect: look.selected
        info: look.selectedInfo
        // most of the page once an effect is picked; a slim hint otherwise
        SplitView.preferredHeight: look.selected === "" ? 110 : Math.round(look.height * 0.6)
        SplitView.minimumHeight: 72
        onCloseRequested: look.selected = ""
    }
    }
}
