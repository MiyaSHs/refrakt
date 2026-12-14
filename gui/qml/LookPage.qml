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
    // Why AI depth is greyed out (`refrakt gpu --json` reason: no GPU route, or only the slow Vulkan path).
    readonly property string aiDepthWhy: (rk.gpu.aiDepthReason || "") !== ""
                                         ? rk.gpu.aiDepthReason
                                         : "needs a Vulkan 1.3 GPU with fp16 compute (or NVIDIA with CUDA)"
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
    // Optional heavy parts of a look ([preset] optional): non-blocking popup,
    // opened after choosing such a look (unless "Don't ask again") or by Options….
    function openOptions(name) {
        optionsPopup.preset = name
        optionsPopup.rows = rk.presetOptions(name)
        dontAsk.checked = !rk.presetAsk(name)
        if (optionsPopup.rows.length > 0) optionsPopup.open()
    }
    property bool quietApply: false   // Discard changes: no popup
    Connections {
        target: rk
        function onPresetOptionsRequested(name) { if (!look.quietApply) look.openOptions(name) }
    }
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

    // Save: always asks for a name. Built-in looks are read-only (refused,
    // Save off); the name of one of your own looks replaces it.
    Dialog {
        id: saveDialog
        title: "Save this look"
        modal: true
        parent: Overlay.overlay
        anchors.centerIn: parent
        width: Math.min(parent ? parent.width - 2 * Theme.s6 : 420, 440)
        readonly property var check: rk.checkSaveName(nameField.text)
        onOpened: {
            nameField.text = rk.defaultSaveName()
            nameField.forceActiveFocus()
            nameField.selectAll()
        }
        footer: DialogButtonBox {
            Button {
                objectName: "saveLookButton"
                text: saveDialog.check.overwrite ? "Replace" : "Save"
                highlighted: true
                enabled: saveDialog.check.ok === true
                DialogButtonBox.buttonRole: DialogButtonBox.AcceptRole
            }
            Button { text: "Cancel"; DialogButtonBox.buttonRole: DialogButtonBox.RejectRole }
        }
        onAccepted: rk.savePreset(nameField.text)
        ColumnLayout {
            anchors.fill: parent
            spacing: Theme.s2
            TextField {
                id: nameField
                objectName: "saveLookName"
                Layout.fillWidth: true
                placeholderText: "Name of the look"
                onAccepted: if (saveDialog.check.ok === true) saveDialog.accept()
                Accessible.name: "Name of the look"
            }
            Label {
                objectName: "saveLookNote"
                visible: text !== ""
                Layout.fillWidth: true
                wrapMode: Text.WordWrap
                color: saveDialog.check.ok === true ? Theme.subtext : Theme.warn
                font.pointSize: Theme.fCaption
                text: saveDialog.check.message || ""
            }
        }
    }
    Popup {
        id: optionsPopup
        property string preset: ""
        property var rows: []
        modal: false
        focus: true
        closePolicy: Popup.CloseOnEscape
        parent: Overlay.overlay
        x: Math.round((parent.width - width) / 2)
        y: Theme.s6 * 3
        width: Math.min(parent ? parent.width - 2 * Theme.s4 : 440, 460)
        padding: Theme.s4
        background: Rectangle {
            color: Theme.card
            radius: 8
            border.color: Qt.rgba(Theme.subtext.r, Theme.subtext.g, Theme.subtext.b, 0.35)
        }
        function apply() {
            const on = []
            for (let i = 0; i < optRepeater.count; ++i) {
                const cb = optRepeater.itemAt(i)
                if (cb && cb.checked) on.push(rows[i].id)
            }
            rk.setPresetOptions(preset, on, dontAsk.checked)
        }
        ColumnLayout {
            objectName: "presetOptionsPopup"
            anchors.left: parent.left
            anchors.right: parent.right
            spacing: Theme.s2
            Label {
                text: optionsPopup.preset + ": optional parts"
                font.bold: true
                font.pointSize: Theme.fTitle
                Layout.fillWidth: true
                elide: Text.ElideRight
            }
            Label {
                text: "Heavier extras of this look. They cost frame time; switch on what your GPU has room for."
                color: Theme.subtext
                font.pointSize: Theme.fCaption
                wrapMode: Text.WordWrap
                Layout.fillWidth: true
            }
            Repeater {
                id: optRepeater
                model: optionsPopup.rows
                delegate: ColumnLayout {
                    id: optRow
                    required property var modelData
                    property alias checked: optBox.checked
                    Layout.fillWidth: true
                    spacing: 0
                    CheckBox {
                        id: optBox
                        objectName: "presetOption_" + optRow.modelData.id
                        Layout.fillWidth: true
                        enabled: optRow.modelData.available
                        checked: optRow.modelData.enabled && optRow.modelData.available
                        text: optRow.modelData.label + " (HEAVY" +
                              (optRow.modelData.cost !== "" ? ", " + optRow.modelData.cost : "") + ")"
                        onToggled: optionsPopup.apply()
                        Accessible.description: optRow.modelData.reason
                    }
                    Label {
                        visible: !optRow.modelData.available
                        text: optRow.modelData.reason
                        color: Theme.warn
                        font.pointSize: Theme.fCaption
                        leftPadding: optBox.indicator ? optBox.indicator.width + optBox.spacing + optBox.leftPadding : Theme.s6
                        wrapMode: Text.WordWrap
                        Layout.fillWidth: true
                    }
                }
            }
            CheckBox {
                id: dontAsk
                objectName: "presetOptionsDontAsk"
                Layout.fillWidth: true
                text: "Don't ask again for " + optionsPopup.preset
                onToggled: optionsPopup.apply()
            }
            RowLayout {
                Layout.fillWidth: true
                Label {
                    text: "Change later with Options… next to the look."
                    color: Theme.subtext
                    font.pointSize: Theme.fCaption
                    wrapMode: Text.WordWrap
                    Layout.fillWidth: true
                }
                Button { text: "Done"; highlighted: true; onClicked: optionsPopup.close() }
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
                title: rk.gpu.aiDepthSlow === true ? "AI depth available (slow) on this GPU" : "AI depth unavailable on this GPU"
                text: (rk.gpu.aiDepthSlow === true ? rk.gpu.aiDepthNote : look.aiDepthWhy + ".")
                      + " Effects that need depth (shadows, haze, focus, GI) are greyed out in Overlay mode; "
                      + "Inject mode uses the game's own depth and keeps them."
            }
            InlineMessage {
                objectName: "aiDepthVulkanNote"
                // AMD / Intel: AI depth runs on refraktd's Vulkan backend, untested on that hardware
                visible: rk.settingVisible("ai_depth") && rk.gpu.aiDepth === true && rk.gpu.aiDepthExperimental === true
                Layout.leftMargin: Theme.s4
                Layout.rightMargin: Theme.s4
                kind: "info"
                text: rk.gpu.aiDepthNote || ""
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
                        text: "Save…"
                        icon.name: "document-save"
                        highlighted: rk.presetModified
                        onClicked: saveDialog.open()
                    }
                    Button {
                        text: "Discard changes"
                        flat: true
                        visible: rk.presetModified
                        onClicked: { look.quietApply = true; rk.applyPreset(rk.currentPreset); look.quietApply = false }
                    }
                    Button {
                        objectName: "presetOptionsButton"
                        text: "Options…"
                        icon.name: "configure"
                        flat: true
                        visible: { rk.presets; rk.gpu; return rk.presetOptions(rk.currentPreset).length > 0 }
                        onClicked: look.openOptions(rk.currentPreset)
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

            // look problems that belong to no row (catalog errors); order warnings
            // ("X should run after Y") are shown on the row they are about
            Repeater {
                model: orderList.otherWarnings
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
                        text: (rk.manualOrder ? "In the order they run (your order). "
                                              : "In the order they run (sorted automatically). ")
                              + "Drag ≡ (or press and hold a row) to move, Alt+↑/↓ with the keyboard; × removes."
                    }
                }
                Button {
                    flat: true
                    text: rk.manualOrder ? "Sort automatically" : "Set my own order"
                    onClicked: { orderList.autoSwitched = false; rk.setManualOrder(!rk.manualOrder) }
                }
            }
            // A drag in auto order switched to your own order: say so, one click undoes it.
            InlineMessage {
                objectName: "customOrderNote"
                visible: orderList.autoSwitched && rk.manualOrder
                Layout.leftMargin: Theme.s4
                Layout.rightMargin: Theme.s4
                kind: "info"
                text: "Custom order: automatic sorting is off for this look."
                Button {
                    objectName: "customOrderUndo"
                    text: "Sort automatically"
                    onClicked: { orderList.autoSwitched = false; rk.setManualOrder(false) }
                }
                Button {
                    text: "Keep"
                    flat: true
                    onClicked: orderList.autoSwitched = false
                }
            }
            // Drag & drop: the row follows the pointer, the others slide out of the
            // way, the gap is the drop indicator; one config write on the drop
            // (rk.moveTo). A local ListModel mirrors rk.enabledEffects so moves
            // animate and rows (and keyboard focus) survive a reorder.
            ListView {
                id: orderList
                objectName: "orderList"
                Layout.fillWidth: true
                Layout.leftMargin: Theme.s4
                Layout.rightMargin: Theme.s4
                Layout.preferredHeight: contentHeight
                visible: count > 0
                interactive: false
                spacing: Theme.s3
                cacheBuffer: 100000   // every row exists: heights for the drop math, text checks
                model: ListModel { id: orderModel }

                property string dragName: ""        // row being dragged ("" = none)
                property int dragFrom: -1
                property real grabDy: 0             // pointer offset inside the lifted row
                property real dragY: 0              // lifted row's top (list coordinates)
                property point dragScene: Qt.point(0, 0)
                property bool settling: false       // drop animation running
                property bool autoSwitched: false   // a move switched auto order off
                property var notes: ({})            // name -> [order warnings]
                property var otherWarnings: []
                readonly property var byName: {
                    const o = {}
                    for (const e of rk.enabledEffects) o[e.name] = e
                    return o
                }

                function names() {
                    const out = []
                    for (let i = 0; i < orderModel.count; ++i) out.push(orderModel.get(i).name)
                    return out
                }
                function indexOfName(n) {
                    for (let i = 0; i < orderModel.count; ++i) if (orderModel.get(i).name === n) return i
                    return -1
                }
                function refreshNotes() {
                    const w = rk.orderWarnings(names())
                    notes = w.rows
                    otherWarnings = w.other
                }
                // follow rk.enabledEffects with moves/inserts/removes (no reset)
                function sync() {
                    if (dragName !== "") return
                    const want = rk.enabledEffects.map(e => e.name)
                    for (let i = 0; i < want.length; ++i) {
                        let j = -1
                        for (let k = i; k < orderModel.count; ++k)
                            if (orderModel.get(k).name === want[i]) { j = k; break }
                        if (j < 0) orderModel.insert(i, { name: want[i] })
                        else if (j !== i) orderModel.move(j, i, 1)
                    }
                    if (orderModel.count > want.length) orderModel.remove(want.length, orderModel.count - want.length)
                    refreshNotes()
                }
                Component.onCompleted: sync()
                Connections {
                    target: rk
                    function onEffectsChanged() { orderList.sync() }
                    function onConfigChanged() { if (orderList.dragName === "") orderList.refreshNotes() }
                }

                // layout top of row i (not the animated position: no jitter while rows slide)
                function slotTop(i) {
                    let y = 0
                    for (let k = 0; k < i; ++k) {
                        const it = itemAtIndex(k)
                        y += (it ? it.height : 0) + spacing
                    }
                    return y
                }
                function commitMove(n, to) {
                    const wasAuto = !rk.manualOrder
                    if (rk.moveTo(n, to) && wasAuto) autoSwitched = true
                }
                function begin(n, sx, sy) {
                    if (dragName !== "" || settling) return
                    const i = indexOfName(n)
                    if (i < 0) return
                    const p = contentItem.mapFromItem(null, sx, sy)
                    dragFrom = i
                    grabDy = p.y - slotTop(i)
                    dragScene = Qt.point(sx, sy)
                    dragY = slotTop(i)
                    dragName = n
                }
                function drag(sx, sy) {
                    if (dragName === "" || settling) return
                    dragScene = Qt.point(sx, sy)
                    follow()
                }
                // lifted row under the pointer; swap with a neighbour once its middle is passed
                function follow() {
                    const p = contentItem.mapFromItem(null, dragScene.x, dragScene.y)
                    const cur = indexOfName(dragName)
                    const me = itemAtIndex(cur)
                    if (!me) return
                    dragY = Math.max(-me.height / 2, Math.min(p.y - grabDy, contentHeight - me.height / 2))
                    const top = dragY, bottom = dragY + me.height
                    let to = cur
                    for (let k = cur - 1; k >= 0; --k) {
                        const o = itemAtIndex(k)
                        if (o && top < slotTop(k) + o.height / 2) to = k
                        else break
                    }
                    for (let k = cur + 1; to === cur && k < orderModel.count; ++k) {
                        const o = itemAtIndex(k)
                        if (o && bottom > slotTop(k) + o.height / 2) to = k
                        else break
                    }
                    if (to !== cur) {
                        orderModel.move(cur, to, 1)
                        refreshNotes()   // warnings live while dragging
                    }
                }
                function end(commit) {
                    if (dragName === "" || settling) return
                    const n = dragName
                    if (!commit) {
                        const cur = indexOfName(n)
                        if (cur !== dragFrom) orderModel.move(cur, dragFrom, 1)
                    }
                    const to = indexOfName(n)
                    if (commit && to !== dragFrom) commitMove(n, to)
                    settleAnim.to = slotTop(to)
                    settling = true
                    settleAnim.restart()
                }
                NumberAnimation {
                    id: settleAnim
                    target: orderList
                    property: "dragY"
                    duration: 140
                    easing.type: Easing.OutCubic
                    onFinished: {
                        orderList.dragName = ""
                        orderList.settling = false
                        orderList.sync()
                    }
                }
                // keyboard / gamepad: Alt+Up/Down or the handle's move mode
                function moveBy(n, delta) {
                    if (dragName !== "") return
                    const i = indexOfName(n)
                    const j = Math.max(0, Math.min(orderModel.count - 1, i + delta))
                    if (i < 0 || j === i) return
                    orderModel.move(i, j, 1)
                    refreshNotes()
                    commitMove(n, j)
                    Qt.callLater(() => { const it = itemAtIndex(indexOfName(n)); if (it) look.revealRow(it) })
                }

                // autoscroll the page while the lifted row is near its top / bottom edge
                Timer {
                    interval: 16
                    repeat: true
                    running: orderList.dragName !== "" && !orderList.settling
                    onTriggered: {
                        const fl = sv.contentItem
                        const p = fl.mapFromItem(null, orderList.dragScene.x, orderList.dragScene.y)
                        const edge = 64
                        let v = 0
                        if (p.y < edge) v = -Math.min(1, (edge - p.y) / edge) * 18
                        else if (p.y > fl.height - edge) v = Math.min(1, (p.y - fl.height + edge) / edge) * 18
                        if (v === 0) return
                        const y = Math.max(0, Math.min(fl.contentHeight - fl.height, fl.contentY + v))
                        if (y === fl.contentY) return
                        fl.contentY = y
                        orderList.follow()
                    }
                }
                Binding {
                    target: sv.contentItem
                    property: "interactive"
                    value: false
                    when: orderList.dragName !== ""
                    restoreMode: Binding.RestoreBindingOrValue
                }
                Shortcut {
                    sequence: "Escape"
                    enabled: orderList.dragName !== "" && !orderList.settling
                    onActivated: orderList.end(false)
                }

                move: Transition { NumberAnimation { property: "y"; duration: 180; easing.type: Easing.OutCubic } }
                moveDisplaced: Transition { NumberAnimation { property: "y"; duration: 180; easing.type: Easing.OutCubic } }
                addDisplaced: Transition { NumberAnimation { property: "y"; duration: 150; easing.type: Easing.OutCubic } }
                removeDisplaced: Transition { NumberAnimation { property: "y"; duration: 150; easing.type: Easing.OutCubic } }

                delegate: Item {
                    id: slot
                    required property string name
                    required property int index
                    readonly property bool lifted: orderList.dragName === name
                    width: orderList.width
                    height: er.implicitHeight
                    EffectRow {
                        id: er
                        objectName: "orderRow_" + slot.name
                        width: parent.width
                        opacity: slot.lifted ? 0 : 1
                        effect: orderList.byName[slot.name] || ({ name: slot.name })
                        removable: true
                        draggable: true
                        orderNotes: orderList.notes[slot.name] || []
                        expanded: look.selected === slot.name
                        reveal: look.revealRow
                        onToggleExpand: look.select(slot.name)
                        onDragStart: (x, y) => orderList.begin(slot.name, x, y)
                        onDragMove: (x, y) => orderList.drag(x, y)
                        onDragEnd: (commit) => orderList.end(commit)
                        onMoveBy: (d) => orderList.moveBy(slot.name, d)
                    }
                    // drop indicator: the gap where the dragged row lands
                    Rectangle {
                        objectName: "dropIndicator"
                        visible: slot.lifted
                        anchors.fill: parent
                        radius: Theme.radius
                        color: Theme.accentSoft
                        border.color: Theme.accent
                        border.width: 2
                    }
                }

                // the lifted row, following the pointer above the others
                EffectRow {
                    objectName: "draggedRow"
                    visible: orderList.dragName !== ""
                    z: 100
                    x: 0
                    y: orderList.dragY
                    width: orderList.width
                    effect: orderList.byName[orderList.dragName] || ({ name: orderList.dragName })
                    removable: true
                    draggable: true
                    lifted: true
                    orderNotes: orderList.notes[orderList.dragName] || []
                    expanded: look.selected === orderList.dragName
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
