// SPDX-License-Identifier: MIT-0
// Settings pane at the bottom of the Look tab: the selected effect's settings
// across the full width, in its own scroll area (visible scrollbar, wheel,
// PageUp/PageDown, and keyboard focus scrolls the focused control into view).
// Settings are grouped by their effects.json "group"; Advanced and Debug start
// collapsed. Reset per setting (in ParamRow) and for the whole effect here.
import QtQuick
import QtQuick.Controls
import QtQuick.Layouts

Rectangle {
    id: pane
    property string effect: ""      // effect name ("" = nothing selected)
    property var info: ({})         // the effect's entry from rk.effectGroups / enabledEffects
    property var params: []         // structure: replaced only when the effect / its settings change
    property var values: ({})       // key -> current value, refreshed on every config change
    property var openSections: ({})
    signal closeRequested()

    readonly property string title: info.title || effect
    readonly property string help: effect !== "" ? rk.effectHelp(effect) : ""
    readonly property var order: ["Strength", "Look", "Quality", "Inputs", "Advanced", "Debug"]
    readonly property var collapsedByDefault: ["Advanced", "Debug"]
    // [{name, params: [...]}] in display order; settings without a group first
    readonly property var sections: {
        const by = {}
        const names = []
        for (const q of params) {
            const g = q.group || ""
            if (by[g] === undefined) { by[g] = []; names.push(g) }
            by[g].push(q)
        }
        names.sort((a, b) => {
            const ia = a === "" ? -1 : (order.indexOf(a) < 0 ? 50 : order.indexOf(a))
            const ib = b === "" ? -1 : (order.indexOf(b) < 0 ? 50 : order.indexOf(b))
            return ia - ib
        })
        return names.map(n => ({ name: n, params: by[n] }))
    }
    function isChanged(q) {
        const v = values[q.key] !== undefined ? values[q.key] : q.value
        return q.isBool ? ((v >= 0.5) !== (q.def >= 0.5)) : Math.abs(v - q.def) > q.step / 2
    }
    readonly property int changedCount: { values; return params.filter(q => isChanged(q)).length }

    // Keeps the rows (and a slider being dragged) alive: only the values are
    // replaced unless the list of settings itself changed.
    function reload() {
        const list = effect !== "" ? rk.params(effect) : []
        const v = {}
        for (const q of list) v[q.key] = q.value
        const same = list.length === params.length && list.every((q, i) => q.key === params[i].key)
        if (!same) params = list
        values = v
    }
    function sectionOpen(n) {
        if (openSections[n] !== undefined) return openSections[n]
        return sections.length <= 1 || collapsedByDefault.indexOf(n) < 0
    }
    function setSection(n, on) { const o = Object.assign({}, openSections); o[n] = on; openSections = o }
    function openAll() {
        const o = {}
        for (const s of sections) o[s.name] = true
        openSections = o
    }
    function ensureVisible(item) {
        if (!item || !item.visible) return
        const fl = sv.contentItem
        const p = item.mapToItem(content, 0, 0)
        const top = p.y - Theme.s2, bottom = p.y + item.height + Theme.s2
        if (top < fl.contentY) fl.contentY = Math.max(0, top)
        else if (bottom > fl.contentY + fl.height)
            fl.contentY = Math.min(Math.max(0, content.height - fl.height), bottom - fl.height)
    }

    onEffectChanged: { openSections = ({}); params = []; reload(); sv.contentItem.contentY = 0 }
    Component.onCompleted: reload()
    Connections {
        target: rk
        // the look changed from outside (preset, hot reload, reset): refresh values
        function onConfigChanged() { if (pane.effect !== "") pane.reload() }
    }
    Connections {
        target: pane.Window.window
        function onActiveFocusItemChanged() {
            const it = pane.Window.window ? pane.Window.window.activeFocusItem : null
            for (let p = it; p; p = p.parent)
                if (p === content) { pane.ensureVisible(it); return }
        }
    }

    color: Theme.window
    implicitHeight: 200

    Rectangle { anchors.top: parent.top; width: parent.width; height: 1; color: Theme.border }

    ColumnLayout {
        anchors.fill: parent
        anchors.topMargin: 1
        spacing: 0

        // ---- header: effect name, overview, reset all -------------------------
        Rectangle {
            Layout.fillWidth: true
            color: Theme.strip
            implicitHeight: head.implicitHeight + 2 * Theme.s2
            ColumnLayout {
                id: head
                anchors.left: parent.left
                anchors.right: parent.right
                anchors.verticalCenter: parent.verticalCenter
                anchors.leftMargin: Theme.s4
                anchors.rightMargin: Theme.s2
                spacing: 0
                RowLayout {
                    Layout.fillWidth: true
                    spacing: Theme.s2
                    Label {
                        objectName: "settingsTitle"
                        Layout.fillWidth: true
                        text: pane.effect === "" ? "Settings" : "Settings: " + pane.title
                        font.pointSize: Theme.fTitle
                        font.bold: true
                        wrapMode: Text.WordWrap
                        color: Theme.text
                    }
                    Button {
                        objectName: "resetEffectButton"
                        visible: pane.params.length > 0
                        enabled: pane.changedCount > 0
                        text: "Reset all"
                        icon.name: "edit-undo"
                        flat: true
                        onClicked: { rk.resetEffect(pane.effect); pane.reload() }
                        ToolTip.visible: hovered
                        ToolTip.text: "Put every setting of " + pane.title + " back to its default"
                    }
                    ToolButton {
                        visible: pane.effect !== ""
                        text: "✕"
                        onClicked: pane.closeRequested()
                        Accessible.name: "Close the settings"
                        ToolTip.visible: hovered
                        ToolTip.text: "Close the settings"
                    }
                }
            }
        }

        ScrollView {
            id: sv
            objectName: "settingsScroll"
            Layout.fillWidth: true
            Layout.fillHeight: true
            contentWidth: availableWidth
            clip: true
            ScrollBar.vertical.policy: ScrollBar.AlwaysOn
            ScrollBar.horizontal.policy: ScrollBar.AlwaysOff
            Keys.onPressed: (e) => {
                const fl = sv.contentItem
                const page = fl.height * 0.9
                if (e.key === Qt.Key_PageDown) fl.contentY = Math.min(Math.max(0, content.height - fl.height), fl.contentY + page)
                else if (e.key === Qt.Key_PageUp) fl.contentY = Math.max(0, fl.contentY - page)
                else return
                e.accepted = true
            }

            ColumnLayout {
                id: content
                objectName: "settingsContent"
                width: sv.availableWidth
                spacing: Theme.s1

                Item { Layout.preferredHeight: Theme.s1 }

                Label {
                    objectName: "settingsEmpty"
                    visible: pane.effect === ""
                    Layout.fillWidth: true
                    Layout.margins: Theme.s4
                    wrapMode: Text.WordWrap
                    color: Theme.subtext
                    text: "Pick an effect above (⚙ or click its name) to see all of its settings here, each with its range and what it does."
                }

                Label {
                    objectName: "effectDescription"
                    visible: pane.effect !== "" && text !== ""
                    Layout.fillWidth: true
                    Layout.leftMargin: Theme.s4
                    Layout.rightMargin: Theme.s4
                    wrapMode: Text.WordWrap
                    color: Theme.subtext
                    text: pane.help !== "" ? pane.help : (pane.info.description || "")
                }

                Label {
                    visible: pane.effect !== "" && pane.params.length === 0
                    Layout.fillWidth: true
                    Layout.margins: Theme.s4
                    wrapMode: Text.WordWrap
                    color: Theme.subtext
                    text: pane.effect.startsWith("fx:")
                          ? "No sliders: this ReShade effect has no adjustable settings, or it could not be compiled."
                          : "This effect has no adjustable settings."
                }

                Repeater {
                    model: pane.sections
                    delegate: ColumnLayout {
                        id: sec
                        required property var modelData
                        readonly property bool open: pane.sectionOpen(modelData.name)
                        readonly property int changed: { pane.values; return modelData.params.filter(q => pane.isChanged(q)).length }
                        Layout.fillWidth: true
                        Layout.leftMargin: Theme.s2
                        Layout.rightMargin: Theme.s2
                        spacing: 0

                        ItemDelegate {
                            objectName: "section_" + sec.modelData.name
                            visible: sec.modelData.name !== "" && pane.sections.length > 1
                            Layout.fillWidth: true
                            onClicked: pane.setSection(sec.modelData.name, !sec.open)
                            Accessible.name: (sec.open ? "Collapse " : "Expand ") + sec.modelData.name
                            contentItem: RowLayout {
                                spacing: Theme.s2
                                Label { text: sec.open ? "▾" : "▸"; color: Theme.subtext }
                                Label {
                                    text: sec.modelData.name.toUpperCase()
                                    font.pointSize: Theme.fCaption
                                    font.bold: true
                                    font.letterSpacing: 1
                                    color: Theme.subtext
                                }
                                Label {
                                    Layout.fillWidth: true
                                    wrapMode: Text.WordWrap
                                    text: sec.modelData.params.length + (sec.modelData.params.length === 1 ? " setting" : " settings")
                                          + (sec.changed > 0 ? " · " + sec.changed + " changed" : "")
                                          + (sec.modelData.name === "Advanced" && !sec.open ? " · for fine-tuning, usually best left alone" : "")
                                    color: sec.changed > 0 ? Theme.accent : Theme.faint
                                    font.pointSize: Theme.fCaption
                                }
                            }
                        }
                        Repeater {
                            model: sec.open ? sec.modelData.params : []
                            delegate: ParamRow {
                                required property var modelData
                                Layout.fillWidth: true
                                effect: pane.effect
                                p: modelData
                                value: pane.values[modelData.key] !== undefined ? pane.values[modelData.key] : modelData.value
                            }
                        }
                    }
                }
                Item { Layout.preferredHeight: Theme.s4 }
            }
        }
    }
}
