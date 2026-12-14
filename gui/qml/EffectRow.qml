// SPDX-License-Identifier: MIT-0
// One effect in the Look tab: on/off, name + description, GPU cost and the
// settings button; its settings open in the pane at the bottom of the tab
// (EffectSettings.qml). `effect` is an entry of rk.effectGroups[].effects.
// Texts wrap (never elided).
import QtQuick
import QtQuick.Controls
import QtQuick.Layouts

Rectangle {
    id: row
    property var effect: ({})
    readonly property string name: effect.name || ""
    readonly property string title: effect.title || name
    readonly property bool active: effect.active === true
    // GPU gate (ui_logic effectGate): blocked = can't be switched on here (no AI
    // depth in Overlay mode, or an NVIDIA-only effect); badge + note say why.
    readonly property bool blocked: effect.blocked === true
    readonly property string gateBadge: effect.gateBadge || ""
    readonly property string gateNote: effect.gateNote || ""
    // Per-game hint (rk.gameHints): shown only when refrakt's effect is not recommended.
    readonly property var hint: (rk.gameHints.effects || {})[name] || null
    readonly property bool hinted: hint !== null && hint.rec !== "on"
    readonly property string hintText: !hinted ? ""
        : (hint.rec === "off" ? "Not recommended: " + hint.reason
                              : "Off unless you " + hint.unless + " (" + hint.reason + ")")
          + (hint.unverified ? " [unverified]" : "")
    property bool expanded: false   // selected: its settings are in the bottom pane
    // called with this row when it gets selected, so the list can scroll it into
    // view above the settings pane (only the row that should be revealed sets it)
    property var reveal: null
    onExpandedChanged: if (expanded && reveal) Qt.callLater(() => reveal(row))
    // "Enabled" section: remove button, and up/down when the order is manual.
    property bool removable: false
    property bool movable: false
    property bool canUp: false
    property bool canDown: false
    signal toggleExpand()

    radius: Theme.radius
    color: expanded ? Theme.accentSoft : active ? Theme.card : "transparent"
    border.color: expanded ? Theme.accent : active ? Theme.border : Qt.rgba(Theme.border.r, Theme.border.g, Theme.border.b, 0.5)
    border.width: 1
    implicitHeight: col.implicitHeight + 2 * Theme.s2

    ColumnLayout {
        id: col
        anchors.fill: parent
        anchors.margins: Theme.s2
        spacing: Theme.s2

        RowLayout {
            Layout.fillWidth: true
            spacing: Theme.s2
            Switch {
                objectName: "effectSwitch_" + row.name
                checked: row.active
                // greyed out, not hidden; an effect already on can still be switched off
                enabled: !row.blocked || row.active
                onToggled: rk.setEffectOn(row.name, checked)
                Accessible.name: row.title + (checked ? " on" : " off")
                Accessible.description: row.gateNote
                ToolTip.visible: swHover.hovered && row.gateNote !== ""
                ToolTip.text: row.gateNote
                HoverHandler { id: swHover }
            }
            ColumnLayout {
                Layout.fillWidth: true
                spacing: 0
                RowLayout {
                    Layout.fillWidth: true
                    spacing: Theme.s1
                    Label {
                        text: row.title
                        font.bold: row.active
                        color: row.active ? Theme.text : row.blocked ? Theme.faint : Theme.subtext
                        wrapMode: Text.WordWrap
                        Layout.fillWidth: true
                        TapHandler { enabled: row.effect.hasParams === true; onTapped: row.toggleExpand() }
                    }
                    // Requirement tags: what the effect needs and whether the current
                    // mode has it (Inject: the game's depth; Overlay: the AI switches).
                    Chip {
                        objectName: "gateBadge"
                        visible: row.gateBadge !== ""
                        text: row.gateBadge
                        tint: row.blocked ? Theme.warn : Theme.subtext
                        ToolTip.visible: gateMa.containsMouse
                        ToolTip.text: row.gateNote
                        MouseArea { id: gateMa; anchors.fill: parent; hoverEnabled: true }
                    }
                    Label {
                        visible: row.effect.needsDepth === true && row.gateBadge === ""
                        text: rk.depthUsable ? "depth" : "needs AI depth (off)"
                        color: rk.depthUsable ? Theme.accent : Theme.warn
                        font.pointSize: Theme.fCaption
                    }
                    Chip {
                        objectName: "hintBadge"
                        visible: row.hinted
                        text: row.hinted && row.hint.rec === "off" ? "not for this game" : "game has its own"
                        tint: row.hinted && row.hint.rec === "off" && row.active ? Theme.warn : Theme.subtext
                        ToolTip.visible: hintMa.containsMouse
                        ToolTip.text: row.hintText
                        MouseArea { id: hintMa; anchors.fill: parent; hoverEnabled: true }
                    }
                    Label {
                        visible: row.effect.needsMotion === true
                        text: rk.motionUsable ? "motion" : "needs motion (off)"
                        color: rk.motionUsable ? Theme.accent : Theme.warn
                        font.pointSize: Theme.fCaption
                    }
                }
                Label {
                    Layout.fillWidth: true
                    text: row.effect.description || ""
                    color: Theme.subtext
                    font.pointSize: Theme.fCaption
                    wrapMode: Text.WordWrap
                }
                Label {
                    objectName: "gateNote"
                    visible: row.gateNote !== "" && (row.blocked || row.active || row.expanded)
                    Layout.fillWidth: true
                    text: row.gateNote
                    color: row.blocked ? Theme.warn : Theme.subtext
                    font.pointSize: Theme.fCaption
                    wrapMode: Text.WordWrap
                }
                Label {
                    visible: row.hinted && (row.active || row.expanded)
                    Layout.fillWidth: true
                    text: row.hintText
                    color: row.hinted && row.hint.rec === "off" ? Theme.warn : Theme.subtext
                    font.pointSize: Theme.fCaption
                    wrapMode: Text.WordWrap
                }
            }
            Label {
                visible: row.active && (row.effect.costText || "") !== ""
                text: row.effect.costText || ""
                color: Theme.subtext
                font.pointSize: Theme.fCaption
                Layout.minimumWidth: 52
                horizontalAlignment: Text.AlignRight
            }
            ToolButton {
                visible: row.movable
                enabled: row.canUp
                text: "↑"
                onClicked: rk.moveEnabled(row.name, -1)
                Accessible.name: "Move " + row.title + " up"
                ToolTip.visible: hovered
                ToolTip.text: "Run earlier"
            }
            ToolButton {
                visible: row.movable
                enabled: row.canDown
                text: "↓"
                onClicked: rk.moveEnabled(row.name, 1)
                Accessible.name: "Move " + row.title + " down"
                ToolTip.visible: hovered
                ToolTip.text: "Run later"
            }
            ToolButton {
                objectName: "settingsButton"
                visible: row.effect.hasParams === true
                text: "⚙"
                checkable: true
                checked: row.expanded
                onClicked: row.toggleExpand()
                Accessible.name: (row.expanded ? "Hide settings of " : "Show settings of ") + row.title
                ToolTip.visible: hovered
                ToolTip.text: row.expanded ? "Hide settings" : "Settings (shown at the bottom)"
            }
            ToolButton {
                visible: row.removable
                text: "×"
                font.pointSize: Theme.fTitle
                onClicked: rk.removeEffect(row.name)
                Accessible.name: "Remove " + row.title
                ToolTip.visible: hovered
                ToolTip.text: "Remove from the look"
            }
        }
    }
}
